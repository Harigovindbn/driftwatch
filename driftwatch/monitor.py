"""The drift monitor: compares a batch of live data with the reference data.

Signals checked per batch
  - each numeric input:     PSI + KS test, and the share of empty values
  - each categorical input: PSI over categories, unseen categories, empty values
  - the model's score:      PSI of the prediction distribution
  - performance (once labels arrive): accuracy vs. the accuracy at approval

Each signal gets a status: ok / warn / alert, plus a plain-English reason.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from . import stats

STATUS_RANK = {"ok": 0, "warn": 1, "alert": 2}


@dataclass
class Config:
    psi_bins: int = 10
    psi_warn: float = 0.10          # common industry rule of thumb
    psi_alert: float = 0.20
    ks_alpha: float = 1e-3          # KS only counts when p is tiny ...
    ks_min_stat: float = 0.10       # ... and the CDF gap is big enough to matter
    chi2_alpha: float = 1e-3        # category mix: chi-square p is tiny ...
    chi2_min_tvd: float = 0.06      # ... and at least 6% of rows moved category
    missing_min_delta: float = 0.05  # +5 percentage points of empty values
    missing_alpha: float = 1e-3
    unseen_alert_share: float = 0.02
    pred_psi_alert: float = 0.20
    perf_window: int = 3            # labelled batches pooled for accuracy
    perf_min_drop: float = 0.04     # at least 4 accuracy points ...
    perf_z: float = 3.0             # ... and 3 standard errors below baseline
    persistence: int = 2            # consecutive alerting batches before raising

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _fmt(x: float) -> str:
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.3g}"


def _worst(statuses) -> str:
    return max(statuses, key=lambda s: STATUS_RANK[s], default="ok")


class DriftMonitor:
    def __init__(self, reference: pd.DataFrame, numeric: list[str], categorical: list[str],
                 score: str | None = None, target: str | None = None,
                 threshold: float = 0.5, config: Config | None = None):
        self.config = config or Config()
        self.numeric, self.categorical = list(numeric), list(categorical)
        self.score, self.target, self.threshold = score, target, threshold
        self.n_ref = len(reference)
        c = self.config
        self.ref = {}
        for f in self.numeric:
            x = reference[f].astype(float).to_numpy()
            self.ref[f] = {
                "values": x, "edges": stats.quantile_edges(x, c.psi_bins),
                "missing": int(np.isnan(x).sum()), "median": float(np.nanmedian(x)),
                "iqr": float(np.nanpercentile(x, 75) - np.nanpercentile(x, 25)) or 1.0,
            }
            self.ref[f]["shares"] = stats.bin_shares(x, self.ref[f]["edges"])
        for f in self.categorical:
            col = reference[f]
            cats = sorted(col.dropna().astype(str).unique().tolist())
            self.ref[f] = {
                "categories": cats, "missing": int(col.isna().sum()),
                "shares": stats.category_shares(col.dropna().astype(str).tolist(), cats),
            }
        if score:
            s = reference[score].astype(float).to_numpy()
            self.ref[score] = {"values": s, "edges": stats.quantile_edges(s, c.psi_bins),
                               "mean": float(np.mean(s))}
        if score and target and target in reference:
            y = reference[target].astype(int).to_numpy()
            pred = (reference[score].astype(float).to_numpy() >= threshold).astype(int)
            self.baseline_accuracy = float((pred == y).mean())
            self.baseline_auc = stats.auc(y, reference[score].to_numpy())
        else:
            self.baseline_accuracy = self.baseline_auc = None

    # ------------------------------------------------------------------ inputs
    def _missing_check(self, f: str, col: pd.Series) -> dict:
        c = self.config
        n = len(col)
        miss = int(col.isna().sum())
        ref_rate = self.ref[f]["missing"] / self.n_ref
        cur_rate = miss / n if n else 0.0
        _, p = stats.two_proportion_z(self.ref[f]["missing"], self.n_ref, miss, n)
        alert = (cur_rate - ref_rate) >= c.missing_min_delta and p < c.missing_alpha
        return {"missing_ref": round(ref_rate, 4), "missing_cur": round(cur_rate, 4),
                "missing_p": p, "missing_alert": bool(alert)}

    def _numeric(self, f: str, col: pd.Series) -> dict:
        c, r = self.config, self.ref[f]
        x = col.astype(float).to_numpy()
        cur_shares = stats.bin_shares(x, r["edges"])
        psi = stats.psi_from_shares(r["shares"], cur_shares)
        d, p = stats.ks_2samp(r["values"], x)
        out = {"feature": f, "kind": "numeric", "psi": round(psi, 4), "ks_stat": round(d, 4),
               "ks_p": p, "median_ref": r["median"],
               "median_cur": float(np.nanmedian(x)) if np.any(~np.isnan(x)) else float("nan")}
        out.update(self._missing_check(f, col))
        reasons, status = [], "ok"
        ks_hit = p < c.ks_alpha and d >= c.ks_min_stat
        if psi >= c.psi_alert or ks_hit:
            status = "alert"
            cur_iqr = float(np.nanpercentile(x, 75) - np.nanpercentile(x, 25))
            spread = cur_iqr / r["iqr"]
            moved = abs(out["median_cur"] - r["median"]) / r["iqr"]
            if moved < 0.1 and (spread > 1.2 or spread < 0.83):
                word = "wider" if spread > 1 else "narrower"
                reasons.append(f"Spread got {word}: middle 50% of values spans "
                               f"{_fmt(cur_iqr)} vs {_fmt(r['iqr'])} (PSI {psi:.2f}, KS {d:.2f}).")
            else:
                direction = "up" if out["median_cur"] > r["median"] else "down"
                reasons.append(f"Values moved {direction}: median {_fmt(r['median'])} -> "
                               f"{_fmt(out['median_cur'])} (PSI {psi:.2f}, KS {d:.2f}).")
        elif psi >= c.psi_warn:
            status = "warn"
            reasons.append(f"Small shift (PSI {psi:.2f}); watch it.")
        if out["missing_alert"]:
            status = "alert"
            reasons.append(f"Empty in {out['missing_cur']:.0%} of rows "
                           f"(normally {out['missing_ref']:.0%}).")
        out["status"], out["reasons"] = status, reasons
        return out

    def _categorical(self, f: str, col: pd.Series) -> dict:
        c, r = self.config, self.ref[f]
        vals = col.dropna().astype(str).tolist()
        cur = stats.category_shares(vals, r["categories"])
        psi = stats.psi_from_shares(r["shares"], cur)
        unseen_share = float(cur[-1])
        unseen_vals = sorted({v for v in vals if v not in set(r["categories"])})
        out = {"feature": f, "kind": "categorical", "psi": round(psi, 4),
               "unseen_share": round(unseen_share, 4), "unseen_values": unseen_vals[:5]}
        out.update(self._missing_check(f, col))
        reasons, status = [], "ok"
        if unseen_share >= c.unseen_alert_share:
            status = "alert"
            reasons.append(f"New value(s) never seen in training: "
                           f"{', '.join(repr(v) for v in unseen_vals[:3])} "
                           f"({unseen_share:.0%} of rows).")
        chi, chi_p = stats.chi2_goodness(r["shares"], cur * len(vals))
        tvd = stats.total_variation(r["shares"][:-1], cur[:-1])
        out.update({"chi2": round(chi, 2), "chi2_p": chi_p, "tvd": round(tvd, 4)})
        chi_hit = chi_p < c.chi2_alpha and tvd >= c.chi2_min_tvd
        if psi >= c.psi_alert or chi_hit:
            status = "alert"
            diffs = cur[:-1] - r["shares"][:-1]
            i = int(np.argmax(np.abs(diffs)))
            reasons.append(f"Mix changed: '{r['categories'][i]}' {r['shares'][i]:.0%} -> "
                           f"{cur[i]:.0%} of rows (PSI {psi:.2f}, {tvd:.0%} of rows moved).")
        elif psi >= c.psi_warn and status == "ok":
            status = "warn"
            reasons.append(f"Small change in mix (PSI {psi:.2f}); watch it.")
        if out["missing_alert"]:
            status = "alert"
            reasons.append(f"Empty in {out['missing_cur']:.0%} of rows "
                           f"(normally {out['missing_ref']:.0%}).")
        out["status"], out["reasons"] = status, reasons
        return out

    def _prediction(self, batch: pd.DataFrame) -> dict:
        c, r = self.config, self.ref[self.score]
        s = batch[self.score].astype(float).to_numpy()
        psi = stats.psi_numeric(r["values"], s, edges=r["edges"])
        mean_cur = float(np.mean(s))
        status = "alert" if psi >= c.pred_psi_alert else ("warn" if psi >= c.psi_warn else "ok")
        reasons = []
        if status != "ok":
            reasons.append(f"Model scores shifted: average {r['mean']:.2f} -> {mean_cur:.2f} "
                           f"(PSI {psi:.2f}).")
        return {"feature": self.score, "kind": "prediction", "psi": round(psi, 4),
                "mean_ref": round(r["mean"], 4), "mean_cur": round(mean_cur, 4),
                "status": status, "reasons": reasons}

    def check(self, batch: pd.DataFrame) -> dict:
        """Check one batch of live inputs (labels not needed)."""
        features = [self._numeric(f, batch[f]) for f in self.numeric if f in batch]
        features += [self._categorical(f, batch[f]) for f in self.categorical if f in batch]
        pred = self._prediction(batch) if self.score and self.score in batch else None
        statuses = [x["status"] for x in features] + ([pred["status"]] if pred else [])
        return {"n_rows": int(len(batch)), "features": features, "prediction": pred,
                "status": _worst(statuses)}

    # ------------------------------------------------------------- performance
    def check_performance(self, labelled: pd.DataFrame) -> dict:
        """Compare accuracy on labelled live data with the accuracy at approval."""
        c = self.config
        y = labelled[self.target].astype(int).to_numpy()
        s = labelled[self.score].astype(float).to_numpy()
        n = len(y)
        acc = float(((s >= self.threshold).astype(int) == y).mean()) if n else float("nan")
        base = self.baseline_accuracy
        se = math.sqrt(base * (1 - base) / n) if n else float("inf")
        drop = base - acc
        z = drop / se if se > 0 else 0.0
        if drop >= c.perf_min_drop and z >= c.perf_z:
            status = "alert"
        elif drop >= c.perf_min_drop / 2 and z >= 2:
            status = "warn"
        else:
            status = "ok"
        reasons = []
        if status != "ok":
            reasons.append(f"Accuracy on the latest labelled data is {acc:.1%} vs "
                           f"{base:.1%} at approval ({drop * 100:.1f} points lower, "
                           f"n={n}).")
        return {"n_labelled": n, "accuracy": round(acc, 4), "baseline_accuracy": round(base, 4),
                "drop": round(drop, 4), "z": round(z, 2),
                "auc": round(stats.auc(y, s), 4) if n else None,
                "baseline_auc": round(self.baseline_auc, 4),
                "status": status, "reasons": reasons}


def config_fingerprint(config: Config) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode()).hexdigest()
