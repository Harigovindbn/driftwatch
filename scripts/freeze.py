"""Record SHA-256 hashes of the detection code and config (run once, before the held-out set)."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from driftwatch.monitor import Config, config_fingerprint  # noqa: E402

FILES = ["driftwatch/stats.py", "driftwatch/monitor.py", "driftwatch/stream.py",
         "driftwatch/evaluate.py", "driftwatch/simulate.py", "driftwatch/model.py"]


def file_hashes():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FILES}


if __name__ == "__main__":
    out = ROOT / "eval" / "FROZEN.json"
    if out.exists() and "--force" not in sys.argv:
        sys.exit("eval/FROZEN.json already exists; the rules are frozen.")
    out.write_text(json.dumps({
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config": Config().to_dict(), "config_sha256": config_fingerprint(Config()),
        "files": file_hashes()}, indent=1))
    print("frozen:", out.relative_to(ROOT))
