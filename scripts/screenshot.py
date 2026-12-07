"""Save docs/screenshot.png from index.html (needs: pip install playwright)."""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 1500}, device_scale_factor=2)
    pg.goto((ROOT / "index.html").as_uri())
    pg.evaluate("document.querySelector('.intro').style.display='none';"
                "document.querySelectorAll('.card')[0].style.display='none'")
    y = pg.evaluate("document.querySelectorAll('.card')[3].getBoundingClientRect().bottom")
    pg.screenshot(path=str(ROOT / "docs" / "screenshot.png"),
                  clip={"x": 0, "y": 0, "width": 1280, "height": y + 16})
    b.close()
