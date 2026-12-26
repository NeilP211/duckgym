"""Open the running demo page in a headless browser, check it, and capture docs/hero.gif.

    uv run --with playwright python scripts/demo_capture.py [--shot page.png] [--gif docs/hero.gif]

Builds the page, serves it on a free local port and opens it. Fails on any request besides the page itself, on any
console message or page error, and when the exhibit, the squares or the replays are not there. The GIF is one
screenshot per step of the first exhibit, the finished one first so that a still preview shows the whole story.
Playwright is not a dependency of the project. It drives the installed Chrome (--channel).
"""

from __future__ import annotations

import argparse
import functools
import http.server
import io
import json
import sys
import tempfile
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo  # noqa: E402 - lives beside this script


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gif", type=Path, help="write the replay of the first exhibit as a GIF")
    p.add_argument("--shot", type=Path, help="write a screenshot of the whole page")
    p.add_argument("--channel", default="chrome", help="browser channel for Playwright")
    args = p.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as play:
        page_file = Path(tmp) / "index.html"
        demo.main(["--build-only", "--out", str(page_file)])
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=tmp))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/"
        browser = play.chromium.launch(channel=args.channel, args=["--mute-audio"])
        page = browser.new_page(viewport={"width": 1200, "height": 800})
        requests, noise = [], []
        page.on("request", lambda r: requests.append(r.url))
        page.on("console", lambda m: noise.append(m.text))
        page.on("pageerror", lambda e: noise.append(str(e)))
        page.goto(url)
        page.wait_for_timeout(10_000)  # the exhibit plays through on its own
        seen = page.evaluate("""() => ({
            unrevealed: document.querySelectorAll('.later').length,
            lamps: document.querySelectorAll('.lamps li').length,
            squares: document.querySelectorAll('.squares .sq').length,
            replays: document.querySelectorAll('#replays .replay').length})""")
        page.click("#odd")
        page.click("[data-seed='12']")
        page.click("[data-move='1']")
        page.locator(".evaluation[data-run='B-s12'] .sq").nth(150).click()
        seen["after_clicks"] = page.locator("#replays .replay .say").count()
        if args.shot:
            page.wait_for_timeout(1_500)
            page.screenshot(path=args.shot, full_page=True)
        if args.gif:
            box = page.evaluate("clearInterval(timer), scrollTo(0, 0), "
                                "document.querySelector('#exhibit').getBoundingClientRect().toJSON()")
            last = page.evaluate("LAST")
            frames = []
            for step in [last, *range(last)]:
                page.evaluate(f"seek({step})")
                shot = page.screenshot(clip={k: round(box[k]) for k in ("x", "y", "width", "height")})
                frames.append(Image.open(io.BytesIO(shot)).convert("RGB"))
            palette = frames[0].quantize(128)
            frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
            frames[0].save(args.gif, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                           duration=[5000] + [850] * last)
            print(f"wrote {args.gif}: {args.gif.stat().st_size:,} bytes, {frames[0].size}, {len(frames)} frames")
        browser.close()
        server.shutdown()
    want = {"unrevealed": 0, "lamps": 10, "squares": 7 * 240, "replays": 3}
    ok = {k: seen[k] for k in want} == want and seen["after_clicks"] > 0 and requests == [url] and not noise
    print(f"page: {json.dumps(seen)}")
    print(f"requests: {len(requests)}, only the page: {requests == [url]}; console messages and errors: {len(noise)}")
    for line in noise:
        print(f"  {line}")
    print(f"browser check: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
