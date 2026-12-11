"""Design2Code default Chromium screenshot; lossless CSS-pixel tiles on capture failure."""

import argparse, base64, io, math, os
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright, Error


def capture(html, png):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(Path(html).resolve().as_uri(), timeout=60000)
        fixed = os.environ.get("WEB_STABLE_CAPTURE") == "1"
        if fixed:
            # Freeze the same finite/infinite animations that Playwright disables during a screenshot,
            # but before measuring the page, so color-only variants have the same layout.
            page.evaluate("""async () => {
     await document.fonts.ready;
     for (const a of document.getAnimations()) {
       try {if (Number.isFinite(a.effect.getComputedTiming().endTime)) {a.finish();a.pause()} else a.cancel()} catch(e){}
     }
     await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
   }""")
        if not fixed:
            try:
                page.screenshot(
                    path=png, full_page=True, animations="disabled", timeout=60000
                )
                browser.close()
                return
            except Error:
                pass
        session = page.context.new_cdp_session(page)
        s = session.send("Page.getLayoutMetrics")["cssContentSize"]
        w, h = math.ceil(s["width"]), math.ceil(s["height"])
        if min(w, h) < 1 or w * h > (288300000):
            raise ValueError(f"unsafe canvas dimensions {w}x{h}")
        canvas = Image.new("RGB", (w, h))
        for y in range(0, h, 2048):
            for x in range(0, w, 2048):
                size = (min(2048, w - x), min(2048, h - y))
                clip = dict(x=x, y=y, width=size[0], height=size[1], scale=1)
                tile = Image.open(
                    io.BytesIO(
                        base64.b64decode(
                            session.send(
                                "Page.captureScreenshot",
                                dict(
                                    format="png", clip=clip, captureBeyondViewport=True
                                ),
                            )["data"]
                        )
                    )
                )
                if tile.size != size:
                    raise ValueError("tile size mismatch")
                canvas.paste(tile, (x, y))
        canvas.save(png)
        browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--html")
    p.add_argument("--png")
    a = p.parse_args()
    capture(a.html, a.png)
