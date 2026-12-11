"""Exact Design2Code OCR-free block statistics, computed in stripes.
RGB ranges intentionally wrap uint8 just like cv2.inRange in the release.
"""

from pathlib import Path
import subprocess, sys
import numpy as np
from PIL import Image


def install():
    from Design2Code.metrics import ocr_free_utils as o, visual_score as v
    from pathlib import Path

    def blocks(name):
        html, tag0, tag1, p0, p1 = o.get_itermediate_names(name)
        for tag, p, offset in [(tag0, p0, 0), (tag1, p1, 50)]:
            o.process_html(html, tag, offset)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(o.__file__).parent / "screenshot_single.py"),
                    "--html",
                    tag,
                    "--png",
                    p,
                ],
                check=True,
            )
        import os

        with Image.open(p0) as im0, Image.open(p1) as im1:
            mismatch = im0.size != im1.size
        if mismatch or os.environ.get("WEB_STABLE_CAPTURE") == "1":
            for tag, p in [(html, name), (tag0, p0), (tag1, p1)]:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(o.__file__).parent / "screenshot_single.py"),
                        "--html",
                        tag,
                        "--png",
                        p,
                    ],
                    check=True,
                    env=dict(os.environ, WEB_STABLE_CAPTURE="1"),
                )
        tree = o.flatten_tree(o.extract_text_with_color(tag0))
        result = stat_blocks(name, p0, p1, tree)
        import os

        if os.environ.get("WEB_COMPARE"):
            pts = o.find_different_pixels(p0, p1)
            baseline = (
                o.get_blocks_from_image_diff_pixels(p0, tree, pts)
                if pts is not None
                else []
            )
            assert result == baseline, (
                name,
                len(result),
                len(baseline),
                next(((x, y) for x, y in zip(result, baseline) if x != y), None),
            )
        for f in [tag0, tag1, p0, p1]:
            Path(f).unlink()
        return result

    # During official merge search, the same block texts are scored repeatedly.
    from functools import lru_cache
    from difflib import SequenceMatcher

    @lru_cache(maxsize=262144)
    def ratio(a, b):
        return SequenceMatcher(None, a, b).ratio()

    v.calculate_similarity = lambda a, b, max_distance=1.42: ratio(a["text"], b["text"])
    context = v.adjust_cost_for_context
    v.adjust_cost_for_context = lambda m, consecutive_bonus=1.0, window_size=20: (
        m if consecutive_bonus == 0 else context(m, consecutive_bonus, window_size)
    )
    v.get_blocks_ocr_free = blocks


def stat_blocks(name, p0, p1, tree):
    stats = {}
    with Image.open(name) as raw, Image.open(p0) as a, Image.open(p1) as b:
        w, h = a.size
        if b.size != a.size:
            raise ValueError(f"color-only screenshots disagree: {a.size}, {b.size}")
        for y0 in range(0, h, 384):
            box = (0, y0, w, min(y0 + 384, h))
            A = np.asarray(a.crop(box).convert("RGB"))
            B = np.asarray(b.crop(box).convert("RGB"))
            # Compute the same modular +50 then signed absolute difference as the scalar implementation.
            keep = np.all(
                np.abs((A + np.uint8(50)).astype(np.int16) - B.astype(np.int16)) <= 8,
                axis=2,
            )
            ys, xs = np.nonzero(keep)
            if not len(xs):
                continue
            # A screenshot can occasionally differ in size after HTML recoloring; never silently crop.
            if xs.max() >= raw.width or ys.max() + y0 >= raw.height:
                raise ValueError("text pixel outside original screenshot")
            pix = A[ys, xs].astype(np.int32)
            codes = (pix[:, 0] << 16) | (pix[:, 1] << 8) | pix[:, 2]
            colors = np.asarray(raw.crop(box).convert("RGB"))[ys, xs]
            ys += y0
            order = np.argsort(codes)
            idx = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
            keys = codes[order][idx]
            counts = np.diff(np.r_[idx, len(order)])
            vals = np.column_stack(
                [
                    np.minimum.reduceat(xs[order], idx),
                    np.minimum.reduceat(ys[order], idx),
                    np.maximum.reduceat(xs[order], idx),
                    np.maximum.reduceat(ys[order], idx),
                    counts,
                    np.add.reduceat(colors[order], idx, axis=0, dtype=np.int64),
                ]
            )
            for k, row in zip(keys, vals):
                prev = stats.get(k)
                if prev is None:
                    stats[k] = row.copy()
                else:
                    prev[:2] = np.minimum(prev[:2], row[:2])
                    prev[2:4] = np.maximum(prev[2:4], row[2:4])
                    prev[4:] += row[4:]
    if not stats:
        return []
    keys = np.array(list(stats))
    rgb = np.column_stack([keys >> 16, (keys >> 8) & 255, keys & 255])
    values = np.array(list(stats.values()))
    blocks = []
    for t, hexcolor in tree:
        try:
            c = np.array(list(bytes.fromhex(hexcolor.lstrip("#"))), dtype=np.uint8)
        except (ValueError, TypeError):
            continue
        if c.shape != (3,):
            continue
        rows = values[np.all((rgb >= c - 4) & (rgb <= c + 4), axis=1)]
        if not len(rows):
            continue
        x, y = rows[:, :2].min(axis=0)
        X, Y = rows[:, 2:4].max(axis=0)
        total = rows[:, 4:].sum(axis=0)
        blocks.append(
            dict(
                text=t.lower(),
                bbox=(x / w, y / h, (X - x + 1) / w, (Y - y + 1) / h),
                color=tuple(total[1:] // total[0]),
            )
        )
    return blocks
