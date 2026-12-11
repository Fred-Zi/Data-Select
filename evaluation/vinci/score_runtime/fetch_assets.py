"""Install fixed upstream scoring implementations and metric weights in the CPU image."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request


def install(root):
    assets = json.loads(Path(__file__).with_name("assets.json").read_bytes())

    def fetch(item):
        name, (url, expected) = item
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        for i in range(4):
            try:
                with (
                    urllib.request.urlopen(url, timeout=180) as src,
                    tmp.open("wb") as out,
                ):
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(f"Checksum mismatch: {name}")
                tmp.replace(dest)
                return
            except Exception:
                tmp.unlink(missing_ok=True)
                if i == 3:
                    raise
                time.sleep(2**i)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, assets.items()))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
