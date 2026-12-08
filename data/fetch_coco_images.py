"""Fetch the selected COCO validation images without downloading the full archive."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

root = Path(__file__).resolve().parent
names = json.loads((root / "captions.json").read_text(encoding="utf-8"))


def fetch(name):
    target = root / "real" / name
    if target.is_file():
        return
    temporary = target.with_suffix(".part")
    for host in (
        "https://s3.amazonaws.com/images.cocodataset.org",
        "http://images.cocodataset.org",
    ):
        try:
            with urlopen(f"{host}/val2017/{name}", timeout=25) as response:
                temporary.write_bytes(response.read())
            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(target)
            return
        except (OSError, ValueError) as error:
            failure = error
    print(f"{name}: {failure}", flush=True)


with ThreadPoolExecutor(max_workers=20) as pool:
    for index, _ in enumerate(pool.map(fetch, names), 1):
        if index % 100 == 0:
            print(f"COCO: {index}/{len(names)} checked", flush=True)
count = sum((root / "real" / name).is_file() for name in names)
print(f"COCO: {count}/{len(names)} ready", flush=True)
raise SystemExit(count != len(names))
