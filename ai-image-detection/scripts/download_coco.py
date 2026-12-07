"""Download COCO val2017 images (5k) + captions into data/real and data/captions.json.
Usage: python scripts/download_coco.py --n 2000
"""
import argparse, io, json, zipfile, urllib.request
from pathlib import Path

IMG = "http://images.cocodataset.org/zips/val2017.zip"
ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def fetch(url):
    print("downloading", url)
    return urllib.request.urlopen(url).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    out = Path(a.out); (out / "real").mkdir(parents=True, exist_ok=True)
    ann = zipfile.ZipFile(io.BytesIO(fetch(ANN)))
    caps = json.load(ann.open("annotations/captions_val2017.json"))
    id2file = {i["id"]: i["file_name"] for i in caps["images"]}
    first = {}
    for c in caps["annotations"]:
        first.setdefault(id2file[c["image_id"]], c["caption"].strip())
    z = zipfile.ZipFile(io.BytesIO(fetch(IMG)))
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[: a.n]
    for n in names:
        (out / "real" / Path(n).name).write_bytes(z.read(n))
    json.dump({Path(n).name: first[Path(n).name] for n in names}, open(out / "captions.json", "w"), indent=0)
    print(f"saved {len(names)} images + captions to {out}")


if __name__ == "__main__":
    main()
