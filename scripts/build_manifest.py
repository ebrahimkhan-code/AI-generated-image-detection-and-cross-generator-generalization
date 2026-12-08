"""Build data/manifest.csv from a folder layout:

  data/real/*.{jpg,png}          -> generator "real", label 0
  data/fake/<generator>/*.{...}  -> generator <name>, label 1

GenImage / ForenSynths can be used by symlinking their per-generator folders into data/fake/<name>/
(and their real folders into data/real/). Splits are random 70/15/15 within each generator (seeded).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def split_col(n, rng, frac=(0.7, 0.15, 0.15)):
    idx = rng.permutation(n)
    s = np.empty(n, dtype=object)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    s[idx[:a]], s[idx[a:b]], s[idx[b:]] = "train", "val", "test"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_per_gen", type=int, default=None, help="cap images per generator (balance)")
    a = ap.parse_args()
    root, rng = Path(a.data), np.random.default_rng(a.seed)
    groups = {"real": sorted(p for p in (root / "real").rglob("*") if p.suffix.lower() in EXT)}
    for d in sorted((root / "fake").iterdir()):
        if d.is_dir():
            groups[d.name] = sorted(p for p in d.rglob("*") if p.suffix.lower() in EXT)
    frames = []
    for g, paths in groups.items():
        if a.max_per_gen:
            paths = paths[: a.max_per_gen]
        if not paths:
            continue
        frames.append(pd.DataFrame(dict(path=[str(p.resolve()) for p in paths], label=int(g != "real"),
                                        generator=g, split=split_col(len(paths), rng))))
    m = pd.concat(frames, ignore_index=True)
    out = Path(a.out or root / "manifest.csv")
    m.to_csv(out, index=False)
    print(m.groupby(["generator", "split"]).size().unstack(fill_value=0))
    print("wrote", out)


if __name__ == "__main__":
    main()
