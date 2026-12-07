"""Tiny synthetic dataset for smoke-testing the pipeline WITHOUT downloads or GPUs.

'Real' images are smooth random scenes; each fake 'generator' adds a different artifact
(periodic grid / high-frequency noise / over-smoothing / checkerboard). This is NOT a substitute for the real
experiments, it only verifies that the code runs end to end.
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def scene(rng, s=256):
    img = Image.fromarray(rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)).resize((s, s), Image.BICUBIC)
    a = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:s, 0:s]
    for _ in range(3):
        cx, cy, r = rng.integers(0, s, 2).tolist() + [rng.integers(15, 60)]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        a[m] = rng.integers(0, 255, 3)
    a += rng.normal(0, 3, a.shape)
    return a


ART = {
    "grid": lambda a, rng: a + 8 * np.sin(np.arange(a.shape[1]) * 2 * np.pi / 4)[None, :, None],
    "hfnoise": lambda a, rng: a + rng.normal(0, 10, a.shape),
    "smooth": lambda a, rng: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))).astype(np.float32),
    "checker": lambda a, rng: a + 7 * (((np.arange(a.shape[0])[:, None] + np.arange(a.shape[1])[None, :]) % 2) * 2 - 1)[..., None],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    out, rng = Path(a.out), np.random.default_rng(0)
    (out / "real").mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        Image.fromarray(np.clip(scene(rng), 0, 255).astype(np.uint8)).save(out / "real" / f"r{i}.jpg", quality=95)
    for g, f in ART.items():
        (out / "fake" / g).mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            Image.fromarray(np.clip(f(scene(rng), rng), 0, 255).astype(np.uint8)).save(out / "fake" / g / f"{g}{i}.png")
    print("synthetic data in", out)


if __name__ == "__main__":
    main()
