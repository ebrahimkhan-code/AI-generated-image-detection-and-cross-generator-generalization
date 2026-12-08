"""Manifest-driven dataset.

Manifest CSV columns: path, label (0=real, 1=fake), generator ("real" for real images), split (train/val/test).
"""
import io
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])


def load_manifest(path):
    df = pd.read_csv(path)
    missing = {"path", "label", "generator", "split"} - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    return df


def generators(df):
    return sorted(g for g in df.generator.unique() if g != "real")


def select_train(df, train_gens, split):
    """Real images + fakes from the chosen generators, for a given split."""
    d = df[df.split == split]
    return d[(d.label == 0) | d.generator.isin(train_gens)].reset_index(drop=True)


# ---- degradations (used both as training augmentation and as test-time robustness probes)
def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img, sigma):
    return img.filter(ImageFilter.GaussianBlur(sigma))


def rescale(img, s):
    w, h = img.size
    nw, nh = max(8, int(round(w * s))), max(8, int(round(h * s)))
    return img.resize((nw, nh), Image.BILINEAR)


def apply_degrade(img, spec):
    """spec: None or (kind, value) with kind in jpeg|blur|resize."""
    if spec is None:
        return img
    kind, v = spec
    return {"jpeg": jpeg, "blur": blur, "resize": rescale}[kind](img, v)


class RandomDegrade:
    def __init__(self, cfg, rng=None):
        self.c = cfg or {}
        self.rng = rng or np.random.default_rng()

    def __call__(self, img):
        c, r = self.c, self.rng
        if r.random() < c.get("resize_p", 0):
            img = rescale(img, r.uniform(*c["resize_scale"]))
        if r.random() < c.get("blur_p", 0):
            img = blur(img, r.uniform(*c["blur_sigma"]))
        if r.random() < c.get("jpeg_p", 0):
            img = jpeg(img, r.integers(c["jpeg_quality"][0], c["jpeg_quality"][1] + 1))
        return img


def build_transform(cfg, model_name, train, degrade=None):
    mean, std = CLIP if model_name == "clip_linear" else IMAGENET
    s = cfg["img_size"]
    ops = []
    fq = cfg.get("force_jpeg_quality")
    if fq:
        ops.append(lambda im: jpeg(im, fq))
    if train:
        ops.append(RandomDegrade(cfg.get("train_augment")))
        # crop (never resize) so high-frequency artifacts are preserved
        ops += [T.RandomCrop(s, pad_if_needed=True, padding_mode="reflect"), T.RandomHorizontalFlip()]
    else:
        if degrade is not None:
            ops.append(lambda im: apply_degrade(im, degrade))
        ops.append(T.CenterCrop(s))
    ops += [T.ToTensor(), T.Normalize(mean, std)]
    return T.Compose(ops)


class ImageDataset(Dataset):
    def __init__(self, df, transform):
        self.paths = df.path.tolist()
        self.labels = df.label.astype(np.float32).tolist()
        self.tf = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        w, h = img.size
        if min(w, h) < 8:
            raise ValueError(self.paths[i])
        return self.tf(img), torch.tensor(self.labels[i]), i
