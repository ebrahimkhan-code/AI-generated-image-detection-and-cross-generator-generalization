"""Generate fake images with open-source diffusion models, using COCO captions as prompts
(so real and fake content are matched).

Usage:
  python scripts/generate_images.py --gen sd15 --n 500
  python scripts/generate_images.py --gen sd21 --n 500
  python scripts/generate_images.py --gen sdxl_turbo --n 500
Output: data/fake/<gen>/*.png

GAN samples: either use a public pretrained GAN (e.g. StyleGAN / ProGAN / BigGAN checkpoints) and drop PNGs into
data/fake/<gan_name>/, or take the GAN subsets of existing datasets (ForenSynths ProGAN, GenImage BigGAN).
build_manifest.py picks up any folder under data/fake/.
"""
import argparse, json
from pathlib import Path
import torch

MODELS = {
    "sd15": ("runwayml/stable-diffusion-v1-5", dict(num_inference_steps=30, guidance_scale=7.5)),
    "sd21": ("sd2-community/stable-diffusion-2-1", dict(num_inference_steps=30, guidance_scale=7.5)),
    "sdxl_turbo": ("stabilityai/sdxl-turbo", dict(num_inference_steps=4, guidance_scale=0.0)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=MODELS)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    from diffusers import AutoPipelineForText2Image
    repo, kw = MODELS[a.gen]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = {"torch_dtype": torch.float16 if dev == "cuda" else torch.float32}
    if dev == "cuda" and a.gen in {"sd21", "sdxl_turbo"}:
        weights.update(variant="fp16", use_safetensors=True)
    pipe = AutoPipelineForText2Image.from_pretrained(repo, **weights).to(dev)
    pipe.set_progress_bar_config(disable=True)
    caps = json.load(open(Path(a.data) / "captions.json"))
    items = list(caps.items())[: a.n]
    out = Path(a.data) / "fake" / a.gen
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(dev).manual_seed(0)
    for i in range(0, len(items), a.batch):
        chunk = [(f, c) for f, c in items[i:i + a.batch] if not (out / (Path(f).stem + ".png")).exists()]
        if not chunk:
            continue
        imgs = pipe([c for _, c in chunk], generator=g, **kw).images
        for (f, _), im in zip(chunk, imgs):
            im.save(out / (Path(f).stem + ".png"))
        print(f"{a.gen}: {min(i + a.batch, len(items))}/{len(items)}")


if __name__ == "__main__":
    main()
