import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import build_transform
from .models import cam_layer
from .train import get_device


def grad_cam(model, x, layer):
    """x: (1,3,H,W). Returns heatmap (H,W) in [0,1] for the 'fake' logit."""
    acts, grads = [], []
    h1 = layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    model.eval()
    x = x.clone().requires_grad_(True)
    model.zero_grad()
    logit = model(x)
    logit.sum().backward()
    h1.remove(); h2.remove()
    a, g = acts[0].detach(), grads[0].detach()
    w = g.mean((2, 3), keepdim=True)
    cam = torch.relu((w * a).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).cpu().numpy(), torch.sigmoid(logit).item()


def save_gradcam_grid(model, model_name, cfg, df, out_path, n_per_group=3, seed=0):
    """Grid of Grad-CAM overlays: rows = real + each generator in df."""
    layer = cam_layer(model)
    if layer is None:
        print(f"Grad-CAM not implemented for {model_name}; skipping")
        return
    device = get_device()
    model.to(device)
    tf = build_transform(cfg, model_name, train=False)
    groups = sorted(df.generator.unique())
    fig, axes = plt.subplots(len(groups), n_per_group, figsize=(3 * n_per_group, 3 * len(groups)), squeeze=False)
    rng = np.random.default_rng(seed)
    for r, g in enumerate(groups):
        sub = df[df.generator == g]
        idx = rng.choice(len(sub), size=min(n_per_group, len(sub)), replace=False)
        for c in range(n_per_group):
            ax = axes[r][c]
            ax.axis("off")
            if c >= len(idx):
                continue
            img = Image.open(sub.iloc[idx[c]].path).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            cam, p = grad_cam(model, x, layer)
            base = np.asarray(img.crop(((img.width - 224) // 2, (img.height - 224) // 2,
                                        (img.width - 224) // 2 + 224, (img.height - 224) // 2 + 224))
                              .resize((cam.shape[1], cam.shape[0])))
            ax.imshow(base)
            ax.imshow(cam, cmap="jet", alpha=0.45)
            ax.set_title(f"{g}  P(fake)={p:.2f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
