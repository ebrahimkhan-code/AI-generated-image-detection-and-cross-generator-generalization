"""Models: ResNet-50 baseline, CLIP linear probe, ViT-B/16, ResNet-50 + frequency branch, tiny CNN (tests)."""
import torch
import torch.nn as nn
import torchvision.models as tvm


class Tiny(nn.Module):
    """Small CNN used for CPU smoke tests."""
    def __init__(self):
        super().__init__()
        ch = [3, 16, 32, 64]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU()]
        self.layer4 = nn.Sequential(*layers)  # named layer4 so Grad-CAM works uniformly
        self.fc = nn.Linear(ch[-1], 1)

    def forward(self, x):
        return self.fc(self.layer4(x).mean((2, 3))).squeeze(1)


class ResNet50(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(2048, 1)
        self.m = m

    @property
    def cam_layer(self):
        return self.m.layer4

    def forward(self, x):
        return self.m(x).squeeze(1)


class ViTB16(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        m.heads = nn.Linear(768, 1)
        self.m = m

    def forward(self, x):
        return self.m(x).squeeze(1)


class CLIPLinear(nn.Module):
    """Frozen CLIP image encoder + linear head (Ojha et al., 2023)."""
    def __init__(self, name="openai/clip-vit-large-patch14"):
        super().__init__()
        from transformers import CLIPVisionModelWithProjection
        self.enc = CLIPVisionModelWithProjection.from_pretrained(name)
        for p in self.enc.parameters():
            p.requires_grad = False
        self.head = nn.Linear(self.enc.config.projection_dim, 1)

    def train(self, mode=True):
        super().train(mode)
        self.enc.eval()  # backbone always frozen
        return self

    def forward(self, x):
        with torch.no_grad():
            f = self.enc(pixel_values=x).image_embeds
        f = f / f.norm(dim=-1, keepdim=True)
        return self.head(f).squeeze(1)


class FreqBranch(nn.Module):
    """Small CNN over the centred log-magnitude spectrum of the grayscale image."""
    def __init__(self, out=128):
        super().__init__()
        ch = [1, 32, 64, 96, out]
        L = []
        for a, b in zip(ch[:-1], ch[1:]):
            L += [nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.ReLU()]
        self.net = nn.Sequential(*L)

    def forward(self, x):
        g = x.mean(1, keepdim=True)
        spec = torch.fft.fftshift(torch.fft.fft2(g.float()), dim=(-2, -1))
        mag = torch.log1p(spec.abs())
        mag = (mag - mag.mean((2, 3), keepdim=True)) / (mag.std((2, 3), keepdim=True) + 1e-6)
        return self.net(mag).mean((2, 3))


class ResNet50Freq(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity()
        self.m = m
        self.freq = FreqBranch(128)
        self.head = nn.Linear(2048 + 128, 1)

    @property
    def cam_layer(self):
        return self.m.layer4

    def forward(self, x):
        return self.head(torch.cat([self.m(x), self.freq(x)], 1)).squeeze(1)


def build_model(name, cfg):
    pre = cfg.get("pretrained", True)
    if name == "resnet50":
        return ResNet50(pre)
    if name == "resnet50_freq":
        return ResNet50Freq(pre)
    if name == "vit_b16":
        return ViTB16(pre)
    if name == "clip_linear":
        return CLIPLinear(cfg.get("clip_name", "openai/clip-vit-large-patch14"))
    if name == "tiny":
        return Tiny()
    raise ValueError(name)


def cam_layer(model):
    if hasattr(model, "cam_layer"):
        return model.cam_layer
    if isinstance(model, Tiny):
        return model.layer4
    return None


def lr_for(name, cfg):
    return cfg["lr_linear"] if name == "clip_linear" else cfg["lr"]
