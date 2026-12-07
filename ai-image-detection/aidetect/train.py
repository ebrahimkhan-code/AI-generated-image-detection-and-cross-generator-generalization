import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from .data import ImageDataset, build_transform, select_train
from .models import build_model, lr_for


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, df, cfg, model_name, degrade=None, device=None):
    """Return sigmoid scores (probability of 'fake') for every row of df."""
    device = device or get_device()
    ds = ImageDataset(df, build_transform(cfg, model_name, train=False, degrade=degrade))
    dl = DataLoader(ds, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"])
    model.eval().to(device)
    out = []
    for x, _, _ in dl:
        out.append(torch.sigmoid(model(x.to(device))).float().cpu())
    return torch.cat(out).numpy() if out else np.array([])


def train_model(cfg, df, model_name, train_gens, seed, log=print):
    """Train on real + fakes from `train_gens`. Returns the model with the best-val-AUC weights loaded."""
    set_seed(seed)
    device = get_device()
    tr = select_train(df, train_gens, "train")
    va = select_train(df, train_gens, "val")
    model = build_model(model_name, cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_for(model_name, cfg), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg["epochs"]))
    pos_w = torch.tensor((tr.label == 0).sum() / max(1, (tr.label == 1).sum()), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)  # real:fake imbalance
    dl = DataLoader(ImageDataset(tr, build_transform(cfg, model_name, train=True)),
                    batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], drop_last=len(tr) > cfg["batch_size"])
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    buffers = {n for n, _ in model.named_buffers()}
    keep = trainable | buffers
    best_auc, best_state = -1, None
    for ep in range(cfg["epochs"]):
        model.train()
        tot = 0
        for x, y, _ in tqdm(dl, desc=f"ep{ep}", leave=False):
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        s = predict(model, va, cfg, model_name, device=device)
        auc = roc_auc_score(va.label, s) if va.label.nunique() > 1 else 0.5
        log(f"  epoch {ep}: loss={tot/len(tr):.4f} val_auc={auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}
    model.load_state_dict(best_state, strict=False)
    return model, best_auc
