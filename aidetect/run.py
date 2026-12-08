"""Run experiments.

Protocols
  single : train on ONE generator (+ real), test on every generator          -> generalization heatmap
  logo   : leave-one-generator-out: train on all generators but one, test on all
  all    : train on all generators (in-distribution upper bound)

Example:
  python -m aidetect.run --protocol logo --model resnet50 --name baseline --robustness
"""
import argparse
import copy
import json
from pathlib import Path
import yaml

from .data import load_manifest, generators
from .train import train_model, predict
from .gradcam import save_gradcam_grid


def plan(protocol, gens):
    if protocol == "single":
        return [(f"train-{g}", [g]) for g in gens]
    if protocol == "logo":
        return [(f"holdout-{g}", [x for x in gens if x != g]) for g in gens]
    if protocol == "all":
        return [("all", list(gens))]
    raise ValueError(protocol)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model", default="resnet50", choices=["resnet50", "resnet50_freq", "vit_b16", "clip_linear", "tiny"])
    ap.add_argument("--protocol", default="logo", choices=["single", "logo", "all"])
    ap.add_argument("--name", default="baseline", help="experiment name (e.g. baseline, aug_all)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--robustness", action="store_true", help="also evaluate under JPEG/resize/blur")
    ap.add_argument("--gradcam", action="store_true", help="save Grad-CAM grid for seed 0 (resnet-based models)")
    ap.add_argument("--set", nargs="*", default=[], help="override config, e.g. epochs=1 train_augment.jpeg_p=0.5")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(open(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        d = cfg
        ks = k.split(".")
        for q in ks[:-1]:
            d = d[q]
        d[ks[-1]] = yaml.safe_load(v)
    seeds = a.seeds if a.seeds is not None else cfg["seeds"]

    df = load_manifest(cfg["manifest"])
    gens = generators(df)
    test = df[df.split == "test"].reset_index(drop=True)
    for tag, train_gens in plan(a.protocol, gens):
        for seed in seeds:
            out = Path(cfg["results_dir"]) / a.name / a.model / tag / f"seed{seed}"
            if (out / "preds_clean.csv").exists():
                print(f"[skip] {out}")
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f"[run] {a.name}/{a.model}/{tag}/seed{seed}  train_gens={train_gens}")
            model, val_auc = train_model(cfg, df, a.model, train_gens, seed)
            t = test.copy()
            t["score"] = predict(model, t, cfg, a.model)
            t.to_csv(out / "preds_clean.csv", index=False)
            json.dump(dict(train_gens=train_gens, val_auc=val_auc, model=a.model, seed=seed, cfg=cfg),
                      open(out / "meta.json", "w"), indent=1)
            if a.robustness:
                for kind, vals in cfg["robustness"].items():
                    for v in vals:
                        r = test.copy()
                        r["score"] = predict(model, r, cfg, a.model, degrade=(kind, v))
                        r.to_csv(out / f"preds_{kind}{v}.csv", index=False)
            if a.gradcam and seed == seeds[0]:
                save_gradcam_grid(model, a.model, cfg, test, out / "gradcam.png")


if __name__ == "__main__":
    main()
