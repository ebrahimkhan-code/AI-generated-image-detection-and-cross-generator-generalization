"""Aggregate results over seeds -> tables and figures.

  python -m aidetect.report --results results --name baseline --model resnet50
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

from .evaluate import per_generator, overall, confusion, mean_ci


def load_runs(root):
    """Yield (tag, seed, train_gens, Path) for each run dir under root."""
    for d in sorted(Path(root).glob("*/seed*")):
        if (d / "preds_clean.csv").exists():
            meta = json.load(open(d / "meta.json"))
            yield d.parent.name, int(d.name[4:]), meta["train_gens"], d


def aggregate_pergen(root, fname="preds_clean.csv"):
    """Long table: tag, seed, test generator, metrics, and whether the test generator was seen in training."""
    rows = []
    for tag, seed, tg, d in load_runs(root):
        p = d / fname
        if not p.exists():
            continue
        pg = per_generator(pd.read_csv(p))
        pg["tag"], pg["seed"] = tag, seed
        pg["seen"] = pg.generator.isin(tg)
        rows.append(pg)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarize(long, metrics=("acc", "precision", "recall", "f1", "auc")):
    rows = []
    for (tag, g, seen), grp in long.groupby(["tag", "generator", "seen"]):
        r = dict(tag=tag, test_generator=g, seen=seen, n_seeds=len(grp))
        for m in metrics:
            mu, h = mean_ci(grp[m])
            r[m], r[m + "_ci95"] = mu, h
        rows.append(r)
    return pd.DataFrame(rows)


def seen_vs_unseen(long):
    out = []
    for seen, grp in long.groupby("seen"):
        per_seed = grp.groupby("seed")[["acc", "f1", "auc"]].mean()
        r = {"setting": "seen (in-distribution)" if seen else "unseen (cross-generator)"}
        for m in ["acc", "f1", "auc"]:
            mu, h = mean_ci(per_seed[m])
            r[m] = f"{mu:.3f} ± {0 if np.isnan(h) else h:.3f}"
        out.append(r)
    return pd.DataFrame(out)


def heatmap(root, out, metric="auc"):
    """Rows: training generator (single protocol). Cols: test generator."""
    long = aggregate_pergen(root)
    long = long[long.tag.str.startswith("train-")]
    if long.empty:
        return
    long["train_gen"] = long.tag.str.replace("train-", "", regex=False)
    pv = long.groupby(["train_gen", "generator"])[metric].mean().unstack()
    plt.figure(figsize=(1.2 * len(pv.columns) + 2, 1 * len(pv) + 2))
    sns.heatmap(pv, annot=True, fmt=".2f", cmap="viridis", vmin=0.4 if metric == "auc" else 0, vmax=1, cbar_kws={"label": metric.upper()})
    plt.xlabel("test generator"); plt.ylabel("training generator"); plt.title(f"Generalization heatmap ({metric.upper()}, mean over seeds)")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    pv.to_csv(Path(out).with_suffix(".csv"))


def roc_plot(root, out):
    plt.figure(figsize=(5, 5))
    for tag in sorted({t for t, _, _, _ in load_runs(root)}):
        dfs = [pd.read_csv(d / "preds_clean.csv") for t, s, _, d in load_runs(root) if t == tag and s == 0]
        if not dfs:
            continue
        d = dfs[0]
        fpr, tpr, _ = roc_curve(d.label, d.score)
        plt.plot(fpr, tpr, label=tag)
    plt.plot([0, 1], [0, 1], "k:", lw=1)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(fontsize=7); plt.title("ROC (seed 0, all test generators)")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


def confusion_plot(root, out):
    tags = sorted({t for t, _, _, _ in load_runs(root)})
    fig, axes = plt.subplots(1, len(tags), figsize=(3.2 * len(tags), 3), squeeze=False)
    for ax, tag in zip(axes[0], tags):
        d = next(dd for t, s, _, dd in load_runs(root) if t == tag and s == 0)
        sns.heatmap(confusion(pd.read_csv(d / "preds_clean.csv")), annot=True, fmt="d", cbar=False, ax=ax,
                    xticklabels=["real", "fake"], yticklabels=["real", "fake"])
        ax.set_title(tag, fontsize=8); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


def robustness_table(root):
    rows = []
    for tag, seed, tg, d in load_runs(root):
        for p in sorted(d.glob("preds_*.csv")):
            cond = p.stem[len("preds_"):]
            m = overall(pd.read_csv(p))
            rows.append(dict(tag=tag, seed=seed, condition=cond, **m))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.groupby("condition")[["acc", "f1", "auc"]].mean().reset_index()


def failure_cases(root, out, k=8):
    """Most confidently wrong test images (seed 0, all runs)."""
    rows = []
    for tag, seed, tg, d in load_runs(root):
        if seed != 0:
            continue
        p = pd.read_csv(d / "preds_clean.csv")
        p["tag"] = tag
        p["err"] = np.abs(p.label - p.score)
        rows.append(p[p.err > 0.5])
    if not rows:
        return
    bad = pd.concat(rows).sort_values("err", ascending=False).head(k)
    bad.to_csv(Path(out).with_suffix(".csv"), index=False)
    from PIL import Image
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax, (_, r) in zip(axes.ravel(), bad.iterrows()):
        ax.imshow(Image.open(r.path).convert("RGB")); ax.axis("off")
        ax.set_title(f"{r.generator} | true={'fake' if r.label else 'real'}\nP(fake)={r.score:.2f} [{r.tag}]", fontsize=7)
    for ax in axes.ravel()[len(bad):]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--model", default="resnet50")
    a = ap.parse_args(argv)
    root = Path(a.results) / a.name / a.model
    figs = root / "report"
    figs.mkdir(parents=True, exist_ok=True)
    long = aggregate_pergen(root)
    if long.empty:
        print("no results found under", root); return
    summ = summarize(long)
    summ.to_csv(figs / "per_generator_metrics.csv", index=False)
    sv = seen_vs_unseen(long)
    sv.to_csv(figs / "seen_vs_unseen.csv", index=False)
    print("\nPer-generator metrics (mean over seeds, ±95% CI):\n", summ.round(3).to_string(index=False))
    print("\nSeen vs unseen:\n", sv.to_string(index=False))
    heatmap(root, figs / "generalization_heatmap.png")
    roc_plot(root, figs / "roc.png")
    confusion_plot(root, figs / "confusion.png")
    failure_cases(root, figs / "failure_cases.png")
    rob = robustness_table(root)
    if not rob.empty:
        rob.to_csv(figs / "robustness.csv", index=False)
        print("\nRobustness:\n", rob.round(3).to_string(index=False))
    print("\nFigures written to", figs)


if __name__ == "__main__":
    main()
