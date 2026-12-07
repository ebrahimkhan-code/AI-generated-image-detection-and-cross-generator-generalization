import numpy as np, pandas as pd, torch
from aidetect.evaluate import metrics, per_generator, mean_ci
from aidetect.data import apply_degrade, select_train
from aidetect.models import build_model
from PIL import Image


def test_metrics_perfect():
    m = metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["acc"] == 1 and m["auc"] == 1


def test_per_generator_uses_all_real():
    p = pd.DataFrame(dict(label=[0, 0, 1, 1], generator=["real", "real", "a", "b"], score=[.1, .2, .9, .3]))
    pg = per_generator(p).set_index("generator")
    assert pg.loc["a", "auc"] == 1 and pg.loc["b", "auc"] == 1  # 0.3 > both real scores
    assert pg.loc["b", "recall"] == 0


def test_degrade_changes_size():
    im = Image.new("RGB", (100, 100))
    assert apply_degrade(im, ("resize", 0.5)).size == (50, 50)
    assert apply_degrade(im, ("jpeg", 50)).size == (100, 100)


def test_select_train_excludes_heldout():
    df = pd.DataFrame(dict(path="x", label=[0, 1, 1], generator=["real", "a", "b"], split="train"))
    assert set(select_train(df, ["a"], "train").generator) == {"real", "a"}


def test_models_forward():
    for n in ["tiny", "resnet50", "resnet50_freq", "vit_b16"]:
        m = build_model(n, dict(pretrained=False)).eval()
        assert m(torch.randn(2, 3, 224, 224)).shape == (2,)


def test_mean_ci():
    mu, h = mean_ci([0.8, 0.9, 1.0])
    assert abs(mu - 0.9) < 1e-9 and h > 0
