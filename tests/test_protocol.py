import numpy as np
import pandas as pd
import pytest
from sklearn.utils import Bunch

import experiment as run


def test_adult_preserves_categories_until_training(monkeypatch):
    frame = pd.DataFrame({"group": pd.Categorical(["a", "b", "c"] * 1000)})
    target = pd.Series([">50K", "<=50K"] * 1500)
    monkeypatch.setattr(
        run, "fetch_openml", lambda *a, **kw: Bunch(data=frame, target=target)
    )
    X, y = run.datasets()["Adult (3k)"]
    assert isinstance(X, pd.DataFrame)
    np.testing.assert_array_equal(y, (target.loc[X.index] == ">50K").astype(int))


def test_validation_does_not_determine_scaling():
    half = run.Half(np.arange(100).reshape(-1, 1), np.arange(100) % 2, 0)
    assert half.Xtr.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert half.Xtr.var(unbiased=False).item() == pytest.approx(1.0, abs=1e-6)


def test_validation_does_not_promote_categories():
    rows = np.arange(125)
    tr, va = run.train_test_split(rows, test_size=0.2, random_state=0)
    group = np.full(125, "rare", dtype="object")
    group[tr[:50]] = "common"
    group[tr[-1]] = "single"
    frame = pd.DataFrame({"group": pd.Categorical(group)})
    half = run.Half(frame, rows % 2, 0)
    assert half.Xtr.shape == (100, 2)
    assert half.Xval.shape == (len(va), 2)
    np.testing.assert_allclose(half.Xval[0], half.Xtr[-1])
    np.testing.assert_allclose(half.Xtr[50], half.Xtr[-1])
    assert not np.allclose(half.Xtr[0], half.Xtr[-1])


def test_fraction_scaling_and_subset_stay_fixed_across_model_seeds():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    a = run.Half(X, y, 0, frac=0.25, subset_seed=1)
    b = run.Half(X, y, 0, frac=0.25, subset_seed=1)
    np.testing.assert_array_equal(a.ytr, b.ytr)
    assert len(a.ytr) == 20
    assert not set(a.ytr.tolist()) & set(a.yval.tolist())
    assert a.Xtr.mean().item() == pytest.approx(0.0, abs=1e-6)
