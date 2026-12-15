import numpy as np
import pandas as pd
import pytest

from src import data_processing as dp
from src import features as fe
from src import evaluate as ev
from src.monitoring import psi
from src.woe import WoEBinner


@pytest.fixture(scope="module")
def data():
    return fe.build_features(dp.clean(dp.load_raw()))


def test_shape_and_target(data):
    assert len(data) == 30000
    assert set(data["default"].unique()) == {0, 1}
    assert data[fe.MODEL_FEATURES].isna().sum().sum() == 0


def test_cleaning(data):
    assert set(data["EDUCATION"].unique()) <= {1, 2, 3, 4}
    assert set(data["MARRIAGE"].unique()) <= {1, 2, 3}


def test_protected_variable_excluded():
    assert "SEX" not in fe.MODEL_FEATURES


def test_features_rowwise_no_leakage(data):
    """Les variables sont calculées ligne à ligne : calculer sur un sous-ensemble
    donne exactement les mêmes valeurs (aucune statistique d'échantillon)."""
    raw = dp.clean(dp.load_raw())
    sub = fe.build_features(raw.iloc[:500])
    pd.testing.assert_frame_equal(sub[fe.ENGINEERED], data.iloc[:500][fe.ENGINEERED])


def test_split_disjoint_and_stratified(data):
    tr, va, te = dp.split(data)
    assert len(set(tr.index) & set(te.index)) == 0 and len(set(va.index) & set(te.index)) == 0
    for d in (tr, va, te):
        assert abs(d["default"].mean() - data["default"].mean()) < 0.005


def test_woe_monotonic_and_iv(data):
    b = WoEBinner().fit(data[["PAY_1", "LIMIT_BAL"]], data["default"])
    for c in ["PAY_1", "LIMIT_BAL"]:
        r = b.tables_[c]["bad_rate"].to_numpy()
        assert np.all(np.diff(r) >= 0) or np.all(np.diff(r) <= 0)
        assert b.tables_[c]["share"].min() >= 0.05 - 1e-9
    assert b.iv_["PAY_1"] > b.iv_["LIMIT_BAL"] > 0


def test_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    m = ev.discrimination_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["gini"] == pytest.approx(0.5)
    assert 0 <= m["ks"] <= 1


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9
    assert psi(x, x + 1) > 0.25
