"""Tests de la version 3 : simulation des mois à venir, modèle cohérent, choix des plans, lettre."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src import data_processing as dp
from src import features as fe
from src import letter as L
from src import models as M
from src import recourse as R
from src.data_processing import BILL, PAY_STATUS, PAYAMT


@pytest.fixture(scope="module")
def raw():
    return dp.clean(dp.load_raw())


@pytest.fixture(scope="module")
def advisor():
    return L.RecourseAdvisor()


def client(pay, bill, amt, limit=100_000):
    d = dict(zip(PAY_STATUS + BILL + PAYAMT, list(pay) + list(bill) + list(amt)), LIMIT_BAL=limit)
    return pd.DataFrame([d], index=[1])


def test_past_months_are_never_rewritten(raw):
    """Après h mois, l'historique restant est exactement le passé du client, décalé de h mois."""
    s = raw.iloc[:500]
    states, _ = R.simulate(s, 0.2, 1.0)
    for h in range(1, 6):
        for cols in (PAY_STATUS, BILL, PAYAMT):
            skip = 1 if cols is PAY_STATUS else 0      # le statut provisoire du dernier mois peut être recodé
            np.testing.assert_array_equal(states[h - 1][cols].to_numpy()[:, h + skip:], s[cols].to_numpy()[:, skip:6 - h])
    assert (states[-1]["LIMIT_BAL"] == s["LIMIT_BAL"]).all()


def test_balance_and_minimum_payment_by_hand():
    """Facture 10 000, 2 mois de retard : rattrapage = 3 x 5 % = 1 500, puis intérêts de 1,5 %."""
    c = client([2, 2, 0, 0, 0, 0], [10_000] * 6, [0, 0, 500, 500, 500, 500])
    states, paid = R.simulate(c, 0, 0.0, 2)
    assert paid[0, 0] == 1_500
    assert states[0]["BILL_AMT1"].iloc[0] == round(8_500 * 1.015)
    assert states[0]["PAY_1"].iloc[0] == 1        # code provisoire, comme dans les données
    assert states[1]["PAY_2"].iloc[0] == 0        # puis considéré comme régularisé
    assert R.simulate(c, 1.0, 0.0, 1)[0][0]["PAY_1"].iloc[0] == -1    # tout payé


def test_payment_never_above_bill_and_bill_below_limit(raw):
    s = raw.iloc[:2000]
    states, paid = R.simulate(s, 1.0, 1.0)
    assert (paid[:, 0] <= np.clip(s["BILL_AMT1"], 0, None) + 1e-9).all()
    over = s["BILL_AMT1"] > s["LIMIT_BAL"]
    assert (states[0]["BILL_AMT1"][~over] <= s["LIMIT_BAL"][~over] + 1).all()


def test_coherent_model_paying_more_never_raises_pd(raw):
    """Contrôle de la propriété centrale, sur un petit modèle réentraîné ici."""
    X, f = fe.build_features(raw.iloc[:6000]), fe.COHERENT_FEATURES
    m = M._xgb({"n_estimators": 60, "max_depth": 4}, f, fe.MONOTONE_COHERENT).fit(X[f], X[C.TARGET])
    assert R.pays_more_pd_up(raw.iloc[6000:9000], lambda Z: m.predict_proba(Z[f])[:, 1], eps=1e-6) == 0
    assert not set(C.PROTECTED) & set(f)


def test_safe_pd_is_worst_of_better_plans():
    grid = [(s, p) for s in C.RECOURSE_SPEND_GRID for p in C.RECOURSE_PAY_GRID]
    t = pd.DataFrame({"ID": 1, "mois": 1, "achats": [g[0] for g in grid], "part_payee": [g[1] for g in grid]})
    t["pd"] = np.random.default_rng(0).uniform(size=len(t))
    t = R.add_safe_pd(t)
    for r in t.itertuples():
        better = t[(t["part_payee"] >= r.part_payee) & (t["achats"] <= r.achats)]
        assert r.pd_sure == pytest.approx(better["pd"].max())


def test_proposed_plans_respect_promises(raw, advisor):
    """Plan proposé : sous la cible et jamais au-dessus de ce que le client a déjà versé en un mois."""
    s = raw.iloc[:400]
    s = s[advisor.predict(fe.build_features(s)) >= advisor.a["threshold"]]
    t = R.explore(s, advisor.predict)
    target = advisor.a["threshold"] - advisor.a["margin"]
    for plans in R.best_plans(t, target):
        assert len(plans) and (plans["pd"] < target).all()
        assert (plans[["paiement_1", "paiement_suite"]].max(axis=1) <= plans["capacite"]).all()
        np.testing.assert_allclose(R.replay(s, plans, advisor.predict), plans["pd"], atol=1e-6)


def test_letter_reasons_and_rights(raw, advisor):
    row = raw.drop(columns=[C.TARGET]).loc[[898]]
    s = advisor.study(row)
    text = L.write(898, s)
    assert s["signale"] and s["motifs"].index[0] == "vos retards de paiement"
    assert "présenter vos observations" in text and "pas une promesse" in text


def test_v2_artifacts_unchanged():
    a = joblib.load(C.MODELS_DIR / "credit_scoring_artifacts.joblib")
    assert a["final_model"] == "XGBoost" and a["threshold"] == pytest.approx(0.145) and "months_revolving" in a["features"]
