"""Tests de robustesse : apport de chaque choix, calibration sur plusieurs découpages, monotonie.

Les hyperparamètres du modèle final sont repris tels quels (pas de nouvelle optimisation) :
les comparaisons isolent donc l'effet du choix étudié.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

from . import calibration as cal
from . import config as C
from . import data_processing as dp
from . import evaluate as ev
from . import features as fe
from . import models as M

DEMOGRAPHIC = ["AGE", "MARRIAGE", "EDUCATION"]


def ablation(train, test, lr_params, xgb_params):
    """AUC en CV (train) et sur le test, en ajoutant les choix un par un."""
    y, yt = train[C.TARGET], test[C.TARGET].to_numpy()
    raw, full = fe.RAW_FEATURES, fe.MODEL_FEATURES
    lr = lambda f, cat=(): M.logistic_pipeline(f, cat).set_params(**lr_params, lr__max_iter=1000)
    cases = [("Logistique, variables brutes", lr(raw), raw),
             ("Logistique, variables brutes, retards en modalités", lr(raw, dp.PAY_STATUS), raw),
             ("Logistique, variables construites", lr(full), full),
             ("XGBoost, variables brutes", M._xgb(xgb_params, raw, False), raw),
             ("XGBoost, variables construites", M._xgb(xgb_params, full, False), full),
             ("XGBoost, variables construites + monotonie (final)", M._xgb(xgb_params, full), full),
             ("XGBoost final + âge, situation familiale, études", M._xgb(xgb_params, full + DEMOGRAPHIC), full + DEMOGRAPHIC)]
    rows, preds = [], {}
    for name, model, f in cases:
        cv = cross_val_score(model, train[f], y, cv=M.CV, scoring="roc_auc").mean()
        preds[name] = model.fit(train[f], y).predict_proba(test[f])[:, 1]
        rows.append({"modele": name, "cv_auc": cv, "test_auc": roc_auc_score(yt, preds[name])})
    pairs = [(1, 0), (2, 1), (4, 3), (5, 4), (6, 5)]
    tests = []
    for a, b in pairs:
        d, p = ev.delong_test(yt, preds[cases[a][0]], preds[cases[b][0]])
        tests.append({"modele": cases[a][0], "vs": cases[b][0], "delta_auc": d, "p_value": p})
    return pd.DataFrame(rows), pd.DataFrame(tests)


def repeated_splits(df, xgb_params, n=12):
    """Refait découpage, apprentissage et calibration de Platt n fois (graines 0 à n-1)."""
    f, rows = fe.MODEL_FEATURES, []
    for seed in range(n):
        tr, va, te = dp.split(df, seed=seed)
        m = M._xgb(xgb_params, f).fit(tr[f], tr[C.TARGET])
        c = cal.PlattCalibrator().fit(m.predict_proba(va[f])[:, 1], va[C.TARGET])
        p = c.predict(m.predict_proba(te[f])[:, 1])
        y = te[C.TARGET].to_numpy()
        g = ev.grade_calibration(y, p)
        rows.append({"graine": seed, "auc": roc_auc_score(y, p), "ece": ev.expected_calibration_error(y, p),
                     "grades_p_inf_5pct": int((g["binom_pvalue"] < 0.05).sum()), "p_min": g["binom_pvalue"].min(),
                     "defaut_croissant": bool((np.diff(g["observed_dr"]) > 0).all()),
                     "ecart_max_pd_observe": (g["mean_pd"] - g["observed_dr"]).abs().max(),
                     "defaut_A": g["observed_dr"].iloc[0], "defaut_G": g["observed_dr"].iloc[-1]})
    return pd.DataFrame(rows)


def worsen_recent_delay(raw):
    """Clients déjà en retard en septembre : un mois de retard de plus, tout le reste inchangé."""
    late = raw[raw["PAY_1"].between(1, 7)]
    return late, late.assign(PAY_1=late["PAY_1"] + 1)


def monotonicity_check(train, raw_test, xgb_params):
    """Part des clients dont la PD baisse quand leur retard récent s'aggrave d'un mois."""
    f = fe.MODEL_FEATURES
    base, worse = (fe.build_features(d)[f] for d in worsen_recent_delay(raw_test))
    rows = []
    for name, mono in [("sans contrainte", False), ("avec contraintes", True)]:
        m = M._xgb(xgb_params, f, mono).fit(train[f], train[C.TARGET])
        d = m.predict_proba(worse)[:, 1] - m.predict_proba(base)[:, 1]
        rows.append({"modele": name, "clients": len(d), "part_pd_en_baisse": float((d < -1e-6).mean()),
                     "baisse_max": float(max(-d.min(), 0)), "variation_moyenne": float(d.mean())})
    return pd.DataFrame(rows)
