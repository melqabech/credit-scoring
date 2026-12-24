"""Modèle lisible (v3) : Explainable Boosting Machine sur les 7 variables de la scorecard.

score = base + f1(x1) + ... + f7(x7) + quelques interactions f(xi, xj), puis transformation logistique.
Chaque fonction se lit sur une courbe (ou un tableau de couleurs) : l'explication EST le modèle.
"""
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import config as C
from . import features as fe
from . import models as M
from .robustness import worsen_recent_delay


def make_ebm(features, interactions=0, monotone=True, bags=8):
    mc = [fe.MONOTONE.get(f, 0) for f in features] if monotone else None
    return ExplainableBoostingClassifier(interactions=interactions, monotone_constraints=mc, outer_bags=bags,
                                         random_state=C.SEED, n_jobs=4)


def cv_auc(make, X, y):
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    return float(np.mean([roc_auc_score(y[te], make().fit(X.loc[tr], y[tr]).predict_proba(X.loc[te])[:, 1])
                          for tr, te in M.CV.split(X, y)]))


def share_pd_drops_when_late(model, raw, features):
    """Part des clients en retard dont la PD baisse quand leur retard s'aggrave d'un mois."""
    base, worse = (fe.build_features(d)[features] for d in worsen_recent_delay(raw))
    return float((model.predict_proba(worse)[:, 1] < model.predict_proba(base)[:, 1] - 1e-6).mean())


def compare(train, valid_raw, features):
    """Validation croisée (train) et contrôle de cohérence (validation) selon les interactions."""
    X, y = train[features], train[C.TARGET]
    rows = []
    for mono in (True, False):
        for k in C.EBM_INTERACTIONS:
            m = make_ebm(features, k, mono).fit(X, y)
            rows.append({"contraintes": mono, "interactions": k, "cv_auc": cv_auc(lambda: make_ebm(features, k, mono), X, y),
                         "part_pd_baisse_si_retard": share_pd_drops_when_late(m, valid_raw, features)})
    return pd.DataFrame(rows)
