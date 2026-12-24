"""Scorecard bancaire : sélection des variables WoE, régression logistique et points."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV

from . import config as C


def select_variables(binner, X_woe, iv_min=0.02, corr_max=C.SCORECARD_CORR_MAX, max_vars=12):
    """IV >= iv_min, puis filtre de corrélation (on garde la variable à plus forte IV)."""
    iv = binner.iv_[binner.iv_.index.isin(X_woe.columns) & (binner.iv_ >= iv_min)]
    kept = []
    corr = X_woe[iv.index].corr().abs()
    for v in iv.index:
        if all(corr.loc[v, k] <= corr_max for k in kept):
            kept.append(v)
        if len(kept) >= max_vars:
            break
    return kept


def fit_scorecard_lr(X_woe, y, variables, seed=C.SEED):
    """LR L2 avec C choisi par CV ; retire itérativement les variables au signe incohérent
    (avec la convention WoE = ln(bons/mauvais), tous les coefficients doivent être négatifs)."""
    vars_ = list(variables)
    while True:
        lr = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=C.CV_FOLDS, scoring="roc_auc",
                                  l1_ratios=(0.0,), solver="lbfgs", max_iter=2000,
                                  use_legacy_attributes=False, random_state=seed)
        lr.fit(X_woe[vars_], y)
        coefs = pd.Series(lr.coef_[0], index=vars_)
        bad = coefs[coefs >= 0]
        if bad.empty:
            return lr, vars_
        vars_.remove(bad.idxmax())


def build_points_table(binner, lr, variables):
    factor = C.PDO / np.log(2)
    offset = C.SCORE_BASE - factor * np.log(C.ODDS_BASE)
    n = len(variables)
    alpha = float(lr.intercept_[0])
    rows = []
    for j, v in enumerate(variables):
        beta = float(lr.coef_[0][j])
        t = binner.tables_[v]
        for _, r in t.iterrows():
            pts = -(beta * r["woe"] + alpha / n) * factor + offset / n
            rows.append({"variable": v, "bin": r["bin"], "share": r["share"], "bad_rate": r["bad_rate"],
                         "woe": r["woe"], "coef": beta, "points": pts})
    tab = pd.DataFrame(rows)
    tab["points_rounded"] = tab["points"].round().astype(int)
    return tab, factor, offset


def score_from_logit(logit_bad, factor, offset):
    """Score = Offset + Factor x ln(cote bons/mauvais)."""
    return offset - factor * logit_bad


def individual_score(binner, lr, variables, points_table, row: pd.DataFrame):
    """Décompose le score d'un client : points obtenus pour chaque variable."""
    idx = binner.bin_index(row[variables]).iloc[0]
    parts = []
    for v in variables:
        t = points_table[points_table.variable == v].reset_index(drop=True)
        r = t.iloc[int(idx[v])]
        parts.append({"variable": v, "valeur": row[v].iloc[0], "bin": r["bin"], "points": r["points_rounded"]})
    df = pd.DataFrame(parts)
    return df, int(df["points"].sum())
