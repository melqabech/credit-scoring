"""Métriques de discrimination, de calibration et analyse des seuils."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                             precision_score, recall_score, f1_score, confusion_matrix, roc_curve)

from . import config as C


def ks_statistic(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def expected_calibration_error(y, p, n_bins=10):
    """ECE sur des bins de quantiles de PD."""
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((g["n"] / g["n"].sum() * (g["p"] - g["y"]).abs()).sum())


def discrimination_metrics(y, p):
    auc = roc_auc_score(y, p)
    return {"roc_auc": auc, "gini": 2 * auc - 1, "ks": ks_statistic(y, p),
            "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "ece": expected_calibration_error(y, p),
            "mean_pd": float(np.mean(p)), "default_rate": float(np.mean(y))}


def classification_metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": threshold, "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "reject_rate": pred.mean(),
            "bad_rate_accepted": y[pred == 0].mean() if (pred == 0).any() else np.nan,
            "cost": (C.COST_FN * fn + C.COST_FP * fp) / len(y)}


def threshold_table(y, p, thresholds=None):
    thresholds = np.round(np.arange(0.05, 0.85, 0.05), 2) if thresholds is None else thresholds
    return pd.DataFrame([classification_metrics(y, p, t) for t in thresholds])


def optimal_cost_threshold(y, p, cost_fn=C.COST_FN, cost_fp=C.COST_FP):
    grid = np.linspace(0.02, 0.9, 177)
    costs = []
    for t in grid:
        pred = p >= t
        fn = ((~pred) & (y == 1)).sum()
        fp = (pred & (y == 0)).sum()
        costs.append((cost_fn * fn + cost_fp * fp) / len(y))
    i = int(np.argmin(costs))
    return float(grid[i]), pd.DataFrame({"threshold": grid, "cost": costs})


def bootstrap_ci(y, p, metric=roc_auc_score, n=500, seed=C.SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(metric(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def delong_test(y, p1, p2):
    """Test de DeLong pour deux AUC corrélées (même échantillon)."""
    y = np.asarray(y)
    pos, neg = y == 1, y == 0

    def comps(p):
        x, z = p[pos], p[neg]
        # V10 / V01 via rangs
        allp = np.concatenate([x, z])
        r = stats.rankdata(allp)
        rx = stats.rankdata(x)
        rz = stats.rankdata(z)
        m, n = len(x), len(z)
        v10 = (r[:m] - rx) / n
        v01 = 1 - (r[m:] - rz) / m
        auc = v10.mean()
        return auc, v10, v01

    a1, v10a, v01a = comps(np.asarray(p1))
    a2, v10b, v01b = comps(np.asarray(p2))
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    m, n = len(v10a), len(v01a)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (a1 - a2) / np.sqrt(var)
    return float(a1 - a2), float(2 * stats.norm.sf(abs(z)))


def assign_grade(pd_values):
    return pd.cut(pd_values, bins=C.PD_GRADES, labels=C.GRADE_LABELS, right=False)


def grade_calibration(y, p):
    """Calibration par grade de risque : PD moyenne vs taux observé + test binomial."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["grade"] = assign_grade(df["p"])
    rows = []
    for g, d in df.groupby("grade", observed=False):
        if len(d) == 0:
            rows.append({"grade": g, "n": 0})
            continue
        k, n, pm = int(d["y"].sum()), len(d), d["p"].mean()
        pval = stats.binomtest(k, n, pm).pvalue
        rows.append({"grade": g, "n": n, "share": n / len(df), "mean_pd": pm, "observed_dr": k / n,
                     "defaults": k, "binom_pvalue": pval})
    return pd.DataFrame(rows)


def hosmer_lemeshow(y, p, g=10):
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), g, labels=False)
    s = df.groupby("bin").agg(o=("y", "sum"), e=("p", "sum"), n=("y", "size"))
    hl = (((s.o - s.e) ** 2) / (s.e * (1 - s.e / s.n))).sum()
    return float(hl), float(stats.chi2.sf(hl, g - 2))
