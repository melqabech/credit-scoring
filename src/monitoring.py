"""Suivi de la stabilité : PSI / CSI et scénarios de dérive simulés."""
import numpy as np
import pandas as pd


def psi(expected, actual, bins=10, edges=None):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.maximum(e, 1e-6), np.maximum(a, 1e-6)
    return float(((a - e) * np.log(a / e)).sum())


def psi_label(v):
    return "stable" if v < 0.10 else ("à surveiller" if v < 0.25 else "dérive significative")


def feature_psi_table(ref: pd.DataFrame, cur: pd.DataFrame, cols):
    rows = []
    for c in cols:
        v = psi(ref[c], cur[c])
        rows.append({"variable": c, "psi": v, "statut": psi_label(v)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def stress_scenario(df_raw: pd.DataFrame, seed=42, share_delayed=0.15, bill_mult=1.20, pay_mult=0.80):
    """Scénario SIMULÉ de détérioration économique (pas des données réelles) :
    factures +20 %, paiements -20 %, 15 % des clients voient leur retard augmenter d'un mois."""
    rng = np.random.default_rng(seed)
    d = df_raw.copy()
    bills = [f"BILL_AMT{i}" for i in range(1, 7)]
    pays = [f"PAY_AMT{i}" for i in range(1, 7)]
    status = [f"PAY_{i}" for i in range(1, 7)]
    d[bills] = d[bills] * bill_mult
    d[pays] = d[pays] * pay_mult
    hit = rng.random(len(d)) < share_delayed
    for s in status[:3]:
        d.loc[hit, s] = np.where(d.loc[hit, s] < 1, 1, d.loc[hit, s] + 1)
    return d
