"""Introduction IFRS 9 : ECL = PD x LGD x EAD (version simplifiée, illustrative)."""
import numpy as np
import pandas as pd

from . import config as C


def exposure_at_default(df, ccf=C.CCF):
    drawn = np.clip(df["BILL_AMT1"].to_numpy(float), 0, None)
    undrawn = np.clip(df["LIMIT_BAL"].to_numpy(float) - drawn, 0, None)
    return drawn + ccf * undrawn


def staging(df, pd_values, sicr_pd=0.30):
    """Staging simplifié : Stage 3 si retard >= 3 mois (~90 jours),
    Stage 2 si retard >= 1 mois (backstop 30 jours) ou PD >= sicr_pd, sinon Stage 1.
    (Un vrai SICR compare la PD actuelle à la PD à l'origination, absente ici.)"""
    pay1 = df["PAY_1"].to_numpy()
    stage = np.where(pay1 >= 3, 3, np.where((pay1 >= 1) | (np.asarray(pd_values) >= sicr_pd), 2, 1))
    return stage


def expected_credit_loss(df, pd_values, lgd=C.LGD, ccf=C.CCF):
    out = pd.DataFrame(index=df.index)
    out["pd"] = np.asarray(pd_values)
    out["stage"] = staging(df, pd_values)
    out.loc[out["stage"] == 3, "pd"] = 1.0
    out["ead"] = exposure_at_default(df, ccf)
    out["lgd"] = lgd
    out["ecl"] = out["pd"] * out["lgd"] * out["ead"]
    return out


def ecl_summary(ecl):
    g = ecl.groupby("stage").agg(clients=("ead", "size"), ead=("ead", "sum"), ecl=("ecl", "sum"),
                                 pd_moyenne=("pd", "mean"))
    g.loc["Total"] = [g["clients"].sum(), g["ead"].sum(), g["ecl"].sum(), ecl["pd"].mean()]
    g["taux_couverture"] = g["ecl"] / g["ead"]
    return g
