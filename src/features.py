"""Feature engineering.

Toutes les variables sont calculées uniquement à partir des 6 mois d'historique
(avril -> septembre 2005), donc disponibles au moment de la prédiction du défaut
d'octobre. Aucune statistique n'est apprise sur l'échantillon (pas de fuite) :
les transformations sont ligne à ligne.
"""
import warnings

import numpy as np
import pandas as pd

from .data_processing import PAY_STATUS, BILL, PAYAMT

EPS = 1.0

FEATURE_DICTIONARY = {
    "delay_count_6m": "Nombre de mois (sur 6) avec au moins 1 mois de retard (PAY_k >= 1)",
    "delay_count_3m": "Nombre de mois avec retard sur les 3 derniers mois",
    "max_delay_6m": "Retard maximal observé sur 6 mois (en mois)",
    "max_delay_3m": "Retard maximal sur les 3 derniers mois",
    "delay_recent": "Statut de retard du mois le plus récent (PAY_1, borné à 0)",
    "delay_trend": "PAY_1 - moyenne(PAY_2..PAY_6) : aggravation (>0) ou amélioration du retard",
    "months_paid_full": "Nombre de mois où le solde a été payé intégralement (PAY_k = -1)",
    "months_no_use": "Nombre de mois sans consommation (PAY_k = -2)",
    "months_revolving": "Nombre de mois en crédit renouvelable (PAY_k = 0)",
    "utilization_1": "Taux d'utilisation du mois récent : BILL_AMT1 / LIMIT_BAL",
    "utilization_avg": "Taux d'utilisation moyen sur 6 mois",
    "utilization_max": "Taux d'utilisation maximal sur 6 mois",
    "utilization_trend": "Utilisation récente - utilisation moyenne des mois 4-6",
    "avg_balance": "Encours moyen sur 6 mois (BILL_AMT moyen)",
    "balance_growth": "Croissance de l'encours : (BILL_AMT1 - BILL_AMT6) / LIMIT_BAL",
    "pay_ratio_avg": "Ratio moyen paiement / facture du mois précédent (PAY_AMTk / BILL_AMT(k+1)), borné [0, 2]",
    "pay_ratio_recent": "Ratio paiement / facture du mois le plus récent (PAY_AMT1 / BILL_AMT2), borné [0, 2]",
    "pay_amt_avg": "Paiement moyen sur 6 mois",
    "pay_trend": "Tendance des paiements : moyenne(PAY_AMT1..3) - moyenne(PAY_AMT4..6), normalisée par la limite",
    "months_zero_payment": "Nombre de mois sans aucun paiement alors qu'une facture était due",
    "pay_to_limit": "Paiement moyen / limite de crédit",
    "bill_volatility": "Écart-type des factures / limite de crédit",
    "headroom": "Ligne disponible : (LIMIT_BAL - BILL_AMT1) / LIMIT_BAL",
    "log_limit": "log(1 + LIMIT_BAL)",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pay = df[PAY_STATUS].to_numpy(dtype=float)
    bill = df[BILL].to_numpy(dtype=float)
    pamt = df[PAYAMT].to_numpy(dtype=float)
    lim = df["LIMIT_BAL"].to_numpy(dtype=float)

    late = pay >= 1
    out["delay_count_6m"] = late.sum(1)
    out["delay_count_3m"] = late[:, :3].sum(1)
    out["max_delay_6m"] = np.clip(pay, 0, None).max(1)
    out["max_delay_3m"] = np.clip(pay[:, :3], 0, None).max(1)
    out["delay_recent"] = np.clip(pay[:, 0], 0, None)
    out["delay_trend"] = pay[:, 0] - pay[:, 1:].mean(1)
    out["months_paid_full"] = (pay == -1).sum(1)
    out["months_no_use"] = (pay == -2).sum(1)
    out["months_revolving"] = (pay == 0).sum(1)

    util = bill / lim[:, None]
    out["utilization_1"] = util[:, 0]
    out["utilization_avg"] = util.mean(1)
    out["utilization_max"] = util.max(1)
    out["utilization_trend"] = util[:, 0] - util[:, 3:].mean(1)
    out["avg_balance"] = bill.mean(1)
    out["balance_growth"] = (bill[:, 0] - bill[:, 5]) / lim

    # Le paiement du mois k règle la facture du mois k+1 (mois précédent).
    prev_bill = bill[:, 1:]          # BILL_AMT2..6
    pay_k = pamt[:, :5]              # PAY_AMT1..5
    ratio = np.where(prev_bill > 0, pay_k / np.maximum(prev_bill, EPS), np.nan)
    ratio = np.clip(ratio, 0, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # clients sans facture : moyenne vide -> 1
        out["pay_ratio_avg"] = np.where(np.isnan(ratio).all(1), 1.0, np.nanmean(ratio, 1))
    out["pay_ratio_recent"] = np.where(np.isnan(ratio[:, 0]), 1.0, ratio[:, 0])
    out["pay_amt_avg"] = pamt.mean(1)
    out["pay_trend"] = (pamt[:, :3].mean(1) - pamt[:, 3:].mean(1)) / lim
    out["months_zero_payment"] = ((pay_k == 0) & (prev_bill > 0)).sum(1)
    out["pay_to_limit"] = pamt.mean(1) / lim
    out["bill_volatility"] = bill.std(1) / lim
    out["headroom"] = (lim - bill[:, 0]) / lim
    out["log_limit"] = np.log1p(lim)
    return out


RAW_FEATURES = ["LIMIT_BAL"] + PAY_STATUS + BILL + PAYAMT
ENGINEERED = list(FEATURE_DICTIONARY)
MODEL_FEATURES = RAW_FEATURES + ENGINEERED  # sans SEX, AGE, MARRIAGE, EDUCATION (config.PROTECTED)

# Contraintes de monotonie des boostings : +1 = la PD ne peut pas baisser quand la variable
# augmente (retards), -1 = elle ne peut pas monter (paiements, limite). Conséquence assumée :
# les états sans retard de PAY_k (-2, -1, 0) sont ordonnés ; les variables months_paid_full,
# months_no_use et months_revolving, non contraintes, permettent de les distinguer.
MONOTONE = {**{c: 1 for c in PAY_STATUS + ["delay_count_6m", "delay_count_3m", "max_delay_6m", "max_delay_3m",
                                          "delay_recent", "delay_trend", "months_zero_payment"]},
            **{c: -1 for c in PAYAMT + ["pay_amt_avg", "LIMIT_BAL", "log_limit"]}}


# v3 : modèle « cohérent ». La PD ne doit pas non plus monter quand le client rembourse davantage.
# Un paiement plus élevé réduit le solde et l'utilisation, et peut changer le mois de « minimum payé »
# à « payé en totalité ». Toutes les variables touchées reçoivent donc un sens. Trois sont retirées :
# months_revolving et months_no_use (dans les données, le client qui ne paie que le minimum fait un peu
# moins défaut que celui qui solde tout : le modèle en déduisait qu'il vaut mieux ne pas rembourser),
# et bill_volatility (un paiement peut la faire monter ou baisser).
MONOTONE_COHERENT = {
    **MONOTONE,
    **{c: 1 for c in BILL + ["utilization_1", "utilization_avg", "utilization_max", "utilization_trend",
                             "avg_balance", "balance_growth"]},
    **{c: -1 for c in ["headroom", "pay_ratio_avg", "pay_ratio_recent", "pay_trend", "pay_to_limit",
                       "months_paid_full"]}}
COHERENT_FEATURES = [f for f in MODEL_FEATURES if f not in ("months_revolving", "months_no_use", "bill_volatility")]


def feature_dictionary_frame() -> pd.DataFrame:
    return pd.DataFrame({"variable": list(FEATURE_DICTIONARY), "description": list(FEATURE_DICTIONARY.values())})
