"""Refus réparable : que peut faire un client signalé pour repasser sous le seuil de décision ?

Une explication contrefactuelle classique cherche la plus petite modification du dossier qui change
la décision. Appliquée ici, elle conseillerait d'« avoir eu moins de retards », ce qui est impossible :
les 18 variables brutes autres que le plafond décrivent des mois déjà écoulés. On simule donc les mois À VENIR :

1. le client suit un plan pendant H mois (H = 1 à 6) : il paie à l'heure, verse un montant fixe et
   maintient ou réduit ses achats ;
2. chaque mois simulé entre dans la fenêtre de 6 mois et le mois le plus ancien en sort ;
3. les variables sont recalculées par la même fonction que pour l'apprentissage, puis le modèle
   (inchangé) donne la nouvelle PD.

La limite de crédit n'est jamais modifiée : c'est la banque qui la fixe, pas le client.

ATTENTION : la PD simulée dit comment le SCORE réagirait, pas l'effet causal du plan sur le risque.
"""
import numpy as np
import pandas as pd

from . import config as C
from . import features as fe
from .data_processing import BILL, PAY_STATUS, PAYAMT

H = C.RECOURSE_HORIZON


def shift_status(pay, regularised, conservative=False):
    """Statut du mois le plus récent quand il devient le 2e mois de la fenêtre.

    Dans les données, le code 1 (« 1 mois de retard ») n'existe que pour le mois le plus récent
    (3 688 clients contre 28 un mois plus tôt) : c'est un statut provisoire. Au mois suivant il devient :
      - 0 si le client a régularisé (mois simulé) ou n'était pas en retard le mois d'avant ;
      - 2 s'il était déjà en retard. Variante prudente : 2 dans tous les cas non régularisés.
    """
    first, prev = pay[:, 0], pay[:, 1]
    settled = np.where(conservative, 2, np.where(prev >= 1, 2, 0))
    return np.where(first == 1, np.where(regularised, 0, settled), first)


def simulate(raw, pay_share, spend, horizon=H, conservative=False):
    """Rejoue `horizon` mois du plan. Rend (états, paiements) :
    états[h] = dossier brut après h+1 mois ; paiements = tableau clients x mois.

    pay_share : paiement mensuel visé, en part du solde actuel (scalaire ou un par client) ;
    spend     : achats futurs, en part des achats habituels. Le paiement versé n'est jamais inférieur au
    minimum qui met le client à jour, ni supérieur à la facture.
    """
    pay = raw[PAY_STATUS].to_numpy(float)
    bill = raw[BILL].to_numpy(float)
    amt = raw[PAYAMT].to_numpy(float)
    lim = raw["LIMIT_BAL"].to_numpy(float)
    target = np.asarray(pay_share, float) * np.clip(bill[:, 0], 0, None)
    purchases = usual_purchases(raw) * np.asarray(spend, float)
    regularised = np.zeros(len(raw), bool)
    states, paid = [], []
    for h in range(horizon):
        due = np.clip(bill[:, 0], 0, None)
        arrears = np.clip(pay[:, 0], 0, None) if h == 0 else 0        # mois de retard à rattraper
        minimum = np.minimum(due, (1 + arrears) * C.RECOURSE_MIN_RATE * due)
        p = np.round(np.clip(target, minimum, due))
        late = pay[:, 0] >= 1 if h == 0 else np.zeros(len(raw), bool)
        # statut du nouveau mois : payé en totalité (-1), rien à payer (-2), à jour (0) ; un retard qui
        # vient d'être régularisé porte encore le code provisoire 1, comme dans les données.
        new = np.where(due <= 0, -2, np.where(p >= due, -1, 0))
        new = np.where(late & (new == 0), 1, new)
        prev = shift_status(pay, regularised, conservative)
        balance = due - p
        new_bill = np.minimum(balance * (1 + C.RECOURSE_MONTHLY_RATE) + purchases, np.maximum(lim, balance))
        pay = np.column_stack([new, prev, pay[:, 1:5]])
        amt = np.column_stack([p, amt[:, :5]])
        bill = np.column_stack([np.round(new_bill), bill[:, :5]])
        regularised = late
        s = raw.copy()
        s[PAY_STATUS], s[BILL], s[PAYAMT] = pay, bill, amt
        states.append(s)
        paid.append(p)
    return states, np.column_stack(paid)


def usual_purchases(raw):
    """Achats mensuels habituels : variation de facture + paiement - intérêts, médiane sur 5 mois."""
    bill, amt = raw[BILL].to_numpy(float), raw[PAYAMT].to_numpy(float)
    balance = bill[:, 1:] - amt[:, :5]
    charges = bill[:, :5] - balance
    return np.median(np.clip(charges - C.RECOURSE_MONTHLY_RATE * np.clip(balance, 0, None), 0, None), axis=1)


def capacity(raw):
    """Ce que le client a déjà su payer : son plus gros paiement mensuel des 6 derniers mois."""
    return raw[PAYAMT].to_numpy(float).max(1)


def explore(raw, predict, conservative=False):
    """PD de chaque client pour tous les plans de la grille et tous les horizons.
    Rend une table longue : client, plan, durée, PD, paiements (1er mois, mois suivants, moyenne)."""
    cap, rows = capacity(raw), []
    for spend in C.RECOURSE_SPEND_GRID:
        for share in C.RECOURSE_PAY_GRID:
            states, paid = simulate(raw, share, spend, conservative=conservative)
            for h, s in enumerate(states):
                rows.append(pd.DataFrame({
                    "ID": raw.index, "mois": h + 1, "part_payee": share, "achats": spend,
                    "pd": predict(fe.build_features(s)), "paiement_1": paid[:, 0],
                    "paiement_suite": paid[:, 1:h + 1].max(1) if h else 0.0,
                    "paiement_moyen": paid[:, :h + 1].mean(1), "capacite": cap}))
    out = pd.concat(rows, ignore_index=True)
    out["accessible"] = out[["paiement_1", "paiement_suite"]].max(axis=1) <= out["capacite"]
    out["a_etaler"] = ~out["accessible"] & (out["mois"] > 1) & (out["paiement_suite"] <= out["capacite"])
    return add_safe_pd(out)


def add_safe_pd(table):
    """PD « sûre » d'un plan : la pire PD parmi les plans au moins aussi vertueux, à durée égale
    (payer autant ou plus, acheter autant ou moins).

    Le modèle est contraint sur les retards, pas sur tout ce qu'un paiement modifie : il arrive que la
    PD monte quand on paie davantage. Exiger que la PD sûre soit sous la cible garantit au client qu'en
    faisant mieux que le conseil il ne perd pas le bénéfice du plan (sur la grille simulée).
    """
    t = table.sort_values(["ID", "mois", "part_payee", "achats"], ascending=[True, True, False, True])
    n_pay, n_spend = len(C.RECOURSE_PAY_GRID), len(C.RECOURSE_SPEND_GRID)
    cube = t["pd"].to_numpy().reshape(-1, n_pay, n_spend)
    t["pd_sure"] = np.maximum.accumulate(np.maximum.accumulate(cube, axis=1), axis=2).ravel()
    return t.sort_index()


def best_plans(table, target):
    """Pour chaque client, deux options dont la PD sûre est sous la cible :
    « rapide » = le moins de mois ; « douce » = le plus petit paiement mensuel moyen.
    À égalité : on garde les achats habituels, puis le plus petit paiement."""
    ok = table[(table["pd_sure"] < target) & table["accessible"]].assign(baisse=lambda d: -d["achats"])
    fast = ok.sort_values(["ID", "mois", "baisse", "paiement_moyen"]).groupby("ID").first()
    soft = ok.sort_values(["ID", "paiement_moyen", "mois", "baisse"]).groupby("ID").first()
    return fast.drop(columns="baisse"), soft.drop(columns="baisse")


PATHS = ["accessible", "à étaler", "trop cher", "aucun"]


def classify(table, target):
    """Situation de chaque client :
    accessible : un plan tient dans ce que le client a déjà su payer ;
    à étaler   : seul le rattrapage du 1er mois dépasse, la banque peut l'étaler ;
    trop cher  : un plan existe, mais au-dessus de ses paiements passés tous les mois ;
    aucun      : aucun plan de la grille ne suffit en 6 mois."""
    under = table["pd_sure"] < target
    g = pd.DataFrame({"ID": table["ID"], "a": under & table["accessible"], "e": under & table["a_etaler"],
                      "b": under}).groupby("ID").any()
    return pd.Series(np.select([g["a"], g["e"], g["b"]], PATHS[:3], PATHS[3]), index=g.index, name="chemin")


def replay(raw, plans, predict):
    """PD finale de chaque plan (une ligne par client) selon un autre modèle."""
    out = pd.Series(np.nan, index=plans.index)
    for (h, share, spend), g in plans.groupby(["mois", "part_payee", "achats"]):
        states, _ = simulate(raw.loc[g.index], share, spend, int(h))
        out.loc[g.index] = predict(fe.build_features(states[-1]))
    return out


def pays_more_pd_up(raw, predict, eps=0.005):
    """Part des clients pour qui payer davantage le mois prochain fait MONTER la PD de plus de `eps`."""
    p = np.column_stack([predict(fe.build_features(simulate(raw, s, 1, 1)[0][0])) for s in C.RECOURSE_PAY_GRID])
    return float((np.diff(p, axis=1).max(1) > eps).mean())


def recovery_paths(raw, y, pd_hat):
    """Contrôle sur des clients RÉELS : retard d'au moins 2 mois, puis k mois sans retard.
    Compare la PD du modèle au défaut réellement observé. (Le code 1 du dernier mois est provisoire :
    il est accepté pour k = 1 seulement.)"""
    rows = [{"mois_propres": 0, "ok": raw["PAY_1"].to_numpy() >= 2}]
    for k in range(1, 6):
        clean = (raw["PAY_1"] <= (1 if k == 1 else 0)).to_numpy(copy=True)
        for i in range(2, k + 1):
            clean &= (raw[f"PAY_{i}"] <= 0).to_numpy()
        rows.append({"mois_propres": k, "ok": clean & (raw[f"PAY_{k + 1}"] >= 2).to_numpy()})
    return pd.DataFrame([{"mois_propres": r["mois_propres"], "clients": int(r["ok"].sum()),
                          "pd_modele": float(pd_hat[r["ok"]].mean()), "defaut_observe": float(y[r["ok"]].mean())}
                         for r in rows])


# ---------------------------------------------------------------- motifs de la décision
FAMILIES = {
    "vos retards de paiement": PAY_STATUS + ["delay_count_6m", "delay_count_3m", "max_delay_6m", "max_delay_3m",
                                             "delay_recent", "delay_trend"],
    "le montant et la régularité de vos paiements": PAYAMT + ["pay_ratio_avg", "pay_ratio_recent", "pay_amt_avg",
                                                              "pay_trend", "months_zero_payment", "pay_to_limit"],
    "le solde de votre carte et sa part du plafond": BILL + [
        "utilization_1", "utilization_avg", "utilization_max", "utilization_trend", "avg_balance",
        "balance_growth", "bill_volatility", "headroom"],
    "votre façon d'utiliser la carte": ["months_paid_full", "months_no_use", "months_revolving"],
    "le plafond de votre carte": ["LIMIT_BAL", "log_limit"],
}


def reasons(model, X):
    """Contributions SHAP exactes de XGBoost (log-cote), additionnées par famille de variables."""
    import xgboost as xgb
    contrib = pd.DataFrame(model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1],
                           columns=X.columns, index=X.index)
    return pd.DataFrame({k: contrib[[c for c in v if c in contrib]].sum(axis=1) for k, v in FAMILIES.items()})
