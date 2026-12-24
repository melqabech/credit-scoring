"""Version 3 : modèle cohérent, modèle lisible et recours du client.

Usage : python run_recourse.py          (≈ 2 min, réglages déjà choisis)
        python run_recourse.py --tune   (≈ 7 min : refait les 40 essais Optuna et la validation croisée de l'EBM)
Suppose que run_pipeline.py a déjà tourné : les modèles et résultats de la v2 ne sont pas modifiés.

Règle suivie : tous les choix (variables, seuil, marge) sont faits sur l'entraînement et la validation ;
le test ne sert qu'aux tableaux finaux.
"""
import json
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import calibration as cal
from src import config as C
from src import data_processing as dp
from src import ebm as eb
from src import evaluate as ev
from src import features as fe
from src import models as M
from src import recourse as R
from src.plots import save, setup

warnings.filterwarnings("ignore")
setup()
COL, T0, OUT = C.COLORS, time.time(), {}
PARAMS_FILE = C.MODELS_DIR / "xgb_coherent_params.json"


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def table(df, name, index=False):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index, float_format="%.6g")
    return df


class Decision:
    """Modèle + calibration de Platt + seuil de coût, choisis sur la validation."""

    def __init__(self, model, features, Xv, yv, calibrator=None, threshold=None):
        self.model, self.features = model, features
        self.cal = calibrator or cal.PlattCalibrator().fit(model.predict_proba(Xv[features])[:, 1], yv)
        self.threshold = threshold or ev.optimal_cost_threshold(yv, self(Xv))[0]

    def __call__(self, X):
        return self.cal.predict(self.model.predict_proba(X[self.features])[:, 1])


# ---------------------------------------------------------------- 1. Données et modèles
raw = dp.clean(dp.load_raw())
tr, va, te = dp.split(raw)
Xtr, Xva, Xte = (fe.build_features(d) for d in (tr, va, te))
ytr, yva, yte = tr[C.TARGET], va[C.TARGET].to_numpy(), te[C.TARGET].to_numpy()

art = joblib.load(C.MODELS_DIR / "credit_scoring_artifacts.joblib")
v2 = Decision(art["models"]["XGBoost"][1], art["features"], Xva, yva, art["final_calibrator"], art["threshold"])

if "--tune" in sys.argv or not PARAMS_FILE.exists():
    _, params, best, _ = M.tune_xgboost(Xtr[fe.COHERENT_FEATURES], ytr, monotone=fe.MONOTONE_COHERENT)
    PARAMS_FILE.write_text(json.dumps({"cv_auc": best, "params": params}, indent=1))
tuned = json.loads(PARAMS_FILE.read_text())
f3 = fe.COHERENT_FEATURES
v3 = Decision(M._xgb(tuned["params"], f3, fe.MONOTONE_COHERENT).fit(Xtr[f3], ytr), f3, Xva, yva)
log(f"modèle cohérent : seuil {v3.threshold:.3f}, AUC en validation croisée {tuned['cv_auc']:.4f}")

# ---------------------------------------------------------------- 2. Modèle lisible (EBM)
EBM_FILE = C.TABLE_DIR / "ebm_validation_croisee.csv"
if "--tune" in sys.argv or not EBM_FILE.exists():
    table(eb.compare(Xtr, va, C.SCORECARD_POOL), "ebm_validation_croisee")
ebm_cv = pd.read_csv(EBM_FILE)
f_ebm = C.SCORECARD_POOL
# règle : le modèle doit passer le contrôle « un retard aggravé ne fait jamais baisser la PD »
ok = ebm_cv[ebm_cv["part_pd_baisse_si_retard"] == 0].sort_values(["cv_auc", "interactions"], ascending=[False, True])
k_best = int(ok.iloc[0]["interactions"])
ebm = Decision(eb.make_ebm(f_ebm, k_best, bool(ok.iloc[0]["contraintes"])).fit(Xtr[f_ebm], ytr), f_ebm, Xva, yva)
log(f"EBM : {k_best} interaction(s), AUC en validation croisée {ok.iloc[0]['cv_auc']:.4f}")

# ---------------------------------------------------------------- 3. Comparaison des modèles
scorecard_lr, sc_vars = art["models"]["Scorecard WoE"][1:]


class Scorecard:
    features = sc_vars
    model = scorecard_lr

    def __call__(self, X):
        return self.cal.predict(scorecard_lr.predict_proba(art["binner"].transform(X[sc_vars]))[:, 1])

    def __init__(self):
        self.cal = art["scorecard_calibrator"]
        self.threshold = ev.optimal_cost_threshold(yva, self(Xva))[0]


models = {"Scorecard (v2)": Scorecard(), "EBM lisible (v3)": ebm, "XGBoost (v2)": v2, "XGBoost cohérent (v3)": v3}
pte = {n: m(Xte) for n, m in models.items()}
rows = []
for n, m in models.items():
    c = ev.classification_metrics(yte, pte[n], m.threshold)
    lo, hi = ev.bootstrap_ci(yte, pte[n])
    d_v2, p_v2 = ev.delong_test(yte, pte[n], pte["XGBoost (v2)"]) if n != "XGBoost (v2)" else (0, np.nan)
    d_sc, p_sc = ev.delong_test(yte, pte[n], pte["Scorecard (v2)"]) if n != "Scorecard (v2)" else (0, np.nan)
    rows.append({"modele": n, "variables": len(m.features), "auc_validation": roc_auc_score(yva, m(Xva)),
                 "auc_test": roc_auc_score(yte, pte[n]), "ic_bas": lo, "ic_haut": hi,
                 "delta_vs_v2": d_v2, "p_vs_v2": p_v2, "delta_vs_scorecard": d_sc, "p_vs_scorecard": p_sc,
                 "ece": ev.expected_calibration_error(yte, pte[n]), "seuil": m.threshold,
                 "signales": c["reject_rate"], "rappel": c["recall"], "cout_par_client": c["cost"],
                 "payer_plus_fait_monter_pd": R.pays_more_pd_up(te[pte[n] >= m.threshold], m)})
comparison = table(pd.DataFrame(rows), "v3_comparaison_modeles")
table(ev.grade_calibration(yte, pte["XGBoost cohérent (v3)"]), "v3_grades")
rng = np.random.default_rng(C.SEED)
cost = lambda p, t: np.where(p >= t, C.COST_FP * (yte == 0), C.COST_FN * (yte == 1)).astype(float)
diff = cost(pte["XGBoost cohérent (v3)"], v3.threshold) - cost(pte["XGBoost (v2)"], v2.threshold)
boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
OUT["cout_v3_moins_v2"] = {"ecart": diff.mean(), "ic95": np.percentile(boot, [2.5, 97.5]).tolist()}
log("comparaison des modèles faite\n" + comparison.round(3).to_string())

# ---------------------------------------------------------------- 4. Marge de sécurité (validation)
fl_va = va[v3(Xva) >= v3.threshold]
t_va = R.explore(fl_va, v3)
refits = []
for b in range(C.RECOURSE_N_REFITS):
    i = np.random.default_rng(b).integers(0, len(tr), len(tr))
    m = M._xgb(tuned["params"], f3, fe.MONOTONE_COHERENT).set_params(random_state=b).fit(Xtr[f3].iloc[i], ytr.iloc[i])
    refits.append(Decision(m, f3, Xva, yva, threshold=v3.threshold))   # seuil de décision inchangé


def hold_rate(raw_clients, tab, margin):
    fast, _ = R.best_plans(tab, v3.threshold - margin)
    if fast.empty:
        return np.nan, 0
    held = np.mean([(R.replay(raw_clients, fast, m) < v3.threshold).mean() for m in refits])
    return float(held), len(fast)


rows = []
for mg in C.RECOURSE_MARGINS:
    h, n = hold_rate(fl_va, t_va, mg)
    share = R.classify(t_va, v3.threshold - mg).value_counts(normalize=True)
    rows.append({"marge": mg, "plans": n, "plans_qui_tiennent": h, **{p: share.get(p, 0.0) for p in R.PATHS}})
margins = table(pd.DataFrame(rows), "v3_choix_marge")
margin = float(margins.loc[margins["plans_qui_tiennent"] >= C.RECOURSE_MIN_HOLD, "marge"].min())
joblib.dump({"model": v3.model, "features": f3, "calibrator": v3.cal, "threshold": v3.threshold, "margin": margin},
            C.MODELS_DIR / "recourse_v3.joblib")
log(f"marge retenue : {margin}\n" + margins.round(3).to_string())

# ---------------------------------------------------------------- 5. Recours sur le test
fl = te[pte["XGBoost cohérent (v3)"] >= v3.threshold]
t3 = R.explore(fl, v3)
target = v3.threshold - margin
paths = R.classify(t3, target)
fast, soft = R.best_plans(t3, target)
share = lambda s: {p: float((s == p).mean()) for p in R.PATHS}
fl2 = te[pte["XGBoost (v2)"] >= v2.threshold]
t2 = R.explore(fl2, v2)
prudent = R.classify(R.explore(fl, v3, conservative=True), target)
overview = table(pd.DataFrame([
    {"cas": "XGBoost (v2), même marge", "clients": len(fl2), **share(R.classify(t2, v2.threshold - margin))},
    {"cas": "XGBoost cohérent (v3)", "clients": len(fl), **share(paths)},
    {"cas": "v3, codage prudent du statut provisoire", "clients": len(fl), **share(prudent)},
    {"cas": "v3, sans marge", "clients": len(fl), **share(R.classify(t3, v3.threshold))}]), "v3_recours_vue_ensemble")
held, _ = hold_rate(fl, t3, margin)
info = fl.assign(chemin=paths.reindex(fl.index), pd=pte["XGBoost cohérent (v3)"][te.index.isin(fl.index)])
info["Sexe"] = info["SEX"].map({1: "Homme", 2: "Femme"})
info["Âge"] = pd.cut(info["AGE"], C.AGE_BANDS, labels=C.AGE_LABELS, right=False).astype(str)
info["Plafond"] = pd.cut(info["LIMIT_BAL"], [0, 50_000, 100_000, 200_000, 1e7],
                         labels=["≤ 50 000", "50 001 à 100 000", "100 001 à 200 000", "> 200 000"]).astype(str)
info["Statut récent"] = np.select([info["PAY_1"] >= 2, info["PAY_1"] == 1, info["PAY_1"] == 0],
                                  ["2 mois de retard ou plus", "1 mois (provisoire)", "minimum payé"], "tout payé ou inactif")
groups = []
for g in ["Statut récent", "Plafond", "Âge", "Sexe"]:
    for v, d in info.groupby(g):
        se = np.sqrt((d["chemin"] == "aucun").mean() * (d["chemin"] != "aucun").mean() / len(d))
        groups.append({"critere": g, "groupe": v, "clients": len(d), "pd_moyenne": d["pd"].mean(),
                       **share(d["chemin"]), "erreur_type_aucun": se})
groups = table(pd.DataFrame(groups), "v3_recours_par_groupe")
recovery = table(R.recovery_paths(te, yte, pte["XGBoost cohérent (v3)"]), "v3_controle_clients_reels")
recovery_all = table(R.recovery_paths(va, yva, v3(Xva)), "v3_controle_clients_reels_validation")
min_plan = t3[(t3["part_payee"] == 0) & (t3["achats"] == 1)].merge(info["PAY_1"].rename("s"), left_on="ID", right_index=True)
OUT.update(seuil_v3=v3.threshold, marge=margin, cible=target, plans_qui_tiennent_test=held,
           chemins=share(paths), n_signales=len(fl), n_plans=len(fast),
           mois_option_rapide=fast["mois"].value_counts(normalize=True).sort_index().to_dict(),
           mois_mediane=float(fast["mois"].median()), garde_achats=float((fast["achats"] == 1).mean()),
           paiement_moyen_median_rapide=float(fast["paiement_moyen"].median()),
           paiement_moyen_median_douce=float(soft["paiement_moyen"].median()),
           ebm_interactions=k_best, xgb_coherent_cv_auc=tuned["cv_auc"])
log("recours :\n" + overview.round(3).to_string() + "\n" + groups.round(3).to_string() + "\n" + recovery.round(3).to_string())

# ---------------------------------------------------------------- 6. Figures
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.set_axisbelow(True)
x = np.arange(len(recovery))
ax.bar(x - 0.19, recovery["pd_modele"] * 100, 0.36, color=COL["blue"], label="PD du modèle")
ax.bar(x + 0.19, recovery["defaut_observe"] * 100, 0.36, color=COL["orange"], label="défaut observé")
ax.axhline(v3.threshold * 100, color=COL["text2"], lw=1, ls="--")
ax.text(len(x) - 0.45, v3.threshold * 100 + 1, "seuil", color=COL["text2"], ha="right")
ax.set_xticks(x, ["toujours\nen retard"] + [f"{k} mois\nsans retard" for k in range(1, 6)])
ax.set_ylabel("%")
ax.grid(axis="x", visible=False)
ax.set_title("Clients réels sortis d'un retard : le risque baisse mois après mois")
ax.legend()
save(fig, "17_recours_clients_reels.png")

fig, ax = plt.subplots(figsize=(8, 2.6))
colors = dict(zip(R.PATHS, [COL["blue"], COL["aqua"], COL["yellow"], COL["grey"]]))
for i, r in enumerate(overview.iloc[[1, 0]].itertuples()):
    left = 0
    for p, w in zip(R.PATHS, r[3:]):
        ax.barh(i, w * 100, left=left, color=colors[p], edgecolor="white", linewidth=2, height=0.6, label=p if i == 0 else None)
        if w > 0.04:
            ax.text(left + w * 50, i, f"{w:.0%}".replace("%", " %"), ha="center", va="center", color=COL["text"])
        left += w * 100
ax.set_yticks([0, 1], ["XGBoost cohérent (v3)", "XGBoost (v2)"])
ax.set_xlim(0, 100)
ax.set_xlabel("% des clients signalés")
ax.grid(False)
ax.set_title("Un modèle cohérent donne un chemin à plus de clients")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.28))
save(fig, "18_recours_chemins.png")

(C.REPORTS_DIR / "results_v3.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False, default=float))
log("terminé : " + json.dumps(OUT, ensure_ascii=False, default=float))
