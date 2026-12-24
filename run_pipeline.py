"""Pipeline complet Advanced Credit Scoring.

Usage :  python run_pipeline.py            (≈ 15-25 min, dont l'optimisation Optuna)
         python run_pipeline.py --fast     (5 essais Optuna, pour tester)
Produit : models/, reports/figures/, reports/tables/, reports/results.json
"""
import json
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, confusion_matrix
from sklearn.model_selection import cross_val_predict

from src import config as C
from src import data_processing as dp
from src import features as fe
from src import models as M
from src import evaluate as ev
from src import calibration as cal
from src import monitoring as mon
from src import ifrs9
from src import robustness as rb
from src.woe import WoEBinner
from src import scorecard as sc
from src.plots import setup, save

warnings.filterwarnings("ignore")
setup()
COL = C.COLORS
RESULTS = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def table(df, name, index=False):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index, float_format="%.6g")
    return df


# ---------------------------------------------------------------- 1. Données
def load_data():
    raw = dp.clean(dp.load_raw())
    df = fe.build_features(raw)
    train, valid, test = dp.split(df)
    for name, d in [("train", train), ("valid", valid), ("test", test)]:
        df.loc[d.index, "sample"] = name
    df.to_csv(C.PROCESSED_DIR / "credit_features.csv")
    table(fe.feature_dictionary_frame(), "feature_dictionary")
    RESULTS["data"] = {"n": len(df), "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
                       "default_rate": float(df[C.TARGET].mean()),
                       "duplicates_excl_id": int(raw.duplicated().sum())}
    log(f"Données : {df.shape}, taux de défaut {df[C.TARGET].mean():.3f}")
    return raw, df, train, valid, test


# ---------------------------------------------------------------- 2. EDA
def eda(raw, df):
    y = df[C.TARGET]
    desc = raw.drop(columns=[C.TARGET]).describe().T
    desc["missing"] = raw.isna().sum()
    table(desc, "eda_descriptive_stats", index=True)

    # Valeurs atypiques
    bills = [f"BILL_AMT{i}" for i in range(1, 7)]
    out = {"factures_negatives_clients": int((raw[bills] < 0).any(axis=1).sum()),
           "facture_sup_limite_clients": int((raw["BILL_AMT1"] > raw["LIMIT_BAL"]).sum()),
           "utilisation_sup_150pct": int((df["utilization_1"] > 1.5).sum())}
    iqr_rows = []
    for c in ["LIMIT_BAL", "AGE"] + bills + [f"PAY_AMT{i}" for i in range(1, 7)]:
        q1, q3 = raw[c].quantile([.25, .75])
        k = ((raw[c] < q1 - 3 * (q3 - q1)) | (raw[c] > q3 + 3 * (q3 - q1))).mean()
        iqr_rows.append({"variable": c, "part_outliers_3IQR": k, "skewness": raw[c].skew()})
    table(pd.DataFrame(iqr_rows), "eda_outliers")
    RESULTS["eda_outliers"] = out

    # Taux de défaut par modalité
    rows = []
    df_ = df.assign(AGE_BAND=pd.cut(df["AGE"], [20, 25, 30, 35, 40, 50, 60, 80], right=False))
    for c in ["SEX", "EDUCATION", "MARRIAGE", "AGE_BAND", "PAY_1"]:
        g = df_.groupby(c, observed=True)[C.TARGET].agg(["size", "mean"]).reset_index()
        g.columns = ["modalite", "n", "taux_defaut"]
        g.insert(0, "variable", c)
        g["modalite"] = g["modalite"].astype(str)
        rows.append(g)
    table(pd.concat(rows), "eda_default_rate_by_category")

    # Comparaison défaut / non-défaut
    cmp_cols = ["LIMIT_BAL", "AGE", "delay_count_6m", "max_delay_6m", "utilization_1", "utilization_avg",
                "pay_ratio_avg", "months_paid_full", "months_zero_payment", "avg_balance", "pay_amt_avg"]
    comp = df.groupby(C.TARGET)[cmp_cols].median().T
    comp.columns = ["mediane_non_defaut", "mediane_defaut"]
    comp["moyenne_non_defaut"] = df[df[C.TARGET] == 0][cmp_cols].mean()
    comp["moyenne_defaut"] = df[df[C.TARGET] == 1][cmp_cols].mean()
    table(comp, "eda_defaulters_vs_non", index=True)

    # Figure 1 : taux de défaut par statut de retard récent
    g = df.groupby("PAY_1")[C.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index.astype(str), g["mean"], color=COL["blue"], width=0.7)
    for i, (r, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, r + 0.015, f"{r:.0%}\nn={n}", ha="center", fontsize=8, color=COL["text2"])
    ax.axhline(y.mean(), color=COL["grey"], lw=1, ls="--")
    ax.text(len(g) - 0.5, y.mean() + 0.01, f"moyenne {y.mean():.1%}", ha="right", fontsize=8, color=COL["text2"])
    ax.set_title("Taux de défaut selon le statut de paiement de septembre (PAY_1)")
    ax.set_xlabel("PAY_1 (-2 aucune conso., -1 payé, 0 renouvelable, k = k mois de retard)")
    ax.set_ylabel("Taux de défaut en octobre")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    save(fig, "01_default_rate_by_pay1.png")

    # Figure 2 : distributions comparées
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    spec = [("LIMIT_BAL", "Limite de crédit (NT$)", (0, 600000)), ("AGE", "Âge", (20, 75)),
            ("utilization_1", "Taux d'utilisation (sept.)", (-0.1, 1.3)),
            ("pay_ratio_avg", "Ratio paiement / facture", (0, 2)),
            ("delay_count_6m", "Nb de mois en retard (6 mois)", (-0.5, 6.5)),
            ("months_paid_full", "Nb de mois payés intégralement", (-0.5, 6.5))]
    for ax, (c, lab, rng) in zip(axes.ravel(), spec):
        discrete = df[c].nunique() <= 7
        bins = np.arange(rng[0], rng[1] + 1, 1) if discrete else np.linspace(*rng, 40)
        for t, color, name in [(0, COL["blue"], "Non-défaut"), (1, COL["orange"], "Défaut")]:
            ax.hist(df.loc[df[C.TARGET] == t, c].clip(*rng), bins=bins, density=True, histtype="step",
                    lw=2, color=color, label=name)
        ax.set_title(lab, fontsize=10)
        ax.set_yticks([])
    axes[0, 0].legend()
    fig.suptitle("Distributions comparées : clients en défaut vs non-défaut (densités)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "02_distributions_default_vs_non.png")

    # Figure 3 : retards moyens par mois
    fig, ax = plt.subplots(figsize=(8, 4))
    months = ["avr", "mai", "juin", "juil", "août", "sept"]
    stat_cols = [f"PAY_{i}" for i in range(6, 0, -1)]
    for t, color, name in [(0, COL["blue"], "Non-défaut"), (1, COL["orange"], "Défaut")]:
        share = (df.loc[df[C.TARGET] == t, stat_cols] >= 1).mean().to_numpy()
        ax.plot(months, share, marker="o", ms=7, color=color, label=name)
        ax.text(5.1, share[-1], f"{name} {share[-1]:.0%}", va="center", fontsize=9, color=COL["text"])
    ax.set_xlim(-0.3, 6.3)
    ax.set_title("Part des clients en retard (>= 1 mois), avril -> septembre 2005")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(loc="upper left")
    save(fig, "03_delay_share_by_month.png")

    # Figure 4 : corrélations
    corr_cols = ["LIMIT_BAL", "AGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
                 "BILL_AMT1", "BILL_AMT3", "BILL_AMT6", "PAY_AMT1", "PAY_AMT3", "PAY_AMT6",
                 "utilization_1", "pay_ratio_avg", "delay_count_6m", C.TARGET]
    corr = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8)
    ax.grid(False)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            if abs(corr.iloc[i, j]) >= 0.5 and i != j:
                ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(corr.iloc[i, j]) > 0.75 else COL["text"])
    fig.colorbar(im, ax=ax, shrink=0.7, label="Corrélation de Spearman")
    ax.set_title("Corrélations (Spearman)")
    save(fig, "04_correlation_matrix.png")
    table(corr, "eda_spearman_corr", index=True)
    log("EDA terminée")


# ---------------------------------------------------------------- 3. Scorecard WoE
def scorecard(train, valid, test):
    feats = fe.MODEL_FEATURES
    binner = WoEBinner(max_bins=6, min_bin_frac=0.05).fit(train[feats], train[C.TARGET])
    table(binner.iv_.rename("iv").reset_index().rename(columns={"index": "variable"}), "woe_information_value")
    table(binner.table(), "woe_bins_all")
    Xw_tr = binner.transform(train[feats])
    selected = sc.select_variables(binner, Xw_tr[C.SCORECARD_POOL])
    lr, final_vars = sc.fit_scorecard_lr(Xw_tr, train[C.TARGET], selected)
    points, factor, offset = sc.build_points_table(binner, lr, final_vars)
    table(points, "scorecard_points")
    stab = binner.stability(valid[final_vars], valid[C.TARGET], final_vars)
    table(stab, "woe_bin_stability_valid")
    stab_test = binner.stability(test[final_vars], test[C.TARGET], final_vars)
    table(stab_test, "woe_bin_stability_test")
    coefs = pd.DataFrame({"variable": final_vars, "coef": lr.coef_[0], "iv": binner.iv_[final_vars].values})
    table(coefs, "scorecard_coefficients")
    RESULTS["scorecard"] = {"selected_after_iv_corr": selected, "final_vars": final_vars,
                            "C": float(np.atleast_1d(lr.C_)[0]), "intercept": float(lr.intercept_[0]),
                            "factor": factor, "offset": offset,
                            "min_rank_corr_valid": float(stab["rank_corr_bad_rate"].min()),
                            "max_bin_psi_valid": float(stab["psi_bins"].max())}

    # Figure IV
    iv = binner.iv_.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [COL["blue"] if v in final_vars else COL["grey"] for v in iv.index]
    ax.barh(iv.index, iv.values, color=colors, height=0.7)
    for lim, lab in [(0.02, "faible"), (0.1, "moyen"), (0.3, "fort")]:
        ax.axvline(lim, color=COL["grid"], lw=1, ls="--")
        ax.text(lim, -1.2, lab, fontsize=7, color=COL["text2"], ha="center")
    ax.set_title("Information Value (top 20) - en bleu : variables retenues dans la scorecard")
    ax.set_xlabel("IV")
    save(fig, "05_information_value.png")

    # Figure WoE des variables retenues
    n = len(final_vars)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.2 * nrow))
    for ax, v in zip(axes.ravel(), final_vars):
        t = binner.tables_[v]
        ax.bar(range(len(t)), t["bad_rate"], color=COL["orange"], width=0.65)
        ax.set_xticks(range(len(t)), t["bin"], rotation=30, ha="right", fontsize=7)
        ax.set_title(f"{v} (IV={binner.iv_[v]:.2f})", fontsize=9)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Taux de défaut par classe (bins appris sur train)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "06_woe_bins_selected.png")
    log(f"Scorecard : {len(final_vars)} variables {final_vars}")
    return binner, lr, final_vars, points, factor, offset


# ---------------------------------------------------------------- 4. Modèles
def train_models(train, valid, binner, lr_sc, sc_vars, fast=False):
    feats = fe.MODEL_FEATURES
    Xtr, ytr = train[feats], train[C.TARGET]
    trials = 5 if fast else C.N_OPTUNA_TRIALS
    models, info = {}, {}

    # Benchmark : LR sur variables brutes uniquement (sans feature engineering)
    raw_feats = fe.RAW_FEATURES
    lr_raw = M.logistic_pipeline(raw_feats).set_params(lr__C=1.0, lr__l1_ratio=0.0).fit(train[raw_feats], ytr)
    models["LR brute (benchmark)"] = ("raw", lr_raw, raw_feats)
    log("LR brute ok")

    lr_reg, best, grid = M.tune_logistic(train, ytr, feats)
    table(grid, "logistic_regularization_grid")
    models["LR régularisée (FE)"] = ("pipe", lr_reg, feats)
    info["LR régularisée (FE)"] = {k: float(v) for k, v in best.items()}
    log(f"LR régularisée : {best}")

    models["Scorecard WoE"] = ("woe", lr_sc, sc_vars)

    rf, rf_best, rf_cv = M.tune_random_forest(Xtr, ytr, n_iter=4 if fast else 15)
    models["Random Forest"] = ("tree", rf, feats)
    info["Random Forest"] = {"params": {k: str(v) for k, v in rf_best.items()}, "cv_auc": rf_cv}
    log(f"RF : {rf_cv:.4f}")

    xgb, xgb_best, xgb_cv, xgb_trials = M.tune_xgboost(Xtr, ytr, n_trials=trials)
    table(xgb_trials, "optuna_xgboost_trials")
    models["XGBoost"] = ("tree", xgb, feats)
    info["XGBoost"] = {"params": xgb_best, "cv_auc": xgb_cv}
    log(f"XGB : {xgb_cv:.4f}")

    lgbm, lgb_best, lgb_cv, lgb_trials = M.tune_lightgbm(Xtr, ytr, n_trials=trials)
    table(lgb_trials, "optuna_lightgbm_trials")
    models["LightGBM"] = ("tree", lgbm, feats)
    info["LightGBM"] = {"params": lgb_best, "cv_auc": lgb_cv}
    log(f"LGBM : {lgb_cv:.4f}")

    # Stacking : méta-LR sur prédictions out-of-fold (train) de la scorecard, de XGB et de LGBM
    Xw = binner.transform(train[sc_vars])
    oof = np.column_stack([
        cross_val_predict(LogisticRegression(C=float(np.atleast_1d(lr_sc.C_)[0]), max_iter=2000), Xw, ytr,
                          cv=M.CV, method="predict_proba")[:, 1],
        cross_val_predict(M._xgb(xgb_best, feats), Xtr, ytr, cv=M.CV, method="predict_proba")[:, 1],
        cross_val_predict(M._lgbm(lgb_best, feats), Xtr, ytr, cv=M.CV, method="predict_proba")[:, 1]])
    meta = LogisticRegression(max_iter=1000).fit(np.log(oof / (1 - oof)), ytr)
    models["Stacking"] = ("stack", meta, None)
    info["Stacking"] = {"meta_coefs": dict(zip(["scorecard", "xgb", "lgbm"], meta.coef_[0].tolist()))}
    log("Stacking ok")
    RESULTS["model_tuning"] = info
    return models


def predict(models, name, df, binner):
    kind, model, feats = models[name]
    if kind == "woe":
        return model.predict_proba(binner.transform(df[feats]))[:, 1]
    if kind == "stack":
        base = np.column_stack([predict(models, n, df, binner) for n in ["Scorecard WoE", "XGBoost", "LightGBM"]])
        base = np.clip(base, 1e-6, 1 - 1e-6)
        return model.predict_proba(np.log(base / (1 - base)))[:, 1]
    return model.predict_proba(df[feats])[:, 1]


# ---------------------------------------------------------------- 5. Évaluation
def evaluate_models(models, binner, valid, test):
    preds = {s: {} for s in ["valid", "test"]}
    rows = []
    for name in models:
        for s, d in [("valid", valid), ("test", test)]:
            p = predict(models, name, d, binner)
            preds[s][name] = p
            m = ev.discrimination_metrics(d[C.TARGET].to_numpy(), p)
            m.update(model=name, sample=s)
            if s == "test":
                lo, hi = ev.bootstrap_ci(d[C.TARGET].to_numpy(), p, n=300)
                m.update(auc_ci_low=lo, auc_ci_high=hi)
            rows.append(m)
    comp = pd.DataFrame(rows)
    cols = ["model", "sample", "roc_auc", "auc_ci_low", "auc_ci_high", "gini", "ks", "pr_auc", "brier",
            "log_loss", "ece", "mean_pd", "default_rate"]
    comp = comp[cols]
    table(comp, "model_comparison")

    yt = test[C.TARGET].to_numpy()
    delong = []
    for a in models:
        if a == "Scorecard WoE":
            continue
        d, pv = ev.delong_test(yt, preds["test"][a], preds["test"]["Scorecard WoE"])
        delong.append({"model": a, "vs": "Scorecard WoE", "delta_auc": d, "p_value": pv})
    d, pv = ev.delong_test(yt, preds["test"]["XGBoost"], preds["test"]["LightGBM"])
    delong.append({"model": "XGBoost", "vs": "LightGBM", "delta_auc": d, "p_value": pv})
    d, pv = ev.delong_test(yt, preds["test"]["Stacking"], preds["test"]["XGBoost"])
    delong.append({"model": "Stacking", "vs": "XGBoost", "delta_auc": d, "p_value": pv})
    table(pd.DataFrame(delong), "delong_tests")
    RESULTS["comparison_test"] = comp[comp["sample"] == "test"].drop(columns="sample").to_dict("records")
    RESULTS["delong"] = delong

    # Courbes ROC / PR
    show = ["LR brute (benchmark)", "Scorecard WoE", "LR régularisée (FE)", "Random Forest", "XGBoost", "LightGBM"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for i, name in enumerate(show):
        p = preds["test"][name]
        fpr, tpr, _ = roc_curve(yt, p)
        pr, rc, _ = precision_recall_curve(yt, p)
        auc = roc_auc_score(yt, p)
        axes[0].plot(fpr, tpr, lw=1.6, color=C.SERIES[i], label=f"{name} (AUC {auc:.3f})")
        axes[1].plot(rc, pr, lw=1.6, color=C.SERIES[i], label=name)
    axes[0].plot([0, 1], [0, 1], color=COL["grey"], lw=1, ls="--")
    axes[0].set(title="Courbes ROC (test)", xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs")
    axes[1].axhline(yt.mean(), color=COL["grey"], lw=1, ls="--")
    axes[1].set(title="Courbes Précision-Rappel (test)", xlabel="Rappel", ylabel="Précision")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="upper right")
    save(fig, "07_roc_pr_curves.png")

    # KS
    fig, ax = plt.subplots(figsize=(7, 4.5))
    p = preds["test"]["XGBoost"]
    order = np.sort(p)
    cdf_bad = np.searchsorted(np.sort(p[yt == 1]), order, side="right") / (yt == 1).sum()
    cdf_good = np.searchsorted(np.sort(p[yt == 0]), order, side="right") / (yt == 0).sum()
    k = np.argmax(cdf_good - cdf_bad)
    ax.plot(order, cdf_good, color=COL["blue"], label="Non-défaut (CDF)")
    ax.plot(order, cdf_bad, color=COL["orange"], label="Défaut (CDF)")
    ax.vlines(order[k], cdf_bad[k], cdf_good[k], color=COL["text"], lw=1.2)
    ax.text(order[k] + 0.01, (cdf_bad[k] + cdf_good[k]) / 2, f"KS = {cdf_good[k] - cdf_bad[k]:.3f}", fontsize=9)
    ax.set(title="Statistique KS - XGBoost (test)", xlabel="PD prédite", ylabel="Proportion cumulée")
    ax.legend()
    save(fig, "08_ks_xgboost.png")
    log("Évaluation terminée")
    return preds


# ---------------------------------------------------------------- 6. Calibration
def calibrate(preds, valid, test):
    yv, yt = valid[C.TARGET].to_numpy(), test[C.TARGET].to_numpy()
    rows, calibrators, cal_test = [], {}, {}
    for name in ["Scorecard WoE", "LR régularisée (FE)", "XGBoost", "LightGBM"]:
        pv, pt = preds["valid"][name], preds["test"][name]
        for method, obj in [("aucune", None), ("Platt", cal.PlattCalibrator()), ("Isotonique", cal.IsotonicCalibrator())]:
            if obj is None:
                q = pt
            else:
                obj.fit(pv, yv)
                q = obj.predict(pt)
                calibrators[(name, method)] = obj
            cal_test[(name, method)] = q
            hl, hlp = ev.hosmer_lemeshow(yt, q)
            rows.append({"model": name, "calibration": method, "roc_auc": roc_auc_score(yt, q),
                         "brier": ev.brier_score_loss(yt, q), "ece": ev.expected_calibration_error(yt, q),
                         "hosmer_lemeshow": hl, "hl_pvalue": hlp, "mean_pd": q.mean(), "observed_dr": yt.mean()})
    res = table(pd.DataFrame(rows), "calibration_comparison")
    RESULTS["calibration"] = res.to_dict("records")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ["Scorecard WoE", "XGBoost"]):
        for i, method in enumerate(["aucune", "Platt", "Isotonique"]):
            rc = cal.reliability_curve(yt, cal_test[(name, method)])
            ax.plot(rc["mean_pd"], rc["observed"], marker="o", ms=6, color=C.SERIES[i],
                    label=f"{method} (ECE {ev.expected_calibration_error(yt, cal_test[(name, method)]):.3f})")
        ax.plot([0, 0.9], [0, 0.9], color=COL["grey"], ls="--", lw=1)
        ax.set(title=f"Courbe de calibration - {name} (test, déciles)", xlabel="PD moyenne prédite",
               ylabel="Taux de défaut observé")
        ax.legend(fontsize=8)
    save(fig, "09_calibration_curves.png")
    log("Calibration terminée")
    return calibrators, cal_test


# ---------------------------------------------------------------- 7. Seuils & décisions
def decision_analysis(final_name, calibrator, preds, valid, test):
    yv, yt = valid[C.TARGET].to_numpy(), test[C.TARGET].to_numpy()
    pv = calibrator.predict(preds["valid"][final_name])
    pt = calibrator.predict(preds["test"][final_name])
    thr, cost_curve = ev.optimal_cost_threshold(yv, pv)
    theory = C.COST_FP / (C.COST_FP + C.COST_FN)
    tt = table(ev.threshold_table(yt, pt), "threshold_analysis_test")
    m_opt = ev.classification_metrics(yt, pt, thr)
    m_05 = ev.classification_metrics(yt, pt, 0.5)

    sens = []
    for ratio in [1, 2, 3, 5, 8, 10]:
        t_r, _ = ev.optimal_cost_threshold(yv, pv, cost_fn=ratio, cost_fp=1)
        mm = ev.classification_metrics(yt, pt, t_r)
        sens.append({"ratio_cout_FN_FP": ratio, "seuil_valid": t_r, "rejet_test": mm["reject_rate"],
                     "rappel_test": mm["recall"], "precision_test": mm["precision"],
                     "taux_defaut_acceptes": mm["bad_rate_accepted"]})
    table(pd.DataFrame(sens), "threshold_cost_sensitivity")

    # Stratégie : taux d'acceptation vs taux de défaut parmi les acceptés
    acc = np.linspace(0.3, 1.0, 71)
    order = np.argsort(pt)
    bad_rates = [yt[order[:max(1, int(a * len(yt)))]].mean() for a in acc]
    strat = pd.DataFrame({"taux_acceptation": acc, "taux_defaut_acceptes": bad_rates})
    table(strat, "strategy_curve")

    RESULTS["decision"] = {"final_model": final_name, "threshold_valid_cost_opt": thr, "threshold_theory": theory,
                           "test_at_opt": {k: float(v) for k, v in m_opt.items()},
                           "test_at_0.5": {k: float(v) for k, v in m_05.items()}}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(cost_curve["threshold"], cost_curve["cost"], color=COL["blue"])
    axes[0].axvline(thr, color=COL["orange"], lw=1.2, ls="--")
    axes[0].text(thr + 0.01, cost_curve["cost"].max() * 0.95, f"seuil optimal = {thr:.2f}", fontsize=9)
    axes[0].set(title="Coût moyen simulé (validation)", xlabel="Seuil de PD", ylabel="Coût / client (FN=5, FP=1)")
    axes[1].plot(tt["threshold"], tt["precision"], color=COL["blue"], label="Précision")
    axes[1].plot(tt["threshold"], tt["recall"], color=COL["orange"], label="Rappel")
    axes[1].plot(tt["threshold"], tt["reject_rate"], color=COL["aqua"], label="Taux de refus")
    axes[1].axvline(thr, color=COL["grey"], lw=1, ls="--")
    axes[1].set(title="Compromis selon le seuil (test)", xlabel="Seuil de PD")
    axes[1].legend(fontsize=8)
    axes[2].plot(strat["taux_acceptation"], strat["taux_defaut_acceptes"], color=COL["blue"])
    axes[2].set(title="Courbe de stratégie (test)", xlabel="Taux d'acceptation", ylabel="Taux de défaut des acceptés")
    for ax in axes[1:]:
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[2].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    fig.tight_layout()
    save(fig, "10_threshold_decision.png")

    fig, ax = plt.subplots(figsize=(4.8, 4))
    cm = confusion_matrix(yt, (pt >= thr).astype(int))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else COL["text"])
    ax.set_xticks([0, 1], ["Accepté (prédit sain)", "Refusé (prédit défaut)"], fontsize=8)
    ax.set_yticks([0, 1], ["Non-défaut", "Défaut"], fontsize=8)
    ax.set_title(f"Matrice de confusion (test, seuil {thr:.2f})", fontsize=10)
    save(fig, "11_confusion_matrix.png")
    log(f"Seuil coût-optimal {thr:.3f}")
    return pv, pt, thr


# ---------------------------------------------------------------- 8. Grades & calibration par groupe
def grades(pv, pt, yv, yt, ptr, ytr):
    rows = []
    for s, p, y in [("train", ptr, ytr), ("valid", pv, yv), ("test", pt, yt)]:
        g = ev.grade_calibration(y, p)
        g.insert(0, "sample", s)
        rows.append(g)
    gc = table(pd.concat(rows), "grade_calibration")
    RESULTS["grades_test"] = gc[gc["sample"] == "test"].drop(columns="sample").to_dict("records")

    g = gc[gc["sample"] == "test"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(g))
    ax.bar(x - 0.18, g["mean_pd"], width=0.34, color=COL["blue"], label="PD moyenne calibrée")
    ax.bar(x + 0.18, g["observed_dr"], width=0.34, color=COL["orange"], label="Taux de défaut observé")
    for xi, n in zip(x, g["n"]):
        ax.text(xi, -0.07, f"n={int(n)}", ha="center", fontsize=8, color=COL["text2"])
    ax.set_xticks(x, g["grade"])
    ax.set_ylim(-0.1, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Calibration par grade de risque (test)")
    ax.legend()
    save(fig, "12_grade_calibration.png")


# ---------------------------------------------------------------- 9. SHAP
def explain(models, binner, test, sc_vars, points, pt_final):
    _, xgb, feats = models["XGBoost"]
    Xs = test[feats].sample(2000, random_state=C.SEED)
    explainer = shap.TreeExplainer(xgb)
    sv = explainer(Xs)
    imp = pd.DataFrame({"variable": feats, "mean_abs_shap": np.abs(sv.values).mean(0)}).sort_values(
        "mean_abs_shap", ascending=False)
    table(imp, "shap_importance_xgboost")
    RESULTS["shap_top10"] = imp.head(10).to_dict("records")

    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP - impact des variables sur la log-odds de défaut (XGBoost)", loc="left", fontsize=11)
    plt.gcf().set_size_inches(9, 7)
    save(plt.gcf(), "13_shap_summary.png")

    top = imp["variable"].head(4).tolist()
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, v in zip(axes, top):
        x = Xs[v].to_numpy()
        lo, hi = np.percentile(x, [0.5, 99.5])
        m = (x >= lo) & (x <= hi)
        ax.scatter(x[m], sv[:, v].values[m], s=8, alpha=0.35, color=COL["blue"], edgecolors="none")
        ax.axhline(0, color=COL["grey"], lw=1)
        ax.set(title=f"Dépendance SHAP : {v}", xlabel=v, ylabel="Valeur SHAP")
    fig.tight_layout()
    save(fig, "14_shap_dependence.png")

    # Deux clients : un risqué, un peu risqué (sur le test)
    p_all = pd.Series(pt_final, index=test.index)
    risky = p_all.sort_values().index[int(0.97 * len(p_all))]
    safe = p_all.sort_values().index[int(0.10 * len(p_all))]
    cases = {}
    for tag, cid in [("risque", risky), ("faible_risque", safe)]:
        e = explainer(test.loc[[cid], feats])
        plt.figure()
        shap.plots.waterfall(e[0], max_display=12, show=False)
        plt.title(f"Client {cid} - PD calibrée {p_all[cid]:.1%} (défaut observé : {int(test.loc[cid, C.TARGET])})",
                  loc="left", fontsize=10)
        plt.gcf().set_size_inches(9, 6)
        save(plt.gcf(), f"15_shap_waterfall_{tag}.png")
        decomp, total = sc.individual_score(binner, None, sc_vars, points, test.loc[[cid]])
        table(decomp, f"scorecard_decomposition_client_{tag}")
        cases[tag] = {"id": int(cid), "pd_calibree": float(p_all[cid]), "score_scorecard": total,
                      "defaut_observe": int(test.loc[cid, C.TARGET])}
    RESULTS["explained_clients"] = cases

    # Comparaison importance LR scorecard (|coef| x écart-type WoE) vs SHAP
    Xw = binner.transform(test[sc_vars])
    _, lr_sc, _ = models["Scorecard WoE"]
    lr_imp = pd.Series(np.abs(lr_sc.coef_[0]) * Xw.std().values, index=sc_vars)
    xgb_imp = imp.set_index("variable")["mean_abs_shap"]
    cmp = pd.DataFrame({"scorecard_|coef|x_sd": lr_imp, "xgb_mean_abs_shap": xgb_imp.reindex(sc_vars),
                        "rang_xgb": xgb_imp.rank(ascending=False).reindex(sc_vars)}).sort_values(
        "scorecard_|coef|x_sd", ascending=False)
    table(cmp, "importance_scorecard_vs_xgb", index=True)
    log("SHAP terminé")


# ---------------------------------------------------------------- 10. Équité
def fairness(test, pt, thr):
    y = test[C.TARGET].to_numpy()
    refus = pt >= thr
    age = pd.cut(test["AGE"], C.AGE_BANDS, labels=C.AGE_LABELS, right=False)
    for key, groups in [("sex", test["SEX"].map({1: "Homme", 2: "Femme"})), ("age", age)]:
        rows = []
        for lab in (["Homme", "Femme"] if key == "sex" else C.AGE_LABELS):
            m = (groups == lab).to_numpy()
            rows.append({"groupe": lab, "n": int(m.sum()), "taux_defaut_observe": y[m].mean(), "pd_moyenne": pt[m].mean(),
                         "auc": roc_auc_score(y[m], pt[m]), "taux_refus": refus[m].mean(),
                         "rappel": refus[m & (y == 1)].mean(), "taux_faux_positifs": refus[m & (y == 0)].mean()})
        f = table(pd.DataFrame(rows), f"fairness_by_{key}")
        RESULTS[f"fairness_{key}"] = f.to_dict("records")


# ---------------------------------------------------------------- 10 bis. Robustesse
def robustness(raw, df, train, test, fast=False):
    lr_p = {k: v for k, v in RESULTS["model_tuning"]["LR régularisée (FE)"].items()}
    xgb_p = RESULTS["model_tuning"]["XGBoost"]["params"]
    abl, tests = rb.ablation(train, test, lr_p, xgb_p)
    table(abl, "robustness_ablation")
    table(tests, "robustness_ablation_delong")
    rep = table(rb.repeated_splits(df, xgb_p, n=2 if fast else 12), "robustness_repeated_splits")
    mono = table(rb.monotonicity_check(train, raw.loc[test.index], xgb_p), "robustness_monotonicity")
    RESULTS["robustness"] = {"ablation": abl.to_dict("records"), "delong": tests.to_dict("records"),
                             "monotonicity": mono.to_dict("records"),
                             "repeated_splits": {"n": len(rep), "tests": 7 * len(rep),
                                                 "p_inf_5pct": int(rep["grades_p_inf_5pct"].sum()),
                                                 "toujours_croissant": bool(rep["defaut_croissant"].all()),
                                                 "auc_min": float(rep["auc"].min()), "auc_max": float(rep["auc"].max()),
                                                 "auc_moyenne": float(rep["auc"].mean())}}
    log("Robustesse terminée")


# ---------------------------------------------------------------- 11. Monitoring
def monitoring(models, binner, calibrator, final_name, raw, train, valid, test, ptr, pv, pt, factor, offset, sc_vars):
    def score_points(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return sc.score_from_logit(np.log(p / (1 - p)), factor, offset)

    s_tr, s_v, s_t = score_points(ptr), score_points(pv), score_points(pt)
    # Scénario de stress SIMULÉ appliqué à la population test
    stressed = fe.build_features(mon.stress_scenario(raw.loc[test.index]))
    p_st = calibrator.predict(predict(models, final_name, stressed, binner))
    s_st = score_points(p_st)

    rows = [{"comparaison": "train -> validation", "psi_score": mon.psi(s_tr, s_v)},
            {"comparaison": "train -> test", "psi_score": mon.psi(s_tr, s_t)},
            {"comparaison": "train -> test stressé (SIMULÉ)", "psi_score": mon.psi(s_tr, s_st)}]
    for r in rows:
        r["statut"] = mon.psi_label(r["psi_score"])
    psi_tab = table(pd.DataFrame(rows), "monitoring_score_psi")
    mon_feats = sc_vars + ["LIMIT_BAL", "AGE", "utilization_avg", "pay_ratio_recent"]
    mon_feats = list(dict.fromkeys(mon_feats))
    csi_test = mon.feature_psi_table(train, test, mon_feats).assign(population="test")
    csi_st = mon.feature_psi_table(train, stressed, mon_feats).assign(population="test stressé (SIMULÉ)")
    csi = table(pd.concat([csi_test, csi_st]), "monitoring_feature_csi")

    # Performance par sous-échantillon (dégradation) : AUC sur 10 sous-portefeuilles aléatoires du test
    yt = test[C.TARGET].to_numpy()
    rng = np.random.default_rng(C.SEED)
    folds = rng.permutation(len(yt)) % 10
    perf = pd.DataFrame([{"lot": k + 1, "n": int((folds == k).sum()), "auc": roc_auc_score(yt[folds == k], pt[folds == k]),
                          "pd_moyenne": pt[folds == k].mean(), "taux_defaut": yt[folds == k].mean()} for k in range(10)])
    table(perf, "monitoring_batch_performance")
    grade_mix = pd.DataFrame({s: pd.Series(ev.assign_grade(p)).value_counts(normalize=True).sort_index()
                              for s, p in [("train", ptr), ("valid", pv), ("test", pt), ("test stressé", p_st)]})
    table(grade_mix, "monitoring_grade_mix", index=True)
    RESULTS["monitoring"] = {"score_psi": psi_tab.to_dict("records"),
                             "stress_mean_pd": float(p_st.mean()), "test_mean_pd": float(pt.mean()),
                             "auc_batches_min": float(perf["auc"].min()), "auc_batches_max": float(perf["auc"].max()),
                             "csi_stress_top": csi_st.head(5).to_dict("records")}

    # Tableau de bord (figure composite)
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(min(s_tr.min(), s_st.min()), max(s_tr.max(), s_st.max()), 40)
    for s, lab, col in [(s_tr, "train", COL["blue"]), (s_t, "test", COL["aqua"]), (s_st, "test stressé (simulé)", COL["orange"])]:
        ax.hist(s, bins=bins, density=True, histtype="step", lw=2, color=col, label=lab)
    ax.set(title="Distribution des scores", xlabel="Score (points)")
    ax.set_yticks([])
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(grade_mix))
    w = 0.2
    for i, (c, col) in enumerate(zip(grade_mix.columns, [COL["blue"], COL["aqua"], COL["yellow"], COL["orange"]])):
        ax.bar(x + (i - 1.5) * w, grade_mix[c], width=w * 0.9, color=col, label=c)
    ax.set_xticks(x, grade_mix.index.astype(str))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set(title="Répartition par grade de risque")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    lab = ["train->valid", "train->test", "train->stress"]
    vals = psi_tab["psi_score"].to_numpy()
    cols = [COL["green"] if v < 0.1 else (COL["yellow"] if v < 0.25 else COL["red"]) for v in vals]
    ax.bar(lab, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}\n{mon.psi_label(v)}", ha="center", fontsize=8)
    ax.axhline(0.10, color=COL["grey"], ls="--", lw=1)
    ax.axhline(0.25, color=COL["grey"], ls=":", lw=1)
    ax.set(title="PSI du score (seuils 0,10 / 0,25)")
    ax = fig.add_subplot(gs[1, 0])
    c2 = csi_st.head(8)[::-1]
    ax.barh(c2["variable"], c2["psi"], color=COL["orange"], height=0.6)
    ax.axvline(0.10, color=COL["grey"], ls="--", lw=1)
    ax.axvline(0.25, color=COL["grey"], ls=":", lw=1)
    ax.set(title="CSI des variables - scénario stressé (simulé)", xlabel="PSI")
    ax = fig.add_subplot(gs[1, 1])
    gtest = ev.grade_calibration(yt, pt)
    ax.plot(gtest["grade"].astype(str), gtest["observed_dr"], marker="o", ms=7, color=COL["orange"], label="Observé (test)")
    ax.plot(gtest["grade"].astype(str), gtest["mean_pd"], marker="s", ms=7, color=COL["blue"], label="PD prédite")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set(title="Taux de défaut par grade")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(perf["lot"], perf["auc"], marker="o", ms=7, color=COL["blue"])
    ax.axhline(roc_auc_score(yt, pt), color=COL["grey"], ls="--", lw=1)
    ax.set_ylim(0.65, 0.85)
    ax.set(title="AUC par lot de 600 clients (test)", xlabel="Lot")
    fig.suptitle(f"Tableau de bord de suivi du risque - {final_name} calibré", x=0.01, ha="left",
                 fontweight="bold", fontsize=14)
    fig.savefig(C.ROOT / "dashboard" / "monitoring_dashboard.png")
    save(fig, "16_monitoring_dashboard.png")
    log("Monitoring terminé")


# ---------------------------------------------------------------- 12. IFRS 9
def ifrs9_study(test, pt):
    ecl = ifrs9.expected_credit_loss(test, pt)
    summ = table(ifrs9.ecl_summary(ecl), "ifrs9_ecl_by_stage", index=True)
    sens = []
    for lgd in [0.45, 0.65, 0.75, 0.85]:
        for ccf in [0.25, 0.50, 0.75]:
            e = ifrs9.expected_credit_loss(test, pt, lgd=lgd, ccf=ccf)
            sens.append({"lgd": lgd, "ccf": ccf, "ecl_total": e["ecl"].sum(), "ead_total": e["ead"].sum(),
                         "taux_couverture": e["ecl"].sum() / e["ead"].sum()})
    table(pd.DataFrame(sens), "ifrs9_sensitivity")
    ecl["grade"] = ev.assign_grade(pd.Series(pt, index=test.index))
    by_grade = ecl.groupby("grade", observed=False).agg(clients=("ead", "size"), ead=("ead", "sum"), ecl=("ecl", "sum"))
    by_grade["taux_couverture"] = by_grade["ecl"] / by_grade["ead"]
    table(by_grade, "ifrs9_ecl_by_grade", index=True)
    RESULTS["ifrs9"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in summ.to_dict("index").items()}
    log("IFRS 9 terminé")


def main(fast=False):
    raw, df, train, valid, test = load_data()
    eda(raw, df)
    binner, lr_sc, sc_vars, points, factor, offset = scorecard(train, valid, test)
    cache = C.MODELS_DIR / "_cache_fast.joblib"
    if fast and cache.exists():
        models, RESULTS["model_tuning"] = joblib.load(cache)
    else:
        models = train_models(train, valid, binner, lr_sc, sc_vars, fast=fast)
        if fast:
            joblib.dump((models, RESULTS["model_tuning"]), cache)
    preds = evaluate_models(models, binner, valid, test)
    calibrators, _ = calibrate(preds, valid, test)

    # Choix du modèle final de PD : meilleure AUC de validation parmi XGBoost / LightGBM,
    # calibré par la méthode au meilleur Brier sur validation (CV interne pour éviter l'optimisme).
    comp = pd.read_csv(C.TABLE_DIR / "model_comparison.csv")
    v = comp[(comp["sample"] == "valid") & comp["model"].isin(["XGBoost", "LightGBM"])]
    final_name = v.sort_values("roc_auc", ascending=False)["model"].iloc[0]
    yv = valid[C.TARGET].to_numpy()
    briers = {}
    for method, obj in [("Platt", cal.PlattCalibrator()), ("Isotonique", cal.IsotonicCalibrator())]:
        oof = np.zeros(len(yv))
        for tr_i, te_i in M.CV.split(np.zeros(len(yv)), yv):
            oof[te_i] = obj.fit(preds["valid"][final_name][tr_i], yv[tr_i]).predict(preds["valid"][final_name][te_i])
        briers[method] = ev.brier_score_loss(yv, oof)
    final_cal_name = min(briers, key=briers.get)
    final_cal = calibrators[(final_name, final_cal_name)]
    RESULTS["final_model"] = {"model": final_name, "calibration": final_cal_name, "cv_brier_valid": briers}
    log(f"Modèle final : {final_name} + {final_cal_name}")

    pv, pt, thr = decision_analysis(final_name, final_cal, preds, valid, test)
    ptr = final_cal.predict(predict(models, final_name, train, binner))
    grades(pv, pt, yv, test[C.TARGET].to_numpy(), ptr, train[C.TARGET].to_numpy())
    explain(models, binner, test, sc_vars, points, pt)
    fairness(test, pt, thr)
    robustness(raw, df, train, test, fast=fast)
    monitoring(models, binner, final_cal, final_name, raw, train, valid, test, ptr, pv, pt, factor, offset, sc_vars)
    ifrs9_study(test, pt)

    # Calibration de la scorecard (pour l'usage autonome de la scorecard)
    sc_cal = calibrators[("Scorecard WoE", "Platt")]
    joblib.dump({"models": models, "binner": binner, "scorecard_vars": sc_vars, "points": points,
                 "factor": factor, "offset": offset, "final_model": final_name, "final_calibrator": final_cal,
                 "scorecard_calibrator": sc_cal, "threshold": thr, "features": fe.MODEL_FEATURES},
                C.MODELS_DIR / "credit_scoring_artifacts.joblib")
    with open(C.REPORTS_DIR / "results.json", "w") as f:
        json.dump(RESULTS, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("Pipeline terminé")


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
