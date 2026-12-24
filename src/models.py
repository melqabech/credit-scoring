"""Définition et optimisation des modèles (régularisation + hyperparamètres)."""
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from . import config as C
from .features import MONOTONE

optuna.logging.set_verbosity(optuna.logging.WARNING)
CV = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic_pipeline(features, categorical=()):
    """categorical : variables codées en modalités (one-hot) au lieu d'être lues comme des nombres."""
    cat = [f for f in features if f in categorical]
    num = [f for f in features if f not in categorical]
    steps = [("num", Pipeline([("log", FunctionTransformer(_signed_log, feature_names_out="one-to-one")),
                               ("sc", StandardScaler())]), num)]
    if cat:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat))
    return Pipeline([("pre", ColumnTransformer(steps)),
                     ("lr", LogisticRegression(solver="saga", max_iter=5000, random_state=C.SEED))])


def tune_logistic(X, y, features):
    """Compare L2 (l1_ratio=0), Elastic Net (0.5) et L1 (1) sur une grille de C."""
    grid = {"lr__C": np.logspace(-3, 1, 9), "lr__l1_ratio": [0.0, 0.5, 1.0]}
    gs = GridSearchCV(logistic_pipeline(features), grid, scoring="roc_auc", cv=CV, n_jobs=-1)
    gs.fit(X[features], y)
    res = pd.DataFrame(gs.cv_results_)[["param_lr__C", "param_lr__l1_ratio", "mean_test_score", "std_test_score"]]
    res.columns = ["C", "l1_ratio", "cv_auc", "cv_auc_std"]
    return gs.best_estimator_, gs.best_params_, res


def tune_random_forest(X, y, n_iter=15):
    dist = {"n_estimators": [300, 500], "max_depth": [6, 8, 10, 12, None],
            "min_samples_leaf": [5, 10, 20, 50], "max_features": ["sqrt", 0.3, 0.5]}
    rs = RandomizedSearchCV(RandomForestClassifier(n_jobs=-1, random_state=C.SEED), dist, n_iter=n_iter,
                            scoring="roc_auc", cv=CV, random_state=C.SEED, n_jobs=1)
    rs.fit(X, y)
    return rs.best_estimator_, rs.best_params_, rs.best_score_


def constraints(features, rules=MONOTONE):
    return [rules.get(f, 0) for f in features]


def _xgb(params, features, monotone=True):
    """monotone : True (contraintes de la v2), False (aucune) ou un dictionnaire {variable: sens}."""
    rules = monotone if isinstance(monotone, dict) else MONOTONE
    mc = {"monotone_constraints": tuple(constraints(features, rules))} if monotone else {}
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                         n_jobs=4, random_state=C.SEED, **mc, **params)


def _lgbm(params, features, monotone=True):
    mc = {"monotone_constraints": constraints(features)} if monotone else {}
    return LGBMClassifier(objective="binary", n_jobs=4, random_state=C.SEED, verbose=-1, **mc, **params)


def tune_xgboost(X, y, n_trials=C.N_OPTUNA_TRIALS, monotone=True):
    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 150, 800, step=50),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
             "max_depth": trial.suggest_int("max_depth", 2, 7),
             "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
             "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50, log=True),
             "gamma": trial.suggest_float("gamma", 0, 5)}
        return cross_val_score(_xgb(p, list(X.columns), monotone), X, y, cv=CV, scoring="roc_auc").mean()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=n_trials)
    model = _xgb(study.best_params, list(X.columns), monotone).fit(X, y)
    return model, study.best_params, study.best_value, study.trials_dataframe()


def tune_lightgbm(X, y, n_trials=C.N_OPTUNA_TRIALS):
    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 150, 800, step=50),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
             "num_leaves": trial.suggest_int("num_leaves", 4, 64, log=True),
             "max_depth": trial.suggest_int("max_depth", 2, 8),
             "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
             "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50, log=True)}
        return cross_val_score(_lgbm(p, list(X.columns)), X, y, cv=CV, scoring="roc_auc").mean()
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    study.optimize(objective, n_trials=n_trials)
    params = dict(study.best_params, subsample_freq=1)
    model = _lgbm(params, list(X.columns)).fit(X, y)
    return model, params, study.best_value, study.trials_dataframe()
