"""Scoring d'un nouveau client.

Exemple :
    python -m src.predict --id 12345          # client du dataset
Ou en Python :
    from src.predict import CreditScorer
    scorer = CreditScorer()
    scorer.score(df_clients)   # colonnes brutes UCI (LIMIT_BAL, EDUCATION, ..., PAY_AMT6)
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data_processing as dp
from . import features as fe
from .evaluate import assign_grade
from .scorecard import individual_score


class CreditScorer:
    def __init__(self, path=C.MODELS_DIR / "credit_scoring_artifacts.joblib"):
        self.a = joblib.load(path)

    def _prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.rename(columns={"PAY_0": "PAY_1"})
        return fe.build_features(dp.clean(raw))

    def score(self, raw: pd.DataFrame) -> pd.DataFrame:
        a = self.a
        X = self._prepare(raw)
        _, model, feats = a["models"][a["final_model"]]
        pd_ml = a["final_calibrator"].predict(model.predict_proba(X[feats])[:, 1])
        _, lr_sc, sc_vars = a["models"]["Scorecard WoE"]
        logit = lr_sc.decision_function(a["binner"].transform(X[sc_vars]))
        pts = a["offset"] - a["factor"] * logit
        out = pd.DataFrame({"pd_calibree": pd_ml, "grade": assign_grade(pd_ml).astype(str),
                            "score_scorecard": np.round(pts).astype(int),
                            "decision": np.where(pd_ml >= a["threshold"], "revue / refus", "accepté")},
                           index=X.index)
        return out

    def explain_scorecard(self, raw_row: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare(raw_row)
        decomp, _ = individual_score(self.a["binner"], None, self.a["scorecard_vars"], self.a["points"], X)
        return decomp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, default=1)
    args = ap.parse_args()
    raw = dp.load_raw().drop(columns=[C.TARGET])
    row = raw.loc[[args.id]]
    s = CreditScorer()
    print(s.score(row).to_string())
    print("\nDécomposition de la scorecard :")
    print(s.explain_scorecard(row).to_string(index=False))
