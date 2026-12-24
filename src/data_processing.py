"""Chargement, nettoyage et découpage des données UCI."""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

PAY_STATUS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYAMT = [f"PAY_AMT{i}" for i in range(1, 7)]
# Index 1 = septembre 2005 (mois le plus récent) ... 6 = avril 2005.
MONTHS = {1: "sept", 2: "août", 3: "juil", 4: "juin", 5: "mai", 6: "avr"}


def load_raw(path=C.RAW_FILE) -> pd.DataFrame:
    df = pd.read_excel(path, header=1)
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": C.TARGET})
    return df.set_index("ID")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige les modalités non documentées.

    (EDUCATION et MARRIAGE ne servent qu'à l'EDA : elles sont exclues des modèles.)

    * EDUCATION : 0, 5, 6 ne sont pas documentés -> regroupés dans 4 (« autres »).
    * MARRIAGE : 0 non documenté -> 3 (« autres »).
    * PAY_k : -2 = pas de consommation, -1 = payé intégralement, 0 = crédit
      renouvelable (minimum payé), k>=1 = k mois de retard. Conservé tel quel.
    """
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def split(df: pd.DataFrame, seed: int = C.SEED):
    """Train / validation / test stratifiés sur la cible (60/20/20)."""
    rest, test = train_test_split(df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=seed)
    rel = C.VALID_SIZE / (1 - C.TEST_SIZE)
    train, valid = train_test_split(rest, test_size=rel, stratify=rest[C.TARGET], random_state=seed)
    return train, valid, test
