"""Configuration centrale du projet (chemins, graines, hypothèses métier)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "default of credit card clients.xls"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TABLE_DIR = REPORTS_DIR / "tables"

SEED = 42
TARGET = "default"
# Découpage stratifié : 60 % train (apprentissage + CV), 20 % validation
# (calibration + choix du seuil), 20 % test (évaluation finale, jamais réutilisé).
TEST_SIZE = 0.20
VALID_SIZE = 0.20
CV_FOLDS = 5
N_OPTUNA_TRIALS = 40

# Variables sociodémographiques : exclues des modèles, utilisées uniquement pour l'audit d'équité.
PROTECTED = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]
AGE_BANDS = [0, 30, 40, 50, 120]
AGE_LABELS = ["< 30 ans", "30-39 ans", "40-49 ans", "50 ans et +"]

# Paramètres de la scorecard : 600 points pour une cote bons/mauvais de 50:1,
# la cote double tous les 20 points (PDO).
SCORE_BASE = 600
ODDS_BASE = 50
PDO = 20
# Variables candidates : une seule par famille de comportement (pas de statuts mensuels
# PAY_2..6 redondants avec le nombre de retards). Choix fait par CV sur le train.
SCORECARD_POOL = ["PAY_1", "delay_count_6m", "months_zero_payment", "months_revolving",
                  "pay_amt_avg", "LIMIT_BAL", "utilization_avg"]
SCORECARD_CORR_MAX = 0.80

# Hypothèses économiques (SIMULATION, pas des coûts réels de banque).
COST_FN = 5.0   # client risqué accepté (perte ~ LGD x EAD)
COST_FP = 1.0   # client solvable refusé (marge perdue)
LGD = 0.75      # LGD hypothétique pour une carte de crédit non garantie
CCF = 0.50      # facteur de conversion hypothétique de la part non tirée

# Échelle maîtresse de PD (grades de risque A à G)
PD_GRADES = [0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 1.0001]
GRADE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]

# Palette validée (skill dataviz, mode clair)
COLORS = {
    "blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
    "yellow": "#f2a600", "magenta": "#ee7fac", "green": "#008a17",
    "violet": "#6a4ce2", "red": "#ec4647", "grey": "#8c8c8c",
    "text": "#191919", "text2": "#666666", "grid": "#e6e6e6",
}
SERIES = [COLORS[c] for c in ["blue", "orange", "aqua", "yellow", "magenta", "green", "violet", "red"]]

for d in (PROCESSED_DIR, MODELS_DIR, FIG_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)
