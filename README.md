# Advanced Credit Scoring — PD calibrées, scorecard bancaire et modèles avancés

Projet de portfolio Data Science (spécialisation risque de crédit). Il couvre l'estimation et l'interprétation de la **probabilité de défaut (PD)** de titulaires de cartes de crédit, de la définition du problème jusqu'au suivi du risque et à une introduction à IFRS 9.

## Contexte métier
Une banque doit savoir si un client est risqué, mais aussi **quantifier** ce risque pour fixer une politique d'acceptation, prioriser les actions préventives et provisionner les pertes attendues. Le projet estime

$$PD_i = P(\text{Défaut}_i = 1 \mid X_i)$$

et vérifie que ces probabilités sont **calibrées**, c'est-à-dire cohérentes avec les taux de défaut observés.

## Dataset et limites
[UCI — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) : 30 000 clients d'une banque taïwanaise, 23 variables (limite de crédit, profil, 6 mois de statuts de paiement, factures et paiements, d'avril à septembre 2005). La cible est le défaut de paiement **le mois suivant**, avec un taux de 22,1 %.

Limites assumées : données anciennes, d'un seul pays et d'une seule banque ; horizon de **1 mois**, ce n'est pas une PD 12 mois réglementaire ; score comportemental sur des clients existants ; une seule période, donc pas de validation *out-of-time*. Les résultats illustrent une méthodologie et **ne représentent pas** une clientèle bancaire marocaine.

## Méthodologie
| Phase | Contenu |
|---|---|
| 1. Business understanding | cible, horizon, information disponible, coûts d'erreur → [`reports/cahier_des_charges.md`](reports/cahier_des_charges.md) |
| 2. EDA | qualité, valeurs atypiques, distributions, corrélations, défaut vs non-défaut |
| 3. Feature engineering | 24 variables sans fuite : retards, utilisation, ratios de paiement, tendances |
| 4. Baseline | logistique brute, puis logistique régularisée L1 / L2 / Elastic Net |
| 5. Scorecard | discrétisation monotone → WoE → IV → sélection → logistique → points (600 pts @ 50:1, PDO 20) |
| 6. ML avancé | Random Forest, XGBoost et LightGBM (Optuna), stacking |
| 7. Évaluation | AUC (IC bootstrap), Gini, KS, PR-AUC, Brier, test de DeLong, seuils et coûts |
| 8. Calibration | Platt, isotonique, ECE, Hosmer-Lemeshow, calibration par grade de risque |
| 9. Explicabilité | SHAP (summary, dependence, waterfall), scorecard vs XGBoost |
| 10. Monitoring | PSI / CSI, grades, performance par lot, scénario de stress simulé, IFRS 9 |

Protocole : découpage stratifié **60 % train** (apprentissage et CV 5 plis), **20 % validation** (calibration, choix du seuil et du modèle) et **20 % test** (évaluation finale uniquement). `SEX` est exclue des modèles et sert seulement à l'audit d'équité.

## Résultats (échantillon test)
| Modèle | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| Logistique, variables brutes | 0,728 | 0,457 | 0,387 | 0,145 | 3,0 % |
| Logistique régularisée (L1) + features | 0,767 | 0,534 | 0,411 | 0,139 | 1,4 % |
| **Scorecard WoE (10 variables)** | 0,759 | 0,517 | 0,404 | 0,138 | 1,8 % |
| Random Forest | 0,782 | 0,565 | 0,433 | 0,134 | 1,3 % |
| **XGBoost (modèle final, calibré Platt)** | 0,783 | 0,567 | 0,432 | 0,134 | 1,0 % |
| LightGBM | 0,784 | 0,568 | 0,435 | 0,134 | 0,8 % |
| Stacking | 0,784 | 0,567 | 0,432 | 0,134 | 1,0 % |

- Le **feature engineering** apporte +3,8 points d'AUC à la logistique. Le **boosting** ajoute +2,5 points par rapport à la scorecard (DeLong p < 0,001). Le stacking n'apporte rien (p = 0,80).
- **PD calibrées** : sur 7 grades A–G, le défaut observé correspond à la PD moyenne (tests binomiaux, p > 0,3). Le défaut est strictement croissant, de 3,9 % (A) à 70,3 % (G).
- **Décision** : avec des coûts hypothétiques FN : FP = 5 : 1, le seuil optimal est 0,145 (choisi sur la validation). Il détecte 82 % des défauts, contre 37 % au seuil de 0,5, et réduit le coût simulé de 26 %.
- **Facteurs clés** (SHAP et scorecard concordants) : retard de septembre, historique des retards, montant des paiements.
- **Stabilité** : PSI du score train → test de 0,001. Le scénario de stress simulé donne un PSI de 0,127, qui déclenche l'alerte « à surveiller ».

Rapport complet : [`reports/rapport_credit_scoring.md`](reports/rapport_credit_scoring.md) · Note IFRS 9 : [`reports/note_methodologique_ifrs9.md`](reports/note_methodologique_ifrs9.md) · Tableau de bord : [`dashboard/monitoring_dashboard.png`](dashboard/monitoring_dashboard.png)

## Structure
```
credit_scoring/
├── data/raw/                 # fichier UCI d'origine (.xls)
├── data/processed/           # dataset enrichi (généré)
├── notebooks/                # 01_eda → 05_explainability (exécutés)
├── src/
│   ├── config.py             # chemins, graines, hypothèses métier
│   ├── data_processing.py    # chargement, nettoyage, découpage
│   ├── features.py           # feature engineering + dictionnaire
│   ├── woe.py                # discrétisation monotone, WoE, IV, stabilité
│   ├── scorecard.py          # sélection, logistique, points
│   ├── models.py             # LR régularisée, RF, XGBoost / LightGBM (Optuna)
│   ├── evaluate.py           # AUC / Gini / KS, DeLong, seuils, calibration par grade
│   ├── calibration.py        # Platt, isotonique
│   ├── monitoring.py         # PSI / CSI, scénario de stress
│   ├── ifrs9.py              # ECL = PD × LGD × EAD, staging
│   └── predict.py            # scoring d'un client (PD, grade, score, décision)
├── models/                   # artefacts entraînés (générés)
├── reports/                  # rapport, cahier des charges, note IFRS 9, figures/, tables/, results.json
├── dashboard/                # tableau de bord de suivi
├── tests/                    # tests unitaires (pytest)
└── run_pipeline.py           # exécute tout le projet
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py          # ≈ 10 min sur 4 cœurs (Optuna 40 essais par modèle)
pytest -q tests                 # 8 tests
python -m src.predict --id 898  # scorer un client du dataset
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Exemple de sortie de `src.predict` :
```
     pd_calibree grade  score_scorecard       decision
898     0.754554     G              462  revue / refus
```
