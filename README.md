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
| 6. ML avancé | Random Forest, XGBoost et LightGBM (Optuna, contraintes de monotonie), stacking |
| 7. Évaluation | AUC (IC bootstrap), Gini, KS, PR-AUC, Brier, test de DeLong, seuils et coûts |
| 8. Calibration | Platt, isotonique, ECE, Hosmer-Lemeshow, calibration par grade de risque |
| 9. Explicabilité | SHAP (summary, dependence, waterfall), scorecard vs XGBoost |
| 10. Robustesse et équité | apport de chaque choix, calibration sur 12 découpages, test de monotonie, audit par sexe et par âge |
| 11. Monitoring | PSI / CSI, grades, performance par lot, scénario de stress simulé, IFRS 9 |

Protocole : découpage stratifié **60 % train** (apprentissage et CV 5 plis), **20 % validation** (calibration, choix du seuil et du modèle) et **20 % test** (évaluation finale uniquement). `SEX`, `AGE`, `MARRIAGE` et `EDUCATION` sont exclues des modèles ; le sexe et l'âge servent à l'audit d'équité. Le test avait déjà été consulté pour la v1 du projet.

## Résultats de la version 2 (échantillon test)
| Modèle | AUC | Gini | KS | Brier | ECE |
|---|---|---|---|---|---|
| Logistique, variables brutes | 0,726 | 0,451 | 0,384 | 0,146 | 3,0 % |
| Logistique régularisée (L1) + features | 0,764 | 0,528 | 0,407 | 0,139 | 1,1 % |
| **Scorecard WoE (7 variables)** | 0,763 | 0,525 | 0,398 | 0,139 | 1,5 % |
| Random Forest | 0,782 | 0,564 | 0,432 | 0,134 | 1,1 % |
| **XGBoost (modèle final, avant calibration de Platt)** | 0,782 | 0,563 | 0,430 | 0,135 | 0,9 % |
| LightGBM | 0,782 | 0,564 | 0,433 | 0,134 | 1,2 % |
| Stacking | 0,782 | 0,563 | 0,431 | 0,135 | 1,3 % |

- **L'IA ne gagne que 1,9 point d'AUC** sur une grille lisible de 7 variables (DeLong p < 0,001). Le stacking n'apporte rien (p = 0,82).
- **Un bon score peut cacher un modèle incohérent** : sans contrainte, la PD de XGBoost **baisse pour 31 % des clients en retard** quand leur retard s'aggrave d'un mois. Les contraintes de monotonie suppriment ce défaut sans perte d'AUC significative.
- **PD proches des défauts observés** : aucun écart significatif sur les 7 grades du test, avec un défaut croissant de 3,8 % (A) à 69,7 % (G). Sur 12 autres découpages, l'ordre est toujours respecté et 5 tests binomiaux sur 84 passent sous 5 %.
- **Décision** : avec des coûts hypothétiques FN : FP = 5 : 1, le seuil est 0,145 (choisi sur la validation). Il détecte 81 % des défauts, contre 37 % au seuil de 0,5, réduit le coût simulé de 25 % et signale 52 % des clients.
- **Équité** : retirer l'âge ne supprime pas l'écart de fausses alertes (50 % des bons payeurs de 50 ans et plus, 40 % des 30-39 ans).
- **Variables construites** : elles aident la logistique (+3,8 points), surtout parce qu'elles codent mieux les retards. Pour XGBoost, le gain n'est pas significatif.
- **Stabilité** : PSI du score train → test de 0,001. Le scénario de stress simulé donne un PSI de 0,114, qui déclenche l'alerte « à surveiller ».

Rapport complet : [`reports/rapport_credit_scoring.md`](reports/rapport_credit_scoring.md) · Note IFRS 9 : [`reports/note_methodologique_ifrs9.md`](reports/note_methodologique_ifrs9.md) · Tableau de bord : [`dashboard/monitoring_dashboard.png`](dashboard/monitoring_dashboard.png)

## Version 3 : le refus expliqué et réparable
Quand le modèle signale un client, que peut-il faire pour repasser sous le seuil ? On simule ses **mois à venir** (le passé ne se change pas) et on cherche un plan de paiement réaliste.

- **Défaut trouvé** : pour 43 % des clients signalés, payer davantage pouvait faire *monter* la PD du modèle v2.
- **Modèle cohérent** : ce taux tombe à 0 %, pour 0,7 point d'AUC de moins (0,774 contre 0,782, significatif) et un coût par client non significativement différent.
- **Deux fois plus de clients avec un plan** : 57 % contre 28 % des clients signalés (dont 30 % à condition d'étaler le rattrapage).
- **Contrôle sur des clients réels sortis d'un retard** : 41 % de défaut après 1 mois sans retard, 23 % après 3 mois ; le modèle prévoit 42 % et 25 %.

![Clients réels](reports/figures/17_recours_clients_reels.png)

Le plan dit comment le score réagirait, pas l'effet causal d'un remboursement. Détails : [`reports/rapport_recours_v3.md`](reports/rapport_recours_v3.md).

```bash
python run_recourse.py                      # ≈ 2 min (--tune pour refaire les réglages)
python -m src.letter --id 898               # réponse à un client
streamlit run dashboard/app_recours.py      # page de démonstration
```

## Structure
```
credit_scoring/
├── data/raw/                 # fichier UCI d'origine (.xls)
├── data/processed/           # dataset enrichi (généré)
├── notebooks/                # 01_eda → 06_recours (exécutés)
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
│   ├── robustness.py         # ablation, 12 découpages, test de monotonie
│   ├── ifrs9.py              # ECL = PD × LGD × EAD, staging
│   ├── recourse.py           # v3 : simulation des mois à venir, plans, contrôles
│   ├── ebm.py                # v3 : modèle lisible (EBM)
│   ├── letter.py             # v3 : réponse au client
│   └── predict.py            # scoring d'un client (PD, grade, score, décision)
├── models/                   # artefacts entraînés (générés)
├── reports/                  # rapport, cahier des charges, note IFRS 9, figures/, tables/, results.json
├── dashboard/                # tableau de bord de suivi, page de démonstration (app_recours.py)
├── tests/                    # tests unitaires (pytest)
├── run_pipeline.py           # exécute le projet jusqu'à la v2
└── run_recourse.py           # ajoute la v3
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py          # ≈ 12 min sur 4 cœurs (Optuna 40 essais par modèle)
python run_recourse.py          # version 3
pytest -q tests                 # 17 tests
python -m src.predict --id 898  # scorer un client du dataset
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Exemple de sortie de `src.predict` :
```
     pd_calibree grade  score_scorecard       decision
898     0.720887     G              468  revue / refus
```
