# Rapport — Advanced Credit Scoring

Dataset UCI *Default of Credit Card Clients* · 30 000 clients · Taïwan, avril–septembre 2005 · cible : défaut de paiement en octobre 2005 (horizon 1 mois).

Tous les chiffres viennent de `run_pipeline.py` (graine 42). Les tableaux sont dans `reports/tables/`, les figures dans `reports/figures/`.

---

## Synthèse
- La **scorecard WoE** (10 variables, logistique) atteint un **Gini de 0,52** (AUC 0,759) sur le test. Elle est stable (PSI des classes < 0,002) et entièrement lisible en points.
- Les modèles de boosting (**XGBoost** : Gini 0,567, AUC 0,783 ; LightGBM : AUC 0,784) gagnent **+2,5 points d'AUC**. Le gain est significatif (DeLong p < 0,001), mais il est modeste.
- XGBoost, LightGBM et le stacking sont **statistiquement équivalents** (p = 0,36 et 0,80). Le stacking ne se justifie donc pas.
- Les PD sont **bien calibrées** : ECE de 1,0 à 1,1 % ; pour chacun des 7 grades A–G, le taux observé ne diffère pas de la PD moyenne (tests binomiaux, p > 0,3).
- Avec un coût hypothétique FN : FP = 5 : 1, le seuil optimal choisi sur la validation est **PD = 0,145**. Sur le test, il détecte **82 %** des défauts, contre 37 % au seuil naïf de 0,5, et le coût simulé baisse de **26 %**. En contrepartie, 52 % des clients sont signalés.
- Les facteurs dominants sont les mêmes pour les deux approches : **retard de paiement récent, historique des retards, montant des paiements**.

---

## 1. Business Understanding
Voir [`cahier_des_charges.md`](cahier_des_charges.md) : définition de la cible et de l'horizon (1 mois, score comportemental), information disponible au 30/09/2005, coûts d'erreur (hypothèses), protocole de validation et critères de réussite.

## 2. Data Understanding (EDA)
**Qualité des données**
- Aucune valeur manquante. 35 lignes dupliquées (hors identifiant), conservées : rien ne prouve qu'il s'agisse d'erreurs.
- Des modalités ne figurent pas dans la documentation : `EDUCATION` ∈ {0, 5, 6} (345 clients) a été regroupé dans « autres » (4) ; `MARRIAGE` = 0 (54 clients) a été regroupé dans « autres » (3).
- `PAY_k` = −2 (pas de consommation), −1 (payé intégralement), 0 (crédit renouvelable) : ce sont trois états de **non-retard** distincts, pas une échelle numérique continue. La discrétisation WoE les traite correctement.
- Valeurs atypiques : 1 930 clients ont au moins une facture négative (trop-perçu), 2 115 ont une facture supérieure à leur limite. Ces cas sont réels et conservés. Les montants sont très asymétriques (skewness des paiements > 10), d'où la transformation log signée dans la logistique.

**Fréquence de défaut**
| Facteur | Observation |
|---|---|
| Statut de septembre `PAY_1` | 13–17 % sans retard → 34 % à 1 mois → **69 % à 2 mois** de retard |
| Historique | Les clients en défaut sont environ 4 fois plus souvent en retard, sur chacun des 6 mois (52 % contre 15 % en septembre) |
| Limite de crédit | Médiane 90 000 NT$ (défaut) vs 150 000 (non-défaut) |
| Âge | Courbe en U : 27 % chez les 20–25 ans, minimum 19 % chez les 30–35 ans |
| Sexe | 24,2 % (hommes) vs 20,8 % (femmes), variable exclue du modèle |

**Corrélations** : les factures `BILL_AMT1..6` sont très corrélées entre elles (ρ > 0,9), de même que les statuts `PAY_k` successifs. Il faut donc gérer la multicolinéarité (régularisation, filtre de corrélation sur les WoE).

Figures : `01_default_rate_by_pay1.png`, `02_distributions_default_vs_non.png`, `03_delay_share_by_month.png`, `04_correlation_matrix.png`.

## 3. Feature Engineering
24 variables construites ligne à ligne, sans statistique d'échantillon (pas de fuite, vérifié par un test unitaire). Dictionnaire : `tables/feature_dictionary.csv`.

| Famille | Variables |
|---|---|
| Retards | `delay_count_6m/3m`, `max_delay_6m/3m`, `delay_recent`, `delay_trend`, `months_paid_full`, `months_no_use`, `months_revolving` |
| Utilisation | `utilization_1/avg/max/trend`, `headroom`, `avg_balance`, `balance_growth`, `bill_volatility` |
| Paiements | `pay_ratio_avg/recent` (paiement du mois k / facture du mois k+1), `pay_amt_avg`, `pay_trend`, `pay_to_limit`, `months_zero_payment` |
| Capacité | `log_limit` |

Effet mesuré : avec la même régression logistique, l'AUC test passe de **0,728** (variables brutes) à **0,767** (variables enrichies), soit +3,8 points.

## 4. Baseline : régression logistique régularisée
Grille sur `C` ∈ [10⁻³, 10] et `l1_ratio` ∈ {0 (L2), 0,5 (Elastic Net), 1 (L1)}, avec une CV à 5 plis. Le meilleur réglage est **L1 avec C = 0,32** (AUC CV 0,778). La pénalité L1 élimine les variables redondantes (factures mensuelles). Les écarts entre pénalités restent faibles, < 0,005 d'AUC (`tables/logistic_regularization_grid.csv`).

## 5. Scorecard bancaire
**Méthode**
1. Discrétisation supervisée sur le train : arbre de décision (≤ 6 classes, ≥ 5 % de la population par classe), puis fusion des classes adjacentes jusqu'à obtenir un taux de défaut **monotone**.
2. WoE = ln(%bons / %mauvais), puis IV = Σ(%bons − %mauvais) × WoE.
3. Sélection : IV ≥ 0,02, puis filtre de corrélation des WoE (|ρ| ≤ 0,70, en gardant l'IV la plus forte), 12 variables au maximum.
4. Logistique L2 (C choisi par CV) ; une variable dont le coefficient a un signe incohérent est retirée (`PAY_2` et `delay_trend` l'ont été, à cause de la colinéarité).
5. Points : **600 points à une cote de 50:1, PDO = 20**, avec Factor = 20 / ln 2 ≈ 28,85.

**Variables retenues (10)** : `PAY_1` (IV 0,90), `max_delay_6m` (0,78), `months_zero_payment` (0,42), `PAY_3` à `PAY_6` (0,41 à 0,28), `months_revolving` (0,28), `pay_ratio_recent` (0,25), `pay_amt_avg` (0,21).

Extrait de la grille de points (complète dans `tables/scorecard_points.csv`) :
| Variable | Classe | Taux de défaut | Points |
|---|---|---|---|
| PAY_1 | payé / pas de conso. (< −1,5) | 12,5 % | 65 |
| PAY_1 | renouvelable ou payé ([−1,5 ; 0,5[) | 13,7 % | 63 |
| PAY_1 | 1 mois de retard | 34,4 % | 41 |
| PAY_1 | ≥ 2 mois de retard | 70,1 % | 15 |
| pay_amt_avg | < 49 NT$ | 37,6 % | 42 |
| pay_amt_avg | ≥ 11 320 NT$ | 9,2 % | 67 |

**Score individuel** : il s'obtient en additionnant les points. Par exemple, le client 898 (2 mois de retard sur toute la période, paiement récent de 4 % de la facture) obtient **461 points** en additionnant les points arrondis du tableau (462 avant arrondi, valeur affichée par `src.predict`), soit une PD de 75 %, et il a effectivement fait défaut. Le client 4620 obtient **553 points** (PD de 5 %).

**Stabilité** : les classes apprises sur le train sont stables sur la validation et sur le test (PSI par variable < 0,002). L'ordre des taux de défaut est conservé pour 8 variables sur 10 ; il y a une légère inversion entre deux classes voisines de `months_revolving` et de `pay_amt_avg` (`tables/woe_bin_stability_*.csv`).

**Point d'amélioration** : la CV a choisi une pénalité L2 forte (C ≈ 0,008). Elle resserre la plage de points (≈ 430–590). Une logistique non pénalisée sur moins de variables, par exemple en ne gardant que `PAY_1` et des agrégats des retards au lieu de `PAY_3..6`, donnerait une grille plus étalée et plus facile à présenter, pour une performance très proche.

## 6. Modèles avancés
| Modèle | Optimisation | AUC CV (train) |
|---|---|---|
| Random Forest | RandomizedSearch, 15 itérations | 0,7885 |
| XGBoost | Optuna TPE, 40 essais (profondeur, taux d'apprentissage, L1 / L2, gamma, sous-échantillonnage) | 0,7886 |
| LightGBM | Optuna TPE, 40 essais | 0,7893 |
| Stacking | méta-logistique sur les prédictions out-of-fold (scorecard, XGB, LGBM) | — |

Les hyperparamètres retenus pour les deux boostings sont fortement régularisés : reg_alpha ≈ 7, sous-échantillonnage des colonnes ≈ 0,45, profondeur 5 (`results.json`).

## 7. Évaluation (échantillon test, 6 000 clients)
| Modèle | AUC [IC 95 %] | Gini | KS | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| LR brute (benchmark) | 0,728 [0,712 ; 0,745] | 0,457 | 0,387 | 0,492 | 0,145 | 3,0 % |
| LR régularisée (FE) | 0,767 [0,753 ; 0,784] | 0,534 | 0,411 | 0,528 | 0,139 | 1,4 % |
| **Scorecard WoE** | 0,759 [0,743 ; 0,776] | 0,517 | 0,404 | 0,532 | 0,138 | 1,8 % |
| Random Forest | 0,782 [0,769 ; 0,799] | 0,565 | 0,433 | 0,568 | 0,134 | 1,3 % |
| **XGBoost** | 0,783 [0,770 ; 0,799] | 0,567 | 0,432 | 0,564 | 0,134 | 1,0 % |
| LightGBM | 0,784 [0,771 ; 0,800] | 0,568 | 0,435 | 0,566 | 0,134 | 0,8 % |
| Stacking | 0,784 [0,770 ; 0,799] | 0,567 | 0,432 | 0,565 | 0,134 | 1,0 % |

**Tests de DeLong** : XGBoost bat la scorecard de +0,025 d'AUC (p < 0,001). L'écart XGBoost / LightGBM n'est pas significatif (p = 0,36), pas plus que l'écart stacking / XGBoost (p = 0,80). Le plafond d'AUC vers 0,78 est cohérent avec la littérature sur ce dataset : l'information disponible (6 mois de comportement) limite la performance plus que le choix de l'algorithme.

**Choix** : XGBoost a été retenu sur l'AUC de **validation** (0,7895 contre 0,7888 pour LightGBM). Sur le test, LightGBM est marginalement meilleur, mais ce n'est pas un critère de choix.

**Seuils et décisions** (PD calibrées, coûts FN = 5 / FP = 1, seuil choisi sur la validation)
| Seuil | Signalés | Rappel | Précision | Défaut parmi les acceptés | Coût / client |
|---|---|---|---|---|---|
| 0,50 (naïf) | 12,2 % | 36,7 % | 66,6 % | 15,9 % | 0,741 |
| **0,145 (optimal)** | 52,5 % | **81,8 %** | 34,5 % | **8,5 %** | **0,545** |

Le seuil optimal empirique (0,145) est proche du seuil théorique 1 / (1 + 5) = 0,167 : c'est une conséquence directe de la bonne calibration. Le taux de clients signalés est élevé parce que la cible est fréquente (22 %). En pratique, l'action serait graduée (revue, baisse de limite, relance) plutôt qu'un refus sec. La sensibilité au ratio de coûts est dans `tables/threshold_cost_sensitivity.csv` : avec un ratio de 2, 22 % de clients signalés et un rappel de 54 %.

Figures : `07_roc_pr_curves.png`, `08_ks_xgboost.png`, `10_threshold_decision.png`, `11_confusion_matrix.png`.

## 8. Calibration des probabilités
Les calibrateurs sont appris sur la **validation** et évalués sur le **test**.

| Modèle | Brut : Brier / ECE / HL p | Platt | Isotonique |
|---|---|---|---|
| Scorecard WoE | 0,1383 / 1,8 % / **0,001** | 0,1383 / 1,8 % / 0,001 | **0,1376 / 1,0 % / 0,62** |
| LR régularisée | 0,1385 / 1,4 % / 0,15 | 0,1384 / 1,3 % / 0,29 | 0,1389 / 1,8 % / 0,02 |
| XGBoost | 0,1340 / 1,0 % / 0,28 | 0,1341 / 1,1 % / 0,21 | 0,1343 / 1,1 % / 0,30 |
| LightGBM | 0,1339 / 0,8 % / 0,58 | 0,1339 / 1,0 % / 0,52 | 0,1338 / 1,2 % / 0,33 |

**Lecture**
- Aucun rééchantillonnage ni pondération de classes n'a été utilisé, et les modèles optimisent la log-loss. Les PD brutes sont donc **déjà proches de la calibration** ; Platt et l'isotonique ne changent presque rien pour le boosting. C'est un résultat important : une pondération de classes aurait détruit la calibration.
- La **scorecard** est la seule à être rejetée par Hosmer-Lemeshow (p = 0,001), parce que les classes discrètes créent des paliers de PD. La régression **isotonique** la corrige (p = 0,62).
- Le calibrateur du modèle final a été choisi par CV interne sur la validation (Brier : Platt 0,1335, isotonique 0,1342). Platt a été retenu.

**Calibration par grade (échelle maîtresse A–G, test)**
| Grade | Plage de PD | Part | PD moyenne | Défaut observé | p binomial |
|---|---|---|---|---|---|
| A | < 5 % | 8,1 % | 4,2 % | 3,9 % | 0,82 |
| B | 5–10 % | 22,8 % | 7,3 % | 7,5 % | 0,76 |
| C | 10–15 % | 18,7 % | 12,6 % | 13,1 % | 0,62 |
| D | 15–25 % | 23,0 % | 18,7 % | 18,1 % | 0,63 |
| E | 25–40 % | 11,8 % | 32,2 % | 33,3 % | 0,52 |
| F | 40–60 % | 5,9 % | 48,7 % | 45,9 % | 0,31 |
| G | ≥ 60 % | 9,8 % | 72,0 % | 70,3 % | 0,38 |

Les taux de défaut sont strictement croissants d'un grade à l'autre, et aucun écart n'est significatif. En revanche, sur le **train**, le modèle surestime le risque des bons grades (A : PD 4,2 % contre 1,6 % observé) : c'est la trace du surapprentissage. Cela confirme qu'il ne faut jamais calibrer ni valider sur les données d'apprentissage.

## 9. Explicabilité (SHAP)
**Importance globale (XGBoost, |SHAP| moyen)** : `PAY_1` (0,175) > `max_delay_3m` (0,165) > `delay_count_6m` (0,163) > `max_delay_6m` > `delay_count_3m` > `pay_amt_avg` > `delay_recent` > `avg_balance` > `BILL_AMT1` > `months_zero_payment`. Les **variables construites** occupent 7 des 10 premières places.

**Dépendances** : le risque fait un saut net dès 1 mois de retard en septembre. Il augmente avec le nombre de mois en retard. Il diminue avec le paiement moyen, avec un effet qui sature au-delà d'environ 10 000 NT$.

**Explication individuelle** : pour le client 898 (PD 75 %), le waterfall SHAP montre que la PD est poussée surtout par `PAY_1 = 2`, puis par `max_delay_3m` et `delay_count_6m`. C'est le même diagnostic que la scorecard, où ce client perd des points sur toutes les variables de retard.

**Scorecard vs XGBoost** : les trois facteurs principaux de la scorecard (`PAY_1`, `pay_amt_avg`, `max_delay_6m`) sont aussi dans le top 6 de XGBoost. En revanche, les statuts anciens `PAY_3..6`, qui ont du poids dans la scorecard, sont presque ignorés par XGBoost (rangs 30 à 46). XGBoost les remplace par les agrégats `delay_count_*` et `max_delay_*`. Cela plaide pour une scorecard v2 qui utiliserait ces agrégats.

Figures : `13_shap_summary.png`, `14_shap_dependence.png`, `15_shap_waterfall_*.png`.

## 10. Suivi du risque et stabilité
| Indicateur | Résultat |
|---|---|
| PSI du score, train → validation / test | 0,0006 / 0,0012 : **stable** |
| CSI des variables, train → test | toutes < 0,003 |
| AUC par lot de 600 clients (test) | 0,746 à 0,811 : variabilité d'échantillonnage à connaître avant de déclencher une alerte |
| **Scénario de stress simulé** (factures +20 %, paiements −20 %, +1 mois de retard pour 15 % des clients) | PSI du score **0,127 (à surveiller)** ; PD moyenne de 22,3 % → 25,3 % ; CSI `pay_ratio_recent` = 0,84 (dérive forte), `utilization_avg` = 0,12 |

Limite : le dataset couvre une seule période. La stabilité dans le temps ne peut donc pas être démontrée : les PSI train/test mesurent seulement la représentativité du découpage, et la dérive est **simulée**. Règles de surveillance proposées : PSI < 0,10 stable, 0,10–0,25 analyse, > 0,25 recalibrage ou refonte ; suivi mensuel des taux de défaut par grade (test binomial) dès que les labels sont disponibles.

Tableau de bord : `dashboard/monitoring_dashboard.png`.

## 11. Introduction à IFRS 9
Voir [`note_methodologique_ifrs9.md`](note_methodologique_ifrs9.md). Sur le portefeuille test, avec LGD 75 % et CCF 50 % (hypothèses), l'ECL vaut 92,5 M NT$ pour 661,9 M d'EAD (couverture 14 %), dont 48 % en Stage 2. Ce niveau élevé vient de ce que la PD est une PD d'incident de paiement à 1 mois, et non une PD 12 mois de défaut à 90 jours.

## 12. Équité (variable protégée exclue)
| Groupe | Défaut observé | PD moyenne | AUC | Clients signalés | Rappel |
|---|---|---|---|---|---|
| Hommes | 23,4 % | 22,9 % | 0,777 | 54,3 % | 82,7 % |
| Femmes | 21,3 % | 21,9 % | 0,787 | 51,3 % | 81,1 % |

Le modèle reproduit l'écart de risque observé (PD proches des taux réels dans chaque groupe), avec une performance et un rappel comparables. L'écart de taux de signalement (3 points) suit l'écart de risque réel. Un audit complet ajouterait l'âge et des métriques d'*equal opportunity*.

## 13. Limites
- Données de 2005, de Taïwan, sur une seule banque : **non représentatives** des clients de CIH Bank ou du marché marocain.
- Horizon de 1 mois et définition d'incident de paiement : ce n'est **pas** une PD 12 mois réglementaire.
- Score comportemental sur des clients existants : pas de biais de sélection traité (*reject inference*) comme il faudrait le faire pour un score d'octroi.
- Pas de dimension temporelle : ni validation *out-of-time*, ni monitoring réel.
- Les coûts, la LGD et le CCF sont des **hypothèses de simulation**.

## 14. Pistes d'amélioration
1. Scorecard v2 fondée sur les agrégats de retard (`delay_count_6m`, `max_delay_3m`) plutôt que sur `PAY_3..6`, avec une grille de points plus étalée.
2. Contraintes de monotonie dans XGBoost / LightGBM (`monotone_constraints`), pour rendre le modèle plus défendable devant un régulateur.
3. Industrialisation : suivi MLflow, API FastAPI autour de `src/predict.py`, Docker.
4. Validation sur un dataset avec une dimension temporelle (par exemple Home Credit ou Lending Club), pour faire un vrai backtest *out-of-time*.
