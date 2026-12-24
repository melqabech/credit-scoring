# Rapport — Advanced Credit Scoring

Dataset UCI *Default of Credit Card Clients* · 30 000 clients · Taïwan, avril–septembre 2005 · cible : défaut de paiement en octobre 2005 (horizon 1 mois).

Tous les chiffres viennent de `run_pipeline.py` (graine 42). Les tableaux sont dans `reports/tables/`, les figures dans `reports/figures/`.


> **Version 3 (23/12/2026)** : refus expliqué et réparable, modèle cohérent et modèle lisible (EBM), dans un rapport à part : [`rapport_recours_v3.md`](rapport_recours_v3.md). Ce rapport-ci décrit la version 2, dont les modèles et les chiffres sont inchangés.

---

## Synthèse
- La **scorecard WoE** (7 variables, logistique) atteint un **Gini de 0,53** (AUC 0,763) sur le test. Elle est stable (PSI des classes < 0,002) et entièrement lisible en points.
- **XGBoost** (Gini 0,563, AUC 0,782) gagne **+1,9 point d'AUC** sur cette grille. Le gain est significatif (DeLong p < 0,001), mais il est **modeste** : c'est le prix de la lisibilité.
- XGBoost, LightGBM et le stacking sont **équivalents** (p = 0,28 et 0,82). Le stacking ne se justifie donc pas.
- **Sans contrainte de monotonie, la PD baisse pour 31 % des clients en retard quand leur retard s'aggrave d'un mois.** Avec les contraintes, cela n'arrive plus, sans perte d'AUC significative (−0,1 point, p = 0,40).
- **Sexe, âge, situation familiale et niveau d'études sont exclus** des modèles. Les réintégrer (hors sexe) n'apporte rien de significatif (+0,06 point d'AUC, p = 0,17).
- Les PD sont **proches des défauts observés** : ECE de 1,1 % et aucun écart significatif sur les 7 grades du test. Sur 12 autres découpages, le défaut augmente toujours de A à G, et 5 tests binomiaux sur 84 passent sous 5 % (environ 4 attendus par hasard).
- Avec un coût hypothétique FN : FP = 5 : 1, le seuil choisi sur la validation est **PD = 0,145**. Sur le test, il détecte **81 %** des défauts, contre 37 % au seuil de 0,5, et le coût simulé baisse de **25 %**. En contrepartie, 52 % des clients sont signalés.

> **Version 2 (23/12/2026).** Changements par rapport à la v1 : variables sociodémographiques retirées, contraintes de monotonie, scorecard reconstruite, audit par âge, tests de robustesse (section 13), corrections de texte. **Le test avait déjà été consulté pour la v1 et pendant la relecture.** Les choix de la v2 reposent sur la validation croisée du train et sur des critères métier, mais les chiffres du test ne sont plus ceux d'un échantillon jamais vu.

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

Effet mesuré (section 13) : la régression logistique passe de **0,726** (variables brutes) à **0,764** (variables construites). L'essentiel de ce gain vient du **codage des retards** : en lisant simplement `PAY_k` comme des modalités et non comme des nombres, la logistique sur variables brutes atteint déjà 0,760. Pour XGBoost, qui trouve seul ces seuils, les variables construites n'apportent pas de gain significatif (0,780 → 0,782, p = 0,12).

## 4. Baseline : régression logistique régularisée
Grille sur `C` ∈ [10⁻³, 10] et `l1_ratio` ∈ {0 (L2), 0,5 (Elastic Net), 1 (L1)}, avec une CV à 5 plis. Le meilleur réglage est **L1 avec C = 0,32** (AUC CV 0,781). La pénalité L1 élimine les variables redondantes (factures mensuelles). Pour C ≥ 0,03, les écarts entre pénalités sont inférieurs à 0,002 d'AUC (`tables/logistic_regularization_grid.csv`).

## 5. Scorecard bancaire
**Méthode**
1. Discrétisation supervisée sur le train : arbre de décision (≤ 6 classes, ≥ 5 % de la population par classe), puis fusion des classes adjacentes jusqu'à obtenir un taux de défaut **monotone**.
2. WoE = ln(%bons / %mauvais), puis IV = Σ(%bons − %mauvais) × WoE.
3. Présélection métier : **une variable par famille de comportement** (retard récent, fréquence des retards, impayés, crédit renouvelable, montant payé, limite, utilisation). Les statuts mensuels `PAY_2..6`, redondants avec le nombre de retards, sont écartés. Puis IV ≥ 0,02 et corrélation des WoE ≤ 0,80.
4. Logistique L2 (C choisi par CV) ; une variable dont le coefficient a un signe incohérent serait retirée (aucun cas dans la v2).
5. Points : **600 points à une cote de 50:1, PDO = 20**, avec Factor = 20 / ln 2 ≈ 28,85.

**Variables retenues (7)** : `PAY_1` (IV 0,90), `delay_count_6m` (0,87), `months_zero_payment` (0,42), `months_revolving` (0,28), `pay_amt_avg` (0,21), `LIMIT_BAL` (0,20), `utilization_avg` (0,10).

Extrait de la grille de points (complète dans `tables/scorecard_points.csv`) :
| Variable | Classe | Taux de défaut | Points |
|---|---|---|---|
| PAY_1 | pas de consommation (< −1,5) | 12,5 % | 87 |
| PAY_1 | payé ou renouvelable ([−1,5 ; 0,5[) | 13,7 % | 85 |
| PAY_1 | 1 mois de retard | 34,4 % | 64 |
| PAY_1 | ≥ 2 mois de retard | 70,1 % | 37 |
| pay_amt_avg | < 49 NT$ | 37,6 % | 62 |
| pay_amt_avg | ≥ 11 320 NT$ | 9,2 % | 92 |
| utilization_avg | < 24 % | 17,8 % | 79 |
| utilization_avg | ≥ 83 % | 33,6 % | 65 |

**Score individuel** : il s'obtient en additionnant les points. Le client 12275 (2 mois de retard, 3 mois en retard sur 6, limite utilisée à 85 %) obtient **449 points**. Sa PD selon le modèle final est de 74 %, et il a effectivement fait défaut. Le client 13650 obtient **566 points** (PD de 5 %) et n'a pas fait défaut.

**Stabilité** : le PSI des classes reste < 0,002 sur la validation et sur le test. L'ordre des taux de défaut est strictement conservé pour 4 variables sur 7 sur la validation et pour 5 sur 7 sur le test. Les inversions concernent des classes aux taux proches, par exemple les deux classes sans retard de `PAY_1` (`tables/woe_bin_stability_*.csv`).

**Comparaison avec la v1 (10 variables)** : l'AUC en validation croisée passe de 0,772 à 0,779. Sur le test, elle passe de 0,759 à 0,763, un écart non significatif (p = 0,07) ; la PR-AUC, elle, recule de 0,532 à 0,512. La v2 est donc surtout **plus courte et mieux calibrée** (Hosmer-Lemeshow p = 0,11 contre 0,001), pas nettement plus performante. La v1 proposait d'enlever la pénalité pour étaler la grille : testé sur la v1, l'effet est négligeable (437–566 points contre 441–562).

## 6. Modèles avancés
| Modèle | Optimisation | AUC CV (train) |
|---|---|---|
| Random Forest | RandomizedSearch, 15 itérations | 0,7880 |
| XGBoost | Optuna TPE, 40 essais (profondeur, taux d'apprentissage, L1 / L2, gamma, sous-échantillonnage), avec contraintes de monotonie | 0,7882 |
| LightGBM | Optuna TPE, 40 essais, avec contraintes de monotonie | 0,7883 |
| Stacking | méta-logistique sur les prédictions out-of-fold (scorecard, XGB, LGBM) | — |

**Contraintes de monotonie** (`features.MONOTONE`) : la PD ne peut pas baisser quand un retard ou le nombre de mois impayés augmente, ni monter quand un paiement ou la limite augmente. Conséquence assumée : les états sans retard de `PAY_k` (−2, −1, 0) sont traités comme ordonnés ; les variables `months_paid_full`, `months_no_use` et `months_revolving`, non contraintes, permettent encore de les distinguer.

Les hyperparamètres retenus sont dans `results.json`. Les deux boostings apprennent lentement (taux ≈ 0,013 et 0,016) et sont régularisés par le sous-échantillonnage des lignes et des colonnes.

## 7. Évaluation (échantillon test, 6 000 clients)
| Modèle | AUC [IC 95 %] | Gini | KS | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| LR brute (benchmark) | 0,726 [0,709 ; 0,743] | 0,451 | 0,384 | 0,489 | 0,146 | 3,0 % |
| LR régularisée (FE) | 0,764 [0,750 ; 0,781] | 0,528 | 0,407 | 0,526 | 0,139 | 1,1 % |
| **Scorecard WoE** | 0,763 [0,748 ; 0,779] | 0,525 | 0,398 | 0,512 | 0,139 | 1,5 % |
| Random Forest | 0,782 [0,769 ; 0,798] | 0,564 | 0,432 | 0,566 | 0,134 | 1,1 % |
| **XGBoost** | 0,782 [0,768 ; 0,797] | 0,563 | 0,430 | 0,561 | 0,135 | 0,9 % |
| LightGBM | 0,782 [0,769 ; 0,798] | 0,564 | 0,433 | 0,563 | 0,134 | 1,2 % |
| Stacking | 0,782 [0,769 ; 0,797] | 0,563 | 0,431 | 0,561 | 0,135 | 1,3 % |

**Tests de DeLong** : XGBoost bat la scorecard de +0,019 d'AUC (p < 0,001). L'écart XGBoost / LightGBM n'est pas significatif (p = 0,28), pas plus que l'écart stacking / XGBoost (p = 0,82). Tous les modèles à arbres plafonnent vers 0,78 : l'information disponible (6 mois de comportement) limite la performance plus que le choix de l'algorithme.

**Choix** : XGBoost a été retenu sur l'AUC de **validation** (0,7853 contre 0,7841 pour LightGBM). Le Random Forest, sans contrainte de monotonie, n'est pas candidat au modèle final.

**Coût des nouvelles exigences** : par rapport au XGBoost de la v1 (sans contrainte, avec âge, situation familiale et études), l'AUC du test baisse de 0,783 à 0,782 (−0,19 point, p = 0,03). C'est une perte réelle mais très petite, acceptée pour un modèle plus cohérent et plus facile à justifier.

**Seuils et décisions** (PD calibrées, coûts FN = 5 / FP = 1, seuil choisi sur la validation)
| Seuil | Signalés | Rappel | Précision | Défaut parmi les acceptés | Coût / client |
|---|---|---|---|---|---|
| 0,50 (naïf) | 12,3 % | 37,0 % | 66,5 % | 15,9 % | 0,738 |
| **0,145 (optimal)** | 52,2 % | **80,9 %** | 34,3 % | **8,9 %** | **0,555** |

Le seuil optimal empirique (0,145) est proche du seuil théorique 1 / (1 + 5) = 0,167, ce qui est cohérent avec des PD bien calibrées (sans le prouver). Le taux de clients signalés est élevé parce que la cible est fréquente (22 %). En pratique, l'action serait graduée (revue, baisse de limite, relance) plutôt qu'un refus sec. La sensibilité au ratio de coûts est dans `tables/threshold_cost_sensitivity.csv` : avec un ratio de 2, 18 % de clients signalés et un rappel de 48 %.

Figures : `07_roc_pr_curves.png`, `08_ks_xgboost.png`, `10_threshold_decision.png`, `11_confusion_matrix.png`.

## 8. Calibration des probabilités
Les calibrateurs sont appris sur la **validation** et évalués sur le **test**.

| Modèle | Brut : Brier / ECE / HL p | Platt | Isotonique |
|---|---|---|---|
| Scorecard WoE | 0,1393 / 1,5 % / 0,11 | 0,1392 / 1,4 % / 0,25 | 0,1399 / 1,1 % / 0,16 |
| LR régularisée | 0,1388 / 1,1 % / 0,39 | 0,1387 / 0,9 % / 0,65 | 0,1392 / 1,0 % / 0,57 |
| XGBoost | 0,1345 / 0,9 % / 0,52 | 0,1345 / 1,1 % / 0,48 | 0,1349 / 1,2 % / 0,39 |
| LightGBM | 0,1343 / 1,2 % / 0,33 | 0,1343 / 1,2 % / 0,48 | 0,1342 / 1,2 % / 0,23 |

**Lecture**
- Aucun rééchantillonnage ni pondération de classes n'a été utilisé, et les modèles optimisent la log-loss. Les PD brutes sont donc **déjà proches de la calibration** ; Platt et l'isotonique ne changent presque rien pour le boosting. C'est un résultat important : une pondération de classes aurait détruit la calibration.
- Aucun modèle n'est rejeté par Hosmer-Lemeshow. En v1, la scorecard l'était (p = 0,001) et avait besoin d'une régression isotonique ; ce n'est plus le cas.
- Le calibrateur du modèle final a été choisi par CV interne sur la validation (Brier : Platt 0,1341, isotonique 0,1346). Platt a été retenu.

**Calibration par grade (échelle maîtresse A–G, test)**
| Grade | Plage de PD | Part | PD moyenne | Défaut observé | p binomial |
|---|---|---|---|---|---|
| A | < 5 % | 7,9 % | 4,2 % | 3,8 % | 0,82 |
| B | 5–10 % | 22,0 % | 7,3 % | 7,1 % | 0,83 |
| C | 10–15 % | 19,9 % | 12,6 % | 13,3 % | 0,48 |
| D | 15–25 % | 22,5 % | 18,6 % | 18,4 % | 0,89 |
| E | 25–40 % | 12,2 % | 31,9 % | 31,9 % | 1,00 |
| F | 40–60 % | 5,5 % | 48,9 % | 47,4 % | 0,62 |
| G | ≥ 60 % | 10,0 % | 70,9 % | 69,7 % | 0,53 |

Les bornes des grades sont fixées à dire d'expert : plus fines pour les faibles PD, avec au moins 329 clients par grade sur le test. Les taux de défaut sont strictement croissants et aucun écart n'est significatif sur ce test. Une p-value élevée ne prouve pas la calibration : voir les 12 découpages de la section 13.

Sur le **train**, le modèle surestime le risque des bons grades (A : PD 4,2 % contre 2,3 % observé) : c'est la trace du surapprentissage. Cela confirme qu'il ne faut jamais calibrer ni valider sur les données d'apprentissage.

## 9. Explicabilité (SHAP)
**Importance globale (XGBoost, |SHAP| moyen)** : `max_delay_3m` (0,198) > `PAY_1` (0,189) > `delay_count_6m` (0,157) > `max_delay_6m` (0,137) > `pay_amt_avg` > `delay_count_3m` > `delay_recent` > `LIMIT_BAL` > `BILL_AMT1` > `avg_balance`. Sept des dix premières sont des variables construites, ce qui aide à lire le modèle mais ne prouve pas un gain de performance (section 13).

**Dépendances** : le risque monte légèrement à 1 mois de retard, puis fait un **saut net à 2 mois**. Il augmente aussi avec le nombre de mois en retard, jusqu'à 3 mois environ.

**Explication individuelle** : pour le client 12275 (PD 74 %), le waterfall SHAP montre que la PD est poussée surtout par `PAY_1 = 2`, puis par `max_delay_3m` et `delay_count_6m`. La scorecard donne le même diagnostic : il perd surtout des points sur `PAY_1`.

**Scorecard vs XGBoost** : `PAY_1`, `pay_amt_avg` et `delay_count_6m` pèsent dans les deux modèles. `months_revolving` compte dans la scorecard, mais presque pas dans XGBoost (rang 36), qui a d'autres variables pour décrire le même comportement.

Figures : `13_shap_summary.png`, `14_shap_dependence.png`, `15_shap_waterfall_*.png`.

## 10. Suivi du risque et stabilité
| Indicateur | Résultat |
|---|---|
| PSI du score, train → validation / test | 0,0006 / 0,0012 : **stable** |
| CSI des variables, train → test | toutes < 0,004 |
| AUC par lot de 600 clients (test) | 0,746 à 0,808 : variabilité d'échantillonnage à connaître avant de déclencher une alerte |
| **Scénario de stress simulé** (factures +20 %, paiements −20 %, +1 mois de retard pour 15 % des clients) | PSI du score **0,114 (à surveiller)** ; PD moyenne de 22,3 % → 25,5 % ; CSI `pay_ratio_recent` = 0,84 (dérive forte), `utilization_avg` = 0,12 |

Limite : le dataset couvre une seule période. La stabilité dans le temps ne peut donc pas être démontrée : les PSI train/test mesurent seulement la représentativité du découpage, et la dérive est **simulée**. Règles de surveillance proposées : PSI < 0,10 stable, 0,10–0,25 analyse, > 0,25 recalibrage ou refonte ; suivi mensuel des taux de défaut par grade (test binomial) dès que les labels sont disponibles.

Tableau de bord : `dashboard/monitoring_dashboard.png`.

## 11. Introduction à IFRS 9
Voir [`note_methodologique_ifrs9.md`](note_methodologique_ifrs9.md). Sur le portefeuille test, avec LGD 75 % et CCF 50 % (hypothèses), l'ECL vaut 91,9 M NT$ pour 661,9 M d'EAD (couverture 14 %), dont 47 % en Stage 2. C'est un calcul **simplifié** : la même PD d'incident de paiement à 1 mois est utilisée aux Stages 1 et 2, sans PD 12 mois ni PD sur la durée de vie, et sans scénario macroéconomique.

## 12. Équité (variables sociodémographiques exclues)
Au seuil de 0,145. « Fausses alertes » : part des bons payeurs signalés à tort.

| Groupe | Clients | Défaut observé | PD moyenne | AUC | Signalés | Rappel | Fausses alertes |
|---|---|---|---|---|---|---|---|
| Hommes | 2 402 | 23,4 % | 22,9 % | 0,775 | 53,9 % | 82,4 % | 45,2 % |
| Femmes | 3 598 | 21,3 % | 21,9 % | 0,785 | 51,0 % | 79,8 % | 43,3 % |
| < 30 ans | 1 912 | 22,3 % | 24,0 % | 0,786 | 55,7 % | 82,2 % | 48,1 % |
| 30-39 ans | 2 198 | 20,6 % | 20,7 % | 0,791 | 48,0 % | 80,6 % | 39,5 % |
| 40-49 ans | 1 341 | 23,3 % | 22,0 % | 0,767 | 51,8 % | 79,2 % | 43,4 % |
| 50 ans et + | 549 | 24,6 % | 23,8 % | 0,765 | 57,7 % | 81,5 % | 50,0 % |

- **Entre femmes et hommes**, les écarts sont faibles et suivent l'écart de risque observé.
- **Par âge**, un bon payeur de 50 ans et plus est signalé à tort dans 50 % des cas, contre 40 % entre 30 et 39 ans. **Retirer l'âge ne supprime pas cet écart** : avec le modèle v1, qui utilisait l'âge, il était de 52 % contre 40 %. Il passe donc par d'autres variables liées à l'âge. Les 50 ans et plus ne sont que 549, dont 414 bons payeurs : l'écart est à confirmer sur plus de données avant toute correction.

## 13. Robustesse
**Apport de chaque choix** (`tables/robustness_ablation*.csv`, hyperparamètres du modèle final, sans nouvelle optimisation) :

| Modèle | AUC CV | AUC test | Écart avec la ligne de comparaison |
|---|---|---|---|
| Logistique, variables brutes | 0,742 | 0,726 | – |
| Logistique brute, retards en modalités | 0,777 | 0,760 | +3,5 points (p < 0,001) |
| Logistique, variables construites | 0,781 | 0,764 | +0,4 point sur la précédente (p = 0,17) |
| XGBoost, variables brutes | 0,785 | 0,780 | – |
| XGBoost, variables construites | 0,788 | 0,782 | +0,3 point (p = 0,12) |
| **XGBoost construites + monotonie (final)** | 0,788 | 0,782 | −0,1 point (p = 0,40) |
| XGBoost final + âge, situation familiale, études | 0,788 | 0,782 | +0,06 point (p = 0,17) |

**Monotonie** : on prend les 1 321 clients du test déjà en retard en septembre, on ajoute un mois à leur retard récent sans rien changer d'autre, et on recalcule leur PD. Sans contrainte, elle **baisse pour 31 % d'entre eux**, jusqu'à −9,9 points. Avec les contraintes, elle ne baisse jamais. Un test unitaire le vérifie. Cette garantie porte sur le retard le plus récent (`PAY_1`), pas sur toute modification possible des données.

**Calibration sur 12 découpages** (nouvelle répartition train / validation / test, réapprentissage et calibration à chaque fois) :
- le défaut observé augmente de A à G dans les 12 cas ;
- 5 tests binomiaux sur 84 passent sous 5 % (environ 4 attendus par hasard), dont un très net (p = 0,0004) ;
- l'écart maximal entre PD et défaut observé, dans un grade, va de 1,4 à 5,3 points ;
- l'AUC va de 0,773 à 0,802 (moyenne 0,786).

Limite : les hyperparamètres viennent du découpage principal, et les 12 tests se recouvrent. Ils ne sont donc pas indépendants.

## 14. Limites
- Données de 2005, de Taïwan, sur une seule banque : **non représentatives** des clients de CIH Bank ou du marché marocain.
- Horizon de 1 mois et définition d'incident de paiement : ce n'est **pas** une PD 12 mois réglementaire.
- Score comportemental sur des clients existants : pas de biais de sélection traité (*reject inference*) comme il faudrait le faire pour un score d'octroi.
- Pas de dimension temporelle : ni validation *out-of-time*, ni monitoring réel.
- Les coûts, la LGD et le CCF sont des **hypothèses de simulation**.

## 15. Pistes d'amélioration
1. Validation sur un dataset avec une dimension temporelle (par exemple Home Credit ou Lending Club), pour faire un vrai backtest *out-of-time*.
2. IFRS 9 : PD 12 mois et PD sur la durée de vie, scénarios macroéconomiques pondérés.
3. Étude de l'écart de fausses alertes par âge sur un échantillon plus grand.
4. Industrialisation : suivi MLflow, API FastAPI autour de `src/predict.py`, Docker.
