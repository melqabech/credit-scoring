# Cahier des charges — Advanced Credit Scoring (Phase 1 : Business Understanding)

## 1. Problème métier
Une banque émettrice de cartes de crédit veut **estimer la probabilité de défaut (PD)** de chacun de ses clients afin de :
- prioriser les actions préventives (relance, réduction de limite, refus de renouvellement) ;
- fixer une politique d'acceptation (seuil de décision) cohérente avec ses coûts ;
- provisionner le risque (logique IFRS 9 : ECL = PD × LGD × EAD).

L'objectif n'est pas seulement de **classer** les clients (défaut / non-défaut) mais de **quantifier** le risque :

$$PD_i = P(\text{Défaut}_i = 1 \mid X_i)$$

ce qui impose de vérifier la **calibration** des probabilités, pas uniquement la discrimination.

## 2. Définition de la cible
| Élément | Définition retenue |
|---|---|
| Événement | `default payment next month` = 1 : défaut de paiement sur la facture du mois suivant |
| Horizon | **1 mois** (octobre 2005). Ce n'est **pas** une PD à 12 mois au sens Bâle / IFRS 9 |
| Population | 30 000 titulaires de carte d'une banque taïwanaise, observés d'avril à septembre 2005 |
| Type de score | **Score comportemental** (clients existants), pas un score d'octroi |
| Taux de défaut | 22,1 % (6 636 défauts) — déséquilibre modéré |

Remarque : un taux de 22 % en un mois est très élevé pour un défaut au sens réglementaire (90 jours de retard). La cible correspond plutôt à un **incident de paiement**. Toutes les conclusions doivent respecter cette définition et cet horizon.

## 3. Information disponible au moment de la décision
Au 30 septembre 2005, la banque connaît : la limite de crédit, les caractéristiques socio-démographiques, et 6 mois d'historique (statut de remboursement `PAY_1..6`, factures `BILL_AMT1..6`, paiements `PAY_AMT1..6`). Toutes les variables du modèle sont construites uniquement à partir de ces informations (aucune variable postérieure à septembre).

**Variables sociodémographiques** : `SEX`, `AGE`, `EDUCATION` et `MARRIAGE` sont exclues des modèles (risque de discrimination, et aucun gain significatif pour `AGE`, `EDUCATION` et `MARRIAGE`). `SEX` et `AGE` servent à l'audit d'équité.

## 4. Coûts des erreurs (hypothèses de simulation)
| Erreur | Conséquence | Coût relatif retenu |
|---|---|---|
| Faux négatif (client risqué accepté) | perte ≈ LGD × EAD | **5** |
| Faux positif (client solvable refusé) | marge d'intérêts et commissions perdue | **1** |

Ces coûts sont des **hypothèses** (pas des données de banque) ; une analyse de sensibilité (ratio 1 à 10) est fournie. Seuil théorique optimal pour des PD calibrées : 1 / (1 + 5) ≈ 0,167.

## 5. Méthodologie d'évaluation
- Découpage stratifié **60 % train / 20 % validation / 20 % test** (graine 42).
- Train : apprentissage et sélection des hyperparamètres par validation croisée stratifiée 5 plis.
- Validation : calibration (Platt / isotonique), choix du modèle final et du seuil.
- Test : évaluation finale uniquement. Il a toutefois déjà été consulté pour la v1 : les chiffres de la v2 ne viennent pas d'un échantillon jamais vu.
- Métriques : ROC-AUC (IC bootstrap), Gini, KS, PR-AUC, Brier, log-loss, ECE, Hosmer-Lemeshow, précision / rappel / F1, matrice de confusion, coût simulé ; test de DeLong pour comparer les AUC.

## 6. Modèles comparés
1. Régression logistique sur variables brutes (benchmark naïf).
2. Régression logistique sur variables enrichies, régularisation L1 / L2 / Elastic Net.
3. **Scorecard WoE** (discrétisation, WoE, IV, sélection, logistique, points).
4. Random Forest, XGBoost, LightGBM (optimisation Optuna / RandomizedSearch).
5. Stacking, conservé seulement si le gain justifie la complexité.

## 7. Critères de réussite
- Gini test ≥ 0,50 pour la scorecard, avec une IV par variable ≥ 0,02 et des classes stables (PSI < 0,10).
- PD calibrées : ECE < 2 %, taux de défaut observé dans l'intervalle binomial de la PD moyenne pour chaque grade.
- Gain d'un modèle avancé jugé significatif seulement si le test de DeLong donne p < 0,05.
- PD cohérente : elle ne baisse pas quand le retard récent s'aggrave (contraintes de monotonie, test unitaire).
- Chaque prédiction explicable (points de scorecard et valeurs SHAP).
