# Note méthodologique — Introduction à IFRS 9 (pertes de crédit attendues)

> Étude **illustrative** sur un dataset public. Les montants (NT$) et paramètres ne représentent aucune banque réelle.

## 1. Principe
IFRS 9 (en vigueur depuis 2018) impose de provisionner les **pertes de crédit attendues** (Expected Credit Loss, ECL) dès l'octroi, et plus seulement les pertes avérées. Version simplifiée :

$$ECL = PD \times LGD \times EAD$$

| Paramètre | Définition | Valeur dans cette étude |
|---|---|---|
| **PD** | Probabilité de défaut sur l'horizon | PD calibrée du modèle XGBoost (horizon **1 mois**) |
| **LGD** | Part de l'exposition perdue en cas de défaut | **75 %** (hypothèse carte non garantie), sensibilité 45–85 % |
| **EAD** | Exposition au moment du défaut | encours tiré + CCF × part non tirée, **CCF = 50 %** (sensibilité 25–75 %) |

## 2. Les trois stages
| Stage | Situation | Horizon de la PD | Règle simplifiée utilisée ici |
|---|---|---|---|
| 1 | Pas de dégradation significative | 12 mois | sinon |
| 2 | Augmentation significative du risque (SICR) | durée de vie (lifetime) | retard ≥ 1 mois (backstop 30 jours) **ou** PD ≥ 30 % |
| 3 | Défaut avéré (crédit déprécié) | PD = 100 % | retard ≥ 3 mois (≈ 90 jours) |

Un vrai SICR compare la PD actuelle à la PD **à l'origination**, absente de ce dataset. La règle utilisée est donc une approximation.

**Simplification importante** : la colonne « Horizon de la PD » décrit ce que demande la norme. Dans cette étude, la **même PD à 1 mois** est utilisée aux Stages 1 et 2 ; aucune PD 12 mois ni PD sur la durée de vie n'est calculée.

## 3. Résultats sur le portefeuille test (6 000 clients)
| Stage | Clients | EAD (M NT$) | ECL (M NT$) | Taux de couverture |
|---|---|---|---|---|
| 1 | 4 432 | 533,1 | 43,1 | 8,1 % |
| 2 | 1 461 | 120,8 | 42,9 | 35,5 % |
| 3 | 107 | 7,9 | 5,9 | 75,0 % |
| **Total** | 6 000 | 661,9 | 91,9 | **13,9 %** |

Par grade, le taux de couverture va de 3,1 % (grade A) à 55,2 % (grade G) (`tables/ifrs9_ecl_by_grade.csv`). La sensibilité LGD × CCF donne un taux de couverture entre 8,1 % et 16,6 % (`tables/ifrs9_sensitivity.csv`).

## 4. Pourquoi ces chiffres sont élevés, et ce qui manque pour un calcul conforme
1. **Horizon et définition** : la PD du modèle est une probabilité d'incident de paiement **le mois suivant** (taux moyen 22 %), pas une PD de défaut à 90 jours à 12 mois. L'utiliser telle quelle comme PD 12 mois surestime fortement les provisions. Une conversion par hazard constant, 1 − (1 − PD)^12, n'aurait aucun sens ici (≈ 95 %).
2. **PD lifetime** pour le Stage 2 : il faudrait une structure par terme (courbes de PD marginales, durée de vie comportementale des revolving).
3. **Forward-looking** : IFRS 9 exige plusieurs scénarios macroéconomiques pondérés (central, adverse, favorable), avec des PD conditionnées (modèles satellites).
4. **Actualisation** au taux d'intérêt effectif et prise en compte du profil d'amortissement de l'EAD.
5. **LGD et CCF estimés** sur des historiques de recouvrement et de tirage, et non fixés.

## 5. Formule complète (pour mémoire)
$$ECL_i = \sum_{s} w_s \sum_{t=1}^{T} \frac{PD_{i,t \mid s}^{marg} \times LGD_{i,t \mid s} \times EAD_{i,t}}{(1 + EIR_i)^t}$$
avec *s* les scénarios macroéconomiques de poids *w_s*, *T* = 12 mois (Stage 1) ou durée de vie (Stage 2), et *EIR* le taux d'intérêt effectif.
