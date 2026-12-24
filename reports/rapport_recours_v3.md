# Version 3 : le refus expliqué et réparable

Question : **quand le modèle signale un client, que peut-il faire pour repasser sous le seuil, et le conseil est-il fiable ?**

La version 2 est inchangée (mêmes modèles, mêmes chiffres, voir [`rapport_credit_scoring.md`](rapport_credit_scoring.md)). Cette version ajoute trois choses : un simulateur des mois à venir, un modèle « cohérent », et un modèle lisible (EBM). Tous les chiffres viennent de `run_recourse.py`. Les montants sont en dollars taïwanais (NT$).

## Synthèse
- **Le modèle v2 pouvait conseiller de ne pas rembourser.** Pour 43 % des clients signalés, payer davantage le mois suivant fait *monter* la PD d'au moins 0,5 point à un moment de la grille testée. Les contraintes de la v2 portaient sur les retards, pas sur les paiements.
- **Le modèle cohérent (v3) supprime ce défaut** (0 %). Le prix est réel : **−0,7 point d'AUC** (0,774 contre 0,782, DeLong p < 0,001). Le coût par client passe de 0,555 à 0,571, un écart non significatif (+0,016, IC 95 % de −0,001 à +0,034).
- **La part des clients à qui on peut proposer un plan double : 57 % contre 28 %.** Pour 27 %, le plan tient dans ce qu'ils ont déjà su payer ; pour 30 %, il faut étaler le rattrapage du premier mois.
- **43 % des clients signalés n'ont aucun plan suffisant en 6 mois.** Le groupe le plus touché paie déjà tout ou utilise peu sa carte (79 % sans plan) : il n'a rien à corriger, son dossier doit aller à un conseiller.
- **Contrôle sur des clients réels** : chez ceux qui sont sortis d'un retard, le défaut observé baisse bien mois après mois (69 % s'ils sont encore en retard, 41 % après 1 mois, 23 % après 3 mois, 13 % après 5 mois). La PD du modèle suit la même pente, en restant prudente à la fin (21 % contre 13 %).
- Un plan tient dans **93 %** des cas quand le modèle est réentraîné, grâce à une marge de 1 point choisie sur la validation.

> Le test avait déjà été consulté pour les versions 1 et 2. Variables, contraintes, seuil et marge de la v3 ont été choisis sur l'entraînement et la validation. Le contrôle de la section 4 avait été regardé sur le test avec le modèle v2, avant la construction de la v3. Le reste du test n'a été lu que pour les tableaux finaux ; un premier passage s'est arrêté sur une erreur de programme après la comparaison des modèles, et aucun réglage n'a été changé ensuite.

## 1. Pourquoi ne pas utiliser une explication contrefactuelle classique ?
Une explication contrefactuelle cherche la plus petite modification du dossier qui change la décision : « avec un retard de moins en juillet, vous étiez accepté ». C'est exact mais inutile : juillet est passé. Toutes les variables brutes, sauf le plafond (fixé par la banque), décrivent des mois écoulés.

On simule donc les **mois à venir** (`src/recourse.py`) :
1. le client paie à l'heure, verse un montant mensuel fixe et garde, réduit ou suspend ses achats ;
2. chaque mois simulé entre dans la fenêtre de 6 mois, le plus ancien en sort ;
3. les variables sont recalculées par la même fonction que pour l'apprentissage, puis le modèle donne la nouvelle PD.

On teste 11 niveaux de paiement, 3 niveaux d'achats et 6 durées, soit 198 plans par client.

**Hypothèses** (dans `src/config.py`)
| Hypothèse | Valeur | Justification |
|---|---|---|
| Paiement minimal pour être à jour | 5 % de la facture, plus 5 % par mois de retard à rattraper | dans les données, 90 % des mois « minimum payé » dépassent 3,6 à 3,7 %, médiane proche de 5,5 % |
| Intérêts sur le solde non payé | 1,5 % par mois | hypothèse, non observée dans les données |
| Achats habituels | médiane des achats reconstitués sur 5 mois | variation de facture + paiement − intérêts |
| Paiement « accessible » | au plus le plus gros versement des 6 derniers mois | le revenu n'est pas connu ; c'est ce que le client a déjà su payer |

**Statut provisoire.** Le code « 1 mois de retard » concerne 3 688 clients pour le dernier mois, mais 28 le mois d'avant : c'est un statut provisoire. Un retard régularisé le mois prochain reçoit donc ce code, puis « à jour » le mois suivant. Une variante plus prudente est mesurée plus bas.

## 2. Le défaut trouvé et le modèle cohérent
**Cause.** Dans ces données, le client qui ne paie que le minimum fait un peu *moins* défaut (12,8 %) que celui qui solde tout (16,8 %). C'est une corrélation entre profils de clients, pas un effet du remboursement. Le modèle en déduit pourtant que passer de « minimum payé » à « tout payé » augmente le risque.

**Correction.** Toutes les variables qu'un paiement modifie reçoivent un sens (solde, utilisation, ratios de paiement). Trois variables sont retirées : `months_revolving` et `months_no_use`, qui portent cette corrélation, et `bill_volatility`, dont le sens est ambigu. Les hyperparamètres sont réoptimisés (Optuna, 40 essais).

| Modèle (test, 6 000 clients) | Variables | AUC | Seuil | Clients signalés | Défauts détectés | Coût / client | Payer plus fait monter la PD |
|---|---|---|---|---|---|---|---|
| Scorecard (v2) | 7 | 0,763 | 0,155 | 44 % | 73 % | 0,573 | 19 % |
| EBM lisible (v3) | 7 | 0,770 | 0,160 | 44 % | 74 % | 0,570 | 23 % |
| XGBoost (v2) | 43 | **0,782** | 0,145 | 52 % | 81 % | **0,555** | 43 % |
| **XGBoost cohérent (v3)** | 40 | 0,774 | 0,155 | 47 % | 76 % | 0,571 | **0 %** |

*Seuils choisis par le coût sur la validation (FN : FP = 5 : 1). La dernière colonne porte sur les clients signalés par chaque modèle, pour le mois suivant.*

**Lequel utiliser ?** Si seul le classement compte, la v2 reste meilleure. Si la banque doit donner un conseil au client, la v3 est la seule qui ne se contredit pas. L'avantage de l'IA sur la grille lisible passe alors de 1,9 à 1,2 point d'AUC.

### Le modèle lisible (EBM)
Un EBM additionne une courbe par variable et, si on le permet, quelques interactions. Sur les 7 variables de la scorecard, en validation croisée :

| Contraintes sur les retards | Interactions | AUC | PD qui baisse quand le retard s'aggrave |
|---|---|---|---|
| oui | 0 | 0,7815 | 0 % |
| **oui** | **1** | **0,7822** | **0 %** |
| non | 3 | 0,7840 | 5,6 % des clients en retard |
| non | 5 | 0,7844 | 5,6 % |

La version retenue gagne **0,7 point d'AUC** sur la scorecard au test (0,770 contre 0,763, p = 0,001) avec les mêmes 7 variables. Les versions un peu meilleures ne sont pas cohérentes, elles sont écartées. L'EBM retenu n'est pas contraint sur les paiements : il ne sert pas à donner des conseils.

## 3. Quels clients ont un chemin ?
**Deux garanties pour un plan proposé**
- *PD sûre* : le plan n'est retenu que si payer plus, ou acheter moins, à durée égale, reste aussi sous la cible.
- *Marge* : la cible est 1 point sous le seuil (14,5 % pour un seuil de 15,5 %). Sur la validation, c'est la plus petite marge pour laquelle au moins 90 % des plans tiennent quand on réentraîne le modèle 8 fois (92 % sur la validation, 93 % sur le test).

![Chemins](figures/18_recours_chemins.png)

| Cas (test) | Clients signalés | Accessible | À étaler | Trop cher | Aucun |
|---|---|---|---|---|---|
| XGBoost (v2), même marge | 3 131 | 13 % | 15 % | 0,4 % | 72 % |
| **XGBoost cohérent (v3)** | 2 837 | **27 %** | **30 %** | 0,5 % | 43 % |
| v3, codage prudent du statut provisoire | 2 837 | 24 % | 30 % | 0,5 % | 45 % |
| v3, sans marge | 2 837 | 33 % | 31 % | 0,5 % | 35 % |

Parmi les 755 clients avec un plan accessible, l'option rapide prend **3 mois** en médiane (1 mois pour un tiers d'entre eux), pour un versement moyen médian de 2 332 NT$ par mois. 92 % gardent leurs achats habituels.

| Statut récent du client | Clients | Accessible | À étaler | Aucun |
|---|---|---|---|---|
| Minimum payé | 955 | 52 % | 38 % | 10 % |
| 2 mois de retard ou plus | 636 | 7 % | 52 % | 40 % |
| 1 mois de retard (provisoire) | 648 | 20 % | 21 % | 60 % |
| Tout payé ou inactif | 598 | 15 % | 5 % | **79 %** |

- **Pour les clients en retard de 2 mois ou plus, le levier est du côté de la banque** : 52 % ont un plan qui tient, à condition d'étaler le rattrapage.
- **Les clients qui paient tout ou n'utilisent pas leur carte** n'ont presque jamais de plan : il n'y a pas de comportement à corriger. Leur envoyer un conseil n'aurait pas de sens.

**Équité du recours.** La part sans plan est de 45 % chez les femmes et 40 % chez les hommes, et de 42 à 44 % selon l'âge. L'écart entre sexes (4,4 points, erreur type 1,9) mérite un suivi.

## 4. Le conseil correspond-il à ce qui arrive aux vrais clients ?
On ne peut pas suivre les clients après septembre. On peut en revanche regarder ceux qui, **dans leur passé**, étaient en retard de 2 mois ou plus puis ont enchaîné k mois sans retard.

![Clients réels](figures/17_recours_clients_reels.png)

| Situation (test) | Clients | PD du modèle | Défaut observé |
|---|---|---|---|
| Encore en retard | 636 | 69,8 % | 69,0 % |
| 1 mois sans retard | 437 | 42,3 % | 40,7 % |
| 2 mois | 232 | 30,9 % | 27,2 % |
| 3 mois | 131 | 25,1 % | 22,9 % |
| 4 mois | 94 | 23,4 % | 18,1 % |
| 5 mois | 101 | 20,8 % | 12,9 % |

Le modèle est donc crédible sur ce chemin, et plutôt prudent. **Mais ce n'est pas une preuve d'effet causal** : ceux qui ont réussi à se remettre à jour étaient peut-être déjà plus solides que les autres.

## 5. La réponse envoyée au client
`python -m src.letter --id 898` écrit la réponse : trois motifs au plus (contributions SHAP regroupées par famille), le plan chiffré, et le droit de demander un réexamen. Exemple, pour ce client en retard de 2 mois :

> Plan possible : pendant 6 mois, payer à l'heure : 19 780 NT$ le premier mois, puis au plus 5 702 NT$ par mois ; vos achats habituels restent possibles. Risque estimé ensuite : 7 % (seuil : 15,5 %). Le premier versement dépasse ce que vous avez versé ces six derniers mois : contactez-nous pour étudier son étalement.

**Lien avec le droit marocain.** L'article 11 de la [loi 09-08](https://www.id4africa.com/main/files/Morocco_Loi_09_08.pdf) interdit en principe de fonder une décision produisant des effets juridiques sur le seul profil automatisé d'une personne. Il prévoit une exception pour la conclusion ou l'exécution d'un contrat, si la personne a pu présenter ses observations. D'où la dernière partie de la réponse. C'est une lecture de non-juriste : le texte devrait être validé par la conformité.

## 6. Limites
- Le plan dit comment **le score** réagirait, pas l'effet réel d'un remboursement sur le risque.
- Données de Taïwan, 2005 : la démarche se transpose, pas les montants.
- Le taux d'intérêt et la règle de rattrapage sont des hypothèses ; le revenu est inconnu.
- Le minimum exigé ici suppose que le client tient son plan chaque mois sans incident.
- Les 6 durées et 11 paiements forment une grille : un plan un peu moins cher peut exister entre deux points.
