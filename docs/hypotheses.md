# Hypothèses consignées avant expérience

Ce fichier est écrit avant toute mesure sous décalage d'éclairage. La date du commit qui
l'introduit fait foi. Toute révision ultérieure s'ajoute en bas, datée, sans modifier le tableau.

Définitions : les 15 conditions décalées sont celles de `conditions_for("test")` ; la sévérité 2
est le deuxième paramètre de chaque famille ; le seuil source est le seuil conforme calculé sur la
réserve de calibration non décalée ; le seuil oracle est celui qui maximise le F1 sur le test.

| Question | Prédiction chiffrée | Réfutée si |
|---|---|---|
| QR1 | ρ de Spearman entre dérive de canal et AUROC image ≤ −0,7 (médiane sur les catégories), sur les 15 conditions décalées | ρ médian > −0,7 |
| QR2 | À sévérité 2 : chute médiane d'AUROC image < 5 points et chute médiane de F1 au seuil source > 20 points ; le seuil oracle récupère au moins la moitié de la chute de F1 | l'une des trois conditions est fausse |
| QR3 | B2 récupère au moins 50 % de la chute d'AUROC ; avec B3 (n = 20, α = 0,1), le FPR moyen sur 100 tirages de calibration est ≤ α + 0,02 | récupération < 50 %, ou FPR moyen > 0,12 |
| QR4 | À n = 20, B2-a atteint au moins 95 % du gain obtenu à n = 50 | gain à n = 20 < 95 % du gain à n = 50 |
| QR5 | Surcoût de latence d'inférence de B2 et B3 < 5 % ; à budget de coreset égal, le surcoût de B1 porte sur le temps de construction de la banque, pas sur la latence d'inférence | surcoût B2/B3 ≥ 5 %, ou latence d'inférence de B1 supérieure de plus de 5 % |
| QR6 | Sur flou et perspective, B2 + B3 récupère moins de 25 % de la chute | récupération ≥ 25 % |

Règle de B3 retenue : le seuil est le k-ième plus petit des n scores de calibration, avec
k = ⌈(n+1)(1−α)⌉ ; il n'est défini que si n ≥ 1/α − 1.

## Précisions du 2026-11-09, avant toute mesure sous décalage

Reprises mot pour mot de la section 4.3 de la spec du pilote
([`docs/specs/2026-11-09-sp2-pilote-design.md`](specs/2026-11-09-sp2-pilote-design.md)). Le tableau
ci-dessus n'est pas modifié.

- **QR1** : pour chaque catégorie, ρ de Spearman entre la dérive de la représentation `patch` et l'AUROC image, sur les 15 conditions décalées. Prédiction tenue si la médiane des 15 ρ est ≤ −0,7. Une catégorie dont l'AUROC est identique sous les 15 conditions (ρ indéfini) est exclue de la médiane et signalée. `layer2` et `layer3` sont rapportées à titre secondaire.
- **QR2**, à sévérité 2, sur les 75 couples (catégorie, famille) :
  - chute d'AUROC = AUROC(référence) − AUROC(condition), médiane < 5 points ;
  - chute de F1 au seuil source = F1(référence) − F1(condition), médiane > 20 points ;
  - part récupérée par le seuil oracle = (meilleur F1(condition) − F1 source(condition)) / chute de F1 au seuil source, médiane ≥ 0,5, calculée seulement sur les couples où la chute de F1 dépasse 1 point.

Critère de la phase A (section 3 de la même spec) : une dégradation nette apparaît si au moins une
famille, à sa sévérité de validation la plus forte, fait chuter le F1 au seuil source de plus de
10 points en médiane sur les 3 catégories de développement (`bottle`, `carpet`, `capsule`). Dans ce
cas, on passe à la phase B sans rien changer ; sinon, l'auteur décide de durcir les décalages (en
consignant les nouveaux paramètres ici, datés, avant la phase B) ou de mener l'étude de fiabilité.
