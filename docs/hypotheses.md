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
