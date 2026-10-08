# Valeurs de référence de PatchCore sur MVTec AD

Source : Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022
(arXiv 2106.08265), annexe, tableaux S1 (AUROC image), S2 (AUROC pixel) et S3 (PRO).
Configuration : WideResNet-50, images 224 × 224, coreset à 10 % (« PatchCore-10 »).
Relevé le 2026-10-07 sur la version ar5iv de l'article ; les moyennes recoupent les tableaux 1 à 3
du corps de l'article (99,0 / 98,1 / 93,5).

| Catégorie | AUROC image | AUROC pixel | PRO |
|---|---|---|---|
| bottle | 100 | 98,6 | 96,1 |
| cable | 99,4 | 98,5 | 92,6 |
| capsule | 97,8 | 98,9 | 95,5 |
| carpet | 98,7 | 99,1 | 96,6 |
| grid | 97,9 | 98,7 | 95,9 |
| hazelnut | 100 | 98,7 | 93,9 |
| leather | 100 | 99,3 | 98,9 |
| metal_nut | 100 | 98,4 | 91,3 |
| pill | 96,0 | 97,6 | 94,1 |
| screw | 97,0 | 99,4 | 97,9 |
| tile | 98,9 | 95,9 | 87,4 |
| toothbrush | 99,7 | 98,7 | 91,4 |
| transistor | 100 | 96,4 | 83,5 |
| wood | 99,0 | 95,1 | 89,6 |
| zipper | 99,5 | 98,9 | 97,1 |
| **Moyenne** | **99,0** | **98,1** | **93,5** |

Le dépôt officiel (`amazon-science/patchcore-inspection`) annonce pour la même configuration
des moyennes de 99,2 / 98,1 / 94,4.

Catégories du GO/NO-GO 1 : `bottle`, `carpet`, `capsule`.
