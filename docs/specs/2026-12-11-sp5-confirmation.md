# SP5 — Confirmation sur trois graines

Périmètre confirmé le 11 décembre : WideResNet sur les 15 catégories et DINOv2 sur un sous-ensemble de six. Graines 0, 1, 2. Réutiliser SP3 pour WideResNet à la graine 0. Les banques et réserves sont reconstruites pour les autres graines, avec les mêmes images de test dans chaque comparaison.

Sous-ensemble fixé avant les runs SP5 : bottle, carpet, capsule (trois catégories de développement), cable, leather et wood. Les trois dernières couvrent un objet structuré et deux textures présentant une dérive de calibration dès la référence. Le sous-ensemble est intentionnel, ses statistiques portent sur ces six catégories.

Le bras DINOv2 réduit conserve vanilla et B2-b, puis évalue B3 sur chacune des deux banques. B2-b a la meilleure récupération médiane WRN en SP3 (80,37 %) et demande uniquement les statistiques de l'image à inspecter. La sélection repose sur WRN et doit être évaluée sur DINOv2. Le comparateur inter-backbone est limité aux six catégories communes.

Présenter pour chaque graine les résultats par catégorie et par éclairage, puis les différences appariées sur les mêmes images. Inclure le FPR et le TPR à côté de l'AUROC. Distinguer la variance entre graines de l'incertitude du test. Les ablations de couches et de fraction de coreset et la comparaison B1 issue de SP4 complètent la confirmation principale.
