# SP5 — Confirmation sur trois graines

> Note du 14 décembre 2026. Ce document décrit le protocole initial. Le commit `8deef26` est postérieur au début des exécutions. La mention « fixé avant » ci-dessous n’est donc pas vérifiable à partir de Git. Voir [la chronologie](../hypotheses.md).

Périmètre confirmé le 11 décembre : WideResNet sur les 15 catégories et DINOv2 sur un sous-ensemble de six. Graines 0, 1, 2. Réutiliser SP3 pour WideResNet à la graine 0. Les banques et réserves sont reconstruites pour les autres graines, avec les mêmes images de test dans chaque comparaison.

Sous-ensemble fixé avant les runs SP5 : bottle, carpet, capsule (trois catégories de développement), cable, leather et wood. Les trois dernières couvrent un objet structuré et deux textures présentant une dérive de calibration dès la référence. Le sous-ensemble est intentionnel, ses statistiques portent sur ces six catégories.

Le bras DINOv2 réduit conserve vanilla et B2-b, puis évalue B3 sur chacune des deux banques. B2-b a la meilleure récupération médiane WRN en SP3 (80,37 %) et demande uniquement les statistiques de l'image à inspecter. La sélection repose sur WRN et doit être évaluée sur DINOv2. Le comparateur inter-backbone est limité aux six catégories communes.

Présenter pour chaque graine les résultats par catégorie et par éclairage, puis les différences appariées sur les mêmes images. Inclure le FPR et le TPR à côté de l'AUROC. Distinguer la variance entre graines de l'incertitude du test. Les ablations de couches et de fraction de coreset et la comparaison B1 issue de SP4 complètent la confirmation principale.

## Reproduire la confirmation principale

Exécuter `python -m lightshift.eval.sp5 results` après les analyses des cinq sessions. Le programme inclut la graine 0 de WideResNet issue de SP3 et contrôle les identifiants et les étiquettes des images avant de comparer les méthodes. Les mêmes identifiants de base sont requis entre graines. Le tirage des paramètres spatiaux de l’éclairage peut varier avec la graine.

Dans `results/analyse_sp5_confirmation`, le détail par catégorie et éclairage contient les AUROC de vanilla et de B2-b, leur différence en points et son intervalle percentile à 95 % sur 1 000 rééchantillonnages stratifiés appariés. Pour chaque tirage, une image sélectionnée intervient dans les deux méthodes. Les FPR et TPR sont des proportions, au seuil B3 ajusté sur 20 normales cibles pour un risque nominal de 10 %. Les taux agrègent les tirages de calibration définis dans SP3.

Le tableau par graine donne un poids égal à chacune des 15 conditions perturbées et à chaque catégorie du périmètre indiqué. Le tableau des écarts types mesure la dispersion de ces moyennes sur trois graines (dénominateur 2). Les intervalles bootstrap du détail décrivent, eux, l’incertitude liée aux images de test à graine fixée. Utiliser le périmètre `six_communes` pour comparer les deux backbones.

Depuis le 14 décembre, les trois CSV explicitent la calibration. Les quatre colonnes `fpr_vanilla`, `fpr_b2b`, `tpr_vanilla` et `tpr_b2b` portent désormais le suffixe `_b3_n20`. Les valeurs sont inchangées. Pour les taux au seuil source, filtrer `n_b3 == 0` dans les fichiers `calibration_0.1.csv` de chaque expérience.
