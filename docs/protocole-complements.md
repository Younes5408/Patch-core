# Expériences complémentaires après l’audit

Ces expériences complètent les analyses SP3 à SP6. Elles portent sur la détection à l’échelle de l’image. Elles n’interviennent ni dans la sélection de B2-b ni dans les résultats historiques à trois graines. Les conditions, budgets et critères détaillés ici ont été fixés pour ces compléments après lecture des premiers résultats. Les conclusions restent exploratoires.

## Recalculer les comparaisons depuis les scores

Depuis la racine du dépôt, utiliser l’environnement Python du projet avec PyTorch, torchvision, pandas, pyarrow et scikit-learn. Chaque mode écrit un dossier distinct. Pour vérifier un ou plusieurs dossiers existants, par exemple celui de QR6, exécuter la commande suivante.

```bash
python -m lightshift.eval.complements_summary results/complements/qr6_s0 --check-only
```

Cette commande n’utilise ni images ni GPU. Elle vérifie l’empreinte SHA-256 de chaque table de scores, les identifiants et rôles, les classes, les conditions, la couverture des méthodes et la séparation des ensembles. Elle recalcule les métriques depuis les scores et les confronte aux tableaux par catégorie. Sans `--check-only`, elle écrit aussi `comparison.csv` et `summary.csv` à la racine du dossier, pour **toutes les catégories terminées**. Pour B0, elle ajoute `hb0.csv` selon la règle du pilote.

Les AUROC et leurs écarts sont en points de pourcentage. Les FPR, rappels (TPR), F1 et ratios de récupération sont des proportions. Sauf indication contraire, une moyenne donne le même poids à chaque couple catégorie et condition hors référence. Le nombre de catégories vérifiées est imprimé à l’exécution. Les catégories de développement `bottle`, `carpet` et `capsule` sont reprises en priorité. Elles ne représentent pas les quinze catégories de MVTec AD.

## Relancer l’extraction

Placer les images de MVTec AD dans `data/mvtec_ad/<catégorie>/` selon le README. Le programme réclame CUDA par défaut et accepte `--device cpu` pour un contrôle local. Utiliser les poids WRN-50-2 ImageNet-1K V1 de torchvision. Pour DINOv2, définir `LIGHTSHIFT_DINOV2` vers une copie du [code officiel](https://github.com/facebookresearch/dinov2) contenant `dinov2/hub/backbones.py` et le fichier `dinov2_vits14_pretrain.pth` à la racine. Les empreintes des poids de ce poste sont les suivantes.

| Fichier | SHA-256 |
|---|---|
| `wide_resnet50_2-95faca4d.pth` | `95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8` |
| `dinov2_vits14_pretrain.pth` | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |

Exemples de relance à la graine 0. Choisir un dossier de sortie distinct des résultats publiés pour conserver les deux exécutions. Adapter la liste des catégories au périmètre voulu. Les commandes illustrent les modes disponibles. L’existence d’une mesure se vérifie dans le manifeste de la catégorie concernée.

```bash
python -m lightshift.eval.complements data/mvtec_ad work/complements --qr6-only --batch-size 4 --categories bottle carpet capsule
python -m lightshift.eval.complements data/mvtec_ad work/complements --severity2-only --batch-size 4 --categories bottle carpet capsule
python -m lightshift.eval.complements data/mvtec_ad work/complements --dino --severity2-only --batch-size 4 --categories bottle carpet capsule
python -m lightshift.eval.complements data/mvtec_ad work/complements --dino-b0 --batch-size 4 --categories bottle carpet capsule
```

Le mode `--severity2-only` sélectionne la référence et les cinq niveaux intermédiaires définis dans `lightshift/data/shifts.py` (gamma 2, luminosité 1,5, contraste 0,5, température 0,2 et ombrage 0,5). L’enlever pour évaluer l’ensemble des 16 conditions de test dans un autre dossier. Les modes QR6 et B0 conservent leur propre grille. Pour ajouter une graine, passer `--seed 1` ou `--seed 2`. Chaque graine produit une sortie différente.

| Mode | Dossier à la graine 0 | Contenu attendu par catégorie |
|---|---|---|
| QR6 | `qr6_s0` | 5 lignes, chacune compare la base et B2-b avec deux seuils |
| WRN, sévérité 2 | `ablation_severity2_s0` | 6 conditions et 12 variantes, soit 72 lignes |
| DINOv2, sévérité 2 | `dino_severity2_s0` | 6 conditions et 4 variantes, soit 24 lignes |
| DINOv2, B0 | `dino_b0_s0` | 11 conditions de validation et 2 variantes, soit 22 lignes |
| WRN, pièces cibles | `target_bank_s0` | 16 conditions et 6 variantes, soit 96 lignes |

Chaque catégorie contient `scores.parquet`, `comparison.csv` et `config.json`. Le manifeste final consigne la graine, la taille des lots, le matériel, les identifiants de la banque, de calibration et de test et l’empreinte des scores. Une relance avec les mêmes arguments réutilise les catégories dont le manifeste et les scores concordent. Une catégorie interrompue avant la création du manifeste est recalculée. En cas de relances séparées, reconstruire la synthèse à partir de tous les manifestes avec `complements_summary`. Les changements de matériel et de taille des lots peuvent modifier certaines sélections de centres. Chaque variante est donc comparée à la référence de sa propre exécution.

## QR6, flou et perspective

Le découpage suit SP3. Les normales d’entraînement hors réserve forment deux banques à 10 %, l’une sans correction, l’autre avec normalisation B2-b sur la banque et les images évaluées. On applique la même transformation à une image donnée pour toutes les méthodes.

- Le flou gaussien a pour écart-type 1,5 ou 3 pixels à la résolution 224. Le noyau a pour rayon l’arrondi supérieur de trois écarts-types.
- La perspective contracte un bord du carré de 5 % ou 10 % de la largeur de l’image de chaque côté. Le bord opposé conserve sa longueur. L’axe et le signe sont déterminés par une graine dérivée de l’image et de la condition. Le rééchantillonnage est bilinéaire, avec réflexion aux bords. La direction peut varier entre niveaux.
- Le seuil source est conforme à risque nominal 0,10, sur les normales de réserve en référence. B3 recalcule ce seuil sur 20 normales de réserve de la condition cible, sans recouvrement avec le test. Les taux sont moyennés sur 100 tirages, avec le générateur de calibration de SP3 initialisé à 0.

La perte est l’AUROC de la base en référence moins son AUROC sous la perturbation. Le gain est l’AUROC de B2-b moins celle de la base sous cette même perturbation. Le ratio de récupération divise le gain par la perte, sur les couples où la perte dépasse un point. Une valeur négative indique une aggravation. La médiane est calculée par famille, en indiquant le nombre de couples admissibles. La prédiction QR6 est une récupération inférieure à 25 %. B3 modifie les décisions sans modifier le classement. L’effet propre du seuil se lit dans les colonnes FPR, TPR et F1, distinctes pour le seuil source et B3.

## Ablations WRN

Le découpage est identique entre variantes. Un seuil source conforme est ajusté à risque nominal 0,10 sur la même réserve saine en lumière régulière pour chaque variante. Les gains restent appariés par catégorie et éclairage.

- Couches seules `layer2`, `layer3` et combinaison `vanilla`. Le taux de sélection est fixé à 10 %. La grille de la première couche retenue détermine le nombre de positions. Avec `layer3` seule, le budget absolu est donc plus petit (14 × 14 contre 28 × 28). L’effet mesuré combine la représentation, la résolution et le budget.
- Coreset de 1 %, 10 % ou 25 % sur les deux couches, avec et sans B1. Pour B1, les deux vues par image sont intercalées et la fraction est divisée par deux. L’égalité du nombre de vecteurs avec la base de même budget est contrôlée. Un seul parcours glouton à 25 % suffit car la sélection des centres précédents ne dépend pas de la taille finale. Un test compare ces préfixes avec trois sélections indépendantes.
- Augmentation B1 par famille. À 10 %, la seconde vue est tirée de façon déterministe parmi les deux niveaux de validation d’une seule famille. Les quatre familles de SP4 sont traitées séparément. L’ombrage reste absent de la banque. La banque B1 réunissant les quatre familles sert aussi de comparateur.

Les écarts de `b1_1pct` et `b1_25pct` utilisent la base au même budget. Les autres écarts utilisent la base à 10 %. La colonne `baseline` précise le témoin de chaque ligne.

Le dossier `ablation_severity2_s0` contient bottle et capsule, calculées sur RTX 3060 Ti. Le dossier `ablation_severity2_t4_s0` contient les six catégories de SP5 pour DINOv2, toutes calculées sur Tesla T4 avec le même protocole, soit 432 lignes. Les empreintes des sorties Kaggle figurent dans `manifest_kaggle.json` (cable, carpet, leather et wood) et `manifest_kaggle_bottle_capsule.json`. Ne pas mélanger les deux dossiers dans une même moyenne.

## Pièces cibles dans la banque et B1 + B2-b

Le mode `--target-bank` applique la règle du 26 décembre 2026 de [`hypotheses.md`](hypotheses.md). Le dossier `target_bank_s0` contient six catégories, la référence et 15 conditions de test, et six variantes, soit 576 lignes. `python -m lightshift.eval.target_bank <dossier>` recalcule `verdicts.csv` et `b3.csv` à partir des scores. `target_share.csv` donne, par condition, la part des vecteurs de la banque issus des pièces cibles. Les empreintes de la sortie Kaggle figurent dans `manifest_kaggle.json`.

## Compléments DINOv2 ViT-S/14

La grille est de 32 × 32 jetons pour une entrée de 448 pixels. La banque conserve 10 % des positions de référence. La variante B1 applique les mêmes deux vues et le même budget que SP4.

- Le mode `--dino-b0` traite les dix conditions de validation et la référence. Le monde gris puis CLAHE sont appliqués avant la normalisation ImageNet à la banque et à toutes les images de calibration et de test. Les deux variantes utilisent la réserve complète. La règle H-B0 porte sur la médiane de récupération, pour les pertes de plus d’un point, avec une cible d’au moins 50 % sur les familles globales et de moins de 25 % sur l’ombrage.
- Le mode `--dino` compare la base, B1, B2-a et B2-c. Les deux alignements utilisent le même tirage de 20 normales cibles (tirage 0 de SP3), en référence comme sous perturbation. B2-a aligne les moments par canal et B2-c les covariances régularisées. La banque de ces deux variantes est celle de la base. Les 20 images d’adaptation sont exclues des scores des quatre variantes. Chaque méthode calibre son seuil source sur les mêmes 30 normales restantes pour les six catégories de SP5, en lumière de référence, à risque nominal 0,10. Aucune adaptation n’utilise les étiquettes du test.

Ces protocoles utilisent des budgets et des grilles distincts. Les taux au seuil source de cette ablation DINOv2 ne sont pas directement comparables à ceux de SP5, qui utilisait B3.
