# Comparaison BatchNorm sur les six catégories de SP6

## Question et protocole

Une banque de référence extraite avec les statistiques ImageNet peut être difficile à comparer à des requêtes traitées avec les statistiques de 20 pièces saines de la catégorie étudiée. Le contrôle du 14 décembre 2026 mesure cet effet en changeant uniquement les statistiques utilisées lors de la construction de la banque. Cette analyse fait suite à l'audit de la première expérience.

| Opération | Variante historique `batchnorm` | Contrôle `batchnorm_matched` |
|---|---|---|
| Statistiques pour construire la banque | Valeurs préentraînées sur ImageNet | 20 normales de la réserve sous l'éclairage de référence |
| Statistiques pour chaque requête | 20 normales sous l'éclairage courant | Les mêmes 20 normales sous l'éclairage courant |
| Seuil par catégorie | 30 autres normales en référence | Les mêmes 30 normales en référence |

Chaque variante emploie le même WideResNet-50-2 gelé, les mêmes couches et images de banque, un coreset de 10 % et la graine 0. Les 20 identifiants proviennent du tirage 0 de B2-a à budget 20 dans SP3. Seul l'éclairage de ces 20 pièces varie. Pour chaque estimation, PyTorch remplace les statistiques BatchNorm en une passe avec un lot de 20 et un momentum de 1. Les images à évaluer passent ensuite en mode évaluation. À la sortie du contexte, les valeurs précédentes sont restaurées.

En référence, la banque du contrôle et ses requêtes utilisent ainsi les mêmes statistiques. Pour les 15 perturbations, chaque banque reste fixe et les statistiques des requêtes changent. La méthode nécessite des normales cibles et ne doit pas être présentée comme une solution sans données d'adaptation. Elle s'inspire du [principe d'adaptation des statistiques internes de Schneider et al.](https://proceedings.neurips.cc/paper_files/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html). La comparaison concerne ce montage précis avec PatchCore.

Les 30 pièces de calibration sont distinctes des 20 pièces d'adaptation, de l'entraînement de la banque et du test. Pour chaque méthode, le seuil source est le 28e score croissant parmi ces 30 normales, pour un risque nominal de 10 %. Un score strictement supérieur au seuil déclenche une alarme. Les autres conditions gardent le seuil fixé en référence.

## Recalculer les tableaux sans réextraction

Depuis la racine du dépôt, utiliser un environnement Python 3.11 ou plus récent avec les dépendances du projet. La commande suivante utilise les sorties publiées et ne charge pas les poids du réseau.

```sh
python -m lightshift.eval.sp6_batchnorm_analysis results
```

Les entrées attendues dans `results/` sont les scores, tirages et tailles de banques de `sp3_wrn_kaggle_v1`, les six dossiers historiques `sp6_batchnorm_<catégorie>`, leur analyse `analyse_batchnorm_sp6/comparaison.csv` et les dossiers `sp6_batchnorm_matched/<catégorie>`. L'analyse contrôle la concordance des identifiants, des rôles, des étiquettes, des budgets et des conditions. Elle recalcule les 384 lignes historiques, puis les compare au tableau publié avant de produire les sorties.

Le répertoire `results/analyse_batchnorm_matched_sp6/` contient trois fichiers.

- `comparaison.csv` rassemble 480 lignes, soit six catégories, seize conditions et cinq méthodes. Il indique le seuil, l'AUROC en pourcentage, les écarts à la référence vanilla en points, les taux et les effectifs. Les bornes de l'écart sont les percentiles 2,5 et 97,5 de 1 000 rééchantillonnages stratifiés appariés à l'intérieur d'une catégorie et d'un éclairage.
- `moyennes.csv` sépare la référence des perturbations. Les colonnes `auroc`, `fpr` et `tpr` donnent le même poids à chaque couple catégorie-éclairage. Les colonnes `pooled_*` utilisent la somme des effectifs. Les taux sont des proportions. Les mêmes pièces sont observées à plusieurs éclairages.
- `effet_banque.csv` donne les écarts en points du contrôle moins la variante historique. Les intervalles à 95 % proviennent de 1 000 tirages stratifiés par catégorie et par classe, graine 0. Les identifiants tirés sont identiques pour les deux variantes et tous les éclairages d'une pièce. Les six catégories et les seuils restent fixes. Ces intervalles mesurent la variabilité liée aux pièces de test, sans couvrir celle du choix des normales d'adaptation, des seuils ou de la graine du coreset.

## Refaire l'extraction

Placer les catégories `bottle`, `carpet`, `capsule`, `cable`, `leather` et `wood` sous `data/mvtec_ad/` dans l'arborescence officielle. Utiliser un environnement PyTorch compatible CUDA pour accélérer cette étape. À défaut, le module choisit le CPU. Lors du premier lancement, torchvision a besoin des poids WideResNet-50-2 ImageNet V1 ou d'un accès à leur téléchargement.

Les commandes ci-dessous conservent les sorties publiées et écrivent dans un dossier séparé.

```sh
python -m lightshift.eval.sp6_batchnorm data/mvtec_ad tmp/bn-reproduction --matched
python -m lightshift.eval.sp6_batchnorm_analysis results --matched-root tmp/bn-reproduction --output tmp/bn-analyse
```

L'option `--category bottle` limite l'extraction à une catégorie. Chaque dossier complet contient `scores.parquet` et `config.json`. La configuration conserve les identifiants de découpage, le matériel, la version de PyTorch, le nombre de vecteurs et l'empreinte SHA-256 du module d'extraction après normalisation des fins de ligne. Une relance ignore les dossiers déjà complets. Choisir un nouveau répertoire si les données, le code ou l'environnement ont changé. L'analyse agrégée attend les six catégories.

Pour reproduire une catégorie du protocole historique équivalent au pilote, omettre `--matched` et indiquer un fichier Parquet de destination dans un dossier existant.

```sh
python -m lightshift.eval.sp6_batchnorm data/mvtec_ad bottle-historique.parquet --category bottle
python -m pytest -q tests/test_sp6_batchnorm.py tests/test_sp5_confirmation.py
```

Les tests utilisent un extracteur simulé sur CPU. Ils contrôlent le changement de statistiques pour la banque, leur restauration en cas d'erreur, l'absence de fuite, l'appariement, le seuil et l'agrégation.
