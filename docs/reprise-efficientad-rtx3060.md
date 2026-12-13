# Reprendre SP6 sur la RTX 3060

Les six entraînements EfficientAD-S sont terminés à 70 000 étapes, graine 0. La RTX 3060 Ti locale a traité `wood`, `leather` et `capsule`. Kaggle a traité `bottle`, `carpet` et `cable`. La [comparaison finale](../results/analyse_efficientad_sp6/) et les [huit catégories publiques de MVTec AD 2](../results/analyse_mvtec_ad2_public/) sont disponibles.

## Récupérer et vérifier les résultats

Dans un clone propre, exécuter `git pull --ff-only` sur `main`. Pour vérifier les scores sans GPU, suivre le [guide de reproduction](reproduction.md) et lancer `python -m lightshift.eval.verify_results results`. Les chemins ci-dessous correspondent à GitHub.

| Catégorie | Scores par image | Configuration et identifiants du découpage |
|---|---|---|
| `bottle` | [scores.parquet](../results/efficientad_sp6/bottle/results/bottle/scores.parquet) | [config.json](../results/efficientad_sp6/bottle/results/bottle/config.json) |
| `cable` | [scores.parquet](../results/efficientad_sp6/cable/results/cable/scores.parquet) | [config.json](../results/efficientad_sp6/cable/results/cable/config.json) |
| `carpet` | [scores.parquet](../results/efficientad_sp6/carpet/results/carpet/scores.parquet) | [config.json](../results/efficientad_sp6/carpet/results/carpet/config.json) |
| `wood` | [scores.parquet](../results/efficientad_sp6/wood/scores.parquet) | [config.json](../results/efficientad_sp6/wood/config.json) |
| `capsule` | [scores.parquet](../results/efficientad_sp6/capsule/scores.parquet) | [config.json](../results/efficientad_sp6/capsule/config.json) |
| `leather` | [scores.parquet](../results/efficientad_sp6/leather/scores.parquet) | [config.json](../results/efficientad_sp6/leather/config.json) |

## Reproduire uniquement wood si nécessaire

Conserver les fichiers publiés et écrire dans un dossier neuf. L'environnement GPU et les dépendances sont détaillés dans le [guide](reproduction.md). Remplacer le chemin des données par le répertoire contenant `wood/train/good`, `wood/test` et `wood/ground_truth`. La première exécution nécessite aussi le modèle enseignant et Imagenette.

```powershell
python -m lightshift.eval.efficientad "D:\datasets\mvtec_ad" wood 70000 data/repro/efficientad_sp6/wood --maps-dir data/repro/maps/wood
```

Le module ne sauvegarde aucun point de reprise en cours d’entraînement. Les sorties historiques de `wood` contiennent 1 664 scores de calibration et de test, sur 16 conditions. Les cartes sont facultatives et restent locales. Le modèle entraîné et les cartes de la campagne d’origine ne figurent pas dans le dépôt.
