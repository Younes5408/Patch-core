# Reprendre SP6 sur la RTX 3060

Le second PC prend en charge **`wood` uniquement** sur MVTec AD. Cette catégorie a été retirée de la file Kaggle le 13 décembre 2026. Le premier PC a déjà récupéré les scores de `bottle` et `carpet`, soumis `capsule` et `cable`, et conserve `leather` dans sa file. Il assure la comparaison finale des six catégories puis la validation sous éclairage réel sur MVTec AD 2.

## Résultats disponibles sur GitHub

Après `git pull --ff-only`, les trois entraînements terminés sont disponibles directement dans le dépôt.

| Catégorie | Scores par image | Configuration et identifiants du découpage |
|---|---|---|
| `bottle` | [scores.parquet](../results/efficientad_sp6/bottle/results/bottle/scores.parquet) | [config.json](../results/efficientad_sp6/bottle/results/bottle/config.json) |
| `carpet` | [scores.parquet](../results/efficientad_sp6/carpet/results/carpet/scores.parquet) | [config.json](../results/efficientad_sp6/carpet/results/carpet/config.json) |
| `wood` | [scores.parquet](../results/efficientad_sp6/wood/scores.parquet) | [config.json](../results/efficientad_sp6/wood/config.json) |

Au moment de cette publication, le 13 décembre 2026, Kaggle exécutait [`cable`](https://www.kaggle.com/code/younes5408/lightshift-eff70k-cable) et gardait [`capsule`](https://www.kaggle.com/code/younes5408/lightshift-eff70k-capsule) en attente. Le premier PC suit ces deux sessions. Le second PC a terminé les 70 000 étapes de `wood` sur RTX 3060 Ti et publié ses sorties. Le transfert est terminé.

## Préparer le second PC

Depuis la racine du dépôt à jour sur `main`, vérifier d’abord si `results/efficientad_sp6/wood` contient déjà les deux sorties valides décrites ci-dessous. Dans ce cas, passer directement au transfert.

1. Utiliser Python 3.11 et un environnement virtuel dédié. Le `uv sync` par défaut de ce dépôt sélectionne PyTorch CPU. Installer PyTorch et torchvision avec CUDA, dans des versions compatibles avec le pilote NVIDIA du PC. Les premières sessions Kaggle ont utilisé torch 2.11.0+cu130.
2. Dans cet environnement activé, exécuter `python -m pip install -e . "anomalib[clip]==2.1.0"`. Vérifier le GPU **après** l’installation avec `python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"`.
3. Fournir le jeu **MVTec AD** avec les dossiers `wood/train/good`, `wood/test` et `wood/ground_truth`. Le premier lancement a aussi besoin d’un accès internet pour les poids du modèle enseignant et les images auxiliaires Imagenette.

## Exécuter les 70 000 étapes

Remplacer le chemin d’exemple par le dossier qui **contient** `wood`. Depuis la racine du dépôt, lancer une seule fois dans PowerShell et garder le PC éveillé.

```powershell
python -m lightshift.eval.efficientad "D:\datasets\mvtec_ad" wood 70000 results/efficientad_sp6/wood
```

Le module utilise EfficientAD-S, la graine 0 et le même découpage que Kaggle. Il affiche la perte toutes les 1 000 étapes. Chronométrer deux affichages successifs après l’échauffement pour estimer le temps restant. Les scores sont écrits après l’évaluation. Le script ne sauvegarde aucun point de reprise en cours d’entraînement.

## Rendre les sorties au premier PC

Vérifier que `config.json` indique `wood`, 70 000 étapes, la graine 0 et la RTX 3060. Vérifier que `scores.parquet` contient des scores finis pour les rôles `calib` et `test`. Renvoyer **ces deux fichiers ensemble** au premier PC. Les copier d’abord dans un dossier temporaire, puis déplacer le dossier complet vers `results/efficientad_sp6/wood` pour que la surveillance y trouve des sorties complètes. Conserver une seule copie par catégorie sous `results/efficientad_sp6`.

Le premier PC recoupe les identifiants, les conditions et les scores des six catégories avec PatchCore, publie les résultats validés puis enchaîne avec MVTec AD 2. Le dépôt de code seul ne synchronise pas les sorties entre les deux PC.
