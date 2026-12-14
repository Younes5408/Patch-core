# Reproduire LightShift-PatchCore

Les commandes se lancent à la racine d’un clone complet avec un environnement activé. Les analyses de tableaux et de scores n’exigent ni GPU ni images. Les données sous licence, les poids des réseaux et les jetons restent hors de Git. La version des expériences historiques est [a0c2433](https://github.com/Younes5408/Patch-core/tree/a0c2433). Les compléments sont identifiés séparément.

## Environnement

Pour la lecture des résultats et les tests CPU, utiliser `uv sync --group analysis` puis activer `.venv` ou préfixer chaque commande par `uv run --group analysis`. Les dépendances de développement sont déclarées dans `pyproject.toml`. Pour reproduire l’environnement local GPU, utiliser un autre environnement Python 3.11. La commande CUDA suppose le matériel et un pilote compatibles.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . pytest matplotlib nbclient nbformat ipykernel tifffile
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
python -m pytest -q
```

Pour EfficientAD-S, ajouter `python -m pip install "anomalib==2.1.0" lightning` dans l’environnement GPU. Ne pas exécuter ensuite `uv sync` dans cet environnement, les contraintes locales du dépôt sélectionnent PyTorch CPU. Le mode lent `python -m pytest -m slow` charge les réseaux. Préparer les poids de DINOv2 et les images de `bottle` pour éviter les tests ignorés.

## Contrôler les résultats sur un autre PC

Sur le premier PC, sauvegarder séparément les travaux locaux non suivis avant synchronisation, notamment le module AD 2, ses tests et la spécification modifiée. Ne pas écraser un fichier local non publié. Vérifier le contenu des différences et réconcilier les variantes. Dans un clone propre, exécuter `git switch main` et `git pull --ff-only`.

Vérifier les synthèses publiées sur CPU, sans modifier les fichiers du dépôt, avec `python -m lightshift.eval.verify_results results`. Cette vérification porte sur les scores image, les effectifs, les verdicts QR3 et QR4, les compléments et les latences. Elle ne recrée pas les cartes pixel.

Pour relancer les analyses séparément, utiliser les commandes suivantes.

```sh
python -m lightshift.eval.ad2_public summarize --results results
python -m lightshift.eval.efficientad_compare results --output data/verification/efficientad
python -m lightshift.eval.sp6_batchnorm_analysis results --output data/verification/batchnorm
python -m lightshift.eval.bank_confirmation results --output data/verification/b1
python -m lightshift.eval.sp5 results --output data/verification/sp5
```

Les commandes B1 et SP5 écrivent les synthèses dans `data/verification`. Les contrôles attendent 141 lignes AD 2, 288 lignes EfficientAD et 480 lignes pour les cinq méthodes du comparatif BatchNorm étendu, dont 384 historiques. B1 contient 720 couples et SP5 en contient 1 008, référence comprise. Les AUROC de SP5 et des comparateurs synthétiques sont en points de pourcentage. Dans les CSV AD 2, les AUROC sont des proportions. Les colonnes FPR et TPR de SP5 portent le suffixe `_b3_n20` pour indiquer la recalibration sur 20 normales cibles.

## SP1, SP2 et SP2b

Installer MVTec AD selon l’arborescence du [README](../README.md#données). La reproduction initiale concerne trois catégories, la phase B les quinze. Les commandes suivantes écrivent dans des dossiers neufs sous `data/repro`. Le réglage du seuil exclut les images de test.

```sh
python -m lightshift.run --config configs/vanilla_repro.yaml --run-dir data/repro/reproduction
python -m lightshift.run --config configs/pilot_validation.yaml --run-dir data/repro/pilote_validation
python -m lightshift.run --config configs/b0_validation.yaml --run-dir data/repro/b0
python -m lightshift.run --config configs/pilot.yaml --run-dir data/repro/pilote
python -m lightshift.eval.pilot_intervals data/repro/pilote data/repro/ic_wrn.csv
```

Pour DINOv2, placer le [code officiel](https://github.com/facebookresearch/dinov2) et le [poids ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) dans un dossier hors dépôt. La variable `LIGHTSHIFT_DINOV2` désigne le dossier contenant `dinov2/hub/backbones.py` et `dinov2_vits14_pretrain.pth`. Les compléments locaux emploient le commit Meta `7764ea0f912e53c92e82eb78a2a1631e92725fc8` et le poids de SHA-256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. La révision exacte des anciennes sessions Kaggle n’est pas attestée.

```sh
python -m lightshift.run --config configs/sp2b_dinov2.yaml --run-dir data/repro/dino_validation
python -m lightshift.run --config configs/pilot_dinov2.yaml --run-dir data/repro/pilote_dino
python -m lightshift.eval.pilot_intervals data/repro/pilote_dino data/repro/ic_dino.csv
```

La démo `notebooks/demonstration_eclairage.ipynb` utilise les résultats déjà publiés. Le notebook `notebooks/pilote_qr1_qr2.ipynb` accepte un autre dossier via `PILOT_RUN_DIR`.

## SP3 à SP5

Les YAML des graines complémentaires reprennent les configurations archivées avec un chemin de données local. Pour réexécuter une campagne complète, lancer le bloc Python suivant depuis la racine. Il conserve la structure attendue par les agrégateurs, y compris la réutilisation de SP3 comme référence WRN à la graine 0. Cette étape peut nécessiter plusieurs heures sur GPU.

```python
from pathlib import Path
import subprocess
import sys

root = Path("data/repro")
def execute(module, *args):
    subprocess.run([sys.executable, "-m", "lightshift." + module, *map(str, args)], check=True)

def campaign(name):
    directory = root / (name + "_kaggle_v1") / "results" / name
    execute("run", "--config", f"configs/{name}.yaml", "--run-dir", directory)
    return directory

for seed in range(3):
    wrn = f"sp5_wrn50_s{seed}" if seed else "sp3_wrn"
    dino = f"sp5_dinov2_vits14_s{seed}"
    b1 = f"sp4_wrn_b1_s{seed}" if seed else "sp4_wrn"
    for name in (wrn, dino):
        suffix = name + "_kaggle_v1" if name == "sp3_wrn" else name
        execute("eval.sp3", campaign(name), root / ("analyse_" + suffix))
    baseline = root / (wrn + "_kaggle_v1") / "results" / wrn
    execute("eval.bank", baseline, campaign(b1),
            root / ("analyse_" + (b1 if seed else b1 + "_kaggle_v1")))
execute("eval.bank_confirmation", root)
execute("eval.sp5", root)
```

Le journal inclut les paramètres résolus, les versions, l’état Git quand il est accessible et, pour les nouveaux lancements, une empreinte SHA-256 du paquet Python. Relancer avec le même dossier reprend les catégories achevées si la configuration est identique. Pour une nouvelle version du code, utiliser un nouveau dossier.

## SP6 et SP7

- [BatchNorm historique et banque appariée](reproduction-batchnorm.md). Les 20 normales utilisées pour l’adaptation sont retirées de la calibration.
- [MVTec AD 2 public et préparation du format privé](reproduction-ad2.md). Le protocole public et la vérification du format privé sont deux opérations distinctes.
- [Ablations et QR6](protocole-complements.md). Chaque expérience utilise ses propres témoins et ne remplace pas la confirmation à trois graines.

EfficientAD utilise les six catégories `bottle`, `carpet`, `capsule`, `cable`, `leather` et `wood`. Exécuter une fois par catégorie en adaptant le nom à chaque endroit. À la première exécution, anomalib requiert l’enseignant et Imagenette. Les dossiers locaux `pre_trained` et `datasets` sont exclus de Git.

```sh
python -m lightshift.eval.efficientad data/mvtec_ad bottle 70000 data/repro/efficientad_sp6/bottle --maps-dir data/repro/maps/bottle
python -m lightshift.eval.efficientad_compare data/repro
```

La seconde commande attend les six sorties et la référence SP3. L’option facultative `--maps-dir` écrit la première carte de chaque type de pièce sous chaque condition dans un dossier neuf, avec le même identifiant d’une condition à l’autre. Les cartes sont des tableaux NumPy compressés. Leur maximum doit retrouver le score image. Les essais historiques ne contiennent ni ces cartes ni les poids finaux. Les scores seuls ne permettent pas de reconstruire les cartes.

Le banc QR5 doit être exécuté sans autre charge GPU pour interpréter ses latences. Les résultats dépendent du matériel et des caches. Le calcul historique s’obtient sans option. L’option `--alignments` ajoute B2-a et B2-c avec une réserve disjointe de 20 normales pour l’adaptation, les mêmes 20 normales de seuil que le témoin et un temps d’adaptation mesuré séparément.

```sh
python -m lightshift.eval.cost data/mvtec_ad data/repro/cout --alignments
```

Les contrôles réalisés sur le poste de calcul ne remplacent pas une réplication indépendante par un tiers.
