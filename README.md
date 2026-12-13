# LightShift-PatchCore

Détection d'anomalies industrielles robuste aux changements d'éclairage, par alignement de statistiques de caractéristiques et recalibration conforme du seuil.

Le projet part de [PatchCore](https://arxiv.org/abs/2106.08265) (Roth et al., CVPR 2022) et pose une question précise : quand l'éclairage change, le modèle perd-il sa capacité à reconnaître les défauts, ou est-ce seulement son seuil de décision qui devient faux ?

## Démonstration locale

Depuis la racine du dépôt, avec Docker Desktop en mode conteneurs Linux et les quatre fichiers `data/demo/ombre0.json` à `ombre3.json` déjà préparés, lancer les deux services.

```powershell
docker compose up -d --wait
```

Ouvrir [LightShift](http://127.0.0.1:8000/). Choisir **Cassure nº 011**, puis passer de **Aucun** à **Fort**. Comparer les cercles blancs (maximum de chaque carte lissée) au contour annoté. LightShift retrouve la cassure malgré l'ombrage. Essayer aussi **Saine nº 012** sous fort ombrage pour illustrer une fausse alerte. Les images et les cartes sont précalculées. L'interface ne relance pas le modèle.

Dans **Expériences**, choisir un ombrage et cliquer sur **Comparer dans MLflow** pour ouvrir les deux méthodes côte à côte sur la catégorie bouteille. Le lien **MLflow** de l’en-tête ouvre les 120 exécutions importées dans `LightShift-SP5` (WideResNet-50, graine 0, 15 catégories, 4 éclairages, 2 méthodes). Le premier démarrage peut prendre quelques minutes. Les dates MLflow correspondent à l'import.

Dans [les résultats SP5](results/analyse_sp5_confirmation/comparaisons_appariees.csv) et dans MLflow, l'AUROC est en pourcentage, les taux de fausses alertes et de détection en proportions. Ces taux utilisent les tirages de calibration SP5. La galerie applique un seuil distinct par modèle et éclairage sur les 20 premières images de calibration.

### Préparer ou régénérer les cartes

Sur une nouvelle machine, suivre l'installation Python du projet et placer la catégorie `bottle` dans `data/mvtec_ad/bottle`. Avant le premier démarrage, exécuter la commande ci-dessous dans l'environnement du projet. Elle utilise le CPU et les poids WideResNet-50, téléchargés au premier usage si absents du cache. Les fichiers de données restent hors de Git.

```powershell
uv run python -m demo.export
```

Docker réutilise une même image MLflow pour les deux services. Les fichiers de la galerie et les résultats sont montés en lecture seule. [FastAPI](http://127.0.0.1:8000/docs) reste disponible si MLflow est arrêté. Utiliser `docker compose ps` pour consulter leur état et `docker compose down` pour arrêter la démo en conservant le volume de suivi. En cas de conflit de ports, définir `LIGHTSHIFT_PORT` ou `LIGHTSHIFT_MLFLOW_PORT` avant le lancement.

Pour tester les deux services en fonctionnement sous PowerShell, définir `$env:LIGHTSHIFT_DEMO_URL = "http://127.0.0.1:8000"`, puis lancer `python -m pytest tests/test_demo_api.py`. Sans cette variable, les contrôles HTTP sont ignorés.

## État d'avancement

**Au 13 décembre 2026, la confirmation principale SP5 est terminée et le premier pilote BatchNorm de SP6 a été évalué sur bouteille (`bottle`).** En moyenne sur les 15 conditions d’éclairage synthétique perturbées et sur les trois graines, B2-b améliore l’AUROC image de 3,21 points pour WideResNet sur 15 catégories et de 1,07 point pour DINOv2 sur les six catégories prévues. Sur ces mêmes six catégories, le gain de WideResNet est de 2,35 points. [Résultats par graine](results/analyse_sp5_confirmation/par_graine.csv)

| Élément | État |
|---|---|
| Données, décalages photométriques, découpages avec garde-fou anti-fuite | Fait |
| PatchCore vanilla réécrit, métriques image et pixel, journal de run avec reprise | Fait |
| Hypothèses consignées avant toute expérience | Fait ([`docs/hypotheses.md`](docs/hypotheses.md)) |
| Run de bout en bout sur `bottle`, en local sur CPU | Fait (voir [Résultats](#résultats)) |
| Reproduction sur `bottle`, `carpet` et `capsule` (GO/NO-GO 1) | Recoupement terminé. Cinq contrôles AUROC image/pixel sur six sont dans la tolérance. Le contrôle global échoue sur l’AUROC image de capsule. [Écarts par catégorie](results/anomalib_oracle/recoupement.csv) |
| Étude pilote QR1 et QR2 | Phases A et B exécutées. [Table de validation sur trois catégories](results/pilot_validation_20261116-091629/table_pilote.csv) · [Phase B WideResNet](results/analyse_phase_b_20261125/table_wrn.csv) · [Phase B DINOv2](results/analyse_phase_b_20261125/table_dino.csv) |
| SP2b (DINOv2 ViT-S/14) et B0 (monde gris + CLAHE) : `backbone`, `preprocess`, `lightshift/eval/compare.py` | Runs de validation (2026-11-22) : H-B tenue (DINOv2 retenu), H-B0 réfutée. Phase B : H-B confirmée (chute médiane d'AUROC 0,08 contre 0,47 ; FPR médian sous décalage 21 % contre 90 %) |
| SP3 et SP4 | Analyses de B2 et B3 sur WideResNet, puis de l’augmentation de banque B1. [Résultats SP3](results/analyse_sp3_wrn_kaggle_v1/) · [Résultats SP4](results/analyse_sp4_wrn_kaggle_v1/) |
| SP5 | Cinq sessions terminées, plus la graine 0 WideResNet réutilisée de SP3. Les 1 008 comparaisons catégorie × condition × graine × backbone incluent la référence. Les ablations de couches et de fraction de coreset restent ouvertes. [Protocole et reproduction](docs/specs/2026-12-11-sp5-confirmation.md) |
| SP6 et rapport | Pilote BatchNorm terminé sur `bottle`. [Comparaison par éclairage](results/sp6_batchnorm_bottle/comparaison.csv). EfficientAD, évaluation sur MVTec AD 2 et rapport final à réaliser. [Protocole SP6](docs/specs/2026-12-13-sp6-comparateurs.md) |

## Le problème

PatchCore compare les patchs d'une image de test à une banque mémoire de patchs d'images normales, décrits par un réseau pré-entraîné. Sur MVTec AD, il est presque saturé. Son point faible est le changement de distribution : en production, l'éclairage varie (lampes qui vieillissent, autre machine, autre poste).

Un changement d'éclairage translate et met à l'échelle les statistiques des canaux de caractéristiques. Les distances à la banque augmentent alors partout, y compris sur les zones saines : les scores montent globalement et le seuil appris devient faux.

Le projet sépare donc deux problèmes souvent confondus :

- **Classement** : les images défectueuses restent-elles mieux classées que les normales ? Mesuré par l'AUROC, indépendant du seuil.
- **Calibration** : le seuil choisi sous l'éclairage de référence reste-t-il valable ? Mesuré par le FPR et le F1 à seuil fixé.

**Hypothèse de travail** : une grande part de la dégradation est une dérive de calibration, donc corrigeable sans réentraîner de modèle. Si ce n'est pas le cas, l'analyse explique pourquoi, et l'étude diagnostique devient le livrable principal.

## Les méthodes évaluées

| Brique | Principe | Images normales cibles nécessaires |
|---|---|---|
| **B0** Prétraitement photométrique (ajout du 2026-11-22) | Normaliser chaque image avant le réseau : balance des blancs « monde gris », puis CLAHE sur la luminance. Témoin simple : si B0 suffit, les briques au niveau des caractéristiques ne sont pas justifiées | Aucune |
| **B1** Banque invariante | Construire la banque avec des augmentations photométriques, à budget de coreset constant | Aucune |
| **B2** Alignement de statistiques | Estimer les statistiques de la cible (B2-a), normaliser chaque image (B2-b) ou aligner les covariances (B2-c) | Aucune normale cible pour B2-b. Budgets testés jusqu’à 50 pour les variantes sur réserve |
| **B3** Seuil conforme | Calibrer le seuil sur n images normales de la nouvelle condition, avec une garantie marginale FPR ≤ α si les images sont échangeables | 5 à 50 |

Le seuil de B3 est le k-ième plus **petit** des n scores de calibration, avec k = ⌈(n+1)(1−α)⌉. Il n'existe que si n ≥ 1/α − 1. Le sujet écrit « plus grand », ce qui donnerait un seuil beaucoup trop bas ; la règle standard est retenue.

Les six questions de recherche et leurs prédictions chiffrées sont dans [`docs/hypotheses.md`](docs/hypotheses.md). La date du commit qui introduit ce fichier fait foi : il précède toute mesure sous décalage.

## Architecture

Le calcul est découpé en deux étages, pour que seule l'extraction demande un GPU.

```
Étage 1 (GPU Kaggle, ou CPU)
  images → décalage → prétraitement (B0) → WideResNet-50 → feature_transform (B2) → patchs → kNN contre la banque (B1)
         → scores image, cartes d'anomalie, métriques pixel

Étage 2 (CPU local, à partir de SP2)
  tables de scores → seuils (source, oracle, conforme) → métriques, statistiques, figures
```

Les cartes de caractéristiques sont calculées en mémoire. L’étage 1 conserve les scores et les métriques pixel. SP3 applique B2 aux représentations et SP4 utilise deux vues par image pour B1. La fraction retenue par vue est divisée par deux pour conserver le même nombre de vecteurs que vanilla.

```
lightshift/
  data/       index MVTec AD, chargement, découpages, décalages photométriques
  features/   WideResNet-50 gelé, extraction de layer2 et layer3
  patchcore/  agrégation de patchs, coreset, banque mémoire et scoring kNN
  eval/       métriques image et pixel
  pipeline.py construction de la banque et scoring sous une condition
  config.py   lecture et validation des configs YAML
  journal.py  dossier de run, reprise, synthèse
  run.py      ligne de commande
configs/      une config YAML par expérience
notebooks/    lanceurs Kaggle, sans logique métier
tests/        suite pytest, sans jeu de données
results/      un dossier par run
docs/         spec, plan, hypothèses, valeurs de référence
```

### PatchCore vanilla

| Paramètre | Valeur |
|---|---|
| Backbone | `wide_resnet50_2` de torchvision, poids `IMAGENET1K_V1`, gelé |
| Entrée | redimensionnement à 256, recadrage central à 224, normalisation ImageNet |
| Couches | layer2 et layer3, voisinage 3 × 3, fusion à 1024 dimensions |
| Coreset | k-centres glouton à 10 %, projection aléatoire à 128 dimensions |
| Score | plus proche voisin (k = 1) ; score image = maximum des scores de patch |
| Carte d'anomalie | suréchantillonnage bilinéaire à 224 × 224, lissage gaussien σ = 4 |

### Décalages photométriques

Ils s'appliquent après recadrage et avant normalisation. Chaque image reçoit une graine dérivée de la graine globale, de la condition et de son identifiant : le résultat ne dépend ni de l'ordre ni de la taille des lots.

| Famille | Transformation | Test (sévérités 1, 2, 3) | Validation |
|---|---|---|---|
| `gamma` | I^γ | 1,5 ; 2,0 ; 3,0 | 1,25 ; 2,5 |
| `brightness` | g · I | 1,25 ; 1,5 ; 2,0 | 1,35 ; 1,75 |
| `contrast` | m + c · (I − m) | 0,7 ; 0,5 ; 0,3 | 0,6 ; 0,4 |
| `color_temp` | gains (1 + t, 1, 1 − t) sur R, V, B | 0,1 ; 0,2 ; 0,3 | 0,15 ; 0,25 |
| `shading` | I · (1 − a · u), rampe de direction tirée par image | 0,3 ; 0,5 ; 0,7 | 0,4 ; 0,6 |

Ces paramètres sont définis dans `lightshift/data/shifts.py`. Chaque run consigne ceux qu'il applique, et une reprise est refusée s'ils ont changé.

### Découpages et anti-fuite

- **Banque** : images normales d'entraînement, moins la réserve.
- **Réserve de calibration** : `min(50, ⌊N_train / 3⌋)` images normales, tirées avec graine, jamais dans la banque.
- **Test** : le jeu de test officiel. Aucune de ces images ne sert à calibrer.
- **Reproduction** : réserve nulle, banque sur tout l'entraînement.

Le run s'interrompt si banque, calibration et test partagent une image.

## Installation

Il faut [uv](https://docs.astral.sh/uv/). L'environnement est isolé dans `.venv/`.

```bash
git clone https://github.com/Younes5408/Patch-core.git
cd Patch-core
uv sync
```

`pyproject.toml` fige en local PyTorch 2.11.0 et torchvision 0.26.0 en version CPU, avec Python 3.14 : sur le poste de développement, Smart App Control bloque une DLL de PyTorch 2.14.1. Pour utiliser un GPU en local, il faut retirer ces contraintes de la section `[tool.uv]`. Le paquet lui-même demande seulement Python ≥ 3.11, et Kaggle n'est pas concerné.

## Données

Les jeux de données ne sont pas versionnés. Télécharger [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (licence CC BY-NC-SA 4.0, usage non commercial) et l'extraire ainsi :

```
data/mvtec_ad/<catégorie>/
  train/good/
  test/good/  et  test/<type_de_défaut>/
  ground_truth/<type_de_défaut>/<image>_mask.png
```

## Lancer un run

```bash
uv run python -m lightshift.run --config configs/vanilla_bottle_local.yaml
```

Ce run sur `bottle` a pris environ 9 minutes sur un i7-6600U sans GPU. Options : `--run-dir` (créer ou reprendre un dossier précis), `--data-root` et `--output-dir` (remplacent les valeurs de la config).

| Clé de config | Rôle |
|---|---|
| `run_name`, `output_dir` | nom du run et dossier parent |
| `data_root`, `categories` | emplacement des données et catégories à traiter |
| `seed` | graine du découpage, du coreset et des décalages |
| `reserve` | taille de la réserve de calibration : un entier, ou `auto` pour la règle ci-dessus |
| `coreset_fraction` | fraction conservée, dans ]0, 1] |
| `batch_size` | taille des lots |
| `conditions` | `reference` (1 condition), `test` (16) ou `validation` (11), référence comprise |

Chaque run écrit dans `results/<run_id>/` :

| Fichier | Contenu |
|---|---|
| `config.yaml` | la config et les conditions réellement appliquées |
| `meta.json` | graine et, par session, commit Git, date, matériel, versions des bibliothèques |
| `scores.parquet` | une ligne par image : catégorie, condition, méthode, graine, image, rôle, étiquette, score |
| `pixel_metrics.json` | AUROC pixel, AU-PRO et taille de banque, par condition |

Les résultats sont écrits catégorie par catégorie. Relancer avec le même `--run-dir` reprend là où le run s'est arrêté ; c'est refusé si la config a changé. Pour afficher la synthèse d'un run :

```bash
uv run python -c "from lightshift.journal import summarize; print(summarize('results/<run_id>').to_string(index=False))"
```

## Reproduire sur Kaggle

Deux notebooks servent au GO/NO-GO 1. Attacher `ipythonx/mvtec-ad` et activer Internet pour les dépendances. La reproduction du projet utilise le GPU et l’oracle anomalib publié a été exécuté sur CPU.

1. **`notebooks/kaggle_vanilla_repro.ipynb`** lance `configs/vanilla_repro.yaml` sur `bottle`, `carpet` et `capsule`. Dans la première cellule de code, renseigner `REPO_URL`. Tant que le dépôt est privé, créer aussi un secret Kaggle contenant un jeton GitHub et mettre son nom dans `GITHUB_TOKEN_SECRET`. Les résultats arrivent dans `/kaggle/working/results`.
2. **`notebooks/kaggle_anomalib_oracle.ipynb`** recoupe avec anomalib 2.1.0 et écrit `/kaggle/working/anomalib_oracle.json`.

Le GO/NO-GO 1 est validé si, sur les trois catégories, l'AUROC image et l'AUROC pixel sont à ± 1,0 point des [valeurs publiées](docs/reference_values.md) et des valeurs d'anomalib. Le tableau publié compare deux sessions Kaggle distinctes, avec les mêmes trois catégories. L'AU-PRO est comparé à titre indicatif.

## Étude pilote

Elle répond à QR1 (la dérive des statistiques du réseau prédit-elle la perte d'AUROC ?) et à QR2 (le seuil fixé sans décalage s'effondre-t-il alors que le classement tient ?). Règles de décision : [`docs/hypotheses.md`](docs/hypotheses.md), section du 2026-11-09.

1. **Phase A** : `configs/pilot_validation.yaml`, 3 catégories, sévérités de validation. **Phase B** : `configs/pilot.yaml`, 15 catégories, conditions de test, seulement après le GO/NO-GO 1 et la phase A.
2. Sur Kaggle, `notebooks/kaggle_pilot.ipynb` lance la config choisie (`CONFIG`) ; mêmes réglages que ci-dessus. Pour reprendre une session coupée, attacher la sortie précédente et renseigner `RESUME_FROM`. Le notebook produit `/kaggle/working/pilot-results.zip`.
3. Décompresser ce zip dans `results/` : on obtient un dossier `results/pilot_validation_<date>/` (ou `pilot_<date>/`).
4. En local :

```bash
uv sync --group analysis
PILOT_RUN_DIR=results/pilot_validation_<date> uv run jupyter lab notebooks/pilote_qr1_qr2.ipynb
```

Le notebook de présentation lit seulement les tables du run (scores et statistiques de canal) : il recalcule les métriques avec leurs intervalles de confiance (bootstrap, 1000 tirages), trace les courbes par famille de décalage, compare seuil source et seuil oracle, vérifie l'absence de fuite entre réserve de calibration et test, puis affiche les verdicts. Les images d'exemple ne s'affichent que si MVTec AD est présent dans `data/mvtec_ad` (ou `PILOT_DATA_ROOT`).

## Tests

```bash
uv run pytest            # suite rapide, sans jeu de données ni téléchargement
uv run pytest -m slow    # bout en bout avec le vrai backbone (télécharge les poids)
```

Les tests utilisent des images synthétiques. La suite rapide peut dépasser plusieurs minutes sur une machine modeste.

## Résultats

### Pilote et expériences d’adaptation

**Pilote.** À sévérité 2, sur 75 couples catégorie–famille, le seuil source de WideResNet donne une hausse médiane de FPR de **53,57 points**. La perte médiane d’AUROC est de **0,54 point** et celle de F1 de **6,36 points**. L’hypothèse QR2 exigeait plus de 20 points de perte de F1. Seule sa variante secondaire sur les fausses alarmes est retenue. Pour QR1, le ρ médian publié de −0,67 manque la cible de −0,70. Les tables par condition contiennent les IC à 95 % de l’AUROC et du F1. Les intervalles des verdicts ci-dessous rééchantillonnent les images de test 1 000 fois par classe, en conservant les mêmes pièces entre éclairages et les catégories fixes. [Verdicts du pilote](results/analyse_phase_b_20261125/verdicts.json) · [IC des verdicts WideResNet](results/analyse_phase_b_20261125/intervalles_wrn.csv) · [IC des verdicts DINOv2](results/analyse_phase_b_20261125/intervalles_dino.csv)

**Adaptation.** Sur les 33 couples WideResNet de sévérité 2 où vanilla perd plus d’un point d’AUROC à la graine 0, B2-b récupère en médiane **80,37 %** de cette perte. Le témoin photométrique B0 échoue à atteindre son objectif de récupération sur les perturbations globales. [Verdicts B2](results/analyse_sp3_wrn_kaggle_v1/verdicts.json) · [Comparaison B0 et backbones](results/analyse_sp2b_b0_20261122/verdicts.json)

| WideResNet, graine 0 | Normales rejetées (FPR) | Défauts détectés (TPR) | Défauts manqués |
|---|---:|---:|---:|
| Vanilla, seuil source | 67,64 % | 99,37 % | 0,63 % |
| B2-b seul, seuil source | 45,56 % | 98,54 % | 1,46 % |
| B3 seul sur vanilla | 16,51 % | 84,80 % | 15,20 % |
| B2-b et B3 | 11,47 % | 90,51 % | 9,49 % |

Chaque catégorie et chacun des 15 éclairages perturbés ont le même poids. B3 utilise 20 normales cibles, avec un risque nominal de 10 %. **B3 seul échoue au critère QR3** de FPR moyen ≤ 12 %. Le FPR atteint **47,47 % sur leather**, **44,76 % sur carpet** et **32,58 % sur wood**. Une dérive existe déjà sans perturbation. Au seuil source, en référence, le FPR est respectivement de 87,50 %, 46,43 % et 42,11 %. [Écart en référence](results/analyse_sp3_wrn_kaggle_v1/reference_gap.csv)

Sur **capsule**, B3 seul manque en moyenne **45,39 défauts sur 109** par condition, contre **2,27** avec le seuil source. Sur **pill**, il en manque **56,38 sur 141**. Il s’agit de moyennes sur les éclairages et tirages de calibration. Le seuil modifie les décisions à classement fixé. [Quatre variantes par catégorie](results/analyse_sp3_wrn_kaggle_v1/b2_b3_par_categorie.csv) · [Tous les budgets à risque 10 %](results/analyse_sp3_wrn_kaggle_v1/calibration_0.1.csv) · [Risque 20 %](results/analyse_sp3_wrn_kaggle_v1/calibration_0.2.csv)

**B1 confirmé sur trois graines, à budget égal.** Les 720 comparaisons couvrent 15 catégories, 16 conditions et trois graines. Pour chacune, B1 et vanilla utilisent les mêmes images, le même découpage et exactement le même nombre de vecteurs. Le tableau donne la médiane des écarts B1 moins vanilla sur les couples catégorie–éclairage. Un FPR plus bas signifie moins de rejets de pièces saines.

| Graine | Δ FPR, familles augmentées | Δ AUROC image, familles augmentées | Δ FPR, ombrage tenu à l’écart |
|---|---:|---:|---:|
| 0 | −14,46 points | +0,178 point | 0,00 point |
| 1 | −14,29 points | +0,175 point | −2,50 points |
| 2 | −14,04 points | +0,181 point | −3,33 points |

Sur les familles augmentées, la variation médiane du taux de détection des défauts est nulle à chaque graine. Cette médiane peut masquer des pertes sur certains couples. L’écart type entre les trois réductions médianes de FPR est de 0,21 point. Les sessions Kaggle B1 complètes ont duré environ 62, 62 et 66 minutes, d’après leurs journaux. [720 comparaisons B1](results/analyse_b1_confirmation/comparaisons.csv) · [Médianes par graine](results/analyse_b1_confirmation/medianes_par_graine.csv) · [Dispersion B1](results/analyse_b1_confirmation/ecarts_types_entre_graines.csv) · [Durées des sessions GPU](results/analyse_b1_confirmation/durees_kaggle.csv)

Pour B2-b et B3, SP5 fournit séparément les intervalles appariés à graine fixée et la dispersion entre graines. [IC appariés SP5](results/analyse_sp5_confirmation/comparaisons_appariees.csv) · [Dispersion SP5](results/analyse_sp5_confirmation/ecarts_types_entre_graines.csv)

**Coût mesuré sur CPU.** Sur les 83 pièces de test de `bottle` sous `brightness_1.5`, graine 0, la banque B1 contient les mêmes **12 465 vecteurs** que vanilla (**51 056 640 octets**). Sa construction prend **397,50 s** contre **199,02 s**. La latence médiane par image est de **865,03 ms** contre **868,99 ms**. Le surcoût médian calculé pièce par pièce vaut **−0,07 %**, IC bootstrap à 95 % **[−2,99 % ; +3,80 %]**. Cette mesure porte sur une seule machine CPU à deux threads, une catégorie et un éclairage. Les temps de construction sont mesurés une seule fois par variante, dans l’ordre vanilla, B1, B2-b. [Coûts des cinq variantes](results/cout_bottle_cpu/resume.csv) · [Mesures par pièce](results/cout_bottle_cpu/latences.csv) · [Protocole et extension de B1 aux graines 1 et 2](docs/specs/2026-12-11-sp4-banque.md)

**Coût mesuré sur GPU.** Sur Tesla T4, avec les mêmes 83 pièces et les mêmes tailles de banque, les latences médianes sont de **57,07 ms pour vanilla** et **58,41 ms pour B1**. Le surcoût médian apparié vaut **+1,45 %**, IC à 95 % **[−0,10 % ; +3,16 %]**. Le p95 passe de 98,96 à 136,22 ms. Les constructions uniques ont pris respectivement 20,52 et 14,14 s. Vanilla passe en premier, ce qui mêle son coût à l’initialisation du GPU. Ce protocole étaye la cible de 5 % pour la latence médiane de B1 sur ce cas. Il ne tranche pas le coût de construction GPU à chaud. [Coûts sur Tesla T4](results/cout_bottle_gpu/resume.csv) · [Latences GPU par pièce](results/cout_bottle_gpu/qr5/latences.csv)

La [démonstration sur les scores du projet](notebooks/demonstration_eclairage.ipynb) permet de choisir une catégorie et un éclairage puis de comparer ces quatre variantes et B1 à budget égal, jusqu’à la décision sur chaque pièce. Après `uv sync --group analysis`, lancer `uv run jupyter lab notebooks/demonstration_eclairage.ipynb` depuis la racine.

Pour WideResNet, l’IC à 95 % de la hausse médiane du FPR est **[46,43 ; 62,50] points**. Celui de la perte de F1 est **[4,87 ; 7,28] points** et celui de QR1 est **[−0,74 ; −0,43]**. Le seuil préenregistré de −0,70 se trouve dans cet intervalle. Les verdicts utilisent la règle sur l’estimation ponctuelle.

**Comparateur SP6.** Sur les 15 éclairages perturbés de `bottle`, BatchNorm atteint 96,27 % d’AUROC contre 95,99 % pour vanilla. Au seuil source, le FPR passe de 79,67 % à 24,33 % et le TPR de 100 % à 96,40 %. Les quatre méthodes sont comparées sur les mêmes pièces, avec un seuil source estimé sur les mêmes 30 normales restantes après réservation des 20 normales d’adaptation. Cette expérience est limitée à une catégorie sous éclairage synthétique. EfficientAD et l’évaluation sur éclairages réels de MVTec AD 2 restent ouverts. [Tableau du pilote BatchNorm](results/sp6_batchnorm_bottle/comparaison.csv)

### Première reproduction locale

Le premier run CPU sur `bottle` utilise la condition de référence, la graine 0 et une banque de 16 385 patchs. [Métriques pixel](results/vanilla_bottle_local_20261008-154448/pixel_metrics.json)

| Métrique | Ce run | Publié (PatchCore-10 %) | Écart |
|---|---|---|---|
| AUROC image | 100,00 | 100 | 0,00 |
| AUROC pixel | 98,65 | 98,6 | +0,05 |
| AU-PRO (FPR ≤ 0,3) | 94,94 | 96,1 | −1,16 (indicatif) |

Le recoupement sur trois catégories est terminé. Le projet est à moins de 0,30 point des valeurs publiées pour les six AUROC. Face à anomalib 2.1.0, les deux AUROC de bottle et de carpet et l’AUROC pixel de capsule respectent la tolérance. Sur capsule, l’AUROC image vaut **98,09 % pour le projet et 96,97 % pour anomalib**, soit **+1,12 point** pour une tolérance de ±1,00. Le GO/NO-GO 1 reste donc négatif. L’AU-PRO est indicatif. [Comparaison complète](results/anomalib_oracle/recoupement.csv) · [Sortie brute anomalib](results/anomalib_oracle/anomalib_oracle.json)

## Feuille de route

Chaque sous-projet a son propre cycle : spec, plan, implémentation. Détails dans la [spec](docs/specs/2026-10-07-lightshift-patchcore-design.md).

| Sous-projet | Contenu | Point de contrôle |
|---|---|---|
| **SP1 Socle** (mesuré, GO/NO-GO 1 négatif sur capsule) | Dépôt, données, décalages, PatchCore vanilla, métriques, hypothèses | GO/NO-GO 1 : ± 1 point des valeurs publiées sur 3 catégories |
| **SP2 Pilote** (phases A et B exécutées) | QR1 et QR2 sur 15 catégories en phase B | Verdicts et intervalles publiés dans les tableaux ci-dessus |
| **SP2b Backbone** (fait : DINOv2 retenu) | DINOv2 ViT-S/14 (448 px) contre WideResNet-50 sous les éclairages de validation | Règle H-B : DINOv2 retenu (SP3 à SP5 sur les deux backbones) ou écarté |
| SP3 B0, B2 et B3 | B0 (témoin), variantes a, b, c de B2 ; tests de couverture sur données simulées | B0, B2 et B3 fonctionnels et testés |
| SP4 B1 | Comparaison à budget de banque égal | GO/NO-GO 2 : au moins une brique améliore la métrique cible ; sinon bascule vers l'étude diagnostique |
| SP5 Expériences | Ablations, courbe en n, 3 graines, bootstrap, tests appariés | Tableaux avec intervalles de confiance |
| SP6 Comparateurs | EfficientAD, adaptation BatchNorm au test, soumission MVTec AD 2 | Résultats externes obtenus |
| SP7 Finitions | Coût (QR5), limites (QR6), démo légère, guide de reproductibilité | Reproduction à partir du guide seul |
| SP8 Rapport | Rapport au format article, environ 8 pages | Rapport rendu |

## Écarts au sujet

Le sujet d'origine ([`sujet_LightShift_PatchCore.docx`](sujet_LightShift_PatchCore.docx)) prévoit une équipe de 3 sur 14 semaines. Ce dépôt suit un cadrage adapté à un travail seul, en 6 à 8 semaines :

- **Exclus** : B4 (adaptateur appris) et VisA.
- La démonstration locale utilise FastAPI, Docker et MLflow. Les expériences de recherche conservent leur journal en fichiers et les tests s'exécutent avec `pytest` en local.
- **Corrigé** : la règle du seuil conforme (voir [Les méthodes évaluées](#les-méthodes-évaluées)).

## Documentation

| Document | Contenu |
|---|---|
| [`docs/specs/2026-10-07-lightshift-patchcore-design.md`](docs/specs/2026-10-07-lightshift-patchcore-design.md) | Design global, protocole, risques, points ouverts ; fait autorité |
| [`docs/plans/2026-10-08-lightshift-sp1-socle.md`](docs/plans/2026-10-08-lightshift-sp1-socle.md) | Plan d'implémentation de SP1 |
| [`docs/hypotheses.md`](docs/hypotheses.md) | Prédictions chiffrées et critères de réfutation |
| [`docs/reference_values.md`](docs/reference_values.md) | Valeurs publiées de PatchCore, par catégorie |

## Licences

Aucune licence n'est encore définie pour le code. MVTec AD et MVTec AD 2 sont sous licence CC BY-NC-SA 4.0, non commerciale. Une publication ouverte du dépôt reste à clarifier avec l'établissement, comme le demande le sujet.
