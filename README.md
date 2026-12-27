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

Dans [les résultats SP5](results/analyse_sp5_confirmation/comparaisons_appariees.csv) et dans MLflow, l'AUROC est en pourcentage et les taux de fausses alertes et de détection sont en proportions. Le suffixe `_b3_n20` identifie les taux obtenus avec B3 sur 20 normales cibles, moyennés sur les tirages de calibration. L'API abrège ces noms sans changer les valeurs. La galerie applique un seuil distinct par modèle et éclairage sur les 20 premières images de calibration.

Au redémarrage, l'import vérifie les paramètres et les métriques déjà enregistrés. En cas de doublon ou de désaccord avec le CSV, consulter `docker compose logs mlflow` et vérifier la révision du fichier SP5. Pour conserver l'ancien historique et tester la version courante dans un volume séparé, arrêter la démo avec `docker compose down`, puis lancer `docker compose -p lightshift-verification up -d --wait`. Ne pas ajouter `-v` si l'historique doit être conservé.

### Préparer ou régénérer les cartes

Sur une nouvelle machine, suivre l'installation Python du projet et placer la catégorie `bottle` dans `data/mvtec_ad/bottle`. Avant le premier démarrage, exécuter la commande ci-dessous dans l'environnement du projet. Elle utilise le CPU et les poids WideResNet-50, téléchargés au premier usage si absents du cache. Les fichiers de données restent hors de Git.

```powershell
uv run python -m demo.export
```

Docker réutilise une même image MLflow pour les deux services. Les fichiers de la galerie et les résultats sont montés en lecture seule. [FastAPI](http://127.0.0.1:8000/docs) reste disponible si MLflow est arrêté. Utiliser `docker compose ps` pour consulter leur état et `docker compose down` pour arrêter la démo en conservant le volume de suivi. En cas de conflit de ports, définir `LIGHTSHIFT_PORT` ou `LIGHTSHIFT_MLFLOW_PORT` avant le lancement.

Pour tester les deux services en fonctionnement sous PowerShell, définir `$env:LIGHTSHIFT_DEMO_URL = "http://127.0.0.1:8000"`, puis lancer `python -m pytest tests/test_demo_api.py`. Sans cette variable, les contrôles HTTP sont ignorés.

## État d'avancement

Le [suivi de l’audit et les trois notebooks Kaggle](docs/audit-kaggle.md) distinguent les contrôles terminés des expériences à lancer. Les nouvelles expériences sont réservées à Kaggle.

**Bilan au 14 décembre 2026.** Sur les 15 perturbations synthétiques, la normalisation par image B2-b augmente l’AUROC moyenne de WRN de 3,21 points sur 15 catégories. Sur les six catégories communes, le gain est de 2,35 points pour WRN et de 1,07 point pour la configuration DINOv2. Sur les huit catégories de MVTec AD 2 sous éclairage réel perturbé, B2-b fait perdre 7,03 points à WRN. Au seuil source retenu sur ce jeu, aucune des trois méthodes ne détecte 30 % des défauts. [Résultats par graine](results/analyse_sp5_confirmation/par_graine.csv) · [Validation externe publique](results/analyse_mvtec_ad2_public/summary.csv)

**Pour reprendre sur un autre PC**, consulter le [guide de reproduction](docs/reproduction.md). Dans un clone complet avec les dépendances, `python -m lightshift.eval.verify_results results` vérifie les tableaux sur CPU à partir des scores publiés.

| Élément | État |
|---|---|
| Données, décalages photométriques, découpages avec garde-fou anti-fuite | Fait |
| PatchCore vanilla réécrit, métriques image et pixel, journal de run avec reprise | Fait |
| Hypothèses et traçabilité | [Règles et dates](docs/hypotheses.md). L’antériorité des précisions SP3 à SP5 n’est pas établie pour les premières sessions. |
| Run de bout en bout sur `bottle`, en local sur CPU | Fait (voir [Résultats](#résultats)) |
| Reproduction sur `bottle`, `carpet` et `capsule` (GO/NO-GO 1) | Recoupement terminé. Cinq contrôles AUROC image/pixel sur six sont dans la tolérance. Le contrôle global échoue sur l’AUROC image de capsule. [Écarts par catégorie](results/anomalib_oracle/recoupement.csv) |
| Étude pilote QR1 et QR2 | Phases A et B exécutées. [Table de validation sur trois catégories](results/pilot_validation_20261116-091629/table_pilote.csv) · [Phase B WideResNet](results/analyse_phase_b_20261125/table_wrn.csv) · [Phase B DINOv2](results/analyse_phase_b_20261125/table_dino.csv) |
| SP2b (DINOv2 ViT-S/14) et B0 (monde gris + CLAHE) : `backbone`, `preprocess`, `lightshift/eval/compare.py` | Runs de validation (2026-11-22) : H-B tenue (DINOv2 retenu), H-B0 réfutée. Phase B : H-B confirmée (chute médiane d'AUROC 0,08 contre 0,47 ; FPR médian sous décalage 21 % contre 90 %) |
| SP3 et SP4 | Analyses de B2 et B3 sur WideResNet, puis de l’augmentation de banque B1. [Résultats SP3](results/analyse_sp3_wrn_kaggle_v1/) · [Résultats SP4](results/analyse_sp4_wrn_kaggle_v1/) |
| SP5 | Cinq sessions terminées, plus la graine 0 WideResNet réutilisée de SP3. Les 1 008 comparaisons catégorie × condition × graine × backbone incluent la référence. Les [ablations complémentaires](docs/protocole-complements.md) ont un périmètre distinct. [Protocole et reproduction](docs/specs/2026-12-11-sp5-confirmation.md) |
| SP6 | Six catégories avec EfficientAD-S et deux protocoles BatchNorm. Huit catégories MVTec AD 2 publiques. [Spécification](docs/specs/2026-12-13-sp6-comparateurs.md) |
| SP7 et SP8 | Guide, vérification CPU, démo et compléments exploratoires. Le rapport LaTeX est conservé séparément. |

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

Les six questions de recherche et leurs prédictions chiffrées sont dans [`docs/hypotheses.md`](docs/hypotheses.md). Le premier tableau date du 8 octobre. La date de ce commit ne vaut pas pour les ajouts ultérieurs. Les premières sessions SP3, SP4 et SP5 précèdent la publication de leurs précisions dans `8deef26`. Les anciens fichiers de métadonnées indiquent un identifiant Git nul.

## Architecture

Le calcul est découpé en deux étages, pour que seule l'extraction demande un GPU.

```
Étage 1 (GPU Kaggle, ou CPU)
  images → décalage → prétraitement (B0) → WideResNet-50 ou DINOv2 → alignement (B2) → patchs → kNN contre la banque (B1)
         → scores image, cartes d'anomalie, métriques pixel

Étage 2 (CPU local, à partir de SP2)
  tables de scores → seuils (source, oracle, conforme) → métriques, statistiques, figures
```

Les cartes de caractéristiques sont calculées en mémoire. L’étage 1 conserve les scores et les métriques pixel. SP3 applique B2 aux représentations et SP4 utilise deux vues par image pour B1. La fraction retenue par vue est divisée par deux pour conserver le même nombre de vecteurs que vanilla.

```
lightshift/
  data/       index MVTec AD, chargement, découpages, décalages photométriques
  features/   WideResNet-50 (layer2 et layer3) et DINOv2 ViT-S/14 (jetons spatiaux)
  adapt/      corrections photométriques, augmentation de la banque et alignement
  patchcore/  agrégation de patchs, coreset, banque mémoire et scoring kNN
  eval/       métriques image et pixel
  pipeline.py construction de la banque et scoring sous une condition
  config.py   lecture et validation des configs YAML
  journal.py  dossier de run, reprise, synthèse
  run.py      ligne de commande
configs/      une config YAML par expérience
demo/         préparation des exemples, API FastAPI, interface et import MLflow
compose.yaml  services locaux de la démonstration
notebooks/    lanceurs Kaggle, pilote et démonstration sur les scores publiés
tests/        suite rapide, contrôles des modèles et tests HTTP facultatifs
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

1. **Phase A** : `configs/pilot_validation.yaml`, 3 catégories, sévérités de validation. **Phase B** : `configs/pilot.yaml`, 15 catégories, conditions de test. La campagne a continué malgré la réserve sur la reproduction de capsule. Voir la décision rétrospective ci-dessous.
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

### Verdicts sur les trois graines

| Indicateur WRN | Graine 0 | Graine 1 | Graine 2 |
|---|---:|---:|---:|
| QR3, FPR de B3 seul | 16,51 % | 17,04 % | 16,94 % |
| FPR de B2-b et B3 | 11,47 % | 12,41 % | 11,44 % |
| Perte moyenne de B2-c en référence (points d’AUROC) | 1,27 | 2,47 | 2,64 |
| QR4, part du gain à 50 normales obtenue à 20 | 98,77 % | 97,43 % | 98,62 % |

**QR3 est réfutée dans son ensemble.** Chaque variante B2 récupère au moins la moitié de la perte médiane sur les couples admissibles, mais B3 seul dépasse le plafond de 12 % à chaque graine. L’association B2-b et B3 est un résultat distinct. La perte avec B2-c en référence dépasse systématiquement le point toléré. **QR4 est satisfaite** aux trois graines. À la graine 0, les gains de B2-a sont de 3,573 et 3,617 points à 20 et 50 normales. La réserve de toothbrush est plafonnée à 20. [Graine 0](results/analyse_sp3_wrn_kaggle_v1/verdicts.json) · [Graine 1](results/analyse_sp5_wrn50_s1/verdicts.json) · [Graine 2](results/analyse_sp5_wrn50_s2/verdicts.json)

**QR5.** Les surcoûts médians appariés sur bottle restent sous 5 % pour B1 (−0,07 % CPU, +1,45 % T4) et B2-b (+1,70 % CPU, +1,61 % T4). Pour B3 seul, l’intervalle GPU s’étend jusqu’à 7,08 %. La hausse du p95 et la diversité des matériels limitent la généralisation de ces médianes.

Un [contrôle sur RTX 3060 Ti](results/cout_bottle_rtx3060ti/resume.csv) étend le banc à B2-a et B2-c. La base prend 26,58 ms en médiane. Le surcoût médian apparié est de +0,95 % pour B2-a et +1,48 % pour B2-c. L’estimation des statistiques cibles sur 20 normales demande respectivement 0,37 et 0,67 seconde, en dehors de l’inférence. B2-b avec B3 coûte +1,81 %. Les sept variantes occupent chacune 48,69 Mio de vecteurs. Le critère de latence médiane est satisfait sur ce banc, sans garantie sur le p95 ni sur d’autres catégories.

### Comparateurs synthétiques et éclairages réels

**EfficientAD-S.** Les six entraînements ont chacun duré 70 000 étapes à la graine 0. Sur les 15 éclairages perturbés, la moyenne d’AUROC passe de 97,01 % en référence à 65,57 %. Sur bottle, les moyennes par famille tombent à 43,65 % sous ombrage et 48,44 % sous contraste. Ces chiffres proviennent des scores conservés. Les cartes et poids finaux des anciens essais ne permettent pas de contrôle visuel car ils n’ont pas été archivés. Les prochaines exécutions peuvent conserver des cartes avec `--maps-dir`. [Comparaison](results/analyse_efficientad_sp6/comparaison.csv) · [Moyennes](results/analyse_efficientad_sp6/moyennes.csv)

| Méthode, 15 perturbations, six catégories | AUROC moyenne | Précision groupée | Rappel groupé | FPR groupé |
|---|---:|---:|---:|---:|
| WRN de base | 94,35 % | 79,27 % | 99,35 % | 72,89 % |
| WRN avec B2-b | 96,66 % | 87,32 % | 98,46 % | 40,11 % |
| EfficientAD-S | 65,57 % | 74,39 % | 98,90 % | 95,52 % |

Les décisions groupées additionnent les effectifs de 685 pièces observées sous 15 perturbations. Le FPR moyen de la base à poids égal par catégorie et condition vaut 76,43 % avec 25 normales de seuil pour ce comparatif, et 75,51 % avec 30 normales pour BatchNorm. Les taux de SP5 sont recalibrés par B3 sur 20 normales cibles.

**BatchNorm.** La [campagne historique](results/analyse_batchnorm_sp6/moyennes.csv) utilise les statistiques ImageNet pour la banque puis celles de 20 normales cibles pour les requêtes. Cette asymétrie peut pénaliser la comparaison. Le [contrôle apparié](docs/reproduction-batchnorm.md) estime les statistiques de banque sur ces mêmes 20 pièces en référence. Les 30 autres normales fixent le seuil. Ces mesures caractérisent une adaptation précise de BatchNorm à PatchCore.

| Configuration | AUROC en référence | AUROC perturbée | FPR moyen perturbé | Rappel moyen perturbé |
|---|---:|---:|---:|---:|
| WRN de base | 99,27 % | 94,35 % | 75,51 % | 99,56 % |
| BatchNorm, banque ImageNet | 91,64 % | 89,18 % | 28,35 % | 77,76 % |
| BatchNorm, banque appariée | 98,87 % | 95,84 % | 59,35 % | 99,38 % |
| B2-a | 99,24 % | 97,24 % | 58,80 % | 99,40 % |
| B2-b | 99,02 % | 96,66 % | 43,45 % | 98,37 % |

L’appariement améliore l’AUROC de 6,66 points sous perturbation (IC à 95 % de 5,30 à 8,21), avec 21,62 points de rappel et 31,00 points de fausses alarmes supplémentaires. Le bootstrap réutilise les mêmes pièces pour les deux variantes et tous les éclairages. Les 384 comparaisons historiques ont été reproduites au sein des [480 lignes de la nouvelle analyse](results/analyse_batchnorm_matched_sp6/comparaison.csv). [Effet de la banque](results/analyse_batchnorm_matched_sp6/effet_banque.csv) · [Taux moyens et groupés](results/analyse_batchnorm_matched_sp6/moyennes.csv)

**MVTec AD 2.** Résultats sur les 900 images publiques sous éclairages perturbés. Les 184 images en éclairage régulier sont exclues de ce tableau. La moyenne d’AUROC donne un poids égal aux éclairages d’une catégorie puis aux huit catégories. Les autres taux regroupent les effectifs.

| Méthode WRN | AUROC | Précision | Rappel | FPR | Défauts détectés / 585 |
|---|---:|---:|---:|---:|---:|
| Base | 71,23 % | 82,46 % | 29,74 % | 11,75 % | 174 |
| B1 | 72,14 % | 80,95 % | 29,06 % | 12,70 % | 170 |
| B2-b | 64,20 % | 73,91 % | 14,53 % | 9,52 % | 85 |

B2-b évite 7 fausses alarmes mais manque 89 défauts supplémentaires. B1 gagne 0,91 point d’AUROC et détecte quatre défauts de moins que la base. En lumière régulière, la base ne détecte déjà que 15,83 % des défauts. Les effets du redimensionnement à 224 pixels et du seuil moyenne plus trois écarts-types ne sont pas isolés. Le test privé et la validation sur serveur restent à faire. [Reproduire les résultats publics](docs/reproduction-ad2.md)

**QR6 exploratoire.** Avec WRN sur bottle, carpet et capsule à la graine 0, B2-b fait passer l’AUROC sous flou de 88,63 à 85,91 % et sous perspective de 79,16 à 82,48 %. La récupération médiane est de −30,85 % sous flou (5 couples admissibles) et +25,47 % sous perspective (6 couples). Le critère de récupération inférieure à 25 % est atteint pour le flou et manqué de peu pour la perspective. [Résultats QR6](results/complements/qr6_s0/comparison.csv) · [Protocole et ablations](docs/protocole-complements.md)

### Première reproduction locale

Le premier run CPU sur `bottle` utilise la condition de référence, la graine 0 et une banque de 16 385 patchs. [Métriques pixel](results/vanilla_bottle_local_20261008-154448/pixel_metrics.json)

| Métrique | Ce run | Publié (PatchCore-10 %) | Écart |
|---|---|---|---|
| AUROC image | 100,00 | 100 | 0,00 |
| AUROC pixel | 98,65 | 98,6 | +0,05 |
| AU-PRO (FPR ≤ 0,3) | 94,94 | 96,1 | −1,16 (indicatif) |

Le recoupement sur trois catégories est terminé. Le projet est à moins de 0,30 point des valeurs publiées pour les six AUROC. Face à anomalib 2.1.0, les deux AUROC de bottle et de carpet et l’AUROC pixel de capsule respectent la tolérance. Sur capsule, l’AUROC image vaut **98,09 % pour le projet et 96,97 % pour anomalib**, soit **+1,12 point** pour une tolérance de ±1,00. Le GO/NO-GO 1 reste donc négatif. L’AU-PRO est indicatif. [Comparaison complète](results/anomalib_oracle/recoupement.csv) · [Sortie brute anomalib](results/anomalib_oracle/anomalib_oracle.json)

### Compléments après audit

Ces essais exploratoires reprennent les catégories de développement à la graine 0. Ils ne modifient pas les résultats de confirmation à trois graines.

**DINOv2 sur bottle, capsule et carpet.** À sévérité 2, la moyenne sur les 15 couples catégorie et éclairage atteint 94,21 % pour la base, 98,07 % pour B1, 97,07 % pour B2-a et 96,37 % pour B2-c. Le gain de B1 se concentre sur capsule (83,23 à 94,65 %), alors que la base dépasse déjà 99 % sur bottle et carpet. Ces résultats ne permettent pas de départager les méthodes sous éclairage réel. [Synthèse](results/complements/dino_severity2_s0/summary.csv) · [Détail](results/complements/dino_severity2_s0/comparison.csv)

**B0 avec DINOv2.** Sur les mêmes catégories et les dix perturbations de validation, l’AUROC moyenne baisse de 93,51 à 89,30 %. Pour les pertes de plus d’un point, la récupération médiane est de 12,76 % sur les transformations globales (5 couples) et de −14,70 % sur l’ombrage (3 couples). Le seuil de 50 % sur les transformations globales est manqué. H-B0 est donc aussi réfutée avec DINOv2. Sur bottle, l’AUROC moyenne chute de 99,73 à 84,56 %. [Verdict](results/complements/dino_b0_s0/hb0.csv) · [Moyennes](results/complements/dino_b0_s0/summary.csv)

**WideResNet sur bottle et capsule.** Les ablations à sévérité 2 couvrent 10 couples catégorie et éclairage. La grille complète de chaque catégorie inclut aussi la référence. [Table par condition](results/complements/ablation_severity2_s0/comparison.csv) · [Moyennes](results/complements/ablation_severity2_s0/summary.csv)

| Fraction de la banque | Base, AUROC | B1, AUROC |
|---|---:|---:|
| 1 % | 89,50 % | 96,71 % |
| 10 % | 90,00 % | 97,80 % |
| 25 % | 90,21 % | 97,88 % |

À 10 %, la couche 2 seule atteint 92,23 % et la couche 3 seule 86,15 %. La grille de la couche 3 fournit quatre fois moins de positions, ce qui réduit aussi la taille de la banque. Les augmentations B1 par famille isolée atteignent 91,19 % pour le gamma, 93,38 % pour la luminosité, 92,55 % pour le contraste et 90,95 % pour la température de couleur. Sur ces deux catégories, B1 avec les quatre familles dépasse toutes les variantes isolées. Le passage de 10 à 25 % apporte seulement 0,08 point à B1. Cette ablation ne couvre pas carpet.

**WideResNet sur six catégories.** La même grille a été exécutée sur Tesla T4 pour bottle, cable, capsule, carpet, leather et wood, soit 30 couples catégorie et éclairage. Bottle et capsule ont été recalculées sur cette carte pour ne pas mélanger deux matériels. L’AUROC de la base y est identique à celle de SP3 pour les 36 couples, référence comprise. [Table par condition](results/complements/ablation_severity2_t4_s0/comparison.csv) · [Moyennes](results/complements/ablation_severity2_t4_s0/summary.csv)

| Fraction de la banque | Base, AUROC | B1, AUROC |
|---|---:|---:|
| 1 % | 94,84 % | 97,77 % |
| 10 % | 95,13 % | 98,33 % |
| 25 % | 95,18 % | 98,38 % |

À 10 %, B1 gagne 3,21 points en moyenne, dont 12,47 sur capsule. Sans capsule, le gain est de 1,35 point. La couche 2 seule atteint 95,45 % et la couche 3 seule 94,24 %. Les augmentations par famille isolée atteignent 95,42 % pour le gamma, 96,89 % pour la luminosité, 96,34 % pour le contraste et 95,61 % pour la température de couleur. Sur bottle et capsule, l’AUROC s’écarte de l’exécution précédente sur RTX 3060 Ti de 0,47 point en moyenne sous éclairage modifié et de 9,65 points au plus (couche 2, capsule, luminosité 1,5). L’avantage de 0,32 point de la couche 2 sur la base n’est donc pas concluant.

**Pièces cibles dans la banque et B1 + B2-b.** Cet essai, dont la [règle](docs/hypotheses.md) a été publiée avant le calcul, compare l’ajout de 20 pièces saines du nouvel éclairage à la banque avec B2-a et B2-b, puis B1 + B2-b avec B2-b seule. Il couvre les six mêmes catégories et les 15 conditions de test, à la graine 0 et à taille de banque égale (WideResNet, Tesla T4). FPR et rappel utilisent B3 avec 20 normales. [Table par condition](results/complements/target_bank_s0/comparison.csv) · [Verdicts](results/complements/target_bank_s0/verdicts.csv) · [B3](results/complements/target_bank_s0/b3.csv)

| Méthode | AUROC | FPR avec B3 | Rappel avec B3 |
|---|---:|---:|---:|
| Base | 94,35 % | 25,42 % | 87,71 % |
| B1 | 98,02 % | 29,34 % | 95,69 % |
| B2-a | 97,24 % | 31,59 % | 93,21 % |
| B2-b | 96,66 % | 12,48 % | 91,57 % |
| 20 pièces dans la banque | 98,38 % | 29,63 % | 96,08 % |
| B1 + B2-b | 98,21 % | 12,66 % | 94,96 % |

Selon la règle, l’ajout à la banque est préférable à B2-a (+1,14 point ; IC à 95 % de 0,68 à 1,60) et à B2-b (+1,71 ; 1,03 à 2,47), et B1 + B2-b est préférable à B2-b seule (+1,54 ; 1,19 à 1,91). Quatre catégories sur six progressent dans chaque cas. Capsule porte une grande part des écarts : sans elle, ils tombent à 0,28, 0,65 et 0,35 point. Avec B3, l’ajout à la banque et B2-a consomment 40 pièces cibles, contre 20 pour les autres méthodes.

## Décisions et limites

**GO/NO-GO 1 négatif.** Le 14 décembre, nous documentons rétrospectivement la poursuite des comparaisons internes. Les six écarts aux valeurs publiées restent inférieurs à 0,30 point. L’écart de capsule avec anomalib reste inexpliqué. La réduction à 1 024 composantes diffère de la concaténation à 1 536 d’anomalib. Les deux mesures viennent de sessions séparées sur CPU et GPU, contrairement au contrôle initial prévu. Il manque un recoupement des cartes et des descripteurs à environnement constant pour isoler la cause.

**GO/NO-GO 2 atteint sur le banc synthétique.** B1 réduit les fausses alarmes à budget égal, et B2 récupère une part substantielle de la perte d’AUROC. Ce critère justifie la poursuite de l’étude. Les résultats publics réels limitent toute recommandation de déploiement.

**Portée de DINOv2.** La configuration DINOv2 à 448 pixels et 1 024 positions résiste mieux en médiane dans le pilote que WRN à 224 pixels et 784 positions. La résolution diffère. Les six catégories de confirmation sont intentionnelles. Les compléments B0, B1 et B2-a/c sont séparés du protocole principal. La validation indépendante par un tiers et la soumission privée ne sont pas établies.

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

Le code original du projet, les tests et le code des notebooks sont distribués sous [Apache License 2.0](LICENSE). Cette autorisation porte uniquement sur le code. Elle ne couvre ni les jeux de données, ni les poids tiers, ni les résultats ou le rapport. Les conditions des sources tierces continuent de s’appliquer. [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) et [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2) sont distribués séparément par MVTec.
