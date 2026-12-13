# SP6 — Reproduire les résultats d’éclairage réel sur MVTec AD 2

Les scores du dépôt couvrent les huit catégories de `test_public`. Ils donnent 1 084 images par méthode, dont 184 en lumière régulière et 900 sous d’autres éclairages. L’évaluation privée reste distincte. Le projet utilise [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2), décrit par [Heckler-Kram et al., 2025](https://arxiv.org/abs/2503.21622). Les images sont distribuées séparément par MVTec.

Les commandes s’exécutent à la racine du dépôt avec Python 3.11 ou supérieur. Utiliser l’environnement du projet activé. `uv sync` installe les dépendances CPU du dépôt. Si cet environnement est géré par uv, le préfixe `uv run` peut remplacer son activation. Pour les extractions sur GPU, employer un environnement distinct avec PyTorch et torchvision compilés pour CUDA, puis y installer le projet avec `python -m pip install -e .`. Le premier calcul de caractéristiques requiert les poids torchvision WideResNet-50-2 ImageNet-1K V1, téléchargés si le cache de PyTorch ne les contient pas.

## 1. Vérifier les résultats publiés sans GPU ni images

```sh
python -m lightshift.eval.ad2_public summarize --results results
```

Le module lit les huit dossiers `results/mvtec_ad2_<catégorie>_public_pilot`. Chaque dossier doit contenir `scores.parquet`, `config.json` et `comparison.csv`. Pour chaque méthode, il contrôle les identifiants, les étiquettes et les éclairages, puis vérifie l’égalité des budgets de banque et la présence de seuils finis. Les identifiants attendus proviennent des effectifs par catégorie et par éclairage consignés dans [ad2_data.py](../lightshift/eval/ad2_data.py). Aucune copie d’un catalogue tiers n’est nécessaire.

À partir des scores et des seuils, le module recalcule l’AUROC image, le taux de fausses alarmes (FPR), le rappel (TPR) et les effectifs VP, FP, VN et FN. Les cartes pixel intermédiaires ne sont pas versionnées. Les colonnes AU-PRO et F1 pixel proviennent donc des tableaux individuels, après vérification de leurs bornes. Pour recalculer ces deux métriques depuis les images, suivre les sections 2 et 3.

Si `results/analyse_mvtec_ad2_public` existe, le module compare les deux tableaux aux fichiers enregistrés et échoue en cas de divergence. Pour écrire les synthèses dans un nouveau dossier, utiliser par exemple

```sh
python -m lightshift.eval.ad2_public summarize --results results --output data/ad2-verification
```

Le fichier `comparison.csv` compte 141 lignes, soit 47 couples catégorie-éclairage multipliés par trois méthodes. Le fichier `summary.csv` regroupe les neuf combinaisons entre méthode et sous-ensemble (`regular`, `shifted`, `all`). Les colonnes `macro_*` donnent le même poids aux éclairages d’une catégorie puis aux huit catégories. Les colonnes `pooled_*` additionnent les effectifs des différentes catégories avant le calcul des taux.

### Contrôle de cohérence sous éclairages perturbés

| Méthode | AUROC image macro | Précision groupée | Rappel groupé | FPR groupé | VP / 585 | FP / 315 |
|---|---:|---:|---:|---:|---:|---:|
| PatchCore WRN | 71,23 % | 82,46 % | 29,74 % | 11,75 % | 174 | 37 |
| B1 | 72,14 % | 80,95 % | 29,06 % | 12,70 % | 170 | 40 |
| B2-b | 64,20 % | 73,91 % | 14,53 % | 9,52 % | 85 | 30 |

## 2. Préparer les données officielles

Avec l’archive complète de la campagne, le module vérifie d’abord son SHA-256, puis extrait les 4 619 PNG publics, masques inclus, dans un dossier neuf. Il rejette les images manquantes et les doublons de la liste attendue. L’empreinte de l’archive utilisée était `c0ded99ef32bfc8e352d52beb44515e5b292b8598cb963aadfa91ca0763505e4`. Une archive différente doit être vérifiée auprès de l’éditeur avant de modifier ce protocole.

```sh
python -m lightshift.eval.ad2_data data/mvtec_ad_2.tar.gz data/mvtec_ad_2_public
```

Si l’archive officielle est déjà décompressée, utiliser directement son dossier de catégories comme `--data-root`. Pour chaque catégorie, les chemins requis sont `train/good`, `validation/good`, `test_public/good`, `test_public/bad` et `test_public/ground_truth/bad`. Le contrôle vérifie la liste exacte des PNG publics et ignore les autres lots.

Pour les nouvelles exécutions, le champ `archive_checksum_verified` indique la présence du reçu `archive.sha256` créé par l’extracteur ci-dessus. Une extraction externe sans reçu donnera `false`. Ce reçu ne contrôle pas les modifications ultérieures du contenu des fichiers. Les configurations historiques `can` et `fabric` ont conservé `false` car les essais ont précédé la réception complète de l’archive. Ces deux lots ont été recoupés ensuite avec les entrées de l’archive complète.

## 3. Recalculer les scores et les métriques pixel

La commande suivante traite les huit catégories. Choisir un répertoire distinct des résultats publiés. Le programme refuse de remplacer un résultat existant. Pour calculer une seule catégorie ou reprendre une campagne, ajouter `--category can` ou le nom d’une autre catégorie manquante. La sélection du périphérique est automatique et peut être forcée avec `--device cpu` ou `--device cuda`.

```sh
python -m lightshift.eval.ad2_public run --data-root data/mvtec_ad_2_public --results data/ad2-reproduction
python -m lightshift.eval.ad2_public summarize --results data/ad2-reproduction
```

Les images entières sont ramenées à 224 × 224 par interpolation bilinéaire. Les masques sont réduits avec le filtre BOX de Pillow puis binarisés à une valeur strictement positive. La graine 0 détermine la sélection des centres et les transformations B1. Les images de banque et de validation sont saines et en éclairage régulier.

- **PatchCore WRN** conserve 10 % des descripteurs issus des images originales.
- **B1** fournit une seconde vue par image et conserve 5 % des descripteurs des deux vues. Le nombre final de vecteurs est identique pour les trois méthodes.
- **B2-b** calcule les moments de la source, puis normalise chaque carte de caractéristiques de la banque et des requêtes avant l’agrégation locale.

Pour chaque méthode, les seuils image et pixel sont ajustés séparément avec la moyenne plus trois écarts-types de population des scores de validation. Un score déclenche une alarme quand il dépasse strictement son seuil. Aucun seuil conforme B3 n’est ajusté sur les conditions réelles. Les métriques pixel utilisent l’AU-PRO limitée à 5 % de FPR et le F1 au seuil de validation. Les parcours CPU et GPU peuvent produire des écarts numériques dans la sélection gloutonne des centres. La régénération des synthèses à partir des scores déposés se vérifie séparément en section 1.

## 4. Préparer localement les cartes pour le test privé

Cette étape facultative demande les images privées et le paquet `tifffile`. Le script d’export écrit une méthode par dossier. Il ne se connecte à aucun serveur d’évaluation. Les résultats du rapport concernent exclusivement le test public.

```sh
python -m pip install tifffile
python -m lightshift.eval.ad2_data data/mvtec_ad_2.tar.gz data/mvtec_ad_2_complete --include-private
python -m lightshift.eval.ad2_private --data-root data/mvtec_ad_2_complete --method vanilla --output data/ad2-vanilla
```

Les cartes sont calculées sur `test_private` et `test_private_mixed`, sans utiliser `test_public`. Les normales de validation en éclairage régulier déterminent le seuil pixel. Chaque méthode produit 4 090 cartes TIFF monocanal en float16 et 4 090 masques PNG binaires (0 ou 255), à 224 × 224. Les méthodes `b1` et `b2b` se préparent séparément avec un chemin de sortie neuf.

Placer les utilitaires officiels téléchargés depuis MVTec dans un dossier accessible. Pour contrôler et compresser les cartes, adapter le chemin du script officiel et exécuter dans un répertoire où le nom d’archive est disponible

```sh
python data/MVTecAD2_public_code_utils/check_and_prepare_data_for_upload.py data/ad2-vanilla
```

Le vérificateur local de l’éditeur écrit `ad2-vanilla.tar.gz` dans le répertoire courant. La vérification locale du format n’attribue aucun score officiel. L’envoi éventuel relève du [serveur MVTec](https://www.benchmark.mvtec.com/).

## 5. Tests indépendants des données

```sh
python -m pytest -q tests/test_ad2_public.py
```

Les tests couvrent l’extraction sélective, la séparation des lots, les seuils, la génération de scores avec un extracteur CPU synthétique, les contrôles de cohérence et la pondération des moyennes. Le test du format TIFF privé est ignoré si `tifffile` est absent.
