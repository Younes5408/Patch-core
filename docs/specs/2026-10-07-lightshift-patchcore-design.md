# LightShift-PatchCore : design global et spec du sous-projet 1 (socle)

- Date : 2026-10-07
- Statut : design validé en conversation, spec en attente de relecture
- Source : `sujet_LightShift_PatchCore.docx`

## 1. Objectif

Montrer que la dégradation de PatchCore sous changement d'éclairage relève surtout d'une dérive de calibration (le seuil devient faux) plutôt que d'une perte de pouvoir discriminant (AUROC), et la corriger sans réentraînement par alignement de statistiques de caractéristiques (B2) et seuil conforme (B3).

Le projet réussit si, à la fin :

1. PatchCore vanilla est reproduit à ± 1 point des valeurs publiées sur 3 catégories.
2. L'étude diagnostique QR1/QR2 établit, chiffres et intervalles de confiance à l'appui, la part de la dégradation due au classement et celle due à la calibration.
3. B2, B3 et B1 sont évalués par ablation, y compris là où ils échouent.
4. Les méthodes sont comparées à EfficientAD et à une méthode d'adaptation de la littérature.
5. Une validation externe est obtenue sur MVTec AD 2 via le serveur public.
6. Un tiers peut reproduire les résultats à partir du dépôt et du guide seuls.

Un résultat négatif (B2 + B3 insuffisants) reste un succès si les points 1, 2 et 6 sont tenus : l'étude diagnostique est alors le livrable principal.

## 2. Décisions de cadrage

| Sujet | Décision | Raison |
|---|---|---|
| Équipe | Solo, tous les rôles | Choix de l'auteur |
| Durée | 8 semaines, compressible à 6 | Échéance réelle de 6 à 8 semaines |
| Calcul | Développement et tests en local sur CPU ; extraction et expériences sur GPU Kaggle ou Colab | Machine locale sans GPU, i7-6600U double cœur, 16 Go de RAM, 26 Go de disque libre |
| Base de code | PatchCore réécrit ; anomalib sert d'oracle et fournit EfficientAD | B2 s'insère entre extraction et kNN ; maîtrise du code pour la soutenance |
| Backbone | WideResNet-50, layer2 + layer3 | Configuration de l'article, nécessaire au GO/NO-GO 1 |
| Backbone alternatif (ajout du 2026-11-16) | DINOv2 ViT-S/14 à 448 px, comparé à WideResNet-50 dans SP2b ; règle de décision consignée dans `docs/hypotheses.md` | Entraînement auto-supervisé avec fortes augmentations de couleur : dérive attendue plus faible sous changement d'éclairage. Littérature : plus faible que WRN-50 en PatchCore à 224 px (environ −3 points d'AUROC image), compétitif à haute résolution (AnomalyDINO, WACV 2025) ; aucune comparaison publiée sous décalage d'éclairage |
| Modèle de comparaison | EfficientAD (via anomalib), sur le sous-ensemble d'ablation, une graine | Choix de l'auteur ; entraînement long, donc périmètre réduit |
| Méthode d'adaptation de la littérature | Adaptation des statistiques BatchNorm au test (Schneider et al., 2020), avec les chiffres publiés de RoDA (arXiv 2503.14910) cités à titre indicatif ; SPARC (arXiv 2608.18585) à évaluer comme alternative avant SP6 | Aucun dépôt public trouvé pour RoDA (recherches du 2026-10-07 et du 2026-10-08) |
| Dépôt Git | Initialisé dans le sous-projet 1 ; aucun commit ni push sans demande explicite ; aucune attribution à une IA | Règles de l'auteur |

## 3. Périmètre

**Inclus**

- PatchCore vanilla, générateur de décalages photométriques, métriques image et pixel.
- Étude diagnostique QR1/QR2.
- B2 (variantes a, b, c), B3, B1 à budget de coreset égal.
- B0 (ajout du 2026-11-22) : prétraitement photométrique par image, sans image cible, comme témoin simple des briques au niveau des caractéristiques.
- Ablations obligatoires du sujet, courbe en n, 3 graines, intervalles de confiance par bootstrap, tests appariés.
- EfficientAD et une méthode d'adaptation de la littérature.
- MVTec AD 2 avec soumission au serveur.
- QR5 (coût) et QR6 (limites : flou, perspective).
- Rapport au format article (environ 8 pages), guide de reproductibilité.

**Réduit**

- API FastAPI et application web → démo légère (notebook ou Gradio) : choix d'un éclairage, comparaison vanilla contre méthode proposée.
- Docker, CI, MLflow → tests `pytest` en local et journal d'expériences en fichiers.

**Exclu** : B4 (adaptateur appris), VisA.

## 4. Feuille de route

Chaque sous-projet suit son propre cycle spec → plan → implémentation. Ce document ne détaille que le sous-projet 1 (section 7).

| Sem. | Sous-projet | Point de contrôle |
|---|---|---|
| 1 | SP1 Socle : dépôt, environnement, données, décalages, PatchCore vanilla, métriques, hypothèses consignées, lecture des règles du serveur MVTec AD 2 | GO/NO-GO 1 : vanilla à ± 1 point des valeurs publiées sur 3 catégories |
| 2 | SP2 Pilote QR1/QR2 : dérive des statistiques par couche, AUROC contre F1 au seuil source et au seuil oracle | Dégradation établie ; sinon durcir les décalages ou reformuler |
| 2-3 | SP2b Backbone (ajout du 2026-11-16) : DINOv2 ViT-S/14 contre WideResNet-50, conditions de validation de la phase A, 3 catégories de développement ; témoin facultatif ViT-S supervisé ImageNet | Règle H-B de `docs/hypotheses.md` : DINOv2 retenu ou écarté. Retenu : SP3 à SP5 portent sur les deux backbones (avant et après chaque brique). Écarté : résultat négatif rapporté, suite sur WRN-50 seul |
| 3 | SP3 B0, B2 (a, b, c) et B3, tests de couverture sur données simulées | B0/B2/B3 fonctionnels et testés |
| 4 | SP4 B1 à budget égal | GO/NO-GO 2 : au moins une brique améliore la métrique cible ; sinon bascule vers l'étude diagnostique |
| 5 | SP5 Expériences complètes : ablations, courbe en n, graines, statistiques | Tableaux avec intervalles de confiance |
| 6 | SP6 Comparateurs et soumission MVTec AD 2 | Résultats externes obtenus |
| 7 | SP7 QR5, QR6, démo, guide de reproductibilité | Reproduction à partir du guide seul |
| 8 | SP8 Rapport et marge | Rapport rendu |

**Version 6 semaines** : B1 se réduit à une configuration fusionnée dans SP3 ; SP7 se limite au tableau de coût ; le rapport s'écrit au fil de l'eau.

**Catégories** : tableau principal sur les 15 catégories de MVTec AD. Ablations fines sur 5 à 6 catégories choisies après le pilote ; ce choix repose sur la dégradation observée et sera déclaré comme tel dans le rapport.

## 5. Architecture

### 5.1 Flux en deux étages

**Étage 1, GPU (Kaggle).** images → décalage → backbone → cartes layer2/layer3 en mémoire → transformation de caractéristiques (identité, ou B2) → agrégation de patchs → kNN contre la banque (vanilla ou B1) → scores image et cartes d'anomalie → métriques pixel.

L'étage 1 ne persiste que :

- une table de scores, une ligne par image × condition × méthode × graine (identifiant d'image, étiquette, rôle calibration ou test, score image) ;
- les métriques pixel par configuration ;
- les statistiques de canal agrégées par condition et par couche.

**Étage 2, CPU (local).** tables de scores → seuils (source, oracle, conforme) → métriques image, courbe en n, bootstrap, tests appariés, figures.

Les cartes du backbone ne sont pas stockées sur disque : environ 1,2 Mo par image en demi-précision, soit environ 2,5 Go par catégorie pour 16 conditions (estimation). Les variantes de B2 tournent donc à l'étage 1, où les cartes sont extraites une fois par condition et réutilisées en mémoire. B3 et toutes les statistiques ne dépendent que des scores et se rejouent en local.

### 5.2 Structure du dépôt

```
lightshift/
  data/       index MVTec AD et AD 2, décalages photométriques, découpages
  features/   backbone et extraction layer2/layer3
  patchcore/  agrégation de patchs, coreset, banque mémoire, scoring kNN
  adapt/      B1, B2, B3 (à partir de SP3)
  eval/       métriques, statistiques, dérive
  baselines/  comparateurs (SP6), même format de table de scores
configs/      une config YAML par expérience
notebooks/    lanceurs Kaggle et figures, sans logique métier
tests/        pytest
results/      un dossier par run
docs/         hypothèses, valeurs de référence, specs, guide
```

### 5.3 Points d'extension prévus dès le socle

- **B0** (ajout du 2026-11-22) : une transformation d'image appliquée après le décalage et avant la normalisation ImageNet du backbone, identique pour la banque, la calibration et le test. Méthode fixée dans `docs/hypotheses.md`.
- **B2** : une fonction `feature_transform` appliquée au dictionnaire de cartes entre l'extraction et l'agrégation de patchs. Identité dans SP1.
- **B1** : la construction de la banque accepte une fonction d'augmentation d'image. Aucune dans SP1.
- **B3** : opère sur les tables de scores, à l'étage 2. Rien à prévoir dans SP1 au-delà du format de table.

### 5.4 Journal d'expériences

Chaque run écrit `results/<run_id>/` : `config.yaml`, `meta.json` (graine, puis une entrée par session : commit Git, date, versions des bibliothèques, matériel), `scores.parquet`, `pixel_metrics.json`. Les résultats sont écrits catégorie par catégorie, pour qu'une session interrompue ne perde que la catégorie en cours. Un run peut être repris dans le même dossier ; la reprise est refusée si la config a changé.

## 6. Protocole expérimental

### 6.1 Découpages sur MVTec AD

- **Banque** : images normales d'entraînement, moins la réserve.
- **Réserve de calibration** : `min(50, ⌊N_train / 3⌋)` images normales d'entraînement par catégorie, tirées avec graine, jamais dans la banque. Non décalées, elles fixent le seuil source. Décalées, elles servent d'images normales cibles pour B2 et B3.
- **Test** : le jeu de test officiel, décalé selon la condition. Aucune image de test ne sert à calibrer.
- **Reproduction (GO/NO-GO 1)** : réserve nulle, banque sur l'entraînement complet.

### 6.2 Garde-fous anti-fuite

- Une vérification à l'exécution interrompt le run si banque, calibration et test partagent un identifiant d'image.
- Quand B2 et B3 sont combinés, les statistiques de B2 et le seuil de B3 utilisent deux sous-ensembles disjoints des images cibles ; n désigne leur total.
- Les hyperparamètres sont réglés sur 3 catégories de développement (`bottle`, `carpet`, `capsule`) avec les sévérités de validation, puis gelés. Ces catégories sont signalées dans les tableaux.
- B1 est rapporté séparément selon que la famille de décalage testée figurait ou non dans ses augmentations.
- Le coreset est construit après le découpage, jamais avant.

### 6.3 Conditions

Une condition de référence (aucun décalage) et 5 familles × 3 sévérités, soit 16 conditions de test. Deux sévérités de validation par famille, réservées aux catégories de développement. Paramètres en section 7.3.

### 6.4 Seuil conforme (B3)

- Seuil = le k-ième plus **petit** des n scores de calibration, avec k = ⌈(n+1)(1−α)⌉. Le sujet écrit « plus grand », ce qui donnerait un seuil trop bas (environ 90 % de fausses alarmes pour n = 20, α = 0,1) ; la règle standard est retenue.
- Le seuil n'existe que si n ≥ 1/α − 1. En dessous, il est infini et ne rejette rien.
- Grille : n ∈ {0, 1, 5, 10, 20, 50}. α = 0,1 en principal (défini pour n ≥ 9), α = 0,2 en secondaire (défini pour n ≥ 4).
- La garantie est marginale : elle porte sur la moyenne du FPR sur les tirages de calibration. À n = 20 et α = 0,1, le FPR d'un tirage donné a un écart-type d'environ 6 points. Le FPR est donc évalué sur au moins 100 tirages de calibration.
- MVTec AD compte peu d'images normales de test par catégorie (20 pour `bottle`). Le FPR est rapporté par catégorie et agrégé sur les catégories, avec intervalle de confiance.

### 6.5 Graines et statistiques

Trois graines pour le coreset et pour le tirage de la réserve. Intervalles de confiance par bootstrap sur les images. Tests appariés entre méthodes. Résultats par catégorie, y compris les échecs.

### 6.6 MVTec AD 2

Faits vérifiés le 2026-10-07 dans l'article et sur la page officielle :

- Entraînement et validation : images normales, éclairage régulier uniquement.
- `test_public` : petit, annoté, couvre tous les éclairages.
- `test_private` : éclairage régulier, sans annotation publique.
- `test_private_mixed` : éclairages vus et non vus, tirés au hasard par image, sans annotation publique.
- Le serveur (benchmark.mvtec.com) évalue la segmentation : AU-PRO à 5 % de FPR sur les cartes continues, et un F1 pixel sur des cartes binarisées soumises en plus. Le seuil de référence de l'article est la moyenne plus trois écarts-types des images de validation.
- Licence CC BY-NC-SA 4.0.

Conséquences :

- B2-a et B3 ne sont pas applicables tels quels sur les jeux privés, faute d'images normales cibles identifiées. Soumissions prévues : vanilla, B1, B2-b, et une variante de B2-a dont les statistiques viennent des images de test non annotées, signalée comme hypothèse différente.
- Le même seuil appliqué à `test_private` et à `test_private_mixed` mesure la dérive de calibration en éclairage réel.
- B2-a et B3 complets sont étudiés en local sur `test_public`, avec des intervalles larges.
- Au plus 4 soumissions.

Relevé le 2026-10-08 dans les utilitaires officiels (`MVTecAD2_public_code_utils`) :

- Une soumission contient `anomaly_images/` (cartes continues en `.tiff`, obligatoire) et `anomaly_images_thresholded/` (cartes binarisées en `.png`, facultatif, nécessaire aux métriques dépendant du seuil). On soumet donc des cartes binarisées, pas un seuil numérique.
- Les fichiers des jeux privés s'appellent `NNN_regular` (`test_private`) et `NNN_mixed` (`test_private_mixed`) : l'éclairage d'une image du jeu mixte n'est pas identifiable.
- `test_public` est rangé en `good/` et `bad/`. Le nommage des éclairages par image reste à constater au téléchargement du jeu.

Restent à relever : le quota de soumissions du serveur (compte à créer par l'auteur) et la taille du jeu à télécharger.

## 7. Spec du sous-projet 1 (socle)

### 7.1 Livrables

1. Dépôt Git initialisé, `.gitignore` couvrant `.venv/`, `data/` et les gros artefacts.
2. Paquet `lightshift` installable, avec les modules `data`, `features`, `patchcore`, `eval`.
3. Lanceur en ligne de commande : une config YAML en entrée, un dossier de run en sortie.
4. Notebook Kaggle qui clone le dépôt, installe le paquet et lance une config.
5. Suite `pytest` exécutable en local sans jeu de données.
6. `docs/reference_values.md` : valeurs publiées par catégorie, avec numéro de tableau de l'article.
7. `docs/hypotheses.md` : hypothèses chiffrées (section 7.10).
8. Compte rendu du GO/NO-GO 1 : nos valeurs, valeurs publiées, valeurs anomalib, écarts.

### 7.2 PatchCore vanilla

| Paramètre | Valeur |
|---|---|
| Backbone | `wide_resnet50_2` de torchvision, poids `IMAGENET1K_V1`, gelé |
| Entrée | redimensionnement à 256, recadrage central à 224, normalisation ImageNet |
| Couches | layer2 (512 canaux, 28 × 28) et layer3 (1024 canaux, 14 × 14) |
| Agrégation locale | voisinage 3 × 3, pas de 1 |
| Fusion | layer3 suréchantillonnée en bilinéaire à 28 × 28, chaque couche ramenée à 1024 dimensions par moyenne adaptative, puis fusion à 1024 dimensions |
| Coreset | k-centres glouton, projection aléatoire à 128 dimensions, fraction 10 % (1 % et 25 % en ablation) |
| Score de patch | distance au plus proche voisin (k = 1) |
| Score image | maximum des scores de patch |
| Carte d'anomalie | suréchantillonnage bilinéaire à 224 × 224, lissage gaussien σ = 4 |
| kNN | distances exactes par blocs en PyTorch, sans faiss |

### 7.3 Générateur de décalages

Les décalages s'appliquent à l'image RVB en flottants dans [0, 1], après recadrage et avant normalisation ImageNet ; le résultat est borné à [0, 1]. Chaque image reçoit un générateur aléatoire dérivé de (graine globale, famille, sévérité, identifiant d'image), pour que le résultat ne dépende ni de l'ordre ni de la taille des lots.

| Famille | Transformation | Test (sévérités 1, 2, 3) | Validation |
|---|---|---|---|
| Gamma | I^γ | γ = 1,5 ; 2,0 ; 3,0 | 1,25 ; 2,5 |
| Luminosité | g · I | g = 1,25 ; 1,5 ; 2,0 | 1,35 ; 1,75 |
| Contraste | m + c · (I − m), m = moyenne de l'image | c = 0,7 ; 0,5 ; 0,3 | 0,6 ; 0,4 |
| Température de couleur | gains (1 + t, 1, 1 − t) sur R, V, B | t = 0,1 ; 0,2 ; 0,3 | 0,15 ; 0,25 |
| Ombrage directionnel | I · (1 − a · u), u ∈ [0, 1] projection sur une direction θ tirée par image | a = 0,3 ; 0,5 ; 0,7 | 0,4 ; 0,6 |

Ces valeurs sont des propositions de départ, définies dans `lightshift/data/shifts.py`. Chaque run consigne dans son `config.yaml` la liste des conditions réellement appliquées (famille et paramètre), et la reprise d'un run est refusée si elles ont changé. Le pilote peut les durcir ou ajouter le sens opposé (sous-exposition, par exemple) ; toute modification est consignée avant de lancer les conditions de test.

### 7.4 Données

- **Tests unitaires** : images synthétiques générées dans les tests, sans téléchargement.
- **Local** : la catégorie `bottle` de MVTec AD, pour un run de bout en bout sur CPU.
- **Kaggle** : MVTec AD complet, attaché au notebook depuis un jeu public hébergé sur Kaggle, ou téléchargé depuis le site MVTec.
- L'index d'une catégorie liste, pour chaque image : identifiant stable, chemin, découpage, étiquette, type de défaut, chemin du masque.
- Les masques suivent le même redimensionnement et recadrage que les images, puis sont binarisés à 0,5.

### 7.5 Métriques

- **Image** : AUROC, précision moyenne, F1 et FPR à un seuil donné, meilleur F1 sur tous les seuils (seuil oracle).
- **Pixel** : AUROC pixel ; AU-PRO normalisé avec limite de FPR paramétrable (0,3 pour MVTec AD, 0,05 pour MVTec AD 2), régions par composantes connexes.
- Implémentation propre, vérifiée sur cas jouets, recoupée dans les tests par un balayage de seuils indépendant, et recoupée avec l'AU-PRO d'anomalib sur Kaggle.

### 7.6 Interfaces des modules

| Module | Rôle | Entrée → sortie | Dépend de |
|---|---|---|---|
| `data.mvtec` | Indexer une catégorie | racine, catégorie → liste d'échantillons | système de fichiers |
| `data.splits` | Découper et vérifier | échantillons, taille de réserve, graine → banque, calibration, test ; lève une erreur en cas de recouvrement | aucun |
| `data.shifts` | Décaler une image | image, famille, paramètre, générateur → image | aucun |
| `features.extractor` | Extraire les cartes | lot d'images → dictionnaire couche → tenseur | torchvision |
| `patchcore.embed` | Agréger les patchs | dictionnaire de cartes → descripteurs de patchs et forme de grille | aucun |
| `patchcore.coreset` | Sous-échantillonner | descripteurs, fraction, graine → indices | aucun |
| `patchcore.memory` | Scorer | banque, descripteurs → scores de patch, score image, carte d'anomalie | aucun |
| `eval.metrics` | Mesurer | scores, étiquettes, cartes, masques → métriques | scikit-learn, SciPy |
| `pipeline` | Enchaîner l'étage 1 | images, condition → banque, scores image, cartes d'anomalie | `data`, `features`, `patchcore` |
| `config` | Lire et valider une config | fichier YAML → config typée | PyYAML |
| `journal` | Tenir le dossier de run | tables et métriques → fichiers ; reprise ; synthèse | pandas, pyarrow |
| `run` | Orchestrer | config YAML → dossier de run | tous |

### 7.7 Environnement

- **Local** : environnement `uv` isolé sur le Python 3.14 du système, sans y installer de paquet. PyTorch et torchvision y sont figés aux versions CPU 2.11.0 et 0.26.0 : Smart App Control, actif sur ce poste, bloque une DLL de PyTorch 2.14.1 et accepte celles-ci. Cette contrainte ne touche que le verrouillage local, pas les dépendances déclarées du paquet. Dépendances : PyTorch et torchvision (CPU), NumPy, SciPy, scikit-learn, pandas, pyarrow, Pillow, PyYAML, tqdm, pytest.
- **Kaggle** : installation du paquet depuis le dépôt cloné ; anomalib installé uniquement dans le notebook de recoupement.
- `requires-python = ">=3.11"`, pour rester compatible avec l'image Kaggle.
- Versions figées par `uv.lock`.

### 7.8 Tests

- **Métriques** : AUROC, précision moyenne, F1, FPR et AU-PRO contre des valeurs calculées à la main.
- **Décalages** : identité au paramètre neutre, déterminisme sous graine, indépendance à l'ordre des lots, valeurs dans [0, 1].
- **Découpages** : tailles attendues, déterminisme, erreur levée en cas de recouvrement.
- **Agrégation de patchs** : formes de sortie, grille 28 × 28 pour une entrée de 224.
- **Coreset** : taille égale au budget, déterminisme, indices uniques.
- **Banque** : distance nulle pour un descripteur présent dans la banque ; score image égal au maximum des scores de patch.
- **Bout en bout** : sur images synthétiques, les images avec défaut obtiennent un score supérieur aux images normales (AUROC de 1,0). Ce test charge le backbone et est marqué lent.

### 7.9 Critères d'acceptation (GO/NO-GO 1)

1. `uv run pytest` passe en local.
2. Un run vanilla complet sur `bottle` se termine en local sur CPU et écrit un dossier de run conforme.
3. Sur Kaggle, pour `bottle`, `carpet` et `capsule`, avec un coreset à 10 % : l'AUROC image et l'AUROC pixel sont à ± 1,0 point des valeurs publiées par catégorie pour ce même coreset, et à ± 1,0 point des valeurs obtenues avec anomalib dans la même session.
4. L'AU-PRO est rapporté et comparé à titre indicatif, les implémentations différant entre auteurs.

anomalib n'est pas une copie de l'implémentation officielle : sa version 2.1.0 concatène les couches en 1536 dimensions, sans réduction à 1024, et utilise 9 voisins par défaut (réglé à 1 dans notre recoupement). Un écart avec anomalib seul appelle donc une analyse, pas une conclusion immédiate.

En cas d'échec au critère 3 : comparer les sorties intermédiaires à celles d'anomalib (cartes, descripteurs, scores) pour localiser l'écart ; extension d'une semaine au plus, comme le prévoit le sujet.

Valeurs publiées pour PatchCore-10 % (article, tableaux S1 et S2), AUROC image puis AUROC pixel : `bottle` 100 et 98,6 ; `carpet` 98,7 et 99,1 ; `capsule` 97,8 et 98,9.

### 7.10 Hypothèses à consigner avant le pilote

Propositions de départ, à confirmer ou modifier par l'auteur avant le commit d'horodatage.

| Question | Prédiction chiffrée |
|---|---|
| QR1 | ρ de Spearman entre dérive de canal et AUROC image ≤ −0,7 (médiane sur les catégories), sur les 15 conditions décalées |
| QR2 | À sévérité 2, chute médiane d'AUROC image < 5 points et chute médiane de F1 au seuil source > 20 points ; le seuil oracle récupère au moins la moitié de la chute de F1 |
| QR3 | B2 récupère au moins 50 % de la chute d'AUROC ; avec B3 (n = 20, α = 0,1), le FPR moyen sur 100 tirages est ≤ α + 0,02 |
| QR4 | À n = 20, B2-a atteint au moins 95 % du gain obtenu à n = 50 |
| QR5 | Surcoût de latence d'inférence de B2 et B3 < 5 % ; à budget de coreset égal, le surcoût de B1 porte sur le temps de construction de la banque (au moins proportionnel au nombre d'augmentations), pas sur la latence d'inférence |
| QR6 | Sur flou et perspective, B2 + B3 récupère moins de 25 % de la chute |

## 8. Risques

| Risque | Atténuation | Repli |
|---|---|---|
| PatchCore vanilla ne se reproduit pas | Recoupement avec anomalib sur les sorties intermédiaires | Une semaine de plus sur SP1 |
| Disque local presque plein (26 Go) | Une seule catégorie en local ; aucune carte de backbone sur disque | Tout faire sur Kaggle |
| Quota GPU hebdomadaire de Kaggle | Extraction groupée par catégorie ; étage 2 hors GPU | Colab en complément |
| Pas de dégradation mesurable | Durcir les décalages, ajouter le sens opposé | Reformuler en étude de limites |
| B2 et B3 n'améliorent pas | Analyse QR1/QR2 | Étude diagnostique comme livrable |
| Quota du serveur MVTec AD 2 | Au plus 4 soumissions, validées d'abord sur `test_public` | MVTec AD + décalages synthétiques seuls |
| Pas de code public pour RoDA | Constaté le 2026-10-08 | Adaptation BatchNorm au test, chiffres de RoDA cités à titre indicatif |
| Travaux très proches publiés en août 2026 : SPARC (arXiv 2608.18585) et NFAD (arXiv 2608.29112) | Les lire avant SP3 ; situer B2-a par rapport à SPARC, B1 et B2-b par rapport à NFAD | Recentrer la contribution sur l'analyse classement contre calibration et sur B3 |
| EfficientAD trop long à entraîner | Sous-ensemble d'ablation, une graine | Réduire à 3 catégories |
| B0 annule les décalages globaux simulés parce qu'il en inverse la formule : le banc synthétique paraît résolu | Prédiction datée (H-B0) séparant familles globales et ombrage ; résultats sur les éclairages réels de MVTec AD 2 | Présenter ce résultat comme une limite du banc synthétique |
| B0 efface des défauts de couleur (carpet « color », pill, metal_nut « color ») | AUROC par type de défaut, comparé à vanilla | Signaler les catégories où B0 dégrade |
| DINOv2 moins bon que WRN-50 sous éclairage normal (petits défauts, défauts de couleur) | Résolution 448 px ; critère d'AUROC de référence dans la règle H-B ; résultats par type de défaut | Garder WRN-50 seul ; rapporter DINOv2 comme résultat négatif |
| Le bras DINOv2 double le temps GPU de SP3 à SP5 | Bras DINOv2 limité au sous-ensemble d'ablation (5 à 6 catégories) | Ne garder que vanilla et la meilleure combinaison de briques pour DINOv2 |
| Peu d'images normales de test par catégorie | FPR agrégé sur les catégories, avec intervalle | Rapporter la limite |

## 9. Points ouverts

- Faire valider par l'encadrant les deux corrections sur B3 (section 6.4) et la limite d'applicabilité sur MVTec AD 2 (section 6.6).
- Créer le compte sur le serveur MVTec AD 2 et relever le quota de soumissions (action de l'auteur).
- Relever la taille du jeu MVTec AD 2 et le nommage des éclairages dans `test_public`, au téléchargement.
- Positionnement : d'après son résumé, SPARC calibre un détecteur à partir de quelques images normales vérifiées, en interceptant les caractéristiques de patch entre l'encodeur et le détecteur, sans rétropropagation. C'est très proche de B2-a. NFAD traite le cas sans données cibles. À lire, puis à signaler à l'encadrant avant de revendiquer une contribution.
- Confirmer les prédictions chiffrées de la section 7.10 avant le pilote.
- SP2b : lire Kromp (AIRoV 2023, « Robustness of One-Class Visual Anomaly Detection Methods », PatchCore sous éclairage simulé, travail le plus proche) et la table des backbones du supplément de PatchCore (table S6) avant de lancer la comparaison. Poids DINOv2 à téléverser comme jeu de données Kaggle (pas d'Internet dans les sessions).
- Licences MVTec non commerciales, propriété intellectuelle et co-signature : à clarifier avec l'établissement, comme le demande le sujet.
