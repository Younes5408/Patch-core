# LightShift-PatchCore : spec du sous-projet 2 (étude pilote QR1/QR2)

- Date : 2026-11-09
- Statut : en attente de relecture par l'auteur
- Spec globale : `docs/specs/2026-10-07-lightshift-patchcore-design.md` (elle fait autorité en cas de conflit)
- Prérequis : GO/NO-GO 1 validé. Le code de ce sous-projet peut être écrit avant, mais aucune mesure sous les conditions de test n'est lancée tant que le GO/NO-GO 1 n'est pas tenu.

## 1. Intention

Montrer à l'encadrant ce qui arrive à PatchCore quand l'éclairage change, et pourquoi. La question centrale : sous décalage, le modèle perd-il sa capacité à classer les pièces défectueuses au-dessus des normales (AUROC), ou est-ce surtout son seuil qui devient faux (F1 et fausses alarmes au seuil d'origine) ?

Le livrable est un **notebook de présentation** avec graphiques et explications en français, qui raconte la démarche suivie, les résultats chiffrés et ce qu'ils signifient (demande de l'auteur).

## 2. Objectifs, non-objectifs, anti-objectifs

**Objectifs**

- Mesurer, sur les 15 catégories de MVTec AD et les 16 conditions de test (référence + 5 familles × 3 sévérités) : AUROC image, précision moyenne, F1 et FPR au seuil source, meilleur F1 (seuil oracle), AUROC pixel, AU-PRO.
- Mesurer la dérive des statistiques de canal du réseau sous chaque condition.
- Trancher QR1 et QR2 contre les prédictions consignées dans `docs/hypotheses.md`, avec intervalles de confiance.
- Désigner les 5 à 6 catégories où la lumière gêne le plus, pour les ablations de SP5.

**Non-objectifs**

- Aucune méthode de correction (B1, B2, B3) : elles relèvent de SP3 et SP4.
- Pas de trois graines ici : une graine (0), les trois graines viennent en SP5.
- Pas de MVTec AD 2.

**Anti-objectifs** (échec même si tout tourne)

- Un résultat obtenu avec une fuite de données (une image de test dans la banque ou dans la réserve).
- Des paramètres de décalage ou des règles d'analyse modifiés après avoir vu les résultats sous les conditions de test.
- Des chiffres sans marge d'erreur, ou des catégories défavorables omises.
- Si la lumière gêne peu : présenter ce résultat comme un échec. Dans ce cas, l'auteur veut prouver que le résultat est fiable (pas de fuite, marges d'erreur) et expliquer pourquoi le modèle résiste.

## 3. Déroulement

### Phase A : vérification sur les sévérités de validation

Sur les 3 catégories de développement (`bottle`, `carpet`, `capsule`), avec les conditions `validation` (11 conditions). C'est le seul endroit où l'on peut encore régler les décalages sans tricher.

- Si une dégradation nette apparaît (au moins une famille, à sa sévérité de validation la plus forte, fait chuter le F1 au seuil source de plus de 10 points en médiane sur les 3 catégories), on passe à la phase B sans rien changer.
- Sinon, **point de décision pour l'auteur** : durcir les décalages (ou ajouter le sens opposé, par exemple la sous-exposition) puis consigner les nouveaux paramètres avant la phase B ; ou garder les paramètres et mener l'étude de fiabilité décrite en section 2.

La phase A sert aussi à mesurer le temps de calcul réel sur Kaggle, pour planifier la phase B.

### Phase B : pilote complet

Les 15 catégories, conditions `test` (16 conditions), réserve `auto` (`min(50, ⌊N_train / 3⌋)`), coreset à 10 %, graine 0. Les résultats sont écrits catégorie par catégorie ; un run interrompu (limite de session Kaggle) se reprend dans le même dossier.

### Phase C : analyse et notebook

Le dossier de run est rapatrié en local (quelques Mo de tables) et versionné dans `results/`. Le notebook de présentation le lit, calcule l'analyse et trace les figures. Tout tourne sur CPU.

## 4. Ce qu'il faut ajouter au socle

### 4.1 Étage 1 (Kaggle) : statistiques de canal

En plus des scores, chaque run calcule, pour chaque catégorie, condition et représentation, la moyenne et l'écart-type de chaque canal, sur toutes les positions spatiales de toutes les images de la **réserve de calibration** décalée selon la condition. Jamais sur les images de test.

Trois représentations :

- `layer2` (512 canaux) et `layer3` (1024 canaux), cartes du backbone ;
- `patch` : les descripteurs de patchs à 1024 dimensions, c'est-à-dire ce que le kNN compare réellement.

Les statistiques sont écrites dans un nouveau fichier du dossier de run, `channel_stats.parquet` (catégorie, condition, représentation, canal, moyenne, écart-type), avec la même écriture par catégorie et la même reprise que les scores. Taille : environ 2 560 canaux × 16 conditions × 15 catégories, soit environ 600 000 lignes.

Une config `configs/pilot_validation.yaml` (phase A) et une config `configs/pilot.yaml` (phase B), et un notebook Kaggle `notebooks/kaggle_pilot.ipynb` qui lance une config, sur le modèle de `kaggle_vanilla_repro.ipynb`.

### 4.2 Étage 2 (local) : seuils et analyse

Toute la logique vit dans `lightshift/eval/`, testée par `pytest` ; le notebook ne fait qu'appeler ces fonctions et tracer.

- **Seuil conforme** : le k-ième plus petit des n scores, k = ⌈(n+1)(1−α)⌉ ; infini si n < 1/α − 1.
- **Seuil source** : le seuil conforme à α = 0,1 calculé sur les scores de la réserve **non décalée** (condition de référence). Il est appliqué tel quel à toutes les conditions.
- **Seuil oracle** : celui qui maximise le F1 sur le test de la condition (fonction `best_f1` existante).
- **Dérive** d'une représentation sous une condition : moyenne sur les canaux de |μ_cond − μ_ref| / σ_ref, où μ_ref et σ_ref sont les statistiques de la même réserve en condition de référence (σ_ref borné en dessous par 1e-6).
- **Intervalles de confiance** : bootstrap sur les images de test, 1 000 tirages, stratifié par étiquette (normal ou défectueux), percentiles 2,5 et 97,5, graine fixe.
- **Corrélation** : ρ de Spearman (SciPy).

### 4.3 Règles de décision de QR1 et QR2

`docs/hypotheses.md` laisse trois points ouverts. Ils sont fixés ici et seront ajoutés, datés, en bas de `docs/hypotheses.md` **avant** la phase B.

- **QR1** : pour chaque catégorie, ρ de Spearman entre la dérive de la représentation `patch` et l'AUROC image, sur les 15 conditions décalées. Prédiction tenue si la médiane des 15 ρ est ≤ −0,7. Une catégorie dont l'AUROC est identique sous les 15 conditions (ρ indéfini) est exclue de la médiane et signalée. `layer2` et `layer3` sont rapportées à titre secondaire.
- **QR2**, à sévérité 2, sur les 75 couples (catégorie, famille) :
  - chute d'AUROC = AUROC(référence) − AUROC(condition), médiane < 5 points ;
  - chute de F1 au seuil source = F1(référence) − F1(condition), médiane > 20 points ;
  - part récupérée par le seuil oracle = (meilleur F1(condition) − F1 source(condition)) / chute de F1 au seuil source, médiane ≥ 0,5, calculée seulement sur les couples où la chute de F1 dépasse 1 point.

### 4.4 Notebook de présentation

`notebooks/pilote_qr1_qr2.ipynb`, en français, lit un dossier de run et raconte, dans l'ordre :

1. La question et la démarche : protocole, découpages, garde-fous anti-fuite, ce qui est mesuré.
2. Des exemples d'images sous chaque famille et sévérité.
3. AUROC et F1 au seuil source selon la sévérité, par famille.
4. Seuil source contre seuil oracle : ce que coûte un seuil devenu faux.
5. Les scores des pièces normales sous référence et sous décalage, avec le seuil source : le graphique qui explique pourquoi le seuil casse.
6. Dérive des statistiques contre AUROC, avec le ρ de Spearman (QR1).
7. Un tableau des verdicts : chaque prédiction de `docs/hypotheses.md`, la valeur mesurée et son intervalle, tenue ou réfutée.
8. Les résultats par catégorie, y compris les défavorables, et les catégories retenues pour SP5.
9. Fiabilité : absence de fuite, marges d'erreur, limites (une seule graine, peu d'images normales de test par catégorie).

## 5. Contraintes

- Celles de la spec globale restent valables : pas de carte du backbone sur disque, anti-fuite vérifié à l'exécution, conventions de seuil (`score > seuil` rejette), identifiants en anglais, docstrings et messages en français.
- Nouvelles dépendances, uniquement dans un groupe de dépendances séparé : `matplotlib` pour les figures, `jupyter` pour exécuter le notebook en local. Le paquet installé sur Kaggle n'en dépend pas.
- Le notebook de présentation doit s'exécuter de bout en bout en local sur CPU, à partir des seules tables du dossier de run.
- Aucune modification des paramètres de décalage après la phase A sans consignation datée.

## 6. Tests

- Seuil conforme : valeurs à la main (n = 20, α = 0,1 donne le 19e plus petit), seuil infini sous n < 1/α − 1.
- Dérive : nulle quand la condition égale la référence ; valeur à la main sur un exemple jouet.
- Statistiques de canal : calculées uniquement sur la réserve (un test qui échoue si une image de test y entre) ; reprise d'un run sans doublon.
- Bootstrap : déterministe sous graine, intervalle qui contient la valeur ponctuelle.
- Règles QR1 et QR2 : verdicts corrects sur des tables jouets construites pour tenir ou réfuter chaque prédiction.
- Notebooks : chaque cellule compile ; le notebook de présentation s'exécute sur un petit dossier de run synthétique.

## 7. Décisions laissées au constructeur

Choix de l'endroit exact où collecter les statistiques dans le pipeline, format interne des fonctions d'analyse, mise en page des figures, découpage des modules dans `lightshift/eval/`.

## 8. Choix faits par l'auteur du design (à vérifier à la relecture)

- Une seule graine pour le pilote ; les trois graines en SP5.
- La représentation `patch` est la mesure principale de QR1, `layer2` et `layer3` sont secondaires.
- La médiane de QR2 porte sur les 75 couples (catégorie, famille) à sévérité 2.
- Seuil de « dégradation nette » de la phase A : 10 points de F1 au seuil source.
- Statistiques calculées sur la réserve de calibration, jamais sur le test.
- Le notebook de présentation tourne en local à partir des tables rapatriées de Kaggle, qui sont versionnées.
