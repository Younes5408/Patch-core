# Hypothèses consignées avant expérience

Ce fichier est écrit avant toute mesure sous décalage d'éclairage. La date du commit qui
l'introduit fait foi. Toute révision ultérieure s'ajoute en bas, datée, sans modifier le tableau.

Définitions : les 15 conditions décalées sont celles de `conditions_for("test")` ; la sévérité 2
est le deuxième paramètre de chaque famille ; le seuil source est le seuil conforme calculé sur la
réserve de calibration non décalée ; le seuil oracle est celui qui maximise le F1 sur le test.

| Question | Prédiction chiffrée | Réfutée si |
|---|---|---|
| QR1 | ρ de Spearman entre dérive de canal et AUROC image ≤ −0,7 (médiane sur les catégories), sur les 15 conditions décalées | ρ médian > −0,7 |
| QR2 | À sévérité 2 : chute médiane d'AUROC image < 5 points et chute médiane de F1 au seuil source > 20 points ; le seuil oracle récupère au moins la moitié de la chute de F1 | l'une des trois conditions est fausse |
| QR3 | B2 récupère au moins 50 % de la chute d'AUROC ; avec B3 (n = 20, α = 0,1), le FPR moyen sur 100 tirages de calibration est ≤ α + 0,02 | récupération < 50 %, ou FPR moyen > 0,12 |
| QR4 | À n = 20, B2-a atteint au moins 95 % du gain obtenu à n = 50 | gain à n = 20 < 95 % du gain à n = 50 |
| QR5 | Surcoût de latence d'inférence de B2 et B3 < 5 % ; à budget de coreset égal, le surcoût de B1 porte sur le temps de construction de la banque, pas sur la latence d'inférence | surcoût B2/B3 ≥ 5 %, ou latence d'inférence de B1 supérieure de plus de 5 % |
| QR6 | Sur flou et perspective, B2 + B3 récupère moins de 25 % de la chute | récupération ≥ 25 % |

Règle de B3 retenue : le seuil est le k-ième plus petit des n scores de calibration, avec
k = ⌈(n+1)(1−α)⌉ ; il n'est défini que si n ≥ 1/α − 1.

## Précisions du 2026-11-09, avant toute mesure sous décalage

Reprises mot pour mot de la section 4.3 de la spec du pilote
([`docs/specs/2026-11-09-sp2-pilote-design.md`](specs/2026-11-09-sp2-pilote-design.md)). Le tableau
ci-dessus n'est pas modifié.

- **QR1** : pour chaque catégorie, ρ de Spearman entre la dérive de la représentation `patch` et l'AUROC image, sur les 15 conditions décalées. Prédiction tenue si la médiane des 15 ρ est ≤ −0,7. Une catégorie dont l'AUROC est identique sous les 15 conditions (ρ indéfini) est exclue de la médiane et signalée. `layer2` et `layer3` sont rapportées à titre secondaire.
- **QR2**, à sévérité 2, sur les 75 couples (catégorie, famille) :
  - chute d'AUROC = AUROC(référence) − AUROC(condition), médiane < 5 points ;
  - chute de F1 au seuil source = F1(référence) − F1(condition), médiane > 20 points ;
  - part récupérée par le seuil oracle = (meilleur F1(condition) − F1 source(condition)) / chute de F1 au seuil source, médiane ≥ 0,5, calculée seulement sur les couples où la chute de F1 dépasse 1 point.

Critère de la phase A (section 3 de la même spec) : une dégradation nette apparaît si au moins une
famille, à sa sévérité de validation la plus forte, fait chuter le F1 au seuil source de plus de
10 points en médiane sur les 3 catégories de développement (`bottle`, `carpet`, `capsule`). Dans ce
cas, on passe à la phase B sans rien changer ; sinon, l'auteur décide de durcir les décalages (en
consignant les nouveaux paramètres ici, datés, avant la phase B) ou de mener l'étude de fiabilité.

## Ajout du 2026-11-16 : comparaison de backbones (SP2b), avant toute mesure avec DINOv2

Aucun run avec DINOv2 n'existe à cette date. Les résultats WideResNet-50 de la phase A
(`results/pilot_validation_20261116-091629/`) sont déjà connus ; la règle porte donc sur l'écart
entre les deux backbones, mesurés sur les mêmes images, découpages, conditions et graine.

- **Configuration fixée** : DINOv2 ViT-S/14, poids officiels, gelé, entrée 448 px, tokens de patch de
  la dernière couche (comme AnomalyDINO). Coreset 10 %, kNN k = 1, comme WideResNet-50.
- **Données** : conditions de validation de la phase A, catégories `bottle`, `carpet`, `capsule`.
  Les conditions de test ne servent jamais à choisir le backbone.
- **H-B** : la chute médiane d'AUROC image sous décalage (référence − condition, médiane sur les
  couples catégorie × condition) est plus faible d'au moins 30 % avec DINOv2 qu'avec WideResNet-50.
- **Garde-fou** : l'AUROC image médiane sous éclairage de référence de DINOv2 n'est pas inférieure de
  plus de 2 points à celle de WideResNet-50.
- **Décision** : DINOv2 est retenu si H-B et le garde-fou tiennent tous les deux ; SP3 à SP5 portent
  alors sur les deux backbones, avant et après chaque brique. Sinon, DINOv2 est rapporté comme
  résultat négatif et la suite se fait sur WideResNet-50 seul.
- **Rapporté à titre secondaire, sans effet sur la décision** : dérive des statistiques (QR1) par
  backbone, AUROC pixel, AUROC par type de défaut (en particulier les défauts de couleur), coût.

## Ajout du 2026-11-22 : B0, prétraitement photométrique, avant toute mesure avec B0

Aucun run avec B0 n'existe à cette date. Une seule méthode est fixée ici, pour ne pas en essayer
plusieurs et garder la meilleure.

- **Méthode fixée** : balance des blancs « monde gris » (chaque canal RVB multiplié pour que sa
  moyenne égale la moyenne des trois canaux), puis CLAHE sur le canal L de l'espace Lab (grille de
  8 × 8 tuiles, limite d'écrêtage 2,0 au sens d'OpenCV), retour en RVB. Appliquée après le décalage
  et avant la normalisation ImageNet, de façon identique aux images de la banque, de calibration et
  de test.
- **Données** : conditions de validation de la phase A, catégories `bottle`, `carpet`, `capsule`,
  sur WideResNet-50 ; répété sur DINOv2 si la règle H-B le retient.
- **Part récupérée** d'un couple (catégorie, condition) =
  (AUROC(B0, condition) − AUROC(vanilla, condition)) / (AUROC(vanilla, référence) − AUROC(vanilla, condition)),
  calculée seulement sur les couples où la chute de vanilla dépasse 1 point.
- **H-B0, familles globales** (`gamma`, `brightness`, `contrast`, `color_temp`) : part récupérée
  médiane ≥ 0,5.
- **H-B0, ombrage** (`shading`) : part récupérée médiane < 0,25.
- **Lecture** : si les deux tiennent, les décalages globaux simulés sont en grande partie corrigés par
  un simple prétraitement ; ce résultat est rapporté comme une limite du banc synthétique, et les
  éclairages réels de MVTec AD 2 deviennent le test décisif pour B1 et B2.
- **Rapporté à titre secondaire, sans effet sur les prédictions** : AUROC de B0 sous éclairage de
  référence comparée à vanilla, AUROC par type de défaut (en particulier les défauts de couleur),
  FPR au seuil source.

## Précisions d'implémentation du 2026-11-22, consignées avant lecture des résultats SP2b et B0

Les runs `sp2b_dinov2` et `b0_validation` ont été lancés sur Kaggle le 2026-11-22 ; ces précisions
sont écrites avant d'avoir vu leurs résultats et ne modifient pas les règles H-B et H-B0.

- **DINOv2** : les tokens de patch de la dernière couche ([B, 1024, 384] pour une entrée 448 px)
  sont remis en carte 32 × 32 et passent par exactement le même pipeline que WideResNet-50 :
  agrégation locale 3 × 3, réduction à 1024 dimensions, coreset 10 %, distance euclidienne au plus
  proche voisin. Seul le backbone change ; ni la distance cosinus ni le masquage d'AnomalyDINO ne
  sont repris. L'image est redimensionnée à 512 px puis recadrée à 448 px (même champ que 224 / 256
  pour WideResNet-50) ; les cartes d'anomalie sont rendues en 224 × 224, la taille des masques.
- **B0** : le CLAHE est réécrit en torch selon l'algorithme 8 bits d'OpenCV (le dépôt ne dépend ni
  d'OpenCV ni de scikit-image). Le notebook Kaggle de B0 le compare d'abord à
  `cv2.createCLAHE(2.0, (8, 8))` et consigne l'écart dans `clahe_vs_opencv.json`.
- **Référence** : WideResNet-50 sans prétraitement est le run de phase A déjà existant
  (`results/pilot_validation_20261116-091629/`) ; il n'est pas relancé. Les deux nouveaux runs
  portent sur les mêmes images, découpages, conditions et graine, ce que l'analyse vérifie.

## Proposition du 2026-11-23 : critère complémentaire de la phase A (en attente de l'encadrant)

**Statut : proposition, non adoptée.** Elle ne s'applique qu'après une ligne datée « Adoptée le … »
ajoutée en bas de cette section, avant tout run de la phase B. Le critère de la phase A et le
tableau ci-dessus ne sont pas modifiés.

**Constat.** Avec WideResNet-50, la phase A conclut « pas de dégradation nette » : la chute médiane
de F1 au seuil source est de 6,4 à 6,8 points selon la famille (seuil : 10). Pourtant, à
sévérité 2, le taux de fausses alarmes (FPR) au seuil source vaut 100 % en médiane dans toutes les
familles. Le F1 masque cet effondrement : le test de MVTec contient surtout des pièces
défectueuses (63 contre 20 dans `bottle`), donc un modèle qui rejette tout garde un F1 d'environ
86 %. Le même biais touche la deuxième condition de QR2 (chute de F1 > 20 points).

**Option 1 : FPR au seuil source.** Dégradation nette si au moins une famille, à sévérité 2, fait
monter le FPR au seuil source de plus de 20 points par rapport à la référence (médiane sur les
3 catégories de développement). Le seuil de 20 points vaut 2α : le seuil source vise un FPR d'au
plus α = 10 %, et une hausse de 2α le fait manquer d'un facteur 3 au moins.

**Option 2 : exactitude équilibrée au seuil source.** Exactitude équilibrée = (TPR + TNR) / 2, qui
ne dépend pas de la proportion de défauts. Dégradation nette si au moins une famille, à
sévérité 2, la fait chuter de plus de 10 points (même seuil que le critère F1 d'origine).

Valeurs de la phase A, déjà connues au moment de la rédaction (médianes à sévérité 2, en points) :

| Run | Famille | Chute de F1 | Hausse du FPR | Chute d'exactitude équilibrée |
|---|---|---|---|---|
| WideResNet-50 | gamma, brightness, contrast, color_temp | 6,8 | 90,0 | 43,7 |
| WideResNet-50 | shading | 6,4 | 90,0 | 43,7 |
| DINOv2 | gamma | 3,3 | 60,9 | 28,1 |
| DINOv2 | shading | 10,9 | 95,0 | 41,1 |

Les deux options concluent à une dégradation nette pour WideResNet-50 (et pour DINOv2). Les seuils
(2α, et 10 points comme le critère d'origine) découlent du protocole et non de ces chiffres.

**Recommandation : option 1**, avec l'exactitude équilibrée rapportée à titre secondaire. Le FPR
est exactement ce que le seuil source promet, il ne dépend pas de la proportion de défauts, et
c'est la métrique de B3 (QR3) et celle déjà rapportée pour H-B.

**QR2 n'est pas modifiée.** Elle sera jugée telle qu'écrite en phase B ; si la condition sur le F1
échoue, la hausse du FPR au seuil source sera rapportée à côté, présentée comme une mesure ajoutée
le 2026-11-23, après la phase A.

**Adoptée le 2026-11-23 : option 1** (décision de l'auteur), avant tout run de la phase B.
Implémentée dans `phase_a_verdict` (clé `degraded_fpr`, la clé `degraded` garde la règle F1
d'origine) ; la hausse du FPR est aussi rapportée par `qr2_verdict` (clé `fpr_rise`), hors règle
QR2. Appliquée à la phase A : hausse médiane de 90 points dans les cinq familles pour
WideResNet-50, donc dégradation nette ; la phase B se lance sans changer les décalages.

## Ajout du 2026-11-23 : QR2-FPR et lecture de QR1, avant lecture des résultats de la phase B

À la rédaction, le run de phase B WideResNet-50 est terminé sur Kaggle mais ses sorties n'ont été
ni téléchargées ni lues ; le run DINOv2 est en file d'attente. QR1 et QR2 ne sont pas modifiées.

- **QR2-FPR (hypothèse secondaire).** Mêmes 75 couples (catégorie, famille) à sévérité 2 que QR2.
  Tenue si la chute médiane d'AUROC image est < 5 points (première condition de QR2, inchangée)
  **et** si la hausse médiane du FPR au seuil source dépasse 20 points (2α). Elle dit la même
  chose que QR2 (le classement tient, le seuil casse) avec une métrique qui ne dépend pas de la
  proportion de défauts. Motivée par la phase A (le F1 masque l'effondrement du seuil) ; QR2 reste
  jugée et rapportée telle qu'écrite. Code : `qr2_verdict`, clé `holds_qr2_fpr`.
- **QR1 est jugée sur WideResNet-50**, le backbone pour lequel elle a été écrite. Pour DINOv2,
  ajouté le 2026-11-16, le ρ est rapporté à titre exploratoire, sans prédiction : en phase A il
  valait −0,42, et l'AUROC de DINOv2 varie trop peu pour qu'une prédiction écrite maintenant ne
  soit pas ajustée sur ces chiffres.
- **Analyse exploratoire, sans règle** : ρ de Spearman entre la dérive `patch` et le FPR au seuil
  source, par catégorie, pour les deux backbones. Elle teste si la dérive prédit la casse du seuil
  même quand le classement tient. Elle sera présentée comme exploratoire.

## Précisions du 2026-12-10 pour SP3

Ces précisions sont consignées avant le run B2 et après l'aperçu B3 sur les scores de phase B. Le protocole détaillé figure en section 8 de `docs/specs/2026-11-30-sp3-b2-b3-design.md`.

- QR3-B2 : à sévérité 2 et n = 20, récupération médiane d'au moins 50 % sur les couples où vanilla perd plus d'un point d'AUROC. Pour B2-a/c, moyenner les trois tirages avant la médiane.
- QR3-B3 : à n = 20 et α = 0,1, FPR moyen ≤ 12 %, après moyenne sur les 100 tirages, les 15 conditions décalées puis les 15 catégories. Rapporter également le TPR, le F1 et les résultats par catégorie.
- QR4 : le gain moyen de B2-a à n = 20 atteint 95 % du gain à n = 50. Si le gain à 50 est inférieur à 0,1 point, QR4 est sans objet. Signaler le plafonnement à 20 pour toothbrush.
- Rapporter l'AUROC en référence pour chaque variante B2 et signaler toute perte moyenne supérieure à un point. Les verdicts à la graine 0 sont provisoires jusqu'à SP5.

## Note de traçabilité du 14 décembre 2026

Le tableau initial est conservé. Son historique ne date pas automatiquement les ajouts ultérieurs.
Le commit `8deef26` du 12 décembre à 20 h 18 UTC contient les précisions SP3, les protocoles SP4 et SP5 et des résultats déjà disponibles. Les premières sessions SP3, SP4 et SP5 avaient commencé respectivement le 10 décembre à 16 h 40, le 11 à 16 h 47 et le 11 à 18 h 51 UTC. Les métadonnées de ces sessions ne donnent pas le commit du code exécuté. La chronologie Git ne permet donc pas de garantir l’antériorité de ces précisions. Le premier aperçu de B3 est également mentionné dans la spécification SP3.

Le plan global prévoyait de combiner B2 et B3. Le verdict QR3-B3 porte sur B3 seul, au seuil de 12 % de fausses alarmes. Le résultat de B2-b avec B3 est rapporté séparément. Les essais complémentaires du 14 décembre sont exploratoires.

## Ajout du 26 décembre 2026 : pièces cibles dans la banque et combinaison B1 + B2-b, avant toute mesure

Aucun score de ces deux variantes n'existe à cette date. Tous les autres résultats du dépôt sont
connus, y compris ceux de B2-a, B2-b et B1 sur les mêmes images. L'essai est donc exploratoire et ne
modifie aucun verdict antérieur. Il répond à une question laissée ouverte : si l'on dispose de
20 pièces saines sous la nouvelle lumière, suffit-il de les ajouter à la banque ?

- **Périmètre fixé** : WideResNet-50, graine 0, les six catégories de SP5 pour DINOv2 (`bottle`,
  `carpet`, `capsule`, `cable`, `leather`, `wood`), la référence et les 15 conditions de test.
- **Pièces cibles** : le tirage 0 à n = 20 de SP3, identique à celui de B2-a. Ces pièces sont exclues
  des scores de toutes les méthodes. Les 30 autres normales de réserve servent aux seuils.
- **Méthodes** : `vanilla`, `b1`, `b2a` et `b2b`, recalculées comme témoins, puis
  - `target_add` : pour chaque condition, coreset glouton sur les descripteurs de la banque
    d'entraînement et des 20 pièces vues sous cette condition, au même nombre de vecteurs que
    `vanilla`, sans autre correction ;
  - `b1_b2b` : normalisation B2-b appliquée aux deux vues de la banque B1 et aux requêtes, avec les
    statistiques source de B2-b et le même nombre de vecteurs que `vanilla`.
- **Mesure principale** : différence d'AUROC image, moyennée à poids égal sur les 90 couples
  (catégorie, condition décalée).
- **Règle, identique pour les trois comparaisons** `target_add` − `b2a`, `target_add` − `b2b` et
  `b1_b2b` − `b2b` :
  - la première méthode est préférable si la moyenne dépasse +0,5 point et si la moyenne est positive
    dans au moins quatre catégories sur six ;
  - la seconde est préférable si la moyenne est inférieure à −0,5 point et si la moyenne est négative
    dans au moins quatre catégories sur six ;
  - sinon, la comparaison n'est pas tranchée. Le seuil de 0,5 point correspond à l'écart moyen de
    0,47 point observé entre deux matériels sur l'ablation.
- **Rapporté à titre secondaire, sans effet sur la règle** : intervalle bootstrap apparié sur les
  images (1 000 tirages, catégories et conditions fixées), AUROC en référence, résultats par catégorie
  et par famille, FPR et TPR au seuil source et avec B3 à 20 normales. `b2a` et `target_add` avec B3
  consomment 40 pièces cibles au total, contre 20 pour `b2b` et `b1_b2b`.
- **Contrôle** : `vanilla`, `b2a` et `b2b` sont comparées aux AUROC publiées de SP3. Si l'écart absolu
  moyen de l'une d'elles dépasse 0,5 point, le run n'est pas cité.
- **Un seul run** : aucune variante ne sera ajoutée ou réglée après lecture des scores. En cas de panne
  technique, le run est relancé avec le même protocole et la relance est signalée.

**Résultat, ajouté le 27 décembre 2026.** Un seul run, terminé le 26 décembre sur Tesla T4, sans relance. Contrôle : l'écart
absolu moyen aux AUROC de SP3 vaut 0,001 point pour `vanilla` et 0 pour `b2a` et `b2b`. `target_add` − `b2a` :
+1,14 point ; `target_add` − `b2b` : +1,71 ; `b1_b2b` − `b2b` : +1,54, avec quatre catégories sur six positives à
chaque fois. La première méthode est donc préférable dans les trois comparaisons. Sans `capsule`, calcul fait après
lecture des scores, les écarts valent 0,28, 0,65 et 0,35 point.
