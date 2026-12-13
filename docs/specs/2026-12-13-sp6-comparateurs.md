# SP6 — Comparateurs et éclairage réel

## Pilote BatchNorm

Le premier essai porte sur `bottle`, graine 0, avec les mêmes images de test et les 16 conditions de SP3. La banque WideResNet est construite une fois sous éclairage de référence, avec la fraction de coreset de 10 %. Pour chaque condition, on adapte uniquement les statistiques des couches BatchNorm à partir de 20 images normales de la réserve cible. Les identifiants correspondent au tirage 0 de B2-a à budget 20. Le lot est présenté en une passe, sans gradient, avec remplacement des statistiques source et la convention de variance de PyTorch. Les poids et la banque restent fixes. Les images de calibration restantes et les images de test sont ensuite scorées en mode évaluation. Les statistiques source sont restaurées avant la condition suivante. Ce protocole adapte à PatchCore le principe décrit par [Schneider et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html).

Commande locale depuis la racine du dépôt : `python -m lightshift.eval.sp6_batchnorm data/mvtec_ad scores.parquet --category bottle`.

Pour valider le pilote, vérifier la couverture des 16 conditions, l’appariement avec SP3 par image, les deux classes au test et l’absence des 20 normales d’adaptation dans les scores. Comparer l’AUROC à vanilla, B2-a à budget 20 et B2-b. Rapporter FPR et TPR en précisant le seuil utilisé et le budget de calibration supplémentaire. Une absence de gain reste un résultat exploitable.

## Extension du 14 décembre et contrôle de la banque

L’expérience historique a été étendue aux six catégories de SP5. Elle change les statistiques des requêtes en conservant une banque extraite avec les statistiques ImageNet. La variante appariée estime les statistiques de la banque sur les mêmes 20 pièces saines vues en référence, puis celles des requêtes sous chaque éclairage. Les deux variantes partagent les 30 normales réservées au seuil source. Le [guide BatchNorm](../reproduction-batchnorm.md) décrit la comparaison et ses contrôles. La variante appariée est un contrôle rétrospectif.

## EfficientAD sur MVTec AD

Pour chaque catégorie, EfficientAD-S (anomalib 2.1.0) apprend sur les normales de la banque à la graine 0 pendant 70 000 étapes. Les entrées recadrées de WRN sont redimensionnées à 256 pixels. Les 50 normales hors banque sont séparées en deux groupes de 25, pour les quantiles des cartes puis le seuil. Les identifiants, les étiquettes et les 16 conditions sont appariés à WRN et B2-b. Chaque méthode utilise son propre seuil conforme de référence à 10 %. Le FPR de WRN ne peut donc pas être comparé directement à celui du tableau BatchNorm. Les deux groupes de calibration diffèrent.

## Éclairage réel sur MVTec AD 2

La validation porte sur les huit catégories de `test_public`. WRN extrait les caractéristiques de l’image entière ramenée à 224 pixels. Les banques de référence, B1 et B2-b ont le même nombre de vecteurs par catégorie. Chaque méthode utilise la moyenne plus trois écarts-types de population en validation régulière, séparément pour les scores image et pixel. Le test ne règle aucun seuil. Les [instructions AD 2](../reproduction-ad2.md) distinguent ce protocole de la soumission privée. Les résultats publics ne couvrent ni DINOv2 ni B3 sur AD 2.
