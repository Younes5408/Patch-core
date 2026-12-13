# SP6 — Comparateurs et éclairage réel

## Pilote BatchNorm

Le premier essai porte sur `bottle`, graine 0, avec les mêmes images de test et les 16 conditions de SP3. La banque WideResNet est construite une fois sous éclairage de référence, avec la fraction de coreset de 10 %. Pour chaque condition, on adapte uniquement les statistiques des couches BatchNorm à partir de 20 images normales de la réserve cible. Les identifiants correspondent au tirage 0 de B2-a à budget 20. Le lot est présenté en une passe, sans gradient, avec remplacement des statistiques source et la convention de variance de PyTorch. Les poids et la banque restent fixes. Les images de calibration restantes et les images de test sont ensuite scorées en mode évaluation. Les statistiques source sont restaurées avant la condition suivante. Ce protocole adapte à PatchCore le principe décrit par [Schneider et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/85690f81aadc1749175c187784afc9ee-Abstract.html).

Commande locale depuis la racine du dépôt : `python -m lightshift.eval.sp6_batchnorm data/mvtec_ad scores.parquet --category bottle`.

Pour valider le pilote, vérifier la couverture des 16 conditions, l’appariement avec SP3 par image, les deux classes au test et l’absence des 20 normales d’adaptation dans les scores. Comparer l’AUROC à vanilla, B2-a à budget 20 et B2-b. Rapporter FPR et TPR en précisant le seuil utilisé et le budget de calibration supplémentaire. Une absence de gain reste un résultat exploitable.

## Suite du plan

Après le contrôle du pilote, étendre le comparateur au sous-ensemble de six catégories. Exécuter EfficientAD via anomalib sur ce sous-ensemble à une graine avec le même découpage, puis comparer les scores par image. Le volet MVTec AD 2 porte sur l’éclairage réel et demande une évaluation distincte. Les ablations de couches et de fraction de coreset restent à documenter séparément de la confirmation à trois graines.
