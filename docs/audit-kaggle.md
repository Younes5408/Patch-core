# Audit de livraison et reprise sur Kaggle

État au 14 décembre 2026. Le dépôt de référence pour les chiffres est `7248afe`. La vérification porte sur les fichiers publiés, sans entraînement. Les expériences suivantes doivent se faire sur Kaggle. Aucune des sorties futures ne remplace les résultats historiques.

## Ce qui est vérifié

| Point | Conclusion | Preuve |
|---|---|---|
| PatchCore initial | Les six AUROC se situent à moins de 0,30 point de la publication. Le critère face à anomalib échoue sur capsule pour l’AUROC image (+1,12 point, limite de 1). | [Recoupement](../results/anomalib_oracle/recoupement.csv) |
| QR1 à QR4 | QR1 et QR2 échouent selon leurs critères principaux. QR2-FPR réussit. B2 satisfait son critère de récupération. B3 seul dépasse 12 % aux trois graines. QR3 échoue donc globalement. QR4 réussit. | [Hypothèses et chronologie](hypotheses.md), [graines](../results/analyse_sp5_confirmation/par_graine.csv) |
| BatchNorm | Banque appariée sur les six catégories. L’AUROC passe de 89,18 à 95,84 % et le FPR de 28,35 à 59,35 %. | [Effet de la banque](../results/analyse_batchnorm_matched_sp6/effet_banque.csv) |
| QR5 et QR6 | Mesures de coût étendues sur bottle. La récupération sous flou est de −30,85 %, celle sous perspective de +25,47 %. Trois catégories, graine 0. | [Coûts](../results/cout_bottle_rtx3060ti/resume.csv), [QR6](../results/complements/qr6_s0/summary.csv) |
| DINOv2 | Confirmation principale sur six catégories. Les compléments B0, B1, B2-a et B2-c restent exploratoires sur trois catégories. La résolution diffère de celle de WRN. | [Protocole](protocole-complements.md) |
| Éclairage réel | Les huit catégories publiques sont disponibles. B2-b perd 7,03 points d’AUROC sous éclairage perturbé. Les taux observés ne justifient pas un déploiement industriel. | [Synthèse publique](../results/analyse_mvtec_ad2_public/summary.csv) |

Le [guide de reproduction](reproduction.md) précise les dépendances. Pour vérifier les tables depuis un clone complet, conserver la sortie de ces deux commandes avec la version de Python.

```sh
git rev-parse HEAD
python -m lightshift.eval.verify_results results
```

La campagne actuelle couvre 720 comparaisons B1, 1 008 comparaisons SP5, 141 lignes AD 2, 288 EfficientAD, 480 BatchNorm dont 384 historiques et 297 lignes de compléments. Ce total de 2 934 lignes comprend des réutilisations des mêmes pièces. Le contrôle B1 consolide les comparaisons par graine. SP5 recalcule les AUROC et intervalles appariés depuis les scores et reprend les taux des tables de calibration. Les cartes pixel ne sont pas régénérées.

## Préparer les sessions privées Kaggle

Depuis un clone propre, cette commande Python utilise seulement la bibliothèque standard et assemble le paquet source. Elle ne lit ni les données ni les identifiants de connexion.

```sh
python notebooks/prepare_audit.py output/kaggle
```

Importer chaque fichier .ipynb dans un notebook Kaggle **privé**, choisir un GPU, joindre les entrées indiquées et utiliser une session vierge. Le code est inclus dans le notebook. L’empreinte SHA-256 du paquet est imprimée à la génération et inscrite dans le manifeste de sortie. Consigner également le commit, le lien de la version Kaggle et les versions des datasets. Ne jamais joindre de jeton au notebook.

### 1. Terminer les ablations WRN

`lightshift-ablation.ipynb` traite seulement carpet, cable, leather et wood. Il attend les quatre catégories MVTec AD sous une même racine. Joindre `wide_resnet50_2-95faca4d.pth` ou activer Internet pour le télécharger depuis PyTorch. La graine 0, les lots de 4, les cinq éclairages intermédiaires et les 12 variantes reprennent les paramètres de bottle et capsule. La référence porte le total à 72 comparaisons par catégorie.

Après récupération du dossier `audit-ablation`, contrôler les empreintes, les découpages et les comparaisons, puis réunir les deux provenances dans un nouveau dossier.

```sh
python -m lightshift.eval.merge_ablations results/complements/ablation_severity2_s0 data/audit-ablation data/verification/wrn_six
```

Attendre 432 lignes sur six catégories. La comparaison principale reste celle des variantes appariées au sein de chaque catégorie. Signaler la différence de GPU et de version de PyTorch. Aucune mesure sur six catégories ne doit être annoncée avant réception et contrôle des quatre sorties.

Exécution terminée le 24 décembre 2026. Bottle et capsule ont aussi été recalculées sur Tesla T4, et les six catégories sont réunies dans [`ablation_severity2_t4_s0`](../results/complements/ablation_severity2_t4_s0/summary.csv). Ces 432 lignes s’ajoutent au total indiqué plus haut.

### 2. Examiner EfficientAD sur bottle

`lightshift-efficientad.ipynb` exige la catégorie bottle et l’accès Internet pour anomalib, l’enseignant et Imagenette. Les 70 000 étapes à la graine 0 produisent une nouvelle réplication. L’archive privée doit contenir les 1 728 scores, la configuration, les poids calibrés pour l’inférence, 64 cartes, les AUROC par condition et une planche. Les poids finaux ne constituent pas un point de reprise de l’optimiseur.

Examiner les mêmes quatre pièces en référence, sous ombrage 0,7 et sous contraste 0,3. Comparer la position des maxima aux annotations et relever les alarmes sur les pièces saines. Sur les scores historiques, l’AUROC moyenne vaut 43,65 % sous ombrage et 48,44 % sous contraste. Comparer les trois sévérités de chaque famille avant de conclure. Une planche de quatre pièces illustre les erreurs et ne suffit pas à établir leur fréquence. Conserver les poids, cartes et images hors du dépôt.

### 3. Préparer l’évaluation privée MVTec AD 2

`lightshift-ad2.ipynb` est réservé à une source privée autorisée, déjà extraite sur Kaggle. Il prépare la référence vanilla avec les deux lots privés, les images d’entraînement et la validation. Les images publiques ne servent pas au réglage. L’archive locale n’est pas transférée par le générateur. Ne pas rendre les images publiques.

La sortie attendue comporte 4 090 TIFF et 4 090 PNG. Appliquer le [contrôle officiel de format](reproduction-ad2.md#4-préparer-localement-les-cartes-pour-le-test-privé) au sous-dossier vanilla. Le compte de l’auteur, le quota et le choix de la méthode doivent être confirmés avant soumission. Aucune soumission automatique. Seul le serveur peut fournir le score privé.

## Démo et reproduction indépendante

Les tests de contrat HTTP emploient FastAPI sur des fichiers de test et simulent les réponses MLflow. Pour les exécuter dans un environnement de test distinct avec les dépendances du projet, utiliser les commandes suivantes.

```sh
python -m pip install "fastapi>=0.115,<1" "httpx>=0.27,<0.29" pytest
python -m pytest -q tests/test_demo_http.py tests/test_demo_tracking.py
```

Les deux tests de bout en bout de [la démonstration](../README.md#démonstration-locale) exigent les services Docker actifs et les quatre vues réelles. Ils restent distincts des tests de contrat.

Pour clôturer la reproduction par un tiers, une personne indépendante doit utiliser un clone neuf, noter le commit et les versions, exécuter la vérification et joindre le journal des écarts. Une réexécution par les auteurs ne suffit pas à démontrer cette indépendance. L’ordre historique des premières expériences SP3 à SP6 ne peut pas être certifié rétroactivement.
