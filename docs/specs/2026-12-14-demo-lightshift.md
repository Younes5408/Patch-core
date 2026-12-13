# LightShift en démonstration locale

L’interface validée compare une bouteille, la carte de PatchCore et celle de LightShift B2-b. Le visiteur choisit parmi quatre cas MVTec AD et quatre éclairages. Le contour annoté, le maximum de la carte lissée, le score et le seuil permettent de discuter une détection, un défaut manqué et une fausse alerte.

## Approches

Le mode préparé retenu répond à la contrainte de temps. Il affiche immédiatement de vraies cartes sans charger PyTorch dans le serveur. Une analyse en direct accepterait des photos inédites mais demanderait des banques et un traitement des entrées à chaque déploiement. Le mode hybride conserverait les deux chemins, au prix de deux modes à tester. L’import de photos reste hors de cette première version.

## Intégration proposée

- Reproduire hors ligne les quatre exemples avec WideResNet-50, la configuration SP3, graine 0, les 20 premières images de calibration et un seuil conforme à 10 % par méthode et condition. Séparer ces verdicts des statistiques historiques SP5.
- Servir les cartes préparées et l’onglet Expériences avec FastAPI. Les choix d’ombrage correspondent à la référence et aux intensités 0,3, 0,5 et 0,7. Conserver l’orientation prévue par le protocole pour chaque niveau.
- Dans Docker Compose, deux services locaux réutilisent l’image MLflow contenant FastAPI. MLflow conserve les résultats SP5 dans un volume SQLite. Un lien ouvre l’expérience. La consultation des cartes reste disponible si le suivi est arrêté.
- Les 120 exécutions importées couvrent 15 catégories, 4 éclairages et 2 méthodes pour WideResNet-50, graine 0. Les taux agrégés ne sont pas déduits des quatre exemples. L’import doit être reproductible sans doublons au redémarrage. Les services écoutent uniquement sur la boucle locale de l’hôte.

Vérifier les données exportées, la concordance des mesures, l’affichage et la persistance après redémarrage. Conserver les données MVTec AD hors du dépôt.
