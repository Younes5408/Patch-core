# Démo LightShift — plan d’intégration

**Objectif** — Lancer l’interface validée avec Docker Compose et ouvrir ses expériences dans MLflow.

**Architecture** — Deux services conteneurisés partagent les mêmes données de référence en lecture seule. FastAPI lit les exports locaux et le CSV SP5. MLflow charge les mesures dans un volume séparé.

**Technologies** — Python 3.11, FastAPI, Uvicorn, MLflow et SQLite. Voir la [conception](../specs/2026-12-14-demo-lightshift.md).

## Contraintes

Conserver le rendu de la maquette. Ne pas modifier les résultats scientifiques. Réutiliser les dépendances et les images locales, garder les photos hors de Git et publier uniquement sur 127.0.0.1. Aucun commit.

## Points de contrôle

Vérifier les catégories et conditions incomplètes, l’échelle des cartes, une indisponibilité de MLflow, la séparation entre exemples et mesures globales et les doublons lors du redémarrage.

### 1. Export des cartes

- [x] Tester les formats, dimensions, identifiants et seuils sur des données synthétiques dans `tests/test_demo_export.py`.
- [x] Écrire `demo/export.py` pour produire les fichiers `data/demo/ombre0.json` à `ombre3.json` au format de la maquette avec le pipeline SP3.
- [x] Exécuter `python -m pytest tests/test_demo_export.py` et comparer les 32 cartes à celles de la maquette.

### 2. Suivi des expériences

- [x] Tester la sélection CSV, les unités et la reprise avec `tests/test_demo_tracking.py`.
- [x] Écrire `demo/tracking.py` pour importer dans `LightShift-SP5` les 120 résultats par catégorie, condition et méthode. Exécuter avant le serveur MLflow, sur un volume SQLite.
- [x] Comparer les valeurs importées au CSV et les identifiants des exécutions avant et après redémarrage.

### 3. Interface et déploiement

- [x] Tester les routes, l’indépendance des services et les erreurs de données manquantes.
- [x] Reprendre l’interface dans `demo/static/`, avec `demo/app.py` pour les vues, les métriques et l’accès au suivi.
- [x] Définir `compose.yaml` et documenter préparation et lancement dans `README.md`.
- [x] Vérifier `docker compose config`, `docker compose up -d --wait`, les parcours dans le navigateur et la suite pytest.
