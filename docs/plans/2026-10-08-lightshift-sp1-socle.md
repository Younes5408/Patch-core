# LightShift-PatchCore, SP1 Socle : plan d'implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Livrer un PatchCore vanilla réécrit, testé et reproductible (données, décalages photométriques, extraction, banque mémoire, métriques, journal de run), puis le valider par le GO/NO-GO 1 sur `bottle`, `carpet` et `capsule`.

**Architecture:** Un paquet Python `lightshift` découpé en modules à responsabilité unique (`data`, `features`, `patchcore`, `eval`), orchestrés par `pipeline.py` (calcul) et `run.py` (config, journal, ligne de commande). L'étage 1 (images → scores) tourne sur GPU Kaggle ou sur CPU ; il n'écrit que des tables de scores et des métriques, jamais les cartes du backbone. Les points d'extension de B1 (`bank_augment`) et de B2 (`feature_transform`) existent dès maintenant et valent l'identité.

**Tech Stack:** Python 3.12 (environnement `uv`), PyTorch et torchvision, NumPy, SciPy, scikit-learn, pandas, pyarrow, Pillow, PyYAML, tqdm, pytest.

**Spec:** `docs/superpowers/specs/2026-10-07-lightshift-patchcore-design.md` (sections 5, 6.1, 6.2, 6.3 et 7)

## Global Constraints

- `requires-python = ">=3.11"` ; en local, environnement `uv` isolé sur Python 3.12, sans modification du Python système.
- Dépendances limitées à : PyTorch, torchvision, NumPy, SciPy, scikit-learn, pandas, pyarrow, Pillow, PyYAML, tqdm, pytest. Pas de faiss. anomalib uniquement dans le notebook Kaggle de recoupement.
- PatchCore vanilla : `wide_resnet50_2` de torchvision, poids `IMAGENET1K_V1`, gelé ; redimensionnement à 256 puis recadrage central à 224 ; layer2 et layer3 ; voisinage 3 × 3, pas de 1 ; 1024 dimensions ; coreset k-centres glouton à 10 % avec projection aléatoire à 128 dimensions ; plus proche voisin (k = 1) ; score image = maximum des scores de patch ; carte suréchantillonnée en bilinéaire à 224 × 224 puis lissée par un gaussien σ = 4.
- Convention de seuil : une image est rejetée si `score > seuil` (inégalité stricte).
- Aucune carte de backbone n'est écrite sur disque.
- Journal : `results/<run_id>/` contient `config.yaml`, `meta.json`, `scores.parquet`, `pixel_metrics.json` ; les résultats sont écrits catégorie par catégorie.
- Anti-fuite : une vérification à l'exécution interrompt le run si banque, calibration et test partagent une image ; le coreset est construit après le découpage.
- Les notebooks ne contiennent aucune logique métier.
- Identifiants en anglais ; docstrings, commentaires et messages d'erreur en français. Les messages affichés par `print` restent en caractères Latin-1.
- Git : aucun commit ni push sans demande explicite de l'auteur ; aucune attribution à une IA (ni `Co-Authored-By`, ni mention d'outil) ; `.claude/` ignoré. L'identité Git globale de cette machine est « Claude Assistant <assistant@claude.ai> » : elle ne doit pas signer de commit. Utiliser la skill `repo-owner-commits` avant le premier commit.
- Étapes « Commit » : à exécuter seulement si l'auteur a autorisé les commits pour ce plan ; sinon les ignorer.
- Aucun README ni document au-delà des fichiers listés dans ce plan.
- Les commandes sont données pour Git Bash, depuis la racine du dépôt. Les tests se lancent par `uv run python -m pytest`.

## Review Focus

1. **Réserve nulle** (config de reproduction) : aucune image de calibration. `score_images([])` renvoie des tableaux vides et le run complet aboutit. Tests : tâches 10 et 12.
2. **Images en niveaux de gris** (`grid`, `screw`, `zipper` dans MVTec AD) : chargées en 3 canaux identiques. Test : tâche 4.
3. **Run interrompu puis relancé** dans le même dossier : les catégories terminées ne sont pas recalculées, une catégorie à moitié écrite est refaite, une config différente est refusée. Tests : tâches 11 et 12.
4. **Descripteurs dupliqués** (fonds uniformes, images synthétiques) : le coreset ne sélectionne jamais deux fois le même indice. Test : tâche 7.
5. **Métrique indéfinie** (une seule classe présente) : la fonction renvoie NaN au lieu de lever une exception en fin de calcul ; des scores non finis sont refusés à l'écriture. Tests : tâches 5 et 11.

## Faits vérifiés avant rédaction (2026-10-07 et 2026-10-08)

- Tout le code de ce plan a été extrait puis exécuté sur cette machine, dans un environnement jetable (Python 3.14 système, PyTorch 2.11 CPU, SciPy 1.18, scikit-learn 1.9, pyarrow 25) : 113 tests rapides passent en 1 min 30 environ, et le test de bout en bout avec le WideResNet-50 pré-entraîné passe en 21 secondes. L'environnement `uv` du projet (Python 3.12) reste à créer : les versions y différeront.
- `patch_embeddings` reproduit la transcription de l'implémentation officielle à 2 × 10⁻⁷ près sur des cartes de taille réelle.
- `uv venv --python 3.12` fonctionne (CPython 3.12.13 géré par `uv`, déjà installé). Un blocage ponctuel « stratégie de contrôle d'application » (erreur 4551) a été observé une fois ; le repli est indiqué à la tâche 1.
- Coût mesuré du coreset sur ce CPU : environ 11 ms par itération pour 160 000 descripteurs, soit environ 3 minutes pour `bottle` à 10 %.
- La résolution DNS de ce réseau est intermittente : un même téléchargement a échoué puis réussi à quelques secondes d'écart, avec Python comme avec `curl`. En cas d'échec réseau, relancer la commande une fois avant de chercher une autre cause.
- Les poids `wide_resnet50_2-95faca4d.pth` (132 Mo) sont déjà dans le cache de PyTorch, téléchargés et vérifiés par torchvision pendant cette validation.
- API anomalib 2.1.0 (`MVTecAD`, `Patchcore`, `Engine`, `configure_pre_processor`) relevée dans sa documentation ; le notebook de recoupement n'a pas été exécuté.
- Ni le run complet sur `bottle` ni les notebooks Kaggle n'ont été exécutés.

## Structure des fichiers

| Fichier | Responsabilité |
|---|---|
| `pyproject.toml`, `.python-version`, `.gitignore` | Environnement et dépôt |
| `lightshift/data/mvtec.py` | Indexer une catégorie MVTec AD |
| `lightshift/data/splits.py` | Découper banque / calibration / test, vérifier l'absence de fuite |
| `lightshift/data/shifts.py` | Décalages photométriques déterministes |
| `lightshift/data/loading.py` | Charger images et masques au format 224 × 224 |
| `lightshift/eval/metrics.py` | Métriques image et pixel |
| `lightshift/patchcore/embed.py` | Cartes du backbone → descripteurs de patchs |
| `lightshift/patchcore/coreset.py` | Sous-échantillonnage k-centres glouton |
| `lightshift/patchcore/memory.py` | Banque mémoire, scores, cartes d'anomalie |
| `lightshift/features/extractor.py` | WideResNet-50 gelé, cartes layer2/layer3 |
| `lightshift/pipeline.py` | Étage 1 pour une liste d'images |
| `lightshift/config.py` | Lire et valider une config YAML |
| `lightshift/journal.py` | Dossier de run, reprise, synthèse |
| `lightshift/run.py` | Orchestration et ligne de commande |
| `configs/*.yaml` | Une config par expérience |
| `notebooks/*.ipynb` | Lanceurs Kaggle |
| `tests/` | Un fichier de test par module |
| `docs/reference_values.md`, `docs/hypotheses.md`, `docs/go_no_go_1.md` | Références, hypothèses, compte rendu |

---

### Task 1 : Environnement et index MVTec AD

**Files:**
- Create: `.gitignore`, `.python-version`, `pyproject.toml`
- Create: `lightshift/__init__.py`, `lightshift/data/__init__.py`, `lightshift/data/mvtec.py`
- Test: `tests/conftest.py`, `tests/test_mvtec.py`

**Interfaces:**
- Consumes: rien.
- Produces:
  - `lightshift.data.mvtec.Sample(image_id: str, path: Path, split: str, label: int, defect_type: str, mask_path: Path | None)`, dataclass figée. `image_id` vaut `"<catégorie>/<split>/<type>/<nom sans extension>"` ; `split` vaut `"train"` ou `"test"` ; `label` vaut 0 (normal) ou 1.
  - `lightshift.data.mvtec.index_category(root, category) -> list[Sample]`, ordre déterministe.
  - `tests/conftest.py` : `make_toy_category(root, category="toy", n_train=12, n_good=4, n_defect=4, size=256, seed=0) -> Path`, fixture `toy_root` (dossier contenant la catégorie `toy`), classe `FakeExtractor` et fixture `fake_extractor`.

- [ ] **Step 1 : Initialiser le dépôt et l'identité de l'auteur**

Demander à l'auteur le nom et l'adresse e-mail à utiliser pour ses commits, puis :

```bash
git init -b main
git config user.name "$AUTHOR_NAME"
git config user.email "$AUTHOR_EMAIL"
git config user.name && git config user.email
```

Expected : les deux dernières lignes affichent l'identité de l'auteur, pas « Claude Assistant ».

- [ ] **Step 2 : Écrire les fichiers d'environnement**

Fichier : `.gitignore`

```gitignore
.claude/
.venv/
__pycache__/
*.pyc
.pytest_cache/
*.egg-info/
/data/
results/*/parts/
*.tmp
```

Fichier : `.python-version`

```text
3.12
```

Fichier : `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "lightshift"
version = "0.1.0"
description = "LightShift-PatchCore : detection d'anomalies robuste aux changements d'eclairage"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.2",
    "torchvision>=0.17",
    "numpy>=1.26",
    "scipy>=1.11",
    "scikit-learn>=1.4",
    "pandas>=2.1",
    "pyarrow>=15",
    "pillow>=10",
    "pyyaml>=6",
    "tqdm>=4.66",
]

[dependency-groups]
dev = ["pytest>=8"]

[tool.setuptools.packages.find]
include = ["lightshift*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-m 'not slow'"
markers = ["slow: charge le WideResNet-50 pre-entraine (132 Mo de poids au premier lancement)"]
```

Fichier : `lightshift/__init__.py`

```python
"""LightShift-PatchCore : détection d'anomalies robuste aux changements d'éclairage."""

__version__ = "0.1.0"
```

Fichier : `lightshift/data/__init__.py`

```python
```

- [ ] **Step 3 : Créer l'environnement**

Vérifier d'abord qu'il reste au moins 3 Go libres sur `C:`.

```bash
uv sync
uv run python -c "import torch, torchvision, scipy, sklearn, pandas, pyarrow; print(torch.__version__, torch.cuda.is_available())"
```

Expected : une version de PyTorch suivie de `False` (CPU).

Si `uv sync` échoue avec « stratégie de contrôle d'application » (erreur 4551), ne pas contourner le blocage : remplacer le contenu de `.python-version` par `3.14` (Python système, déjà autorisé), relancer `uv sync`, et signaler le changement à l'auteur.

- [ ] **Step 4 : Écrire les fixtures et le test qui échoue**

Fichier : `tests/conftest.py`

```python
"""Fixtures partagées : mini-catégorie MVTec synthétique et extracteur factice."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image


def make_toy_category(root, category="toy", n_train=12, n_good=4, n_defect=4, size=256, seed=0) -> Path:
    """Écrit une catégorie au format MVTec AD : texture régulière, défaut = carré rouge de 48 px."""
    rng = np.random.default_rng(seed)
    base = Path(root) / category
    yy, xx = np.mgrid[0:size, 0:size]
    pattern = 0.5 + 0.2 * np.sin(xx / 6.0) * np.cos(yy / 9.0)

    def normal():
        img = np.stack([pattern * 0.9, pattern, pattern * 0.8], axis=-1)
        return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)

    def save(img, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((img * 255).astype(np.uint8)).save(path)

    for i in range(n_train):
        save(normal(), base / "train" / "good" / f"{i:03d}.png")
    for i in range(n_good):
        save(normal(), base / "test" / "good" / f"{i:03d}.png")
    for i in range(n_defect):
        img = normal()
        top, left = rng.integers(48, 160, size=2)
        img[top:top + 48, left:left + 48] = (0.9, 0.1, 0.1)
        save(img, base / "test" / "blob" / f"{i:03d}.png")
        mask = np.zeros((size, size))
        mask[top:top + 48, left:left + 48] = 1.0
        save(mask, base / "ground_truth" / "blob" / f"{i:03d}_mask.png")
    return base


@pytest.fixture
def toy_root(tmp_path) -> Path:
    make_toy_category(tmp_path)
    return tmp_path


class FakeExtractor:
    """Remplace le backbone : cartes obtenues par moyenne locale des pixels, sans poids à charger."""

    device = torch.device("cpu")

    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"layer2": F.avg_pool2d(images, 8), "layer3": F.avg_pool2d(images, 16)}


@pytest.fixture
def fake_extractor() -> FakeExtractor:
    return FakeExtractor()
```

Fichier : `tests/test_mvtec.py`

```python
import pytest

from lightshift.data.mvtec import index_category


def test_counts_labels_and_masks(toy_root):
    samples = index_category(toy_root, "toy")
    train = [s for s in samples if s.split == "train"]
    test = [s for s in samples if s.split == "test"]
    assert len(train) == 12 and len(test) == 8
    assert all(s.label == 0 and s.mask_path is None and s.defect_type == "good" for s in train)
    assert sum(s.label for s in test) == 4
    defects = [s for s in test if s.label == 1]
    assert all(s.defect_type == "blob" and s.mask_path.is_file() for s in defects)
    assert all(s.mask_path is None for s in test if s.label == 0)


def test_image_ids_are_stable_and_unique(toy_root):
    first = index_category(toy_root, "toy")
    second = index_category(toy_root, "toy")
    ids = [s.image_id for s in first]
    assert ids == [s.image_id for s in second]
    assert len(set(ids)) == len(ids)
    assert "toy/train/good/000" in ids and "toy/test/blob/003" in ids


def test_stray_files_are_ignored(toy_root):
    (toy_root / "toy" / "train" / "good" / "Thumbs.db").write_bytes(b"x")
    (toy_root / "toy" / "test" / ".DS_Store").write_bytes(b"x")
    samples = index_category(toy_root, "toy")
    assert sum(s.split == "train" for s in samples) == 12
    assert sum(s.split == "test" for s in samples) == 8


def test_missing_mask_is_an_error(toy_root):
    (toy_root / "toy" / "ground_truth" / "blob" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="Masque manquant"):
        index_category(toy_root, "toy")


def test_missing_category_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="introuvable"):
        index_category(tmp_path, "bottle")


def test_empty_train_folder_is_an_error(toy_root):
    for path in (toy_root / "toy" / "train" / "good").iterdir():
        path.unlink()
    with pytest.raises(FileNotFoundError, match="Aucune image"):
        index_category(toy_root, "toy")
```

- [ ] **Step 5 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_mvtec.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.data.mvtec'`

- [ ] **Step 6 : Écrire l'implémentation**

Fichier : `lightshift/data/mvtec.py`

```python
"""Index d'une catégorie MVTec AD (arborescence officielle)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    image_id: str
    path: Path
    split: str
    label: int
    defect_type: str
    mask_path: Path | None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def index_category(root: Path | str, category: str) -> list[Sample]:
    """Liste les images d'une catégorie : entraînement (normales) puis test, dans un ordre stable."""
    base = Path(root) / category
    train_dir = base / "train" / "good"
    test_dir = base / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Catégorie MVTec AD introuvable ou incomplète : {base} (attendu : train/good et test/<type>)"
        )
    samples = [
        Sample(f"{category}/train/good/{p.stem}", p, "train", 0, "good", None)
        for p in _images(train_dir)
    ]
    if not samples:
        raise FileNotFoundError(f"Aucune image d'entraînement dans {train_dir}")
    for defect_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
        defect = defect_dir.name
        for p in _images(defect_dir):
            mask = None
            if defect != "good":
                mask = base / "ground_truth" / defect / f"{p.stem}_mask.png"
                if not mask.is_file():
                    raise FileNotFoundError(f"Masque manquant pour {p} : {mask}")
            samples.append(
                Sample(f"{category}/test/{defect}/{p.stem}", p, "test", int(defect != "good"), defect, mask)
            )
    return samples
```

- [ ] **Step 7 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_mvtec.py -v`
Expected : 6 passed

- [ ] **Step 8 : Commit**

```bash
git add .gitignore .python-version pyproject.toml uv.lock lightshift tests
git commit -m "Environnement uv et index des categories MVTec AD"
```

---

### Task 2 : Découpages et garde-fou anti-fuite

**Files:**
- Create: `lightshift/data/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Consumes: `lightshift.data.mvtec.Sample`.
- Produces:
  - `Split(bank_ids: tuple[str, ...], calib_ids: tuple[str, ...], test_ids: tuple[str, ...])`, dataclass figée.
  - `reserve_size(n_train: int, cap: int = 50) -> int`
  - `make_split(samples: list[Sample], reserve: int, seed: int) -> Split`
  - `assert_disjoint(split: Split) -> None`, lève `ValueError` commençant par « Fuite de données ».

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_splits.py`

```python
from pathlib import Path

import pytest

from lightshift.data.mvtec import Sample
from lightshift.data.splits import Split, assert_disjoint, make_split, reserve_size


def _samples(n_train=30, n_test=10):
    train = [Sample(f"c/train/good/{i:03d}", Path("x"), "train", 0, "good", None) for i in range(n_train)]
    test = [Sample(f"c/test/good/{i:03d}", Path("x"), "test", 0, "good", None) for i in range(n_test)]
    return train + test


def test_reserve_size_rule():
    assert reserve_size(209) == 50
    assert reserve_size(60) == 20
    assert reserve_size(2) == 0


def test_sizes_and_disjointness():
    split = make_split(_samples(), reserve=10, seed=0)
    assert (len(split.bank_ids), len(split.calib_ids), len(split.test_ids)) == (20, 10, 10)
    assert not set(split.bank_ids) & set(split.calib_ids)
    assert not (set(split.bank_ids) | set(split.calib_ids)) & set(split.test_ids)
    assert all("/train/" in i for i in split.bank_ids + split.calib_ids)
    assert all("/test/" in i for i in split.test_ids)


def test_deterministic_and_seed_dependent():
    assert make_split(_samples(), 10, seed=0) == make_split(_samples(), 10, seed=0)
    assert make_split(_samples(), 10, seed=0).calib_ids != make_split(_samples(), 10, seed=1).calib_ids


def test_order_of_samples_does_not_matter():
    assert make_split(_samples(), 10, seed=0) == make_split(_samples()[::-1], 10, seed=0)


def test_zero_reserve_keeps_all_training_images_in_bank():
    split = make_split(_samples(), reserve=0, seed=0)
    assert len(split.bank_ids) == 30 and split.calib_ids == ()


@pytest.mark.parametrize("reserve", [-1, 30, 31])
def test_invalid_reserve_is_rejected(reserve):
    with pytest.raises(ValueError, match="Réserve invalide"):
        make_split(_samples(), reserve=reserve, seed=0)


def test_anomalous_training_image_is_rejected():
    samples = _samples() + [Sample("c/train/bad/000", Path("x"), "train", 1, "bad", None)]
    with pytest.raises(ValueError, match="anormales"):
        make_split(samples, reserve=5, seed=0)


def test_leak_between_groups_is_detected():
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a", "b"), ("b",), ("c",)))
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a",), ("b",), ("a",)))


def test_duplicate_inside_a_group_is_detected():
    with pytest.raises(ValueError, match="Fuite de données"):
        assert_disjoint(Split(("a", "a"), (), ("c",)))
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_splits.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.data.splits'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/data/splits.py`

```python
"""Découpage banque / calibration / test et garde-fou anti-fuite."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lightshift.data.mvtec import Sample


@dataclass(frozen=True)
class Split:
    bank_ids: tuple[str, ...]
    calib_ids: tuple[str, ...]
    test_ids: tuple[str, ...]


def reserve_size(n_train: int, cap: int = 50) -> int:
    """Taille de la réserve de calibration : min(cap, n_train // 3)."""
    return min(cap, n_train // 3)


def assert_disjoint(split: Split) -> None:
    """Lève ValueError si un identifiant apparaît deux fois ou dans deux groupes."""
    groups = {"banque": split.bank_ids, "calibration": split.calib_ids, "test": split.test_ids}
    for name, ids in groups.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"Fuite de données : identifiants dupliqués dans {name}")
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            common = set(groups[first]) & set(groups[second])
            if common:
                raise ValueError(
                    f"Fuite de données : {len(common)} image(s) partagée(s) entre {first} et {second}, "
                    f"par exemple {sorted(common)[0]}"
                )


def make_split(samples: list[Sample], reserve: int, seed: int) -> Split:
    """Tire `reserve` images normales d'entraînement pour la calibration ; le reste forme la banque."""
    if any(s.label != 0 for s in samples if s.split == "train"):
        raise ValueError("Le jeu d'entraînement contient des images anormales")
    train = sorted(s.image_id for s in samples if s.split == "train")
    test = sorted(s.image_id for s in samples if s.split == "test")
    if not 0 <= reserve < len(train):
        raise ValueError(f"Réserve invalide : {reserve} pour {len(train)} images d'entraînement")
    perm = np.random.default_rng(seed).permutation(len(train))
    calib = sorted(train[i] for i in perm[:reserve])
    bank = sorted(train[i] for i in perm[reserve:])
    split = Split(tuple(bank), tuple(calib), tuple(test))
    assert_disjoint(split)
    return split
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_splits.py -v`
Expected : 11 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/data/splits.py tests/test_splits.py
git commit -m "Decoupage banque, calibration, test et garde-fou anti-fuite"
```

---

### Task 3 : Générateur de décalages photométriques

**Files:**
- Create: `lightshift/data/shifts.py`
- Test: `tests/test_shifts.py`

**Interfaces:**
- Consumes: rien.
- Produces:
  - `Condition(family: str, param: float = 0.0)`, dataclass figée, propriété `name` (`"reference"`, `"gamma_1.5"`, ...).
  - `REFERENCE = Condition("reference")`
  - `conditions_for(name: str) -> list[Condition]` avec `name` dans `"reference"` (1 condition), `"test"` (16), `"validation"` (11).
  - `image_seed(global_seed: int, condition: Condition, image_id: str) -> int`
  - `apply_shift(image: Tensor[3, H, W] dans [0, 1], condition: Condition, seed: int = 0) -> Tensor[3, H, W]`
  - Familles : `"gamma"`, `"brightness"`, `"contrast"`, `"color_temp"`, `"shading"`.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_shifts.py`

```python
import pytest
import torch

from lightshift.data.shifts import REFERENCE, Condition, apply_shift, conditions_for, image_seed


@pytest.fixture
def image():
    return torch.rand(3, 32, 40, generator=torch.Generator().manual_seed(0)) * 0.6 + 0.2


def test_condition_sets():
    assert conditions_for("reference") == [REFERENCE]
    test, validation = conditions_for("test"), conditions_for("validation")
    assert len(test) == 16 and len(validation) == 11
    assert test[0] == REFERENCE and validation[0] == REFERENCE
    assert len({c.name for c in test}) == 16
    assert not {c.name for c in test[1:]} & {c.name for c in validation[1:]}
    assert Condition("gamma", 1.5).name == "gamma_1.5" and REFERENCE.name == "reference"
    with pytest.raises(ValueError, match="inconnu"):
        conditions_for("train")


@pytest.mark.parametrize("family,neutral", [
    ("gamma", 1.0), ("brightness", 1.0), ("contrast", 1.0), ("color_temp", 0.0), ("shading", 0.0),
])
def test_neutral_parameter_is_identity(image, family, neutral):
    assert torch.allclose(apply_shift(image, Condition(family, neutral), seed=3), image, atol=1e-6)


def test_reference_is_identity_and_copies(image):
    out = apply_shift(image, REFERENCE)
    assert torch.equal(out, image) and out is not image


def test_output_is_bounded_and_input_untouched(image):
    before = image.clone()
    for condition in conditions_for("test") + conditions_for("validation"):
        out = apply_shift(image, condition, seed=1)
        assert out.shape == image.shape and out.dtype == image.dtype
        assert out.min() >= 0 and out.max() <= 1
    assert torch.equal(image, before)


def test_direction_of_each_family(image):
    assert apply_shift(image, Condition("gamma", 2.0)).mean() < image.mean()
    assert apply_shift(image, Condition("brightness", 1.5)).mean() > image.mean()
    assert apply_shift(image, Condition("contrast", 0.5)).std() < image.std()
    warm = apply_shift(image, Condition("color_temp", 0.2))
    assert warm[0].mean() > image[0].mean() and warm[2].mean() < image[2].mean()
    assert torch.allclose(warm[1], image[1])
    assert apply_shift(image, Condition("shading", 0.5), seed=1).mean() < image.mean()


def test_brightness_saturates_at_one():
    bright = torch.full((3, 4, 4), 0.8)
    assert torch.equal(apply_shift(bright, Condition("brightness", 2.0)), torch.ones(3, 4, 4))


def test_shading_depends_only_on_seed(image):
    condition = Condition("shading", 0.5)
    assert torch.equal(apply_shift(image, condition, seed=7), apply_shift(image, condition, seed=7))
    assert not torch.equal(apply_shift(image, condition, seed=7), apply_shift(image, condition, seed=8))


def test_image_seed_is_stable_across_processes():
    condition = Condition("shading", 0.5)
    assert image_seed(0, condition, "bottle/test/good/000") == 4198225958720341070
    assert image_seed(0, condition, "bottle/test/good/001") != image_seed(0, condition, "bottle/test/good/000")
    assert image_seed(1, condition, "bottle/test/good/000") != image_seed(0, condition, "bottle/test/good/000")


def test_invalid_inputs(image):
    with pytest.raises(ValueError, match="inconnue"):
        apply_shift(image, Condition("blur", 1.0))
    with pytest.raises(ValueError, match="Image attendue"):
        apply_shift(image[None], REFERENCE)
    with pytest.raises(ValueError, match="Image attendue"):
        apply_shift((image * 255).to(torch.uint8), REFERENCE)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_shifts.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.data.shifts'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/data/shifts.py`

```python
"""Décalages photométriques contrôlés, déterministes par image."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch

TEST_PARAMS: dict[str, tuple[float, ...]] = {
    "gamma": (1.5, 2.0, 3.0),
    "brightness": (1.25, 1.5, 2.0),
    "contrast": (0.7, 0.5, 0.3),
    "color_temp": (0.1, 0.2, 0.3),
    "shading": (0.3, 0.5, 0.7),
}
VALIDATION_PARAMS: dict[str, tuple[float, ...]] = {
    "gamma": (1.25, 2.5),
    "brightness": (1.35, 1.75),
    "contrast": (0.6, 0.4),
    "color_temp": (0.15, 0.25),
    "shading": (0.4, 0.6),
}
FAMILIES = tuple(TEST_PARAMS)


@dataclass(frozen=True)
class Condition:
    family: str
    param: float = 0.0

    @property
    def name(self) -> str:
        return "reference" if self.family == "reference" else f"{self.family}_{self.param:g}"


REFERENCE = Condition("reference")


def conditions_for(name: str) -> list[Condition]:
    """« reference » : la référence seule ; « test » et « validation » : référence puis conditions décalées."""
    if name == "reference":
        return [REFERENCE]
    table = {"test": TEST_PARAMS, "validation": VALIDATION_PARAMS}.get(name)
    if table is None:
        raise ValueError(f"Jeu de conditions inconnu : {name!r}")
    return [REFERENCE] + [Condition(family, p) for family, params in table.items() for p in params]


def image_seed(global_seed: int, condition: Condition, image_id: str) -> int:
    """Graine propre à une image, stable d'un processus à l'autre (contrairement à hash())."""
    key = f"{global_seed}|{condition.family}|{condition.param!r}|{image_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


def _ramp(height: int, width: int, seed: int) -> torch.Tensor:
    """Rampe linéaire dans [0, 1] le long d'une direction tirée de la graine."""
    theta = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item() * 2 * math.pi
    ys = torch.linspace(-1, 1, height).view(-1, 1)
    xs = torch.linspace(-1, 1, width).view(1, -1)
    proj = xs * math.cos(theta) + ys * math.sin(theta)
    return (proj - proj.min()) / (proj.max() - proj.min())


def apply_shift(image: torch.Tensor, condition: Condition, seed: int = 0) -> torch.Tensor:
    """Applique un décalage à une image RVB en flottants [3, H, W] dans [0, 1] ; résultat borné à [0, 1]."""
    if image.ndim != 3 or image.shape[0] != 3 or not image.is_floating_point():
        raise ValueError(f"Image attendue : flottants [3, H, W], reçu {tuple(image.shape)} {image.dtype}")
    family, p = condition.family, condition.param
    if family == "reference":
        out = image.clone()
    elif family == "gamma":
        out = image.clamp(0, 1) ** p
    elif family == "brightness":
        out = image * p
    elif family == "contrast":
        mean = image.mean()
        out = mean + p * (image - mean)
    elif family == "color_temp":
        gains = torch.tensor([1 + p, 1.0, 1 - p], dtype=image.dtype, device=image.device)
        out = image * gains.view(3, 1, 1)
    elif family == "shading":
        out = image * (1 - p * _ramp(image.shape[1], image.shape[2], seed).to(image))
    else:
        raise ValueError(f"Famille de décalage inconnue : {family!r}")
    return out.clamp(0, 1)
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_shifts.py -v`
Expected : 13 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/data/shifts.py tests/test_shifts.py
git commit -m "Generateur de decalages photometriques deterministes"
```

---

### Task 4 : Chargement des images et des masques

**Files:**
- Create: `lightshift/data/loading.py`
- Test: `tests/test_loading.py`

**Interfaces:**
- Consumes: fixture `toy_root`, `index_category`.
- Produces:
  - `CROP = 224`, `IMAGENET_MEAN`, `IMAGENET_STD`
  - `load_image(path, resize: int = 256, crop: int = CROP) -> Tensor[3, crop, crop]` en float32 dans [0, 1]
  - `load_mask(path | None, resize: int = 256, crop: int = CROP) -> Tensor[crop, crop]` booléen
  - `normalize(images: Tensor[B, 3, H, W]) -> Tensor[B, 3, H, W]`

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_loading.py`

```python
import numpy as np
import torch
from PIL import Image

from lightshift.data.loading import IMAGENET_MEAN, IMAGENET_STD, load_image, load_mask, normalize
from lightshift.data.mvtec import index_category


def test_image_shape_type_and_range(toy_root):
    sample = index_category(toy_root, "toy")[0]
    image = load_image(sample.path)
    assert image.shape == (3, 224, 224) and image.dtype == torch.float32
    assert 0 <= image.min() and image.max() <= 1


def test_grayscale_image_gets_three_identical_channels(tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.arange(300 * 300, dtype=np.uint32).reshape(300, 300).astype(np.uint8)).save(path)
    image = load_image(path)
    assert image.shape == (3, 224, 224)
    assert torch.equal(image[0], image[1]) and torch.equal(image[1], image[2])


def test_non_square_image_is_cropped_to_square(tmp_path):
    path = tmp_path / "wide.png"
    Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8)).save(path)
    assert load_image(path).shape == (3, 224, 224)


def test_mask_is_boolean_and_aligned_with_the_defect(toy_root):
    defect = next(s for s in index_category(toy_root, "toy") if s.label == 1)
    image, mask = load_image(defect.path), load_mask(defect.mask_path)
    assert mask.shape == (224, 224) and mask.dtype == torch.bool
    assert int(mask.sum()) == 48 * 48
    assert image[0][mask].mean() > 0.8 and image[1][mask].mean() < 0.2
    assert image[0][~mask].mean() < 0.7


def test_missing_mask_path_gives_empty_mask():
    mask = load_mask(None)
    assert mask.shape == (224, 224) and not mask.any()


def test_normalize_uses_imagenet_statistics():
    out = normalize(torch.zeros(2, 3, 4, 4))
    expected = torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])
    assert out.shape == (2, 3, 4, 4)
    assert torch.allclose(out[0, :, 0, 0], expected)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_loading.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.data.loading'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/data/loading.py`

```python
"""Chargement des images et des masques au format d'entrée de PatchCore."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import functional as TF

CROP = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: Path | str, resize: int = 256, crop: int = CROP) -> torch.Tensor:
    """Image RVB en flottants [3, crop, crop] dans [0, 1] : petit côté à `resize`, recadrage central."""
    with Image.open(path) as im:
        im = TF.center_crop(TF.resize(im.convert("RGB"), resize), crop)
        return TF.to_tensor(im)


def load_mask(path: Path | str | None, resize: int = 256, crop: int = CROP) -> torch.Tensor:
    """Masque booléen [crop, crop], traité comme l'image puis binarisé à 0,5 ; vide si path est None."""
    if path is None:
        return torch.zeros(crop, crop, dtype=torch.bool)
    with Image.open(path) as im:
        im = TF.center_crop(TF.resize(im.convert("L"), resize), crop)
        return TF.to_tensor(im)[0] > 0.5


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Normalisation ImageNet d'un lot [B, 3, H, W] dans [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=images.dtype, device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_loading.py -v`
Expected : 6 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/data/loading.py tests/test_loading.py
git commit -m "Chargement des images et des masques en 224 x 224"
```

---

### Task 5 : Métriques image et pixel

**Files:**
- Create: `lightshift/eval/__init__.py`, `lightshift/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: rien.
- Produces (toutes renvoient `float`, NaN si la métrique est indéfinie) :
  - `image_auroc(scores, labels)`, `average_precision(scores, labels)`
  - `f1_at(scores, labels, threshold)`, `fpr_at(scores, labels, threshold)` avec la convention `score > threshold`
  - `best_f1(scores, labels) -> tuple[float, float]` : meilleur F1 et son seuil
  - `pixel_auroc(maps, masks)` avec `maps: [N, H, W]` flottant et `masks: [N, H, W]` booléen
  - `au_pro(maps, masks, fpr_limit: float = 0.3)` : aire normalisée sous la courbe PRO, régions en 8-connexité

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_metrics.py`

```python
import math

import numpy as np
import pytest

from lightshift.eval.metrics import (
    au_pro, average_precision, best_f1, f1_at, fpr_at, image_auroc, pixel_auroc,
)

SCORES = np.array([0.1, 0.4, 0.35, 0.8])
LABELS = np.array([0, 0, 1, 1])


def test_image_auroc_hand_value():
    assert image_auroc(SCORES, LABELS) == pytest.approx(0.75)


def test_average_precision_hand_value():
    assert average_precision(SCORES, LABELS) == pytest.approx(5 / 6)


def test_f1_and_fpr_at_a_threshold():
    assert f1_at(SCORES, LABELS, 0.37) == pytest.approx(0.5)
    assert fpr_at(SCORES, LABELS, 0.37) == pytest.approx(0.5)


def test_threshold_is_strict():
    assert fpr_at(np.array([0.4, 0.2]), np.array([0, 0]), 0.4) == 0.0
    assert f1_at(np.array([0.4]), np.array([1]), 0.4) == 0.0


def test_best_f1_and_its_threshold():
    f1, threshold = best_f1(SCORES, LABELS)
    assert f1 == pytest.approx(0.8)
    assert f1_at(SCORES, LABELS, threshold) == pytest.approx(0.8)


def test_best_f1_with_tied_scores():
    scores, labels = np.array([0.5, 0.5, 0.5, 0.9]), np.array([0, 1, 1, 1])
    f1, threshold = best_f1(scores, labels)
    assert f1 == pytest.approx(6 / 7)
    assert f1_at(scores, labels, threshold) == pytest.approx(6 / 7)


def test_undefined_metrics_return_nan():
    scores, normal_only = np.array([0.1, 0.2, 0.3]), np.array([0, 0, 0])
    assert math.isnan(image_auroc(scores, normal_only))
    assert math.isnan(average_precision(scores, normal_only))
    assert math.isnan(f1_at(scores, normal_only, 0.5))
    assert all(math.isnan(v) for v in best_f1(scores, normal_only))
    assert math.isnan(fpr_at(scores, np.array([1, 1, 1]), 0.5))
    empty = np.zeros((1, 4, 4), dtype=bool)
    assert math.isnan(pixel_auroc(np.zeros((1, 4, 4)), empty))
    assert math.isnan(au_pro(np.zeros((1, 4, 4)), empty))


def _two_regions():
    mask = np.zeros((1, 10, 10), dtype=bool)
    mask[0, 0:2, 0:2] = True
    mask[0, 5:9, 5:9] = True
    return mask


def test_pixel_auroc():
    mask = _two_regions()
    assert pixel_auroc(mask.astype(float), mask) == pytest.approx(1.0)
    assert pixel_auroc(1.0 - mask.astype(float), mask) == pytest.approx(0.0)


def test_au_pro_of_a_perfect_map():
    mask = _two_regions()
    assert au_pro(mask.astype(float), mask) == pytest.approx(1.0)


def test_au_pro_of_a_constant_map_is_half_the_limit():
    mask = _two_regions()
    assert au_pro(np.zeros(mask.shape), mask, fpr_limit=0.3) == pytest.approx(0.15)


def test_au_pro_weights_regions_equally():
    # Seule la petite région (4 pixels sur 20) est détectée : PRO = 1/2, pas 4/20.
    mask = _two_regions()
    maps = np.zeros(mask.shape)
    maps[0, 0:2, 0:2] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(0.575)
    assert au_pro(maps, mask, fpr_limit=0.05) == pytest.approx(0.5125)


def test_au_pro_uses_eight_connectivity():
    # (1,1), (1,2) et (2,3) forment une seule région ; deux pixels sur trois sont détectés.
    mask = np.zeros((1, 6, 6), dtype=bool)
    mask[0, 1, 1] = mask[0, 1, 2] = mask[0, 2, 3] = True
    maps = np.zeros(mask.shape)
    maps[0, 1, 1] = maps[0, 1, 2] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(2 / 3 + (1 / 3) * 0.15)


def test_au_pro_pools_regions_across_images():
    mask = np.zeros((2, 4, 4), dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 3, 3] = True
    maps = np.zeros(mask.shape)
    maps[0, 0, 0] = 1.0
    assert au_pro(maps, mask, fpr_limit=0.3) == pytest.approx(0.575)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_metrics.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.eval'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/eval/__init__.py`

```python
```

Fichier : `lightshift/eval/metrics.py`

```python
"""Métriques image et pixel. Convention : une image est rejetée si score > seuil."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

NAN = float("nan")


def _arrays(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)


def _two_classes(labels: np.ndarray) -> bool:
    return labels.size > 0 and labels.min() != labels.max()


def image_auroc(scores, labels) -> float:
    scores, labels = _arrays(scores, labels)
    return float(roc_auc_score(labels, scores)) if _two_classes(labels) else NAN


def average_precision(scores, labels) -> float:
    scores, labels = _arrays(scores, labels)
    return float(average_precision_score(labels, scores)) if _two_classes(labels) else NAN


def f1_at(scores, labels, threshold: float) -> float:
    """F1 de la classe anormale au seuil donné ; NaN s'il n'y a aucune image anormale."""
    scores, labels = _arrays(scores, labels)
    if not (labels == 1).any():
        return NAN
    rejected = scores > threshold
    tp = int((rejected & (labels == 1)).sum())
    fp = int((rejected & (labels == 0)).sum())
    fn = int((~rejected & (labels == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn)


def fpr_at(scores, labels, threshold: float) -> float:
    """Part des images normales rejetées au seuil donné ; NaN s'il n'y a aucune image normale."""
    scores, labels = _arrays(scores, labels)
    normal = scores[labels == 0]
    return float((normal > threshold).mean()) if normal.size else NAN


def best_f1(scores, labels) -> tuple[float, float]:
    """Meilleur F1 sur tous les seuils et seuil correspondant (seuil oracle)."""
    scores, labels = _arrays(scores, labels)
    if not (labels == 1).any():
        return NAN, NAN
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    f1 = 2 * tp / (2 * tp + fp + (y.sum() - tp))
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    best = int(np.argmax(np.where(last_of_tie, f1, -1.0)))
    return float(f1[best]), float(np.nextafter(s[best], -np.inf))


def pixel_auroc(maps, masks) -> float:
    masks = np.asarray(masks, dtype=bool).ravel()
    if not _two_classes(masks):
        return NAN
    return float(roc_auc_score(masks, np.asarray(maps, dtype=float).ravel()))


def au_pro(maps, masks, fpr_limit: float = 0.3) -> float:
    """Aire normalisée sous la courbe PRO jusqu'à `fpr_limit`.

    PRO : recouvrement moyen des régions de défaut (composantes 8-connexes), chaque région
    pesant autant quelle que soit sa taille. NaN s'il n'y a aucune région ou aucun pixel normal.
    """
    maps = np.asarray(maps, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    region_weight = np.zeros(maps.shape)
    n_regions = 0
    for i, mask in enumerate(masks):
        labeled, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        n_regions += count
        for region in range(1, count + 1):
            pixels = labeled == region
            region_weight[i][pixels] = 1.0 / pixels.sum()
    n_normal = int((~masks).sum())
    if n_regions == 0 or n_normal == 0:
        return NAN
    order = np.argsort(-maps.ravel(), kind="stable")
    s = maps.ravel()[order]
    fpr = np.cumsum((~masks).ravel()[order]) / n_normal
    pro = np.cumsum(region_weight.ravel()[order]) / n_regions
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    fpr, pro = np.r_[0.0, fpr[last_of_tie]], np.r_[0.0, pro[last_of_tie]]
    cut = int(np.searchsorted(fpr, fpr_limit, side="right"))
    if cut < len(fpr):
        slope = (pro[cut] - pro[cut - 1]) / (fpr[cut] - fpr[cut - 1])
        at_limit = pro[cut - 1] + slope * (fpr_limit - fpr[cut - 1])
        fpr, pro = np.r_[fpr[:cut], fpr_limit], np.r_[pro[:cut], at_limit]
    area = float(np.sum((fpr[1:] - fpr[:-1]) * (pro[1:] + pro[:-1]) / 2))
    return area / fpr_limit
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_metrics.py -v`
Expected : 13 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/eval tests/test_metrics.py
git commit -m "Metriques image et pixel, AU-PRO compris"
```

---

### Task 6 : Agrégation des cartes en descripteurs de patchs

**Files:**
- Create: `lightshift/patchcore/__init__.py`, `lightshift/patchcore/embed.py`
- Test: `tests/test_embed.py`

**Interfaces:**
- Consumes: rien.
- Produces: `patch_embeddings(features: dict[str, Tensor[B, C, h, w]], dim: int = 1024, patch_size: int = 3) -> tuple[Tensor[B, H*W, dim], tuple[int, int]]`. La première entrée du dictionnaire fixe la grille `(H, W)` ; les patchs sont rangés ligne par ligne.

Le test contient une transcription de l'implémentation officielle (`amazon-science/patchcore-inspection`, `PatchCore._embed`). Elle sert d'oracle : notre version, plus économe en mémoire, doit donner le même résultat.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_embed.py`

```python
import pytest
import torch
import torch.nn.functional as F

from lightshift.patchcore.embed import patch_embeddings


def official_embed(feats, dim, patchsize=3):
    """Transcription de PatchCore._embed (dépôt officiel), utilisée comme oracle."""
    def patchify(features):
        padding = int((patchsize - 1) / 2)
        unfolded = torch.nn.Unfold(kernel_size=patchsize, stride=1, padding=padding, dilation=1)(features)
        n_patches = [int((s + 2 * padding - (patchsize - 1) - 1) / 1 + 1) for s in features.shape[-2:]]
        unfolded = unfolded.reshape(*features.shape[:2], patchsize, patchsize, -1)
        return unfolded.permute(0, 4, 1, 2, 3), n_patches

    features = [patchify(x) for x in feats]
    shapes = [x[1] for x in features]
    features = [x[0] for x in features]
    ref = shapes[0]
    for i in range(1, len(features)):
        _f, dims = features[i], shapes[i]
        _f = _f.reshape(_f.shape[0], dims[0], dims[1], *_f.shape[2:])
        _f = _f.permute(0, -3, -2, -1, 1, 2)
        base = _f.shape
        _f = _f.reshape(-1, *_f.shape[-2:])
        _f = F.interpolate(_f.unsqueeze(1), size=(ref[0], ref[1]), mode="bilinear", align_corners=False)
        _f = _f.squeeze(1).reshape(*base[:-2], ref[0], ref[1])
        _f = _f.permute(0, -2, -1, 1, 2, 3)
        features[i] = _f.reshape(len(_f), -1, *_f.shape[-3:])
    features = [x.reshape(-1, *x.shape[-3:]) for x in features]
    pooled = [F.adaptive_avg_pool1d(f.reshape(len(f), 1, -1), dim).squeeze(1) for f in features]
    stacked = torch.stack(pooled, dim=1).reshape(len(pooled[0]), 1, -1)
    return F.adaptive_avg_pool1d(stacked, dim).reshape(len(stacked), -1)


def test_matches_the_official_implementation():
    # Mêmes rapports de réduction que le cas réel : 4,5 pour la première couche, 9 pour la seconde.
    gen = torch.Generator().manual_seed(0)
    layer2, layer3 = torch.randn(2, 10, 8, 8, generator=gen), torch.randn(2, 20, 4, 4, generator=gen)
    ours, grid = patch_embeddings({"layer2": layer2, "layer3": layer3}, dim=20)
    assert grid == (8, 8) and ours.shape == (2, 64, 20)
    assert torch.allclose(ours.reshape(-1, 20), official_embed([layer2, layer3], dim=20), atol=1e-5)


def test_real_shapes():
    features = {"layer2": torch.zeros(1, 512, 28, 28), "layer3": torch.zeros(1, 1024, 14, 14)}
    descriptors, grid = patch_embeddings(features)
    assert descriptors.shape == (1, 784, 1024) and grid == (28, 28)


def test_single_layer():
    descriptors, grid = patch_embeddings({"layer2": torch.randn(2, 10, 6, 5)}, dim=16)
    assert descriptors.shape == (2, 30, 16) and grid == (6, 5)


def test_patches_are_row_major_with_a_3x3_neighbourhood():
    fmap = torch.zeros(1, 4, 6, 5)
    fmap[0, :, 2, 3] = 1.0
    descriptors, _ = patch_embeddings({"layer2": fmap}, dim=8)
    active = set(torch.nonzero(descriptors[0].abs().sum(dim=1)).flatten().tolist())
    assert active == {row * 5 + col for row in (1, 2, 3) for col in (2, 3, 4)}


def test_empty_features_are_rejected():
    with pytest.raises(ValueError, match="Aucune carte"):
        patch_embeddings({})
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_embed.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.patchcore'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/patchcore/__init__.py`

```python
```

Fichier : `lightshift/patchcore/embed.py`

```python
"""Agrégation locale des cartes en descripteurs de patchs (PatchCore, Roth et al. 2022)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def patch_embeddings(features: dict[str, torch.Tensor], dim: int = 1024,
                     patch_size: int = 3) -> tuple[torch.Tensor, tuple[int, int]]:
    """{couche: [B, C, h, w]} -> descripteurs [B, H*W, dim] et grille (H, W).

    La première couche fixe la grille ; les suivantes y sont ramenées en bilinéaire. Chaque couche
    est réduite à `dim` par moyenne adaptative sur le voisinage déplié, puis les couches sont
    fusionnées à `dim`. La réduction précède l'interpolation : les deux opérations sont linéaires
    et agissent sur des axes différents, le résultat est donc celui de l'implémentation officielle,
    pour une mémoire bien moindre.
    """
    if not features:
        raise ValueError("Aucune carte de caractéristiques")
    maps = list(features.values())
    batch, grid = maps[0].shape[0], tuple(maps[0].shape[-2:])
    pooled = []
    for fmap in maps:
        b, c, h, w = fmap.shape
        patches = F.unfold(fmap, kernel_size=patch_size, stride=1, padding=(patch_size - 1) // 2)
        patches = patches.transpose(1, 2).reshape(b * h * w, 1, c * patch_size * patch_size)
        layer = F.adaptive_avg_pool1d(patches, dim).reshape(b, h, w, dim).permute(0, 3, 1, 2)
        if (h, w) != grid:
            layer = F.interpolate(layer, size=grid, mode="bilinear", align_corners=False)
        pooled.append(layer.permute(0, 2, 3, 1).reshape(batch * grid[0] * grid[1], dim))
    stacked = torch.stack(pooled, dim=1).reshape(len(pooled[0]), 1, -1)
    merged = F.adaptive_avg_pool1d(stacked, dim).reshape(batch, grid[0] * grid[1], dim)
    return merged, grid
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_embed.py -v`
Expected : 5 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/patchcore/__init__.py lightshift/patchcore/embed.py tests/test_embed.py
git commit -m "Agregation des cartes en descripteurs de patchs"
```

---

### Task 7 : Coreset k-centres glouton

**Files:**
- Create: `lightshift/patchcore/coreset.py`
- Test: `tests/test_coreset.py`

**Interfaces:**
- Consumes: rien.
- Produces: `greedy_coreset(features: Tensor[N, D], fraction: float, seed: int, proj_dim: int = 128, n_start: int = 10) -> Tensor[int64]`. Renvoie `max(1, int(N * fraction))` indices distincts sur CPU, dans l'ordre de sélection ; `fraction == 1` renvoie tous les indices.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_coreset.py`

```python
import pytest
import torch

from lightshift.patchcore.coreset import greedy_coreset


def _points(n=600, d=256, seed=0):
    return torch.randn(n, d, generator=torch.Generator().manual_seed(seed))


def test_size_follows_the_budget():
    x = _points()
    assert len(greedy_coreset(x, 0.1, seed=0)) == 60
    assert len(greedy_coreset(x, 0.25, seed=0)) == 150
    assert len(greedy_coreset(x[:5], 0.1, seed=0)) == 1


def test_fraction_one_keeps_everything():
    assert torch.equal(greedy_coreset(_points(20), 1.0, seed=0), torch.arange(20))


def test_deterministic_and_seed_dependent():
    x = _points()
    assert torch.equal(greedy_coreset(x, 0.1, seed=0), greedy_coreset(x, 0.1, seed=0))
    assert not torch.equal(greedy_coreset(x, 0.1, seed=0), greedy_coreset(x, 0.1, seed=1))


def test_indices_are_unique_and_in_range():
    idx = greedy_coreset(_points(), 0.2, seed=0)
    assert idx.dtype == torch.long and len(set(idx.tolist())) == len(idx)
    assert 0 <= int(idx.min()) and int(idx.max()) < 600


def test_duplicate_descriptors_are_never_selected_twice():
    idx = greedy_coreset(torch.ones(50, 8), 0.5, seed=0)
    assert len(idx) == 25 and len(set(idx.tolist())) == 25


def test_isolated_point_is_selected():
    x = torch.cat([_points(200, 16) * 0.1, torch.full((1, 16), 50.0)])
    assert 200 in greedy_coreset(x, 0.05, seed=0).tolist()


def test_covers_better_than_random_sampling():
    x = _points(2000, 16)
    greedy = greedy_coreset(x, 0.05, seed=0)
    random = torch.randperm(2000, generator=torch.Generator().manual_seed(0))[: len(greedy)]

    def radius(idx):
        return float(torch.cdist(x, x[idx]).min(dim=1).values.max())

    assert radius(greedy) < radius(random)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_invalid_fraction_is_rejected(fraction):
    with pytest.raises(ValueError, match="Fraction"):
        greedy_coreset(_points(20), fraction, seed=0)


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="Aucun descripteur"):
        greedy_coreset(torch.empty(0, 8), 0.1, seed=0)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_coreset.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.patchcore.coreset'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/patchcore/coreset.py`

```python
"""Sous-échantillonnage par k-centres glouton (coreset de PatchCore)."""
from __future__ import annotations

import math

import torch
from tqdm import tqdm


def greedy_coreset(features: torch.Tensor, fraction: float, seed: int,
                   proj_dim: int = 128, n_start: int = 10) -> torch.Tensor:
    """Indices de max(1, int(N * fraction)) descripteurs couvrant au mieux l'ensemble.

    À chaque pas, on retient le descripteur le plus éloigné de ceux déjà retenus. Les distances
    sont calculées après projection aléatoire à `proj_dim` dimensions, comme dans l'article.
    """
    n, d = features.shape
    if n == 0:
        raise ValueError("Aucun descripteur à sous-échantillonner")
    if not 0 < fraction <= 1:
        raise ValueError(f"Fraction de coreset hors de ]0, 1] : {fraction}")
    if fraction == 1:
        return torch.arange(n)
    n_select = max(1, int(n * fraction))
    gen = torch.Generator().manual_seed(seed)
    z = features
    if d > proj_dim:
        proj = torch.randn(d, proj_dim, generator=gen) / math.sqrt(proj_dim)
        z = features @ proj.to(features)
    squared = (z * z).sum(dim=1)

    def distance_to(index: int) -> torch.Tensor:
        return (squared + squared[index] - 2 * (z @ z[index])).clamp_min(0).sqrt()

    start = torch.randperm(n, generator=gen)[: min(n_start, n)].to(z.device)
    min_dist = torch.cdist(z, z[start]).mean(dim=1)
    selected = torch.empty(n_select, dtype=torch.long)
    for i in tqdm(range(n_select), desc="coreset", leave=False, disable=n_select < 5000):
        index = int(torch.argmax(min_dist))
        selected[i] = index
        min_dist = torch.minimum(min_dist, distance_to(index))
        min_dist[index] = -1.0  # un descripteur retenu ne peut plus l'être, même parmi des doublons
    return selected
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_coreset.py -v`
Expected : 11 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/patchcore/coreset.py tests/test_coreset.py
git commit -m "Coreset k-centres glouton avec projection aleatoire"
```

---

### Task 8 : Banque mémoire, scores et cartes d'anomalie

**Files:**
- Create: `lightshift/patchcore/memory.py`
- Test: `tests/test_memory.py`

**Interfaces:**
- Consumes: rien.
- Produces:
  - `MemoryBank(bank: Tensor[M, D])`, `len(bank)`, attribut `bank`
  - `MemoryBank.patch_scores(queries: Tensor[N, D], max_elems: int = 50_000_000) -> Tensor[N]` : distance euclidienne exacte au plus proche voisin, sur le périphérique de la banque
  - `image_scores(patch_scores: Tensor[B, N]) -> Tensor[B]`
  - `anomaly_maps(patch_scores: Tensor[B, N], grid: tuple[int, int], out_size: int = 224, sigma: float = 4.0) -> np.ndarray[B, out_size, out_size]`

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_memory.py`

```python
import numpy as np
import pytest
import torch

from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores


def _bank(m=400, d=64, seed=0):
    return torch.randn(m, d, generator=torch.Generator().manual_seed(seed)) * 3


def test_bank_members_are_at_distance_zero():
    bank = _bank()
    assert MemoryBank(bank).patch_scores(bank[:50]).abs().max() < 1e-4


def test_matches_brute_force_nearest_neighbour():
    bank, queries = _bank(), _bank(120, seed=1)
    expected = torch.cdist(queries.double(), bank.double()).min(dim=1).values.float()
    assert torch.allclose(MemoryBank(bank).patch_scores(queries), expected, atol=1e-4)


def test_chunking_does_not_change_scores():
    bank, queries = _bank(), _bank(120, seed=1)
    memory = MemoryBank(bank)
    assert torch.allclose(memory.patch_scores(queries, max_elems=400), memory.patch_scores(queries), atol=1e-5)


def test_length_and_validation():
    assert len(MemoryBank(_bank(7))) == 7
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.empty(0, 8))
    with pytest.raises(ValueError, match="Banque attendue"):
        MemoryBank(torch.zeros(8))


def test_image_score_is_the_maximum_patch_score():
    patch = torch.tensor([[0.1, 0.9, 0.3], [0.2, 0.2, 0.5]])
    assert torch.equal(image_scores(patch), torch.tensor([0.9, 0.5]))


def test_anomaly_map_shape_and_peak_location():
    patch = torch.zeros(2, 16)
    patch[0, 1 * 4 + 2] = 1.0
    maps = anomaly_maps(patch, grid=(4, 4), out_size=224, sigma=4.0)
    assert maps.shape == (2, 224, 224) and maps.dtype == np.float32
    row, col = np.unravel_index(maps[0].argmax(), maps[0].shape)
    assert abs(row - 84) <= 2 and abs(col - 140) <= 2
    assert maps[0].min() >= 0 and np.all(maps[1] == 0)


def test_constant_scores_give_a_constant_map():
    maps = anomaly_maps(torch.full((1, 16), 2.5), grid=(4, 4), out_size=64)
    assert np.allclose(maps, 2.5, atol=1e-5)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_memory.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.patchcore.memory'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/patchcore/memory.py`

```python
"""Banque mémoire : scores de patch par plus proche voisin, score image, cartes d'anomalie."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


class MemoryBank:
    def __init__(self, bank: torch.Tensor):
        if bank.ndim != 2 or len(bank) == 0:
            raise ValueError(f"Banque attendue : [M, D] non vide, reçu {tuple(bank.shape)}")
        self.bank = bank

    def __len__(self) -> int:
        return len(self.bank)

    @torch.no_grad()
    def patch_scores(self, queries: torch.Tensor, max_elems: int = 50_000_000) -> torch.Tensor:
        """Distance euclidienne de chaque descripteur [N, D] à son plus proche voisin dans la banque.

        La recherche se fait par blocs pour borner la mémoire ; la distance au voisin trouvé est
        ensuite recalculée directement, ce qui évite l'erreur d'annulation du produit matriciel.
        """
        step = max(1, max_elems // len(self.bank))
        out = []
        for i in range(0, len(queries), step):
            q = queries[i:i + step].to(self.bank)
            nearest = torch.cdist(q, self.bank).argmin(dim=1)
            out.append((q - self.bank[nearest]).norm(dim=1))
        return torch.cat(out)


def image_scores(patch_scores: torch.Tensor) -> torch.Tensor:
    """[B, N] -> [B] : maximum des scores de patch de chaque image."""
    return patch_scores.max(dim=1).values


def anomaly_maps(patch_scores: torch.Tensor, grid: tuple[int, int], out_size: int = 224,
                 sigma: float = 4.0) -> np.ndarray:
    """[B, N] -> cartes [B, out_size, out_size] : suréchantillonnage bilinéaire puis lissage gaussien."""
    maps = patch_scores.reshape(patch_scores.shape[0], 1, *grid).float()
    maps = F.interpolate(maps, size=(out_size, out_size), mode="bilinear", align_corners=False)
    maps = maps[:, 0].cpu().numpy()
    return np.stack([ndimage.gaussian_filter(m, sigma=sigma) for m in maps])
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_memory.py -v`
Expected : 7 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/patchcore/memory.py tests/test_memory.py
git commit -m "Banque memoire, scores de patch et cartes d'anomalie"
```

---

### Task 9 : Extracteur WideResNet-50

**Files:**
- Create: `lightshift/features/__init__.py`, `lightshift/features/extractor.py`
- Test: `tests/test_extractor.py`

**Interfaces:**
- Consumes: `lightshift.data.loading.normalize`.
- Produces: `Extractor(layers: tuple[str, ...] = ("layer2", "layer3"), device=None, pretrained: bool = True)`, attribut `device`, appel `extractor(images: Tensor[B, 3, H, W] dans [0, 1]) -> dict[str, Tensor[B, C, h, w]]` sur `extractor.device`, clés dans l'ordre des étages du réseau. La normalisation ImageNet est faite dans l'extracteur.

Ces tests utilisent `pretrained=False` : ils vérifient les formes et le mode évaluation sans télécharger les poids.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_extractor.py`

```python
import pytest
import torch

from lightshift.features.extractor import Extractor


@pytest.fixture(scope="module")
def extractor():
    return Extractor(device="cpu", pretrained=False)


@pytest.fixture(scope="module")
def images():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))


def test_layer_shapes_and_order(extractor, images):
    out = extractor(images)
    assert list(out) == ["layer2", "layer3"]
    assert out["layer2"].shape == (2, 512, 28, 28)
    assert out["layer3"].shape == (2, 1024, 14, 14)
    assert not out["layer2"].requires_grad


def test_backbone_is_frozen_and_in_eval_mode(extractor, images):
    assert not extractor.model.training
    assert not any(p.requires_grad for p in extractor.model.parameters())
    assert torch.equal(extractor(images)["layer3"], extractor(images)["layer3"])


def test_each_image_is_processed_independently(extractor, images):
    alone = extractor(images[:1])["layer2"]
    assert torch.allclose(alone, extractor(images)["layer2"][:1], atol=1e-4)


def test_single_layer():
    out = Extractor(layers=("layer2",), device="cpu", pretrained=False)(torch.rand(1, 3, 64, 64))
    assert list(out) == ["layer2"] and out["layer2"].shape == (1, 512, 8, 8)


@pytest.mark.parametrize("layers", [(), ("layer9",)])
def test_invalid_layers_are_rejected(layers):
    with pytest.raises(ValueError, match="Couches invalides"):
        Extractor(layers=layers, device="cpu", pretrained=False)
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_extractor.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.features'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/features/__init__.py`

```python
```

Fichier : `lightshift/features/extractor.py`

```python
"""Extraction des cartes intermédiaires d'un WideResNet-50 gelé."""
from __future__ import annotations

import torch
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

from lightshift.data.loading import normalize

_STAGES = ("layer1", "layer2", "layer3", "layer4")


class Extractor:
    def __init__(self, layers: tuple[str, ...] = ("layer2", "layer3"),
                 device: torch.device | str | None = None, pretrained: bool = True):
        if not layers or set(layers) - set(_STAGES):
            raise ValueError(f"Couches invalides : {layers}")
        self.layers = tuple(layers)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = wide_resnet50_2(weights=weights).eval().to(self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)
        self._last = max(self.layers, key=_STAGES.index)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """images : [B, 3, H, W] dans [0, 1] -> {couche: [B, C, h, w]}, dans l'ordre des étages."""
        model = self.model
        x = normalize(images.to(self.device, dtype=torch.float32))
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        out: dict[str, torch.Tensor] = {}
        for name in _STAGES:
            x = getattr(model, name)(x)
            if name in self.layers:
                out[name] = x
            if name == self._last:
                break
        return out
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_extractor.py -v`
Expected : 6 passed (quelques secondes sur CPU)

- [ ] **Step 5 : Commit**

```bash
git add lightshift/features tests/test_extractor.py
git commit -m "Extracteur WideResNet-50 gele pour layer2 et layer3"
```

---

### Task 10 : Pipeline de l'étage 1

**Files:**
- Create: `lightshift/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `Sample`, `load_image`, `load_mask`, `CROP`, `Condition`, `REFERENCE`, `apply_shift`, `image_seed`, `patch_embeddings`, `greedy_coreset`, `MemoryBank`, `image_scores`, `anomaly_maps`, `Extractor` ; fixtures `toy_root`, `fake_extractor`.
- Produces:
  - `FeatureTransform = Callable[[dict[str, Tensor]], dict[str, Tensor]]` (point d'extension de B2)
  - `BankAugment = Callable[[Tensor, str], list[Tensor]]` : image et `image_id` → images à verser dans la banque (point d'extension de B1)
  - `build_bank(samples, extractor, coreset_fraction, seed, batch_size=8, feature_transform=None, bank_augment=None) -> MemoryBank`
  - `score_images(samples, bank, extractor, condition=REFERENCE, seed=0, batch_size=8, feature_transform=None) -> tuple[np.ndarray[N], np.ndarray[N, 224, 224]]` ; une liste vide donne des tableaux de formes `(0,)` et `(0, 224, 224)`.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_pipeline.py`

```python
import numpy as np
import pytest

from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import Condition
from lightshift.eval.metrics import image_auroc, pixel_auroc
from lightshift.pipeline import build_bank, score_images


def _train_test(root):
    samples = index_category(root, "toy")
    return [s for s in samples if s.split == "train"], [s for s in samples if s.split == "test"]


def test_bank_size_follows_the_coreset_fraction(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0, batch_size=5)
    assert len(bank) == int(12 * 28 * 28 * 0.1)


def test_scores_and_maps(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    scores, maps = score_images(test, bank, fake_extractor)
    assert scores.shape == (8,) and maps.shape == (8, 224, 224)
    assert np.isfinite(scores).all() and np.isfinite(maps).all()
    labels = np.array([s.label for s in test])
    assert scores[labels == 1].min() > scores[labels == 0].max()
    masks = np.stack([load_mask(s.mask_path).numpy() for s in test])
    assert pixel_auroc(maps, masks) > 0.9


def test_empty_sample_list_gives_empty_arrays(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    scores, maps = score_images([], bank, fake_extractor)
    assert scores.shape == (0,) and maps.shape == (0, 224, 224)


def test_batch_size_does_not_change_scores(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    condition = Condition("shading", 0.5)
    one, _ = score_images(test, bank, fake_extractor, condition, seed=0, batch_size=1)
    many, _ = score_images(test[::-1], bank, fake_extractor, condition, seed=0, batch_size=8)
    assert np.allclose(one, many[::-1], atol=1e-4)


def test_lighting_shift_raises_scores_of_normal_images(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    normal = [s for s in test if s.label == 0]
    bank = build_bank(train, fake_extractor, coreset_fraction=0.1, seed=0)
    reference, _ = score_images(normal, bank, fake_extractor)
    shifted, _ = score_images(normal, bank, fake_extractor, Condition("brightness", 2.0))
    assert shifted.min() > reference.max()


def test_feature_transform_is_applied_to_bank_and_queries(toy_root, fake_extractor):
    train, test = _train_test(toy_root)
    calls = []

    def transform(features):
        calls.append(len(features["layer2"]))
        return {name: fmap * 0 for name, fmap in features.items()}

    bank = build_bank(train, fake_extractor, 0.1, seed=0, batch_size=6, feature_transform=transform)
    scores, _ = score_images(test, bank, fake_extractor, batch_size=8, feature_transform=transform)
    assert calls == [6, 6, 8]
    assert np.allclose(scores, 0)


def test_bank_augment_adds_images_to_the_bank(toy_root, fake_extractor):
    train, _ = _train_test(toy_root)
    seen = []

    def augment(image, image_id):
        seen.append(image_id)
        return [image, image.flip(-1)]

    bank = build_bank(train, fake_extractor, coreset_fraction=1.0, seed=0, bank_augment=augment)
    assert len(bank) == 2 * 12 * 28 * 28
    assert seen == [s.image_id for s in train]


def test_empty_bank_is_rejected(fake_extractor):
    with pytest.raises(ValueError, match="Aucune image"):
        build_bank([], fake_extractor, coreset_fraction=0.1, seed=0)


@pytest.mark.slow
def test_end_to_end_with_the_real_backbone(toy_root):
    from lightshift.features.extractor import Extractor

    train, test = _train_test(toy_root)
    extractor = Extractor()
    bank = build_bank(train, extractor, coreset_fraction=0.1, seed=0, batch_size=4)
    scores, maps = score_images(test, bank, extractor, batch_size=4)
    labels = np.array([s.label for s in test])
    masks = np.stack([load_mask(s.mask_path).numpy() for s in test])
    assert image_auroc(scores, labels) == 1.0
    assert pixel_auroc(maps, masks) > 0.95
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_pipeline.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.pipeline'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/pipeline.py`

```python
"""Étage 1 : des images aux scores, pour une liste d'images d'une catégorie."""
from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import torch

from lightshift.data.loading import CROP, load_image
from lightshift.data.mvtec import Sample
from lightshift.data.shifts import REFERENCE, Condition, apply_shift, image_seed
from lightshift.patchcore.coreset import greedy_coreset
from lightshift.patchcore.embed import patch_embeddings
from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores

FeatureTransform = Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]
BankAugment = Callable[[torch.Tensor, str], list[torch.Tensor]]


def _batches(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _embed(images: list[torch.Tensor], extractor,
           feature_transform: FeatureTransform | None) -> tuple[torch.Tensor, tuple[int, int]]:
    features = extractor(torch.stack(images))
    if feature_transform is not None:
        features = feature_transform(features)
    return patch_embeddings(features)


def build_bank(samples: list[Sample], extractor, coreset_fraction: float, seed: int,
               batch_size: int = 8, feature_transform: FeatureTransform | None = None,
               bank_augment: BankAugment | None = None) -> MemoryBank:
    """Banque mémoire construite sur des images normales en éclairage de référence."""
    if not samples:
        raise ValueError("Aucune image pour construire la banque")
    chunks = []
    for batch in _batches(samples, batch_size):
        images = []
        for sample in batch:
            image = load_image(sample.path)
            images.extend(bank_augment(image, sample.image_id) if bank_augment else [image])
        descriptors, _ = _embed(images, extractor, feature_transform)
        chunks.append(descriptors.reshape(-1, descriptors.shape[-1]))
    descriptors = torch.cat(chunks)
    keep = greedy_coreset(descriptors, coreset_fraction, seed)
    return MemoryBank(descriptors[keep.to(descriptors.device)])


def score_images(samples: list[Sample], bank: MemoryBank, extractor,
                 condition: Condition = REFERENCE, seed: int = 0, batch_size: int = 8,
                 feature_transform: FeatureTransform | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Scores image [N] et cartes d'anomalie [N, 224, 224] sous une condition d'éclairage.

    Le décalage de chaque image ne dépend que de (seed, condition, image_id) : ni l'ordre des
    images ni la taille des lots ne changent le résultat.
    """
    if not samples:
        return np.empty(0, dtype=np.float32), np.empty((0, CROP, CROP), dtype=np.float32)
    scores, maps = [], []
    for batch in _batches(samples, batch_size):
        images = [
            apply_shift(load_image(s.path), condition, image_seed(seed, condition, s.image_id))
            for s in batch
        ]
        descriptors, grid = _embed(images, extractor, feature_transform)
        patch = bank.patch_scores(descriptors.reshape(-1, descriptors.shape[-1])).reshape(len(batch), -1)
        scores.append(image_scores(patch).cpu().numpy())
        maps.append(anomaly_maps(patch, grid, out_size=CROP))
    return np.concatenate(scores), np.concatenate(maps)
```

- [ ] **Step 4 : Vérifier que les tests rapides passent**

Run : `uv run python -m pytest tests/test_pipeline.py -v`
Expected : 8 passed, 1 deselected

- [ ] **Step 5 : Lancer le test de bout en bout avec le vrai backbone**

Les poids (132 Mo) sont déjà dans le cache de PyTorch, `%USERPROFILE%\.cache\torch\hub\checkpoints`. S'ils manquent, torchvision les télécharge et les vérifie au premier appel ; en cas d'erreur réseau, relancer la commande.

```bash
uv run python -m pytest tests/test_pipeline.py -m slow -v
```

Expected : 1 passed, 8 deselected (environ 30 secondes sur ce CPU)

- [ ] **Step 6 : Commit**

```bash
git add lightshift/pipeline.py tests/test_pipeline.py
git commit -m "Pipeline de l'etage 1 : banque et scores sous condition d'eclairage"
```

---

### Task 11 : Configuration et journal de run

**Files:**
- Create: `lightshift/config.py`, `lightshift/journal.py`
- Test: `tests/test_config.py`, `tests/test_journal.py`

**Interfaces:**
- Consumes: `conditions_for`, `image_auroc`, `average_precision`.
- Produces:
  - `RunConfig(run_name, data_root, categories: tuple[str, ...], seed=0, reserve: int | str = 0, coreset_fraction=0.1, batch_size=8, conditions="reference", output_dir="results")`, dataclass figée et validée ; `reserve` vaut un entier ≥ 0 ou `"auto"` ; méthode `to_dict() -> dict`.
  - `load_config(path) -> RunConfig`
  - `journal.SCORE_COLUMNS = ["category", "condition", "method", "seed", "image_id", "role", "label", "score"]`
  - `journal.new_run_dir(output_dir, run_name) -> Path`
  - `journal.open_run(run_dir, config: dict, device: str) -> None` : crée ou reprend un run
  - `journal.category_done(run_dir, category) -> bool`
  - `journal.write_category(run_dir, category, scores: pd.DataFrame, pixel_metrics: list[dict]) -> None`
  - `journal.consolidate(run_dir) -> None` : écrit `scores.parquet` et `pixel_metrics.json`
  - `journal.summarize(run_dir) -> pd.DataFrame` : colonnes `category, condition, method, seed, image_auroc, average_precision, pixel_auroc, au_pro, bank_size`, métriques en pourcentage

- [ ] **Step 1 : Écrire les tests qui échouent**

Fichier : `tests/test_config.py`

```python
import pytest

from lightshift.config import RunConfig, load_config


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_with_defaults(tmp_path):
    config = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: [bottle, carpet]\n"))
    assert config == RunConfig("a", "data", ("bottle", "carpet"))
    assert (config.seed, config.reserve, config.coreset_fraction, config.conditions) == (0, 0, 0.1, "reference")


def test_single_category_as_string(tmp_path):
    config = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: bottle\n"))
    assert config.categories == ("bottle",)


def test_to_dict_round_trips_through_yaml(tmp_path):
    import yaml

    config = RunConfig("a", "data", ("bottle",), reserve="auto", conditions="test")
    path = _write(tmp_path, yaml.safe_dump(config.to_dict()))
    assert load_config(path) == config
    assert config.to_dict()["categories"] == ["bottle"]


def test_unknown_and_missing_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="inconnues"):
        load_config(_write(tmp_path, "run_name: a\ndata_root: d\ncategories: [b]\ncoreset: 0.1\n"))
    with pytest.raises(ValueError, match="manquantes"):
        load_config(_write(tmp_path, "run_name: a\n"))
    with pytest.raises(ValueError, match="dictionnaire"):
        load_config(_write(tmp_path, "- a\n- b\n"))


@pytest.mark.parametrize("field,value", [
    ("reserve", -1), ("reserve", "many"), ("reserve", True), ("reserve", 1.5),
    ("coreset_fraction", 0), ("coreset_fraction", 1.5),
    ("batch_size", 0), ("conditions", "train"), ("categories", ()), ("run_name", ""),
])
def test_invalid_values_are_rejected(field, value):
    kwargs = dict(run_name="a", data_root="d", categories=("b",))
    kwargs[field] = value
    with pytest.raises(ValueError):
        RunConfig(**kwargs)
```

Fichier : `tests/test_journal.py`

```python
import json
import math

import pandas as pd
import pytest

from lightshift import journal
from lightshift.journal import SCORE_COLUMNS

CONFIG = {"run_name": "toy", "seed": 0, "categories": ["toy"]}


def _scores(category="toy"):
    frame = pd.DataFrame({
        "category": category, "condition": "reference", "method": "vanilla", "seed": 0,
        "image_id": [f"{category}/test/x/{i:03d}" for i in range(4)],
        "role": "test", "label": [0, 0, 1, 1], "score": [0.1, 0.4, 0.35, 0.8],
    })
    return frame[SCORE_COLUMNS]


def _pixel(category="toy", **overrides):
    record = {"category": category, "condition": "reference", "method": "vanilla", "seed": 0,
              "pixel_auroc": 0.9, "au_pro": 0.8, "bank_size": 10}
    record.update(overrides)
    return [record]


def test_new_run_dir_is_created_under_output_dir(tmp_path):
    run_dir = journal.new_run_dir(tmp_path / "results", "toy")
    assert run_dir.is_dir() and run_dir.parent == tmp_path / "results"
    assert run_dir.name.startswith("toy_")


def test_open_run_writes_config_and_one_session_per_start(tmp_path):
    journal.open_run(tmp_path, CONFIG, "cpu")
    journal.open_run(tmp_path, CONFIG, "cpu")
    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 0 and len(meta["sessions"]) == 2
    session = meta["sessions"][0]
    assert session["device"] == "cpu" and "torch" in session["versions"]
    assert {"created_utc", "git_commit", "git_dirty", "platform"} <= set(session)
    assert (tmp_path / "config.yaml").is_file()


def test_resuming_with_a_different_config_is_refused(tmp_path):
    journal.open_run(tmp_path, CONFIG, "cpu")
    with pytest.raises(ValueError, match="Reprise refusée"):
        journal.open_run(tmp_path, {**CONFIG, "seed": 1}, "cpu")


def test_category_is_done_only_once_fully_written(tmp_path):
    assert not journal.category_done(tmp_path, "toy")
    (tmp_path / "parts").mkdir()
    _scores().to_parquet(tmp_path / "parts" / "toy.parquet", index=False)
    assert not journal.category_done(tmp_path, "toy")
    journal.write_category(tmp_path, "toy", _scores(), _pixel())
    assert journal.category_done(tmp_path, "toy")
    assert not list((tmp_path / "parts").glob("*.tmp"))


def test_consolidate_and_summarize(tmp_path):
    journal.write_category(tmp_path, "toy", _scores(), _pixel())
    journal.write_category(tmp_path, "toy2", _scores("toy2"), _pixel("toy2", pixel_auroc=0.7))
    journal.consolidate(tmp_path)
    scores = pd.read_parquet(tmp_path / "scores.parquet")
    assert list(scores.columns) == SCORE_COLUMNS and len(scores) == 8
    assert len(json.loads((tmp_path / "pixel_metrics.json").read_text(encoding="utf-8"))) == 2
    summary = journal.summarize(tmp_path)
    assert list(summary["category"]) == ["toy", "toy2"]
    assert summary.loc[0, "image_auroc"] == pytest.approx(75.0)
    assert summary.loc[0, "average_precision"] == pytest.approx(100 * 5 / 6)
    assert summary.loc[0, "pixel_auroc"] == pytest.approx(90.0)
    assert summary.loc[1, "pixel_auroc"] == pytest.approx(70.0)
    assert summary.loc[0, "au_pro"] == pytest.approx(80.0)
    assert summary.loc[0, "bank_size"] == 10


def test_undefined_pixel_metric_is_stored_as_null(tmp_path):
    journal.write_category(tmp_path, "toy", _scores(), _pixel(au_pro=float("nan")))
    assert "NaN" not in (tmp_path / "parts" / "toy.json").read_text(encoding="utf-8")
    journal.consolidate(tmp_path)
    assert math.isnan(journal.summarize(tmp_path).loc[0, "au_pro"])


def test_invalid_scores_are_rejected(tmp_path):
    bad = _scores()
    bad.loc[0, "score"] = float("inf")
    with pytest.raises(ValueError, match="non finis"):
        journal.write_category(tmp_path, "toy", bad, _pixel())
    with pytest.raises(ValueError, match="Colonnes attendues"):
        journal.write_category(tmp_path, "toy", _scores().drop(columns="role"), _pixel())
    assert not journal.category_done(tmp_path, "toy")


def test_consolidate_needs_a_finished_category(tmp_path):
    with pytest.raises(ValueError, match="Aucune catégorie"):
        journal.consolidate(tmp_path)
```

- [ ] **Step 2 : Vérifier que les tests échouent**

Run : `uv run python -m pytest tests/test_config.py tests/test_journal.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.config'`

- [ ] **Step 3 : Écrire l'implémentation**

Fichier : `lightshift/config.py`

```python
"""Configuration d'un run, lue depuis un fichier YAML et validée."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from lightshift.data.shifts import conditions_for


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    data_root: str
    categories: tuple[str, ...]
    seed: int = 0
    reserve: int | str = 0
    coreset_fraction: float = 0.1
    batch_size: int = 8
    conditions: str = "reference"
    output_dir: str = "results"

    def __post_init__(self):
        if not self.run_name or not self.categories:
            raise ValueError("run_name et categories sont obligatoires")
        valid_reserve = self.reserve == "auto" or (
            isinstance(self.reserve, int) and not isinstance(self.reserve, bool) and self.reserve >= 0
        )
        if not valid_reserve:
            raise ValueError(f"reserve doit être un entier positif ou nul, ou « auto » ; reçu {self.reserve!r}")
        if not 0 < self.coreset_fraction <= 1:
            raise ValueError(f"coreset_fraction hors de ]0, 1] : {self.coreset_fraction}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size doit valoir au moins 1 ; reçu {self.batch_size}")
        conditions_for(self.conditions)

    def to_dict(self) -> dict:
        return {**asdict(self), "categories": list(self.categories)}


def load_config(path: Path | str) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config invalide (dictionnaire attendu) : {path}")
    unknown = set(raw) - {f.name for f in fields(RunConfig)}
    if unknown:
        raise ValueError(f"Clés de config inconnues : {sorted(unknown)}")
    missing = {"run_name", "data_root", "categories"} - set(raw)
    if missing:
        raise ValueError(f"Clés de config manquantes : {sorted(missing)}")
    categories = raw["categories"]
    raw["categories"] = (categories,) if isinstance(categories, str) else tuple(categories)
    return RunConfig(**raw)
```

Fichier : `lightshift/journal.py`

```python
"""Journal d'expériences : un dossier par run, écrit catégorie par catégorie."""
from __future__ import annotations

import json
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from lightshift.eval.metrics import average_precision, image_auroc

SCORE_COLUMNS = ["category", "condition", "method", "seed", "image_id", "role", "label", "score"]
KEYS = ["category", "condition", "method", "seed"]
_REPO = Path(__file__).resolve().parent.parent


def new_run_dir(output_dir: Path | str, run_name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) / f"{run_name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def _versions() -> dict[str, str]:
    import scipy
    import sklearn
    import torch
    import torchvision

    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
    }


def open_run(run_dir: Path | str, config: dict, device: str) -> None:
    """Crée ou reprend un run : vérifie la config, ajoute une session à meta.json."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Reprise refusée : la config diffère de celle de {config_path}")
    else:
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"seed": config.get("seed"), "sessions": []}
    status = _git("status", "--porcelain")
    meta["sessions"].append({
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "device": device,
        "platform": platform.platform(),
        "versions": _versions(),
    })
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _part(run_dir: Path | str, category: str, suffix: str) -> Path:
    return Path(run_dir) / "parts" / f"{category}{suffix}"


def category_done(run_dir: Path | str, category: str) -> bool:
    return _part(run_dir, category, ".json").exists()


def _null_if_nan(record: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in record.items()}


def write_category(run_dir: Path | str, category: str, scores: pd.DataFrame,
                   pixel_metrics: list[dict]) -> None:
    """Écrit les sorties d'une catégorie. Le fichier JSON, écrit en dernier, la marque terminée."""
    if list(scores.columns) != SCORE_COLUMNS:
        raise ValueError(f"Colonnes attendues : {SCORE_COLUMNS}")
    if not np.isfinite(scores["score"].to_numpy(dtype=float)).all():
        raise ValueError(f"Scores non finis pour la catégorie {category}")
    (Path(run_dir) / "parts").mkdir(parents=True, exist_ok=True)
    tmp = _part(run_dir, category, ".parquet.tmp")
    scores.to_parquet(tmp, index=False)
    os.replace(tmp, _part(run_dir, category, ".parquet"))
    tmp = _part(run_dir, category, ".json.tmp")
    tmp.write_text(json.dumps([_null_if_nan(m) for m in pixel_metrics], indent=2), encoding="utf-8")
    os.replace(tmp, _part(run_dir, category, ".json"))


def consolidate(run_dir: Path | str) -> None:
    """Assemble les catégories terminées en scores.parquet et pixel_metrics.json."""
    run_dir = Path(run_dir)
    parts = run_dir / "parts"
    done = sorted(p.stem for p in parts.glob("*.json"))
    if not done:
        raise ValueError(f"Aucune catégorie terminée dans {run_dir}")
    scores = pd.concat([pd.read_parquet(parts / f"{c}.parquet") for c in done], ignore_index=True)
    scores.to_parquet(run_dir / "scores.parquet", index=False)
    pixel = [m for c in done for m in json.loads((parts / f"{c}.json").read_text(encoding="utf-8"))]
    (run_dir / "pixel_metrics.json").write_text(json.dumps(pixel, indent=2), encoding="utf-8")


def summarize(run_dir: Path | str) -> pd.DataFrame:
    """Une ligne par catégorie, condition, méthode et graine : métriques image (test) et pixel, en %."""
    run_dir = Path(run_dir)
    scores = pd.read_parquet(run_dir / "scores.parquet")
    rows = []
    for key, group in scores[scores["role"] == "test"].groupby(KEYS, sort=True):
        values, labels = group["score"].to_numpy(), group["label"].to_numpy()
        rows.append({
            **dict(zip(KEYS, key)),
            "image_auroc": 100 * image_auroc(values, labels),
            "average_precision": 100 * average_precision(values, labels),
        })
    pixel = pd.DataFrame(json.loads((run_dir / "pixel_metrics.json").read_text(encoding="utf-8")))
    pixel[["pixel_auroc", "au_pro"]] = 100 * pixel[["pixel_auroc", "au_pro"]].astype(float)
    return pd.DataFrame(rows).merge(pixel, on=KEYS, how="left")
```

- [ ] **Step 4 : Vérifier que les tests passent**

Run : `uv run python -m pytest tests/test_config.py tests/test_journal.py -v`
Expected : 22 passed

- [ ] **Step 5 : Commit**

```bash
git add lightshift/config.py lightshift/journal.py tests/test_config.py tests/test_journal.py
git commit -m "Configuration validee et journal de run avec reprise"
```

---

### Task 12 : Orchestration et ligne de commande

**Files:**
- Create: `lightshift/run.py`, `configs/vanilla_bottle_local.yaml`, `configs/vanilla_repro.yaml`
- Test: `tests/test_run.py`

**Interfaces:**
- Consumes: `RunConfig`, `load_config`, `journal.*`, `index_category`, `make_split`, `reserve_size`, `conditions_for`, `load_mask`, `pixel_auroc`, `au_pro`, `Extractor`, `build_bank`, `score_images` ; `make_toy_category` et `FakeExtractor` de `tests/conftest.py`.
- Produces:
  - `run_category(config: RunConfig, category: str, extractor) -> tuple[pd.DataFrame, list[dict]]`
  - `run(config: RunConfig, run_dir=None, extractor=None) -> Path`
  - `main(argv=None) -> int`, soit `python -m lightshift.run --config <yaml> [--run-dir <dossier>] [--data-root <dossier>] [--output-dir <dossier>]`
  - Valeur de la colonne `method` : `"vanilla"` ; valeurs de `role` : `"calib"` et `"test"`.

- [ ] **Step 1 : Écrire le test qui échoue**

Fichier : `tests/test_run.py`

```python
import pandas as pd
import pytest
from conftest import FakeExtractor, make_toy_category

from lightshift import journal
from lightshift.config import RunConfig
from lightshift.journal import SCORE_COLUMNS
from lightshift.run import main, run


def _config(toy_root, tmp_path, **overrides):
    values = dict(run_name="toy", data_root=str(toy_root), categories=("toy",), seed=0, reserve=0,
                  coreset_fraction=0.1, batch_size=4, conditions="reference",
                  output_dir=str(tmp_path / "results"))
    values.update(overrides)
    return RunConfig(**values)


def test_run_writes_the_journal(toy_root, tmp_path, fake_extractor):
    run_dir = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    for name in ("config.yaml", "meta.json", "scores.parquet", "pixel_metrics.json"):
        assert (run_dir / name).is_file()
    scores = pd.read_parquet(run_dir / "scores.parquet")
    assert list(scores.columns) == SCORE_COLUMNS
    assert len(scores) == 8 and set(scores["role"]) == {"test"} and set(scores["method"]) == {"vanilla"}
    summary = journal.summarize(run_dir)
    assert summary.loc[0, "image_auroc"] == pytest.approx(100.0)
    assert summary.loc[0, "bank_size"] == int(12 * 28 * 28 * 0.1)


def test_reserve_and_shifted_conditions(toy_root, tmp_path, fake_extractor):
    config = _config(toy_root, tmp_path, reserve="auto", conditions="test")
    scores = pd.read_parquet(run(config, extractor=fake_extractor) / "scores.parquet")
    # 12 images d'entraînement : réserve de 4 ; 16 conditions x (4 calibration + 8 test).
    assert len(scores) == 16 * 12 and scores["condition"].nunique() == 16
    calib = scores[scores["role"] == "calib"]
    assert len(calib) == 16 * 4 and set(calib["label"]) == {0}
    assert calib["image_id"].str.contains("/train/").all()
    assert scores[scores["role"] == "test"]["image_id"].str.contains("/test/").all()
    reference = calib[calib["condition"] == "reference"]["score"].mean()
    assert calib[calib["condition"] == "brightness_2"]["score"].mean() > reference


class Flaky(FakeExtractor):
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def __call__(self, images):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("session interrompue")
        return super().__call__(images)


def test_interrupted_run_resumes_without_redoing_finished_categories(toy_root, tmp_path):
    make_toy_category(toy_root, category="toy2", seed=1)
    config = _config(toy_root, tmp_path, categories=("toy", "toy2"))
    run_dir = tmp_path / "resume"
    # Une catégorie coûte 5 appels (3 lots de banque, 2 lots de test) : l'arrêt tombe dans toy2.
    with pytest.raises(RuntimeError, match="interrompue"):
        run(config, run_dir=run_dir, extractor=Flaky(fail_after=6))
    assert journal.category_done(run_dir, "toy") and not journal.category_done(run_dir, "toy2")
    assert not (run_dir / "scores.parquet").exists()
    second = Flaky()
    run(config, run_dir=run_dir, extractor=second)
    assert second.calls == 5
    scores = pd.read_parquet(run_dir / "scores.parquet")
    assert set(scores["category"]) == {"toy", "toy2"} and len(scores) == 16


def test_resuming_with_another_config_is_refused(toy_root, tmp_path, fake_extractor):
    run_dir = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    with pytest.raises(ValueError, match="Reprise refusée"):
        run(_config(toy_root, tmp_path, seed=1), run_dir=run_dir, extractor=fake_extractor)


def test_command_line_overrides(toy_root, tmp_path, monkeypatch):
    monkeypatch.setattr("lightshift.run.Extractor", FakeExtractor)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "run_name: cli\ndata_root: nowhere\ncategories: [toy]\nbatch_size: 4\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    assert main(["--config", str(config_path), "--data-root", str(toy_root), "--output-dir", str(out)]) == 0
    run_dirs = list(out.iterdir())
    assert len(run_dirs) == 1 and run_dirs[0].name.startswith("cli_")
    assert (run_dirs[0] / "scores.parquet").is_file()
```

- [ ] **Step 2 : Vérifier que le test échoue**

Run : `uv run python -m pytest tests/test_run.py -v`
Expected : FAIL, `ModuleNotFoundError: No module named 'lightshift.run'`

- [ ] **Step 3 : Écrire l'implémentation et les configs**

Fichier : `lightshift/run.py`

```python
"""Lanceur : une config YAML en entrée, un dossier de run en sortie."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift import journal
from lightshift.config import RunConfig, load_config
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import conditions_for
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.metrics import au_pro, pixel_auroc
from lightshift.features.extractor import Extractor
from lightshift.pipeline import build_bank, score_images

METHOD = "vanilla"


def run_category(config: RunConfig, category: str, extractor) -> tuple[pd.DataFrame, list[dict]]:
    """Table de scores et métriques pixel d'une catégorie, pour toutes les conditions de la config."""
    samples = index_category(config.data_root, category)
    by_id = {s.image_id: s for s in samples}
    n_train = sum(s.split == "train" for s in samples)
    reserve = reserve_size(n_train) if config.reserve == "auto" else config.reserve
    split = make_split(samples, reserve, config.seed)
    bank = build_bank([by_id[i] for i in split.bank_ids], extractor, config.coreset_fraction,
                      config.seed, config.batch_size)
    roles = {"calib": [by_id[i] for i in split.calib_ids], "test": [by_id[i] for i in split.test_ids]}
    rows, pixel = [], []
    for condition in conditions_for(config.conditions):
        for role, items in roles.items():
            scores, maps = score_images(items, bank, extractor, condition, config.seed, config.batch_size)
            rows += [
                {"category": category, "condition": condition.name, "method": METHOD, "seed": config.seed,
                 "image_id": s.image_id, "role": role, "label": s.label, "score": float(score)}
                for s, score in zip(items, scores)
            ]
            if role == "test" and items:
                masks = np.stack([load_mask(s.mask_path).numpy() for s in items])
                pixel.append({
                    "category": category, "condition": condition.name, "method": METHOD,
                    "seed": config.seed, "pixel_auroc": pixel_auroc(maps, masks),
                    "au_pro": au_pro(maps, masks, fpr_limit=0.3), "bank_size": len(bank),
                })
    return pd.DataFrame(rows, columns=journal.SCORE_COLUMNS), pixel


def run(config: RunConfig, run_dir: Path | str | None = None, extractor=None) -> Path:
    """Lance ou reprend un run ; les catégories déjà terminées dans `run_dir` sont ignorées."""
    extractor = extractor or Extractor()
    run_dir = Path(run_dir) if run_dir else journal.new_run_dir(config.output_dir, config.run_name)
    journal.open_run(run_dir, config.to_dict(), str(extractor.device))
    for category in config.categories:
        if journal.category_done(run_dir, category):
            print(f"[{category}] deja terminee, ignoree")
            continue
        print(f"[{category}] en cours...")
        scores, pixel = run_category(config, category, extractor)
        journal.write_category(run_dir, category, scores, pixel)
    journal.consolidate(run_dir)
    print(journal.summarize(run_dir).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Run ecrit dans {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lance un run LightShift-PatchCore.")
    parser.add_argument("--config", required=True, help="chemin de la config YAML")
    parser.add_argument("--run-dir", help="dossier de run a creer ou a reprendre")
    parser.add_argument("--data-root", help="remplace data_root de la config")
    parser.add_argument("--output-dir", help="remplace output_dir de la config")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    overrides = {k: v for k, v in (("data_root", args.data_root), ("output_dir", args.output_dir)) if v}
    run(replace(config, **overrides), args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Fichier : `configs/vanilla_bottle_local.yaml`

```yaml
# Run vanilla de bout en bout sur CPU (critère d'acceptation 2 de la spec).
run_name: vanilla_bottle_local
data_root: data/mvtec_ad
categories: [bottle]
seed: 0
reserve: 0
coreset_fraction: 0.1
batch_size: 4
conditions: reference
output_dir: results
```

Fichier : `configs/vanilla_repro.yaml`

```yaml
# Reproduction du GO/NO-GO 1 : banque sur l'entraînement complet, coreset à 10 %.
run_name: vanilla_repro
data_root: data/mvtec_ad
categories: [bottle, carpet, capsule]
seed: 0
reserve: 0
coreset_fraction: 0.1
batch_size: 32
conditions: reference
output_dir: results
```

- [ ] **Step 4 : Vérifier que les tests passent, puis toute la suite**

Run : `uv run python -m pytest tests/test_run.py -v`
Expected : 5 passed

Run : `uv run python -m pytest`
Expected : 113 passed, 1 deselected (environ 1 min 30 sur ce CPU, dont 30 secondes pour `test_reserve_and_shifted_conditions`)

- [ ] **Step 5 : Commit**

```bash
git add lightshift/run.py configs tests/test_run.py
git commit -m "Orchestration d'un run et ligne de commande"
```

---

### Task 13 : Run vanilla de bout en bout sur `bottle`, en local

**Files:**
- Create (non versionnés) : `data/mvtec_ad/bottle/`, `results/vanilla_bottle_local_<date>/`

**Interfaces:**
- Consumes: `python -m lightshift.run`, `configs/vanilla_bottle_local.yaml`.
- Produces: un dossier de run conforme, preuve du critère d'acceptation 2.

- [ ] **Step 1 : Télécharger et extraire `bottle` (148 Mo)**

```bash
mkdir -p data/_downloads data/mvtec_ad
curl.exe -L --fail --retry 3 -o data/_downloads/bottle.tar.xz \
  "https://www.mydrive.ch/shares/150452/132a93367fb17cdf968dfb5c4013f6e7/download/420937370-1629958698/bottle.tar.xz"
uv run python -c "import tarfile; tarfile.open('data/_downloads/bottle.tar.xz').extractall('data/mvtec_ad', filter='data')"
uv run python -c "
from lightshift.data.mvtec import index_category
s = index_category('data/mvtec_ad', 'bottle')
print(sum(x.split == 'train' for x in s), sum(x.split == 'test' for x in s), sum(x.label for x in s))"
```

Expected : `209 83 63`. Supprimer ensuite l'archive : `rm data/_downloads/bottle.tar.xz`.

- [ ] **Step 2 : Lancer le run**

```bash
uv run python -m lightshift.run --config configs/vanilla_bottle_local.yaml
```

Expected : une ligne `[bottle] en cours...`, puis un tableau d'une ligne et `Run ecrit dans results/vanilla_bottle_local_<date>`. Compter 10 à 30 minutes sur ce CPU (estimation : extraction de 292 images, puis environ 3 minutes de coreset).

- [ ] **Step 3 : Vérifier le dossier de run**

```bash
ls results/vanilla_bottle_local_*/
```

Expected : `config.yaml`, `meta.json`, `parts`, `pixel_metrics.json`, `scores.parquet`.

Valeurs attendues pour `bottle` (article, PatchCore-10 %) : AUROC image 100, AUROC pixel 98,6. Un écart de plus d'un point à ce stade est un signal à traiter avant Kaggle, avec la skill `superpowers:systematic-debugging`. Noter les valeurs obtenues : elles iront dans `docs/go_no_go_1.md`.

---

### Task 14 : Valeurs de référence et hypothèses consignées

**Files:**
- Create: `docs/reference_values.md`, `docs/hypotheses.md`

**Interfaces:**
- Consumes: rien.
- Produces: les valeurs cibles du GO/NO-GO 1 et les prédictions chiffrées à horodater.

- [ ] **Step 1 : Écrire les valeurs de référence**

Fichier : `docs/reference_values.md`

```markdown
# Valeurs de référence de PatchCore sur MVTec AD

Source : Roth et al., « Towards Total Recall in Industrial Anomaly Detection », CVPR 2022
(arXiv 2106.08265), annexe, tableaux S1 (AUROC image), S2 (AUROC pixel) et S3 (PRO).
Configuration : WideResNet-50, images 224 × 224, coreset à 10 % (« PatchCore-10 »).
Relevé le 2026-10-07 sur la version ar5iv de l'article ; les moyennes recoupent les tableaux 1 à 3
du corps de l'article (99,0 / 98,1 / 93,5).

| Catégorie | AUROC image | AUROC pixel | PRO |
|---|---|---|---|
| bottle | 100 | 98,6 | 96,1 |
| cable | 99,4 | 98,5 | 92,6 |
| capsule | 97,8 | 98,9 | 95,5 |
| carpet | 98,7 | 99,1 | 96,6 |
| grid | 97,9 | 98,7 | 95,9 |
| hazelnut | 100 | 98,7 | 93,9 |
| leather | 100 | 99,3 | 98,9 |
| metal_nut | 100 | 98,4 | 91,3 |
| pill | 96,0 | 97,6 | 94,1 |
| screw | 97,0 | 99,4 | 97,9 |
| tile | 98,9 | 95,9 | 87,4 |
| toothbrush | 99,7 | 98,7 | 91,4 |
| transistor | 100 | 96,4 | 83,5 |
| wood | 99,0 | 95,1 | 89,6 |
| zipper | 99,5 | 98,9 | 97,1 |
| **Moyenne** | **99,0** | **98,1** | **93,5** |

Le dépôt officiel (`amazon-science/patchcore-inspection`) annonce pour la même configuration
des moyennes de 99,2 / 98,1 / 94,4.

Catégories du GO/NO-GO 1 : `bottle`, `carpet`, `capsule`.
```

- [ ] **Step 2 : Écrire les hypothèses**

Les prédictions reprennent la section 7.10 de la spec. Les faire confirmer ou modifier par l'auteur avant de poursuivre : ce sont ses hypothèses scientifiques.

Fichier : `docs/hypotheses.md`

```markdown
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
```

- [ ] **Step 3 : Commit d'horodatage**

Ce commit date les hypothèses : il doit précéder tout run sous décalage.

```bash
git add docs/reference_values.md docs/hypotheses.md docs/superpowers
git commit -m "Valeurs de reference et hypotheses consignees avant experience"
```

---

### Task 15 : Notebooks Kaggle et GO/NO-GO 1

**Files:**
- Create: `notebooks/kaggle_vanilla_repro.ipynb`, `notebooks/kaggle_anomalib_oracle.ipynb`, `docs/go_no_go_1.md`

**Interfaces:**
- Consumes: le dépôt poussé sur GitHub, `configs/vanilla_repro.yaml`, `docs/reference_values.md`.
- Produces: le compte rendu du GO/NO-GO 1.

Prérequis côté auteur : un compte Kaggle vérifié par téléphone (nécessaire pour le GPU et l'accès Internet des notebooks), un dépôt GitHub contenant ce code, et, si ce dépôt est privé, un jeton d'accès en lecture enregistré dans les secrets Kaggle sous le nom `GITHUB_TOKEN`.

- [ ] **Step 1 : Écrire le notebook de reproduction**

Fichier : `notebooks/kaggle_vanilla_repro.ipynb`

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# LightShift-PatchCore : reproduction vanilla (GO/NO-GO 1)\n",
    "\n",
    "Réglages du notebook : accélérateur GPU, Internet activé, jeu de données `ipythonx/mvtec-ad` attaché.\n",
    "Ce notebook ne contient aucune logique : il clone le dépôt et lance une config."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "REPO_URL = \"\"  # URL HTTPS du dépôt GitHub, à renseigner\n",
    "REPO_REF = \"main\"\n",
    "GITHUB_TOKEN_SECRET = \"\"  # \"GITHUB_TOKEN\" si le dépôt est privé, vide s'il est public\n",
    "DATA_ROOT = \"/kaggle/input/mvtec-ad\"\n",
    "CONFIG = \"configs/vanilla_repro.yaml\"\n",
    "SRC = \"/kaggle/working/lightshift-src\"\n",
    "OUT = \"/kaggle/working/results\"\n",
    "assert REPO_URL.startswith(\"https://\"), \"Renseigner REPO_URL\""
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import subprocess, sys\n",
    "\n",
    "url = REPO_URL\n",
    "if GITHUB_TOKEN_SECRET:\n",
    "    from kaggle_secrets import UserSecretsClient\n",
    "    url = REPO_URL.replace(\"https://\", \"https://\" + UserSecretsClient().get_secret(GITHUB_TOKEN_SECRET) + \"@\")\n",
    "try:\n",
    "    subprocess.run([\"git\", \"clone\", \"--depth\", \"1\", \"--branch\", REPO_REF, url, SRC], check=True, capture_output=True)\n",
    "except subprocess.CalledProcessError:\n",
    "    raise RuntimeError(\"git clone a échoué : vérifier REPO_URL, REPO_REF et le jeton\") from None\n",
    "subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"--no-deps\", \"-e\", SRC], check=True)\n",
    "print(subprocess.run([\"git\", \"-C\", SRC, \"rev-parse\", \"HEAD\"], capture_output=True, text=True).stdout)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pathlib, torch\n",
    "\n",
    "assert torch.cuda.is_available(), \"Activer l'accélérateur GPU dans les réglages du notebook\"\n",
    "assert pathlib.Path(DATA_ROOT, \"bottle\", \"train\", \"good\").is_dir(), f\"MVTec AD introuvable sous {DATA_ROOT}\"\n",
    "print(torch.__version__, torch.cuda.get_device_name(0))"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "subprocess.run(\n",
    "    [sys.executable, \"-m\", \"lightshift.run\", \"--config\", CONFIG, \"--data-root\", DATA_ROOT, \"--output-dir\", OUT],\n",
    "    cwd=SRC, check=True,\n",
    ")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import shutil\n",
    "\n",
    "print(shutil.make_archive(\"/kaggle/working/lightshift-results\", \"zip\", OUT))"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python"}
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

- [ ] **Step 2 : Écrire le notebook de recoupement anomalib**

anomalib n'est pas une copie de l'implémentation officielle : dans sa version 2.1.0, il moyenne chaque couche sur un voisinage 3 × 3 puis concatène les couches (1536 dimensions, sans réduction à 1024), et utilise 9 voisins par défaut. Le notebook fixe `num_neighbors=1` pour se rapprocher de notre réglage. Un écart de plus d'un point avec anomalib seul appelle donc une comparaison des sorties intermédiaires, pas une conclusion immédiate.

Fichier : `notebooks/kaggle_anomalib_oracle.ipynb`

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Recoupement avec anomalib (GO/NO-GO 1)\n",
    "\n",
    "Réglages du notebook : accélérateur GPU, Internet activé, jeu de données `ipythonx/mvtec-ad` attaché.\n",
    "API d'anomalib 2.1.0."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import subprocess, sys\n",
    "\n",
    "subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"anomalib==2.1.0\"], check=True)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import json\n",
    "\n",
    "from anomalib.data import MVTecAD\n",
    "from anomalib.engine import Engine\n",
    "from anomalib.models import Patchcore\n",
    "\n",
    "DATA_ROOT = \"/kaggle/input/mvtec-ad\"\n",
    "results = {}\n",
    "for category in [\"bottle\", \"carpet\", \"capsule\"]:\n",
    "    datamodule = MVTecAD(root=DATA_ROOT, category=category, train_batch_size=32, eval_batch_size=32)\n",
    "    pre_processor = Patchcore.configure_pre_processor(image_size=(256, 256), center_crop_size=(224, 224))\n",
    "    model = Patchcore(\n",
    "        backbone=\"wide_resnet50_2\", layers=[\"layer2\", \"layer3\"], coreset_sampling_ratio=0.1,\n",
    "        num_neighbors=1, pre_processor=pre_processor,\n",
    "    )\n",
    "    engine = Engine(default_root_dir=f\"/kaggle/working/anomalib/{category}\")\n",
    "    engine.fit(model=model, datamodule=datamodule)\n",
    "    results[category] = engine.test(model=model, datamodule=datamodule)[0]\n",
    "    print(category, results[category])\n",
    "with open(\"/kaggle/working/anomalib_oracle.json\", \"w\") as handle:\n",
    "    json.dump(results, handle, indent=2, default=float)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python"}
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

- [ ] **Step 3 : Vérifier que les notebooks sont valides**

```bash
uv run python -c "
import json, pathlib
for path in sorted(pathlib.Path('notebooks').glob('*.ipynb')):
    nb = json.loads(path.read_text(encoding='utf-8'))
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), str(path), 'exec')
    print(path.name, len(nb['cells']), 'cellules')"
```

Expected : `kaggle_anomalib_oracle.ipynb 3 cellules` puis `kaggle_vanilla_repro.ipynb 6 cellules`.

- [ ] **Step 4 : Commit, puis publication par l'auteur**

```bash
git add notebooks
git commit -m "Lanceurs Kaggle : reproduction vanilla et recoupement anomalib"
```

Pousser sur GitHub est une action visible de l'extérieur : ne la faire que sur demande explicite de l'auteur, avec la skill `repo-owner-commits`.

- [ ] **Step 5 : Lancer les deux notebooks sur Kaggle (action de l'auteur)**

1. Importer `notebooks/kaggle_vanilla_repro.ipynb` dans Kaggle, attacher `ipythonx/mvtec-ad`, activer GPU et Internet, renseigner `REPO_URL`, puis « Run All ».
2. Télécharger `lightshift-results.zip` depuis l'onglet Output et le décompresser dans `results/`.
3. Faire de même avec `notebooks/kaggle_anomalib_oracle.ipynb` et récupérer `anomalib_oracle.json`.

Si le notebook anomalib échoue à l'installation ou à l'import, relever le message d'erreur et la version installée (`pip show anomalib`) avant toute correction.

- [ ] **Step 6 : Rédiger le compte rendu**

Afficher nos valeurs :

```bash
uv run python -c "
import glob
from lightshift import journal
print(journal.summarize(sorted(glob.glob('results/vanilla_repro_*'))[-1]).to_string(index=False))"
```

Créer `docs/go_no_go_1.md` selon ce modèle, une ligne par catégorie et par métrique, avec les valeurs mesurées :

```markdown
# GO/NO-GO 1 : reproduction de PatchCore vanilla

Date, commit du code, GPU, versions : repris de `meta.json`.

| Catégorie | Métrique | Nous | Publié | Écart | anomalib | Écart |
|---|---|---|---|---|---|---|
| bottle | AUROC image | | 100 | | | |
| bottle | AUROC pixel | | 98,6 | | | |
| carpet | AUROC image | | 98,7 | | | |
| carpet | AUROC pixel | | 99,1 | | | |
| capsule | AUROC image | | 97,8 | | | |
| capsule | AUROC pixel | | 98,9 | | | |

AU-PRO (indicatif) : nous / publié (96,1 ; 96,6 ; 95,5).

Décision : GO si les six écarts aux valeurs publiées et les six écarts à anomalib sont
inférieurs ou égaux à 1,0 point en valeur absolue. Sinon : NO-GO, avec la comparaison des
sorties intermédiaires prévue par la spec (section 7.9) et au plus une semaine d'extension.
```

- [ ] **Step 7 : Commit du compte rendu**

```bash
git add docs/go_no_go_1.md results/vanilla_repro_*/config.yaml results/vanilla_repro_*/meta.json \
  results/vanilla_repro_*/scores.parquet results/vanilla_repro_*/pixel_metrics.json
git commit -m "Compte rendu du GO/NO-GO 1"
```

---

### Task 16 : Vérifications externes de la semaine 1

Cette tâche ne dépend d'aucune autre et peut se faire en parallèle. Elle lève les trois inconnues de la section 6.6 de la spec et tranche la méthode d'adaptation de comparaison (section 2).

**Files:**
- Modify: `docs/superpowers/specs/2026-10-07-lightshift-patchcore-design.md` (sections 2, 6.6 et 9)

**Interfaces:**
- Consumes: rien.
- Produces: une spec à jour, sur laquelle s'appuiera le plan de SP6.

- [ ] **Step 1 : Relever les règles du serveur MVTec AD 2 (action de l'auteur)**

Une fois le compte créé sur https://benchmark.mvtec.com/, relever : le nombre de soumissions autorisées et leur fréquence, le format attendu d'une soumission, et si un seuil de segmentation est obligatoire ou facultatif.

- [ ] **Step 2 : Relever la taille du jeu et l'identification des éclairages**

Relever la taille de l'archive sur https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2, puis télécharger les utilitaires officiels et lire leur README :

```bash
mkdir -p data/_downloads/mvtec_ad_2_utils
curl.exe -L --fail -o data/_downloads/mvtec_ad_2_utils.tar.gz \
  "https://www.mydrive.ch/shares/121509/40399aba7a28cfc47a7d804553228b25/download/466656866-1743171051/MVTecAD2_public_code_utils.tar.gz"
uv run python -c "import tarfile; t = tarfile.open('data/_downloads/mvtec_ad_2_utils.tar.gz'); print(*t.getnames(), sep='\n'); t.extractall('data/_downloads/mvtec_ad_2_utils', filter='data')"
```

Chercher dans le README et dans la classe de jeu de données fournie comment l'éclairage de chaque image de `test_public` est identifié (nom de fichier ou sous-dossier). Si rien ne l'indique, B2-a et B3 ne pourront pas être étudiés par éclairage sur `test_public`, seulement tous éclairages confondus.

- [ ] **Step 3 : Chercher un code public pour RoDA**

Consulter la page https://arxiv.org/abs/2503.14910 (liens de code), puis chercher sur GitHub le titre « Robust Distribution Alignment for Industrial Anomaly Detection under Distribution Shift ». Décision : RoDA si un dépôt public existe et tourne sur MVTec AD ; sinon l'adaptation des statistiques BatchNorm au test (Schneider et al., 2020), en citant les chiffres publiés de RoDA à titre indicatif.

- [ ] **Step 4 : Reporter les réponses dans la spec**

Dans la spec : remplacer la phrase « À vérifier en semaine 1 : ... » de la section 6.6 par les trois réponses datées ; mettre à jour la ligne « Méthode d'adaptation de la littérature » du tableau de la section 2 avec la décision ; retirer de la section 9 les points désormais tranchés. Si une réponse contredit le plan de soumissions de la section 6.6 (quota inférieur à 4, par exemple), le signaler à l'auteur avant de modifier la spec.

- [ ] **Step 5 : Commit**

```bash
git add docs/superpowers/specs/2026-10-07-lightshift-patchcore-design.md
git commit -m "Spec : regles du serveur MVTec AD 2 et choix de la methode d'adaptation"
```
