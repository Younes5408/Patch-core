# LightShift-PatchCore, SP2 Pilote : plan d'implémentation

**Goal:** Ajouter au socle ce qu'il faut pour mesurer l'effet de l'éclairage (statistiques de canal, seuil conforme, analyse QR1/QR2 avec intervalles de confiance) et le notebook de présentation qui raconte les résultats.

**Architecture:** L'étage 1 (Kaggle) gagne une collecte optionnelle de statistiques de canal sur la réserve de calibration, écrite par le journal comme les scores. L'étage 2 (local) est un module `lightshift/eval/pilot.py` qui transforme les tables d'un dossier de run en tableaux et verdicts ; le notebook de présentation ne fait qu'appeler ces fonctions et tracer.

**Tech Stack:** celles du socle ; en plus, dans un groupe de dépendances `analysis` séparé : matplotlib et jupyter.

**Spec:** `docs/specs/2026-11-09-sp2-pilote-design.md` (et la spec globale `docs/specs/2026-10-07-lightshift-patchcore-design.md`)

## Global Constraints

- Identifiants en anglais ; docstrings, commentaires et messages d'erreur en français ; messages `print` en caractères Latin-1.
- Aucune carte du backbone écrite sur disque. Statistiques de canal calculées sur la **réserve de calibration uniquement**, jamais sur le test.
- Convention de seuil : une image est rejetée si `score > seuil`.
- Seuil conforme : k-ième plus petit des n scores, k = ⌈(n+1)(1−α)⌉ ; infini si n < 1/α − 1.
- Métriques rapportées en pourcentage (× 100), comme `journal.summarize`.
- Bootstrap : 1 000 tirages, stratifié par étiquette, percentiles 2,5 et 97,5, graine fixe.
- Les configs existantes (`vanilla_bottle_local.yaml`, `vanilla_repro.yaml`) doivent continuer à se charger sans modification.
- Le paquet installé sur Kaggle ne dépend ni de matplotlib ni de jupyter.
- Notebooks sans logique métier.
- Aucun commit ni push sans demande de l'auteur ; seule l'identité de l'auteur signe ; ni `.claude/` ni `.superpowers/` dans le dépôt ou dans `.gitignore`.

## Review Focus

1. Une catégorie dont l'AUROC vaut 100 sous toutes les conditions : QR1 doit l'exclure de la médiane et la signaler, pas planter ni renvoyer NaN (Task 6).
2. Une réserve trop petite pour α = 0,1 (n < 9) : le seuil source est infini, F1 et FPR valent alors ce que donne « rien n'est rejeté », sans exception (Task 1, Task 5).
3. Un run de pilote repris après une coupure Kaggle : pas de doublon dans `channel_stats.parquet` (Task 3).
4. `channel_stats: true` avec `reserve: 0` : erreur claire au chargement de la config, pas un run de plusieurs heures qui échoue à la fin (Task 4).
5. Le notebook de présentation lancé sans les images MVTec en local : il saute les exemples d'images avec un message au lieu d'échouer (Task 8).

---

### Task 1 : seuil conforme

**Files:**
- Create: `lightshift/eval/thresholds.py`
- Test: `tests/test_thresholds.py`

**Interfaces:**
- Produces: `conformal_threshold(scores, alpha: float) -> float`

- [ ] **Step 1 : écrire les tests**

```python
import math
import numpy as np
import pytest
from lightshift.eval.thresholds import conformal_threshold

def test_k_th_smallest_score():
    scores = np.arange(1, 21, dtype=float)[::-1]           # 20 scores, ordre quelconque
    assert conformal_threshold(scores, 0.1) == 19.0          # k = ceil(21 * 0.9) = 19
    assert conformal_threshold(np.arange(1, 5.0), 0.2) == 4.0  # n = 4, k = 4

def test_infinite_below_the_minimum_size():
    assert conformal_threshold(np.arange(1, 9.0), 0.1) == math.inf   # n = 8 < 9
    assert conformal_threshold(np.arange(1, 10.0), 0.1) == 9.0       # n = 9 : défini
    assert conformal_threshold(np.arange(1, 4.0), 0.2) == math.inf   # n = 3 < 4
    assert conformal_threshold(np.array([]), 0.1) == math.inf

@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
def test_alpha_out_of_range(alpha):
    with pytest.raises(ValueError):
        conformal_threshold(np.arange(5.0), alpha)

def test_non_finite_scores_rejected():
    with pytest.raises(ValueError):
        conformal_threshold(np.array([1.0, np.nan, 2.0]), 0.1)
```

- [ ] **Step 2 : lancer, constater l'échec**

Run: `uv run pytest tests/test_thresholds.py -q`
Expected: erreur d'import (`lightshift.eval.thresholds` absent).

- [ ] **Step 3 : implémenter `conformal_threshold`** dans `lightshift/eval/thresholds.py`. Calculer k en entiers (`math.ceil` sur `(n + 1) * (1 - alpha)` arrondi à 1e-9 près pour éviter qu'une erreur flottante ne donne k + 1), renvoyer `math.inf` si k > n.

- [ ] **Step 4 : relancer**

Run: `uv run pytest tests/test_thresholds.py -q`
Expected: `6 passed`

- [ ] **Step 5 : commit** `Seuil conforme`

### Task 2 : statistiques de canal

**Files:**
- Create: `lightshift/features/stats.py`
- Modify: `lightshift/pipeline.py` (nouvelle fonction)
- Test: `tests/test_stats.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `apply_shift`, `image_seed`, `load_image`, `patch_embeddings`, extracteur renvoyant `{"layer2": [N,C,H,W], "layer3": [N,C,H,W]}`.
- Produces:
  - `class ChannelStats` avec `update(representation: str, x: torch.Tensor, channel_dim: int) -> None` et `to_frame() -> pd.DataFrame` (colonnes `representation, channel, mean, std`, écart-type de population, accumulation en float64).
  - `pipeline.channel_stats(samples, extractor, condition=REFERENCE, seed=0, batch_size=8) -> pd.DataFrame` (mêmes colonnes ; représentations `layer2`, `layer3`, `patch`).

- [ ] **Step 1 : écrire les tests**

`tests/test_stats.py` :

```python
def test_accumulation_matches_numpy():
    # deux update() successifs sur [2,3,4,4] puis [1,3,4,4] (channel_dim=1)
    # == moyenne et écart-type (ddof=0) numpy sur la concaténation, par canal, à 1e-6
def test_patch_layout_uses_last_dim():
    # update("patch", x de forme [2, 5, 7], channel_dim=-1) -> 7 lignes, canaux 0..6
def test_constant_channel_has_zero_std():
```

`tests/test_pipeline.py` (ajouts, avec `toy_root` et `fake_extractor`) :

```python
def test_channel_stats_has_three_representations(toy_root, fake_extractor):
    # set(frame.representation) == {"layer2", "layer3", "patch"}
    # 3 canaux pour layer2 et layer3, 1024 pour patch
def test_channel_stats_do_not_depend_on_order_or_batch(toy_root, fake_extractor):
    # échantillons mélangés et batch_size différent -> mêmes valeurs à 1e-5
def test_channel_stats_move_under_a_shift(toy_root, fake_extractor):
    # brightness 2.0 : moyennes de layer2 différentes de la référence
def test_channel_stats_refuse_an_empty_list(fake_extractor):
    # ValueError
```

- [ ] **Step 2 : lancer, constater l'échec**

Run: `uv run pytest tests/test_stats.py tests/test_pipeline.py -q`
Expected: erreurs d'import pour `lightshift.features.stats` et `channel_stats`.

- [ ] **Step 3 : implémenter** `ChannelStats` (sommes, sommes des carrés et effectifs par représentation), puis `channel_stats` dans `pipeline.py` : même décalage par image que `score_images`, extraction, `update` sur `layer2` et `layer3` (`channel_dim=1`) et sur la sortie de `patch_embeddings` (`channel_dim=-1`).

- [ ] **Step 4 : relancer**

Run: `uv run pytest tests/test_stats.py tests/test_pipeline.py -q`
Expected: tout passe (le test lent reste désélectionné).

- [ ] **Step 5 : commit** `Statistiques de canal sous condition d'eclairage`

### Task 3 : journal des statistiques

**Files:**
- Modify: `lightshift/journal.py`
- Test: `tests/test_journal.py`

**Interfaces:**
- Produces:
  - `STATS_COLUMNS = ["category", "condition", "representation", "channel", "mean", "std"]`
  - `write_category(run_dir, category, scores, pixel_metrics, channel_stats: pd.DataFrame | None = None)` : écrit `parts/<catégorie>.stats.parquet` avant le JSON qui marque la catégorie terminée ; refuse des colonnes différentes de `STATS_COLUMNS` ou des valeurs non finies ; si `channel_stats` vaut `None`, supprime un éventuel fichier de statistiques périmé.
  - `consolidate(run_dir)` : écrit en plus `channel_stats.parquet` quand au moins une catégorie terminée en a.

- [ ] **Step 1 : écrire les tests**

```python
def test_channel_stats_are_written_and_consolidated(tmp_path): ...
def test_resume_does_not_duplicate_channel_stats(tmp_path):
    # write_category deux fois pour la même catégorie, consolidate -> autant de lignes qu'une fois
def test_run_without_stats_writes_no_stats_file(tmp_path): ...
def test_invalid_channel_stats_are_rejected(tmp_path):
    # mauvaise colonne -> ValueError ; std = NaN -> ValueError
```

- [ ] **Step 2 : lancer, constater l'échec** — `uv run pytest tests/test_journal.py -q` ; Expected : les 4 nouveaux tests échouent (argument inconnu `channel_stats`).

- [ ] **Step 3 : implémenter** les changements de `write_category` et `consolidate` (écriture atomique par fichier temporaire puis `os.replace`, comme les scores).

- [ ] **Step 4 : relancer** — Expected : `13 passed`.

- [ ] **Step 5 : commit** `Journal des statistiques de canal`

### Task 4 : config et lanceur du pilote

**Files:**
- Modify: `lightshift/config.py`, `lightshift/run.py`
- Create: `configs/pilot_validation.yaml`, `configs/pilot.yaml`
- Test: `tests/test_config.py`, `tests/test_run.py`

**Interfaces:**
- Consumes: `pipeline.channel_stats`, `journal.write_category(..., channel_stats=...)`.
- Produces:
  - `RunConfig.channel_stats: bool = False`, clé YAML facultative ; `True` avec `reserve == 0` lève `ValueError("channel_stats demande une réserve de calibration (reserve > 0 ou auto)")`.
  - `run_category(config, category, extractor) -> tuple[pd.DataFrame, list[dict], pd.DataFrame | None]` ; quand `config.channel_stats`, les statistiques sont calculées pour chaque condition sur les échantillons du rôle `calib` uniquement, avec les colonnes `category` et `condition` ajoutées.

Valeurs des configs :

| Clé | `pilot_validation.yaml` | `pilot.yaml` |
|---|---|---|
| `run_name` | `pilot_validation` | `pilot` |
| `data_root` | `data/mvtec_ad` | `data/mvtec_ad` |
| `categories` | `[bottle, carpet, capsule]` | les 15 : `bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper` |
| `seed` | 0 | 0 |
| `reserve` | `auto` | `auto` |
| `coreset_fraction` | 0.1 | 0.1 |
| `batch_size` | 32 | 32 |
| `conditions` | `validation` | `test` |
| `channel_stats` | `true` | `true` |

- [ ] **Step 1 : écrire les tests**

```python
# test_config.py
def test_existing_configs_still_load(): ...      # les deux configs vanilla, channel_stats == False
def test_pilot_configs(): ...                     # valeurs du tableau ci-dessus
def test_channel_stats_needs_a_reserve(tmp_path): # reserve 0 + channel_stats true -> ValueError

# test_run.py
def test_pilot_run_writes_channel_stats(toy_root, fake_extractor, tmp_path):
    # reserve 4, conditions "validation", channel_stats True
    # channel_stats.parquet : 11 conditions x {layer2, layer3, patch}, une seule catégorie
def test_channel_stats_only_see_the_calibration_reserve(toy_root, fake_extractor, tmp_path, monkeypatch):
    # espionner lightshift.run.channel_stats : chaque appel ne reçoit que des image_id du rôle calib
```

- [ ] **Step 2 : lancer, constater l'échec** — `uv run pytest tests/test_config.py tests/test_run.py -q`.

- [ ] **Step 3 : implémenter** le champ de config et sa validation, le calcul dans `run_category`, le passage à `write_category` dans `run`, puis écrire les deux YAML (commentaire d'en-tête en français, comme les configs existantes).

- [ ] **Step 4 : relancer** — Expected : tout passe.

- [ ] **Step 5 : commit** `Configs et lanceur du pilote`

### Task 5 : tableau par condition et bootstrap

**Files:**
- Create: `lightshift/eval/pilot.py`
- Test: `tests/test_pilot.py`

**Interfaces:**
- Consumes: `conformal_threshold`, `image_auroc`, `average_precision`, `f1_at`, `fpr_at`, `best_f1`, `TEST_PARAMS`, `VALIDATION_PARAMS`.
- Produces:
  - `parse_condition(name: str) -> tuple[str, float]` : `"reference"` → `("reference", 0.0)` ; `"color_temp_0.2"` → `("color_temp", 0.2)` (découpe au dernier `_`).
  - `severity(name: str) -> int` : 0 pour la référence, sinon rang 1, 2 ou 3 du paramètre dans `TEST_PARAMS`, ou rang 1 ou 2 dans `VALIDATION_PARAMS` ; `ValueError` si inconnu.
  - `bootstrap_ci(scores, labels, metric, n_boot=1000, seed=0, level=0.95) -> tuple[float, float]` : tirage avec remise dans chaque classe séparément ; valeurs NaN ignorées.
  - `condition_table(scores: pd.DataFrame, alpha=0.1, n_boot=1000, seed=0) -> pd.DataFrame` : une ligne par (catégorie, condition) du rôle `test`, colonnes `category, condition, family, param, severity, auroc, auroc_low, auroc_high, ap, threshold, f1_source, f1_low, f1_high, fpr_source, best_f1`, en %. Le seuil de chaque catégorie vient des scores `calib` sous `reference` ; `ValueError` si une catégorie n'en a pas.

- [ ] **Step 1 : écrire les tests**

```python
def test_parse_and_severity():
    assert parse_condition("color_temp_0.2") == ("color_temp", 0.2)
    assert severity("gamma_2") == 2 and severity("contrast_0.3") == 3
    assert severity("gamma_2.5") == 2 and severity("reference") == 0
def test_bootstrap_is_deterministic_and_brackets_the_estimate(): ...
def test_source_threshold_comes_from_the_unshifted_reserve():
    # table jouet : calib reference = 1..20 -> seuil 19 ; calib décalée très haute ignorée
def test_metrics_at_source_threshold():
    # test : normaux [5, 25], défauts [30, 40], seuil 19 -> fpr_source 50, f1_source 80, best_f1 100
def test_small_reserve_gives_an_infinite_threshold():
    # 5 scores calib -> threshold inf, fpr_source 0, f1_source 0, pas d'exception
def test_missing_calibration_is_an_error(): ...
```

- [ ] **Step 2 : lancer, constater l'échec** — `uv run pytest tests/test_pilot.py -q`.
- [ ] **Step 3 : implémenter** les quatre fonctions.
- [ ] **Step 4 : relancer** — Expected : tout passe.
- [ ] **Step 5 : commit** `Analyse du pilote : tableau par condition et bootstrap`

### Task 6 : dérive et verdicts

**Files:**
- Modify: `lightshift/eval/pilot.py`
- Test: `tests/test_pilot.py`

**Interfaces:**
- Produces:
  - `drift_table(stats: pd.DataFrame, eps=1e-6) -> pd.DataFrame` : colonnes `category, condition, representation, drift`, avec drift = moyenne sur les canaux de |μ − μ_ref| / max(σ_ref, eps) ; 0 pour la référence.
  - `qr1_verdict(table, drift, representation="patch") -> dict` : clés `rho` (catégorie → ρ), `excluded` (catégories à ρ indéfini), `median`, `holds` (médiane ≤ −0,7), sur les conditions décalées seulement.
  - `qr2_verdict(table) -> dict` : sur les couples (catégorie, famille) à sévérité 2 ; clés `auroc_drop`, `f1_drop`, `recovery` (médianes), `n_pairs`, `n_recovery` (couples dont la chute de F1 dépasse 1 point), et `holds_auroc` (< 5), `holds_f1` (> 20), `holds_recovery` (≥ 0,5), `holds` (les trois).
  - `phase_a_verdict(table) -> dict` : par famille, médiane sur les catégories de la chute de F1 au seuil source à la sévérité de validation 2 ; `degraded` vrai si l'une dépasse 10 points.

- [ ] **Step 1 : écrire les tests**

```python
def test_drift_is_zero_for_the_reference_and_matches_a_hand_value():
    # μ_ref = [0, 0], σ_ref = [1, 2], μ = [1, 1] -> drift = (1/1 + 1/2) / 2 = 0.75
def test_qr1_holds_on_a_perfectly_anticorrelated_table(): ...
def test_qr1_excludes_a_category_with_constant_auroc(): ...   # ni NaN dans la médiane, ni exception
def test_qr2_holds_and_is_refuted_on_toy_tables(): ...        # un cas qui tient, un cas par sous-critère réfuté
def test_qr2_recovery_skips_pairs_without_f1_drop(): ...
def test_phase_a_flags_a_degraded_family(): ...
```

- [ ] **Step 2 : lancer, constater l'échec.**
- [ ] **Step 3 : implémenter** les quatre fonctions (ρ par `scipy.stats.spearmanr`).
- [ ] **Step 4 : relancer** — Expected : tout passe.
- [ ] **Step 5 : commit** `Analyse du pilote : derive et verdicts QR1 QR2`

### Task 7 : notebook Kaggle du pilote

**Files:**
- Create: `notebooks/kaggle_pilot.ipynb`
- Test: `tests/test_notebooks.py`

Copie de `kaggle_vanilla_repro.ipynb` avec deux différences : `CONFIG = "configs/pilot_validation.yaml"` (avec un commentaire indiquant `configs/pilot.yaml` pour la phase B), et une dernière cellule qui archive le dossier de run dans `/kaggle/working/<run_id>.zip` pour le rapatriement. `REPO_URL` vaut `"https://github.com/Younes5408/Patch-core.git"` et `GITHUB_TOKEN_SECRET` vaut `"GITHUB_TOKEN"` (dépôt privé).

- [ ] **Step 1 :** ajouter le notebook à la paramétrisation de `test_every_code_cell_compiles`, et un test `test_pilot_launcher_targets_the_pilot_config` (la source contient `configs/pilot_validation.yaml` et `.zip`). Le lancer : échec (fichier absent).
- [ ] **Step 2 :** écrire le notebook ; relancer `uv run pytest tests/test_notebooks.py -q` : tout passe.
- [ ] **Step 3 : commit** `Notebook Kaggle du pilote`

### Task 8 : notebook de présentation

**Files:**
- Modify: `pyproject.toml` (groupe `analysis = ["matplotlib>=3.8", "jupyter>=1.1"]`)
- Create: `notebooks/pilote_qr1_qr2.ipynb`
- Test: `tests/test_presentation.py`

Le notebook lit `RUN_DIR` (variable d'environnement `PILOT_RUN_DIR`, défaut `results/pilot`) et `DATA_ROOT` (variable `PILOT_DATA_ROOT`, défaut lu dans `config.yaml` du run). Sections, en français, dans l'ordre de la spec (section 4.4) : démarche ; exemples d'images (sautés avec un message si `DATA_ROOT` est absent) ; AUROC et F1 au seuil source selon la sévérité ; seuil source contre seuil oracle ; histogrammes des scores normaux avec le seuil ; dérive contre AUROC ; tableau des verdicts ; résultats par catégorie et catégories retenues pour SP5 (les 6 plus fortes chutes médianes de F1 au seuil source) ; fiabilité et limites. Il fonctionne aussi bien sur un run `validation` (phase A, verdict de `phase_a_verdict`) que `test` (phase B, verdicts QR1 et QR2), selon `conditions` dans `config.yaml`.

- [ ] **Step 1 : écrire le test**

```python
nbclient = pytest.importorskip("nbclient")

def test_presentation_runs_end_to_end_on_a_synthetic_run(toy_root, fake_extractor, tmp_path, monkeypatch):
    # run() du pilote sur la catégorie jouet (reserve 4, conditions validation, channel_stats True)
    # puis exécution du notebook avec PILOT_RUN_DIR pointé sur ce run et PILOT_DATA_ROOT absent
    # -> aucune cellule en erreur
```

- [ ] **Step 2 :** `uv sync --group analysis`, puis lancer le test : échec (notebook absent).
- [ ] **Step 3 :** écrire le notebook (backend matplotlib non interactif pour l'exécution du test).
- [ ] **Step 4 :** relancer : `1 passed`.
- [ ] **Step 5 : commit** `Notebook de presentation du pilote`

### Task 9 : consignation et documentation

**Files:**
- Modify: `docs/hypotheses.md`, `README.md`

- [ ] **Step 1 :** ajouter en bas de `docs/hypotheses.md` une section datée « Précisions du 2026-11-09, avant toute mesure sous décalage », qui reprend mot pour mot les trois règles de la section 4.3 de la spec du pilote et le critère de la phase A. Le tableau existant n'est pas modifié.
- [ ] **Step 2 :** dans le README, mettre à jour le tableau « État d'avancement » et ajouter une courte section « Étude pilote » : les deux configs, le notebook Kaggle, le rapatriement du zip dans `results/`, `uv sync --group analysis` et l'ouverture du notebook de présentation.
- [ ] **Step 3 :** suite complète, fichier par fichier si la mémoire manque : `uv run pytest -q` ; tout passe.
- [ ] **Step 4 : commit** `Pilote : regles consignees et documentation`
