"""QR6. Expérience complémentaire de robustesse au flou et à la perspective."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torchvision.transforms import functional as TF

from lightshift.adapt.alignment import alignment, moments
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, Condition, image_seed
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.metrics import image_auroc
from lightshift.eval.sp3 import calibration_table
from lightshift.patchcore.memory import image_scores
from lightshift.pipeline import _batches, _load
from lightshift.sp3 import _bank, _cache, _descriptors

CONDITIONS = [REFERENCE, Condition("blur", 1.5), Condition("blur", 3.0),
              Condition("perspective", 0.05), Condition("perspective", 0.10)]


def perturb(image, condition, seed):
    """Perspective en trapèze, bords réfléchis pour éviter des coins noirs."""
    if condition == REFERENCE:
        return image
    if condition.family == "blur":
        return TF.gaussian_blur(image, 2 * math.ceil(3 * condition.param) + 1, condition.param)
    if condition.family != "perspective":
        raise ValueError(condition.name)
    # Homographie inverse sur une grille normalisée. Un côté est contracté,
    # l'autre conserve la largeur de l'original. L'axe et le signe varient par image.
    h, w = image.shape[-2:]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    if seed % 2:
        x, y = y, x
    p = condition.param / (1 - condition.param)
    direction = -1 if seed % 4 < 2 else 1
    denominator = 1 + direction * p * y
    u = (1 + p) * x / denominator
    v = (y + direction * p) / denominator
    grid = torch.stack([v, u] if seed % 2 else [u, v], dim=-1).to(image)
    return torch.nn.functional.grid_sample(image[None], grid[None], align_corners=True,
                                           padding_mode="reflection")[0]


def make_groups(root, category, seed):
    samples = index_category(root, category)
    by_id = {sample.image_id: sample for sample in samples}
    split = make_split(samples, reserve_size(sum(s.split == "train" for s in samples)), seed)
    if len(split.calib_ids) < 20 or {by_id[i].label for i in split.test_ids} != {0, 1}:
        raise ValueError("Vingt normales de réserve et deux classes de test sont nécessaires")
    return tuple([by_id[i] for i in ids] for ids in
                 (split.bank_ids, split.calib_ids, split.test_ids))


def describe(groups, extractor, seed, batch_size, protocol, conditions):
    """Conserve les identifiants exacts et les paramètres utilisés pour la reprise."""
    return dict(protocol=protocol, seed=seed, batch_size=batch_size, torch=str(torch.__version__),
                device=str(extractor.device), backbone=type(extractor).__name__,
                hardware=(torch.cuda.get_device_name(extractor.device)
                          if extractor.device.type == "cuda" else "cpu"),
                split={role: [s.image_id for s in group] for role, group in
                       zip(("bank", "calib", "test"), groups, strict=True)},
                conditions=[c.name for c in conditions])


def extract(samples, images, extractor, batch_size, transform):
    parts = {}
    for batch in _batches(samples, batch_size):
        x = torch.stack([transform(images[s.image_id], s.image_id) for s in batch])
        for key, value in extractor(x).items():
            parts.setdefault(key, []).append(value)
    return {key: torch.cat(values) for key, values in parts.items()}


def score(cache, bank, batch_size, transform=None, indices=None):
    if indices is None:
        indices = list(range(len(next(iter(cache.values())))))
    scores = []
    for patches, _ in _descriptors(cache, indices, transform, batch_size):
        distances = bank.patch_scores(patches.flatten(0, 1)).view(patches.shape[:2])
        scores.extend(image_scores(distances).tolist())
    return scores


def rows_for(scores, samples, category, seed, condition, method, bank_size):
    for value, sample in zip(scores, samples, strict=True):
        if not np.isfinite(value):
            raise ValueError("Score non fini")
        yield dict(category=category, seed=seed, condition=condition.name, family=condition.family,
                   method=method, bank_size=bank_size, image_id=sample.image_id, label=sample.label,
                   role="test" if sample.split == "test" else "calib", score=value)


def recovery(auroc_reference, auroc_shifted, auroc_adapted):
    """QR6 exploratoire. Une perte d'au plus un point n'a pas de ratio interprétable."""
    loss = auroc_reference - auroc_shifted
    return float((auroc_adapted - auroc_shifted) / loss) if loss > 1 else np.nan


def compare_qr6(scores):
    rates = calibration_table(scores, alpha=.1, repeats=100, seed=0)
    tests = scores[scores.role == "test"]
    rows = []
    for (category, seed), group in tests.groupby(["category", "seed"]):
        subset = rates[(rates.category == category) & (rates.seed == seed)]
        indexed = subset.set_index(["condition", "method", "n_b3"])
        expected = group[group.condition.eq("reference") & group.method.eq("vanilla")]
        reference = 100 * image_auroc(expected.score, expected.label)
        for (condition, family), cond in group.groupby(["condition", "family"]):
            wide = cond.pivot(index=["image_id", "label"], columns="method", values="score")
            if (set(wide.columns) != {"vanilla", "b2b"} or wide.isna().any().any()
                    or set(wide.index) != set(zip(expected.image_id, expected.label))):
                raise ValueError("Comparaisons QR6 non appariées")
            y = wide.index.get_level_values("label")
            base = 100 * image_auroc(wide.vanilla, y)
            adapted = 100 * image_auroc(wide.b2b, y)
            row = dict(category=category, seed=seed, condition=condition, family=family,
                       auroc_reference=reference, auroc_vanilla=base, auroc_b2b=adapted,
                       loss=reference-base, delta=adapted-base,
                       recovery=recovery(reference, base, adapted))
            for method in ("vanilla", "b2b"):
                for n in (0, 20):
                    values = indexed.loc[condition, method, n]
                    for metric in ("fpr", "tpr", "f1"):
                        row[f"{metric}_{method}_{'source' if n == 0 else 'b3'}"] = values[metric]
            rows.append(row)
    return pd.DataFrame(rows)


def resume(output, config):
    file = output / "config.json"
    if not file.is_file():
        return None
    saved = json.loads(file.read_text(encoding="utf-8"))
    digest = saved.pop("sha256_scores")
    if saved != config or hashlib.sha256((output / "scores.parquet").read_bytes()).hexdigest() != digest:
        raise ValueError(f"Reprise incompatible dans {output}")
    return pd.read_parquet(output / "scores.parquet")


def save(output, config, scores, comparison):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "scores.parquet"
    scores.to_parquet(path, index=False)
    comparison.to_csv(output / "comparison.csv", index=False)
    cfg = dict(config, sha256_scores=hashlib.sha256(path.read_bytes()).hexdigest())
    tmp = output / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tmp.replace(output / "config.json")


@torch.inference_mode()
def qr6(root: Path, directory: Path, extractor, category, seed=0, batch_size=8):
    groups = make_groups(root, category, seed)
    cfg = describe(groups, extractor, seed, batch_size, "qr6_v1", CONDITIONS)
    cfg.update(alpha=.1, n_b3=20, repeats=100, coreset_fraction=.1)
    output = directory / category
    existing = resume(output, cfg)
    if existing is not None:
        return compare_qr6(existing)
    train, calib, test = groups
    config = SimpleNamespace(seed=seed, coreset_fraction=.1, batch_size=batch_size)
    cache = _cache(train, extractor, REFERENCE, config)
    source = {key: moments(value) for key, value in cache.items()}
    transform = alignment(source, None, "b2b")
    banks = {"vanilla": _bank(cache, None, config), "b2b": _bank(cache, transform, config)}
    del cache
    ids = calib + test
    images = {s.image_id: _load(s, extractor) for s in ids}
    rows = []
    for c in CONDITIONS:
        print(category, c.name, flush=True)
        cache = extract(ids, images, extractor, batch_size,
                        lambda x, i: perturb(x, c, image_seed(seed, c, i)))
        for method, bank in banks.items():
            values = score(cache, bank, batch_size, transform if method == "b2b" else None)
            rows.extend(rows_for(values, ids, category, seed, c, method, len(bank)))
        del cache
    frame = pd.DataFrame(rows)
    table = compare_qr6(frame)
    save(output, cfg, frame, table)
    return table
