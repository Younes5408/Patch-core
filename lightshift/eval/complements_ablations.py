"""Ablations WRN et DINOv2 de fin de projet, au niveau image uniquement."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from lightshift.adapt.alignment import alignment, moments
from lightshift.adapt.bank import bank_views
from lightshift.adapt.photometric import grayworld_clahe
from lightshift.data.shifts import (
    Condition, REFERENCE, VALIDATION_PARAMS, apply_shift, conditions_for, image_seed,
)
from lightshift.eval.compare import GLOBAL_FAMILIES
from lightshift.eval.complements_qr6 import (
    describe, extract, make_groups, resume, rows_for, save, score,
)
from lightshift.eval.metrics import f1_at, fpr_at, image_auroc
from lightshift.eval.thresholds import conformal_threshold
from lightshift.patchcore.coreset import greedy_coreset
from lightshift.patchcore.memory import MemoryBank
from lightshift.pipeline import _load
from lightshift.sp3 import _descriptors, target_draws


def family_view(image, image_id, family, seed):
    params = VALIDATION_PARAMS[family]
    c = Condition(family, params[image_seed(seed, REFERENCE, image_id) % len(params)])
    return apply_shift(image, c, image_seed(seed, c, image_id))


def descriptors(cache, batch_size):
    indices = list(range(len(next(iter(cache.values())))))
    return torch.cat([d for d, _ in _descriptors(cache, indices, None, batch_size)])


def select_banks(base, seed, percents, extra=None):
    """Un seul parcours du coreset. Les premières sélections ne dépendent pas de k."""
    if extra is not None and extra.shape != base.shape:
        raise ValueError("Les vues doivent conserver les mêmes positions")
    count = base.shape[0] * base.shape[1]
    features = base if extra is None else torch.stack([base, extra], dim=1)
    flat = features.reshape(-1, base.shape[-1])
    fraction = max(percents) / 100 / (2 if extra is not None else 1)
    indices = greedy_coreset(flat, fraction, seed)
    selected = flat[indices.to(flat.device)]
    result = {}
    for pct in percents:
        n = max(1, int(count * (pct / 100)))
        if n > len(selected):
            raise ValueError("Coreset incomplet")
        result[pct] = MemoryBank(selected[:n])
    return result


def compare(scores):
    """Chaque seuil source utilise exactement les mêmes identifiants de calibration."""
    if not np.isfinite(scores.score).all() or scores.duplicated(["method", "condition", "image_id"]).any():
        raise ValueError("Scores invalides ou identifiants dupliqués")
    expected_cells = scores.method.nunique() * scores.condition.nunique()
    if (scores.groupby(["method", "condition"]).ngroups != expected_cells
            or scores.groupby("method").bank_size.nunique().ne(1).any()):
        raise ValueError("Grille incomplète ou budget de banque variable")
    calib = scores[scores.role == "calib"]
    if (calib.label != 0).any() or set(calib.image_id) & set(scores[scores.role == "test"].image_id):
        raise ValueError("Réserve contaminée")
    reference = scores[(scores.method == "vanilla") & (scores.condition == "reference")]
    expected = set(zip(reference.image_id, reference.role, reference.label))
    source = calib[calib.condition == "reference"]
    thresholds = source.groupby("method").score.apply(lambda x: conformal_threshold(x, .1))
    if not np.isfinite(thresholds).all():
        raise ValueError("Réserve de calibration insuffisante")
    rows = []
    for (cat, seed, condition, family, method), group in scores.groupby(
            ["category", "seed", "condition", "family", "method"]):
        if set(zip(group.image_id, group.role, group.label)) != expected:
            raise ValueError("Comparaison non appariée")
        test = group[group.role == "test"]
        if set(test.label) != {0, 1}:
            raise ValueError("Test incomplet")
        threshold = thresholds[method]
        rows.append(dict(category=cat, seed=seed, condition=condition, family=family, method=method,
                         bank_size=int(group.bank_size.iloc[0]), n_calib=len(group)-len(test),
                         n_test=len(test), threshold=threshold,
                         auroc=100 * image_auroc(test.score, test.label),
                         fpr=fpr_at(test.score, test.label, threshold),
                         tpr=(test[test.label == 1].score > threshold).mean(),
                         f1=f1_at(test.score, test.label, threshold)))
    idx = {(row["condition"], row["method"]): row for row in rows}
    for row in rows:
        method = row["method"]
        baseline = {"b1_1pct": "vanilla_1pct", "b1_25pct": "vanilla_25pct"}.get(method, "vanilla")
        base = idx[row["condition"], baseline]
        if method.startswith("b1") and base["bank_size"] != row["bank_size"]:
            raise ValueError("Budget de banque inégal pour B1")
        row["baseline"] = baseline
        for metric in ("auroc", "fpr", "tpr", "f1"):
            row["delta_" + metric] = row[metric] - base[metric]
    return pd.DataFrame(rows)


def _views(train, images, extractor, batch_size, seed, family=None):
    if family:
        transform = lambda x, i: family_view(x, i, family, seed)
    else:
        views = bank_views(seed)
        transform = lambda x, i: views(x, i)[1]
    return descriptors(extract(train, images, extractor, batch_size, transform), batch_size)


def _conditions(quick):
    test = conditions_for("test")
    return [REFERENCE, *test[2::3]] if quick else test


def _shift(c, seed):
    return lambda x, i: apply_shift(x, c, image_seed(seed, c, i))


def _score_banks(cache, banks, batch_size):
    """Mutualise l'agrégation locale entre les banques de même représentation."""
    x = descriptors(cache, batch_size)
    for name, bank in banks.items():
        patches = bank.patch_scores(x.flatten(0, 1)).view(x.shape[:2])
        yield name, patches.max(dim=1).values.tolist()


@torch.inference_mode()
def ablations(root, directory, extractor, category, seed=0, batch_size=8, quick=False):
    groups = make_groups(root, category, seed)
    conditions = _conditions(quick)
    cfg = describe(groups, extractor, seed, batch_size, "wrn_ablations_v1", conditions)
    cfg.update(coreset_percent=[1, 10, 25], b1_families=list(GLOBAL_FAMILIES), alpha=.1)
    output = directory / category
    existing = resume(output, cfg)
    if existing is not None:
        return compare(existing)
    train, calib, test = groups
    images = {s.image_id: _load(s, extractor) for s in train}
    cache = extract(train, images, extractor, batch_size, lambda x, _: x)
    layers = {}
    for layer in ("layer2", "layer3"):
        print(category, layer, flush=True)
        layers[layer] = select_banks(descriptors({layer: cache[layer]}, batch_size), seed, [10])[10]
    base = descriptors(cache, batch_size)
    del cache
    banks = {}
    for method in ("vanilla", "b1"):
        print(category, method, "1/10/25%", flush=True)
        extra = None if method == "vanilla" else _views(train, images, extractor, batch_size, seed)
        for pct, bank in select_banks(base, seed, [1, 10, 25], extra).items():
            banks[method if pct == 10 else f"{method}_{pct}pct"] = bank
        del extra
    for family in GLOBAL_FAMILIES:
        print(category, "B1", family, flush=True)
        extra = _views(train, images, extractor, batch_size, seed, family)
        banks["b1_" + family] = select_banks(base, seed, [10], extra)[10]
        del extra
    del base, images
    ids = calib + test
    images = {s.image_id: _load(s, extractor) for s in ids}
    rows = []
    for c in conditions:
        print(category, c.name, flush=True)
        cache = extract(ids, images, extractor, batch_size, _shift(c, seed))
        for name, values in _score_banks(cache, banks, batch_size):
            rows.extend(rows_for(values, ids, category, seed, c, name, len(banks[name])))
        for name, bank in layers.items():
            values = score({name: cache[name]}, bank, batch_size)
            rows.extend(rows_for(values, ids, category, seed, c, name, len(bank)))
        del cache
    frame = pd.DataFrame(rows)
    table = compare(frame)
    save(output, cfg, frame, table)
    return table


@torch.inference_mode()
def dino(root, directory, extractor, category, seed=0, batch_size=8, quick=False, b0=False):
    groups = make_groups(root, category, seed)
    conditions = conditions_for("validation") if b0 else _conditions(quick)
    cfg = describe(groups, extractor, seed, batch_size,
                   "dino_b0_v1" if b0 else "dino_b1_b2_v1", conditions)
    train, calib, test = groups
    used = [] if b0 else target_draws(category, calib, seed)[20, 0]
    if len(calib) - len(used) < 9:
        raise ValueError("Réserve restante insuffisante pour le seuil")
    cfg.update(alpha=.1, coreset_percent=10, adaptation_ids=[calib[i].image_id for i in used])
    output = directory / category
    existing = resume(output, cfg)
    if existing is not None:
        return compare(existing)
    images = {s.image_id: _load(s, extractor) for s in train}
    cache = extract(train, images, extractor, batch_size, lambda x, _: x)
    source = {} if b0 else {k: moments(v, covariance=True) for k, v in cache.items()}
    base = descriptors(cache, batch_size)
    del cache
    banks = {"vanilla": select_banks(base, seed, [10])[10]}
    if b0:
        cache = extract(train, images, extractor, batch_size, lambda x, _: grayworld_clahe(x))
        banks["b0"] = select_banks(descriptors(cache, batch_size), seed, [10])[10]
        del cache
    else:
        extra = _views(train, images, extractor, batch_size, seed)
        banks["b1"] = select_banks(base, seed, [10], extra)[10]
        del extra
    del base, images
    ids = calib + test
    selected = [i for i in range(len(ids)) if i not in used]
    scored = [ids[i] for i in selected]
    images = {s.image_id: _load(s, extractor) for s in ids}
    rows = []
    for c in conditions:
        print(category, c.name, flush=True)
        shift = _shift(c, seed)
        cache = extract(ids, images, extractor, batch_size, shift)
        transforms = {"vanilla": None}
        if not b0:
            target = {k: moments(v[used], covariance=True) for k, v in cache.items()}
            transforms["b1"] = None
            for method in ("b2a", "b2c"):
                transforms[method] = alignment(source, target, method)
        for method, transform in transforms.items():
            bank = banks.get(method, banks["vanilla"])
            values = score(cache, bank, batch_size, transform, selected)
            rows.extend(rows_for(values, scored, category, seed, c, method, len(bank)))
        del cache
        if b0:
            cache = extract(ids, images, extractor, batch_size, lambda x, i: grayworld_clahe(shift(x, i)))
            values = score(cache, banks["b0"], batch_size)
            rows.extend(rows_for(values, scored, category, seed, c, "b0", len(banks["b0"])))
            del cache
    frame = pd.DataFrame(rows)
    table = compare(frame)
    save(output, cfg, frame, table)
    return table
