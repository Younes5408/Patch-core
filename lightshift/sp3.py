"""Run SP3 sur WideResNet. Entrée : python -m lightshift.run --config configs/sp3_wrn.yaml."""

import json

import numpy as np
import pandas as pd
import torch

from lightshift import journal
from lightshift.adapt.alignment import alignment, moments
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, image_seed
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.metrics import au_pro, pixel_auroc
from lightshift.patchcore.coreset import greedy_coreset
from lightshift.patchcore.embed import patch_embeddings
from lightshift.patchcore.memory import MemoryBank, anomaly_maps, image_scores
from lightshift.pipeline import _batches, _shifted


def _cache(samples, extractor, condition, config):
    chunks = {}
    for batch in _batches(samples, config.batch_size):
        images = _shifted(batch, extractor, condition, config.seed, None)
        for key, value in extractor(torch.stack(images)).items():
            chunks.setdefault(key, []).append(value)
    return {key: torch.cat(values) for key, values in chunks.items()}


def _descriptors(cache, indices, transform, batch_size):
    for block in _batches(indices, batch_size):
        features = {key: value[block] for key, value in cache.items()}
        yield patch_embeddings(transform(features) if transform else features)


def _bank(cache, transform, config):
    indices = list(range(len(next(iter(cache.values())))))
    descriptors = torch.cat([d.flatten(0, 1) for d, _ in
                             _descriptors(cache, indices, transform, config.batch_size)])
    selected = greedy_coreset(descriptors, config.coreset_fraction, config.seed)
    return MemoryBank(descriptors[selected])


def target_draws(category, calibration, seed):
    """Indices communs aux conditions et aux méthodes. Un tirage de toute la réserve suffit."""
    sizes = sorted({min(n, len(calibration)) for n in (1, 5, 10, 20, 50)})
    draws = {}
    for n in sizes:
        for draw in range(1 if n == len(calibration) else 3):
            rng = np.random.default_rng(image_seed(seed, REFERENCE, f'{category}/{n}/{draw}'))
            draws[n, draw] = sorted(rng.choice(len(calibration), n, replace=False).tolist())
    return draws


def _variants(cache, source, per_image, draws):
    yield 'vanilla', 0, 0, [], None
    yield 'b2b', 0, 0, [], per_image
    for (n, draw), indices in draws.items():
        target = {key: moments(value[indices], covariance=n >= 5) for key, value in cache.items()}
        for method in (('b2a', 'b2c') if n >= 5 else ('b2a',)):
            yield method, n, draw, indices, alignment(source, target, method)


@torch.inference_mode()
def run_category(config, category, extractor, directory, conditions):
    samples = index_category(config.data_root, category)
    by_id = {s.image_id: s for s in samples}
    size = reserve_size(sum(s.split == 'train' for s in samples)) if config.reserve == 'auto' else config.reserve
    if size < 1:
        raise ValueError('SP3 demande une réserve de calibration non vide')
    split = make_split(samples, size, config.seed)
    calibration = [by_id[i] for i in split.calib_ids]
    test = [by_id[i] for i in split.test_ids]
    cache = _cache([by_id[i] for i in split.bank_ids], extractor, REFERENCE, config)
    reduced_dino = config.protocol == 'sp5' and config.backbone == 'dinov2_vits14'
    source = {key: moments(value, covariance=not reduced_dino) for key, value in cache.items()}
    per_image = alignment(source, None, 'b2b')
    vanilla_bank = _bank(cache, None, config)
    image_bank = _bank(cache, per_image, config)
    del cache
    draws = {} if reduced_dino else target_draws(category, calibration, config.seed)
    ids = calibration + test
    masks = np.stack([load_mask(s.mask_path).numpy() for s in test])
    rows, pixels = [], []
    for condition in conditions:
        cache = _cache(ids, extractor, condition, config)
        for method, n, draw, used, transform in _variants(cache, source, per_image, draws):
            bank = image_bank if method == 'b2b' else vanilla_bank
            fields = dict(category=category, condition=condition.name, method=method,
                          seed=config.seed, n_target=n, draw=draw)
            pixel = method in ('vanilla', 'b2b') or (draw == 0 and n in (10, 20))
            remaining = [i for i in range(size) if i not in used]
            indices = remaining + list(range(size, len(ids)))
            if {ids[i].image_id for i in used} & {ids[i].image_id for i in indices}:
                raise ValueError("Une image utilisée pour B2 apparaît parmi les images scorées")
            scores, maps = [], []
            offset = 0
            for descriptors, grid in _descriptors(cache, indices, transform, config.batch_size):
                patch = bank.patch_scores(descriptors.flatten(0, 1)).reshape(descriptors.shape[:2])
                scores.extend(image_scores(patch).tolist())
                if pixel:
                    start = max(0, len(remaining) - offset)
                    if start < len(patch):
                        maps.extend(anomaly_maps(patch[start:], grid))
                offset += len(patch)
            for i, score in zip(indices, scores, strict=True):
                rows.append(dict(**fields, image_id=ids[i].image_id, label=ids[i].label,
                                 role='calib' if i < size else 'test', score=score))
            if pixel:
                pixels.append(dict(**fields, bank_size=len(bank), pixel_auroc=pixel_auroc(maps, masks),
                                   au_pro=au_pro(maps, masks)))
        del cache
    audit = [{'n_target': n, 'draw': d, 'ids': [calibration[i].image_id for i in ix]}
             for (n, d), ix in draws.items()]
    (directory / f'{category}_draws.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    frame = pd.DataFrame(rows, columns=journal.SCORE_COLUMNS + ['n_target', 'draw'])
    journal.write_category(directory, category, frame, pixels)
