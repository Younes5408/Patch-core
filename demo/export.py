"""Prépare les quatre exemples MVTec AD de la démonstration sur CPU."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from lightshift.adapt.alignment import alignment, moments
from lightshift.config import load_config
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, TEST_PARAMS, Condition
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.thresholds import conformal_threshold
from lightshift.features.extractor import make_extractor
from lightshift.patchcore.memory import anomaly_maps, image_scores
from lightshift.pipeline import _shifted
from lightshift.sp3 import _bank, _cache, _descriptors

CASES = ('broken_large/011', 'broken_small/010', 'contamination/000', 'good/012')
CONDITIONS = (REFERENCE, *(Condition('shading', x) for x in TEST_PARAMS['shading']))


def _encode(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


def _encode_map(values):
    return _encode(np.rint(values * 10_000).astype('<u2'))


def _predictions(cache, bank, transform):
    # Les quatre cas occupent le premier lot. Seules leurs cartes sont affichées.
    indices = list(range(len(next(iter(cache.values())))))
    scores = []
    for descriptors, grid in _descriptors(cache, indices, transform, len(CASES)):
        patch = bank.patch_scores(descriptors.flatten(0, 1)).reshape(descriptors.shape[:2])
        if not scores:
            maps = anomaly_maps(patch, grid)
        scores.extend(image_scores(patch).tolist())
    threshold = conformal_threshold(scores[len(CASES):], 0.1)
    return [dict(score=score, threshold=threshold, map=_encode_map(values))
            for score, values in zip(scores[:len(CASES)], maps, strict=True)]


@torch.inference_mode()
def export(output: Path):
    config = load_config('configs/sp3_wrn.yaml')
    samples = index_category(config.data_root, 'bottle')
    by_id = {s.image_id: s for s in samples}
    split = make_split(samples, reserve_size(sum(s.split == 'train' for s in samples)), config.seed)
    calibration = [by_id[i] for i in split.calib_ids[:20]]
    if len(calibration) < 20:
        raise ValueError('La démonstration exige 20 images de calibration.')
    cases = [by_id[f'bottle/test/{name}'] for name in CASES]

    print('Construction des banques PatchCore et LightShift B2-b…', flush=True)
    extractor = make_extractor(config.backbone, device='cpu')
    train = _cache([by_id[i] for i in split.bank_ids], extractor, REFERENCE, config)
    transform = alignment({k: moments(v) for k, v in train.items()}, None, 'b2b')
    vanilla = _bank(train, None, config)
    adapted = _bank(train, transform, config)
    del train

    output.mkdir(parents=True, exist_ok=True)
    for level, condition in enumerate(CONDITIONS):
        images = _shifted(cases, extractor, condition, config.seed, None)
        cache = _cache(cases + calibration, extractor, condition, config)
        baseline = _predictions(cache, vanilla, None)
        lightshift = _predictions(cache, adapted, transform)
        photos = [
            dict(id=name, im=_encode((image.permute(1, 2, 0) * 255).round().byte().numpy()),
                 mask=_encode(load_mask(case.mask_path).byte().numpy()), pc=pc, ls=ls)
            for name, case, image, pc, ls in zip(CASES, cases, images, baseline, lightshift, strict=True)
        ]
        path = output / f'ombre{level}.json'
        path.write_text(json.dumps(dict(level=level, photos=photos), allow_nan=False), encoding='utf-8')
        print(path, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/demo'))
    export(parser.parse_args(argv).output)


if __name__ == '__main__':
    main()
