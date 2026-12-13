import base64
import json
from dataclasses import replace

import numpy as np
import pytest

from demo import export
from lightshift.config import load_config
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, Condition
from lightshift.eval.thresholds import conformal_threshold
from lightshift.pipeline import _shifted


def test_export_gallery(toy_root, fake_extractor, monkeypatch):
    ids = ['broken_large/011', 'broken_small/010', 'contamination/000', 'good/012']
    toy = index_category(toy_root, 'toy')
    normals = [s for s in toy if s.split == 'train']
    # 63 identifiants donnent une réserve de 21 images, dont seules 20 doivent être utilisées.
    train = [replace(normals[i % len(normals)], image_id=f'bottle/train/good/{i:03d}') for i in range(63)]
    test = [s for s in toy if s.split == 'test']
    samples = [replace(s, image_id=f'bottle/test/{name}')
               for name, s in zip(ids, test[:3] + test[-1:], strict=True)]
    monkeypatch.setattr(export, 'index_category', lambda root, category: train + samples)
    config = replace(load_config('configs/sp3_wrn.yaml'), coreset_fraction=0.001)
    monkeypatch.setattr(export, 'load_config', lambda path: config)
    monkeypatch.setattr(export, 'make_extractor', lambda backbone, device: fake_extractor)
    thresholds = []

    def threshold(scores, alpha):
        assert len(scores) == 20 and alpha == 0.1
        thresholds.append(conformal_threshold(scores, alpha))
        return thresholds[-1]

    monkeypatch.setattr(export, 'conformal_threshold', threshold)
    output = toy_root / 'demo'
    export.main(['--output', str(output)])

    assert len(thresholds) == 8
    assert sorted(p.name for p in output.iterdir()) == [f'ombre{i}.json' for i in range(4)]
    for level, amount in enumerate([0, 0.3, 0.5, 0.7]):
        data = json.loads((output / f'ombre{level}.json').read_text(encoding='utf-8'))
        assert set(data) == {'level', 'photos'} and data['level'] == level
        assert [p['id'] for p in data['photos']] == ids
        condition = Condition('shading', amount) if amount else REFERENCE
        images = _shifted(samples, fake_extractor, condition, 0, None)
        for photo, sample, image in zip(data['photos'], samples, images, strict=True):
            assert set(photo) == {'id', 'im', 'mask', 'pc', 'ls'}
            rgb = (image.permute(1, 2, 0) * 255).round().byte().numpy()
            assert base64.b64decode(photo['im']) == rgb.tobytes()
            assert base64.b64decode(photo['mask']) == load_mask(sample.mask_path).byte().numpy().tobytes()
            for index, tag in enumerate(('pc', 'ls')):
                result = photo[tag]
                assert set(result) == {'threshold', 'score', 'map'}
                assert result['threshold'] == thresholds[2 * level + index]
                values = np.frombuffer(base64.b64decode(result['map']), dtype='<u2')
                assert len(values) == 224 * 224
                assert 0 < values.max() / 10_000 <= result['score'] + 0.0001


def test_map_scale_and_endianness():
    raw = base64.b64decode(export._encode_map(np.array([0.0001, 1.23456])))
    assert raw == b'\x01\x00\x3a\x30'


def test_requires_twenty_calibration_images(toy_root, monkeypatch):
    monkeypatch.setattr(export, 'index_category', lambda root, category: index_category(toy_root, 'toy'))
    with pytest.raises(ValueError, match='20'):
        export.main(['--output', str(toy_root / 'demo')])
