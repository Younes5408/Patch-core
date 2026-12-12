import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.covariance import ledoit_wolf

from lightshift.adapt.alignment import alignment, moments
from lightshift.config import RunConfig
from lightshift.data import shifts
from lightshift.eval.thresholds import conformal_threshold
from lightshift.eval.sp3 import calibration_table, exchangeability_diagnostic, verdicts
from lightshift.eval.sp3 import _auroc_interval
from lightshift.eval.pilot import bootstrap_ci
from lightshift.eval.metrics import image_auroc
from lightshift.features.extractor import make_extractor
from lightshift.run import run


def test_alignment_and_shrinkage():
    rng = torch.Generator().manual_seed(12)
    x = torch.randn(4, 8, 3, 3, generator=rng, dtype=torch.float64)
    y = 3 * x + 2
    src, tgt = moments(x, True), moments(y, True)
    expected, _ = ledoit_wolf(x.movedim(1, -1).reshape(-1, 8).numpy())
    np.testing.assert_allclose(src.covariance, expected, atol=1e-10)
    for method in ('b2a', 'b2c'):
        transform = alignment({'layer': src}, {'layer': tgt}, method)
        torch.testing.assert_close(transform({'layer': y})['layer'], x, atol=1e-5, rtol=1e-5)
    corrected = alignment({'layer': src}, None, 'b2b')({'layer': y})['layer']
    torch.testing.assert_close(corrected.mean((-2, -1)), src.mean.expand(4, -1))
    torch.testing.assert_close(corrected.std((-2, -1), correction=0), src.image_std.expand(4, -1),
                               rtol=1e-5, atol=1e-5)
    sparse = moments(x[:1, :, :1, :3], True)
    assert torch.linalg.eigvalsh(sparse.covariance).min() > 0


def test_b3_coverage():
    rng = np.random.default_rng(0)
    thresholds = [conformal_threshold(rng.normal(size=20), 0.1) for _ in range(2000)]
    fpr = (rng.normal(size=(2000, 100)) > np.array(thresholds)[:, None]).mean()
    assert 0.1 - 1 / 21 <= fpr <= 0.1


def test_bootstrap_auc_matches_reference_with_ties():
    y = np.array([1,0,1,0,0,1,1,0,1,0])
    s = np.array([2,3,1,2,1,4,2,3,1,2])
    np.testing.assert_allclose(_auroc_interval(s, y), bootstrap_ci(s, y, image_auroc), atol=1e-12)


def test_verdicts_on_paired_grid(monkeypatch):
    from lightshift.data import mvtec
    monkeypatch.setattr(mvtec, 'CATEGORIES', ('toy',))
    monkeypatch.setattr(shifts, 'TEST_PARAMS', {'gamma': (1.5, 2.0)})
    rows, rates = [], []
    for condition in ('reference', 'gamma_1.5', 'gamma_2'):
        for method, n in [('vanilla', 0), ('b2b', 0), ('b2a', 20), ('b2a', 50), ('b2c', 20)]:
            for label in (0, 1):
                rows.append(dict(category='toy', condition=condition, method=method, n_target=n,
                                 draw=0, role='test', seed=0, label=label,
                                 score=-label if method=='vanilla' and condition=='gamma_2' else label))
        rates.append(dict(category='toy', condition=condition, method='vanilla', n_b3=20, alpha=.1, fpr=.1))
    report = verdicts(pd.DataFrame(rows), pd.DataFrame(rates))
    assert report['b2a']['recovery'] == 1 and report['b2a']['pairs'] == 1
    assert report['qr4']['holds'] and report['qr3_b3']['holds']


def test_sp3_entry_point(toy_root, tmp_path, fake_extractor, monkeypatch):
    monkeypatch.setattr(shifts, 'TEST_PARAMS', {'gamma': (2.0,)})
    cf = RunConfig('sp3', str(toy_root), ('toy',), protocol='sp3', reserve=5, conditions='test',
                   coreset_fraction=0.001, batch_size=4)
    directory = run(cf, tmp_path/'results', fake_extractor)
    scores = pd.read_parquet(directory/'scores.parquet')
    audit = json.loads((directory/'toy_draws.json').read_text())
    assert set(scores.method) == {'vanilla','b2a','b2b','b2c'}
    assert set(scores.condition) == {'reference','gamma_2'}
    for item in audit:
        part = scores[(scores.n_target == item['n_target']) & (scores.draw == item['draw'])]
        assert set(item['ids']).isdisjoint(part.image_id)
        assert part[part.role == 'test'].image_id.nunique() == 8
    result = calibration_table(scores, repeats=2)
    too_small = result[result.n_b3 == 1]
    assert len(too_small) and not too_small.defined.any() and too_small.fpr.isna().all()
    diagnostic = exchangeability_diagnostic(scores, repeats=2)
    assert (diagnostic.n_test == 2).all() and not diagnostic.defined.any()


@pytest.mark.slow
def test_real_bottle_cpu(tmp_path, monkeypatch):
    """Mesure de coût réduite et comparaison des scores WRN avec le pipeline du pilote."""
    data = Path('data/mvtec_ad/bottle')
    if not data.is_dir():
        pytest.skip('bottle absent')
    for folder, count in [('train/good', 9), ('test/good', 2), ('test/broken_large', 2),
                          ('ground_truth/broken_large', 2)]:
        dest = tmp_path/'bottle'/folder
        dest.mkdir(parents=True)
        for path in sorted((data/folder).glob('*.png'))[:count]:
            shutil.copyfile(path, dest/path.name)
    monkeypatch.setattr(shifts, 'TEST_PARAMS', {'gamma': (2.0,)})
    cfg = RunConfig('bottle', str(tmp_path), ('bottle',), protocol='sp3', reserve=5,
                    conditions='test', batch_size=2)
    ex = make_extractor('wrn50', device='cpu')
    def reference_scores(config):
        directory = run(config, tmp_path/config.protocol, ex)
        table = pd.read_parquet(directory/'scores.parquet')
        return table[table.method == 'vanilla'].set_index(['condition', 'image_id']).score.sort_index()
    a = reference_scores(cfg)
    b = reference_scores(replace(cfg, protocol='pilot'))
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
