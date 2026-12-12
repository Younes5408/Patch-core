from dataclasses import replace

import pandas as pd

from lightshift import journal
from lightshift.config import RunConfig
from lightshift.run import run


def test_b1_matches_vanilla_budget_and_split(toy_root, tmp_path, fake_extractor):
    cfg = RunConfig('b1', str(toy_root), ('toy',), reserve=4, coreset_fraction=0.003, batch_size=2)
    baseline = run(cfg, tmp_path/'baseline', fake_extractor)
    augmented = run(replace(cfg, protocol='sp4'), tmp_path/'augmented', fake_extractor)
    assert journal.summarize(baseline).bank_size.item() == journal.summarize(augmented).bank_size.item()
    a, b = [pd.read_parquet(p/'scores.parquet') for p in (baseline, augmented)]
    assert set(b.method) == {'b1'}
    assert a[['image_id','role','label']].equals(b[['image_id','role','label']])
