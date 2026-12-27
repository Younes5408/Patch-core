"""Pièces cibles dans la banque et B1 + B2-b, sans poids ni GPU."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_toy_category
from lightshift.eval.complements_summary import regenerate
from lightshift.eval.target_bank import add_target, analyze, target_bank, verdict
from test_sp7_complements import ToyExtractor


def test_target_bank_keeps_budget_and_excludes_target_pieces(tmp_path):
    make_toy_category(tmp_path, n_train=250, n_good=3, n_defect=3, size=64)
    out = tmp_path / "out"
    result = target_bank(tmp_path, out, ToyExtractor(), "toy")
    assert len(result) == 16 * 6
    assert result.bank_size.nunique() == 1
    config = json.loads((out / "toy" / "config.json").read_text(encoding="utf-8"))
    scores = pd.read_parquet(out / "toy" / "scores.parquet")
    assert len(config["adaptation_ids"]) == 20
    assert set(config["adaptation_ids"]).isdisjoint(scores.image_id)
    assert result.n_calib.eq(30).all()
    table, _ = regenerate(out, write=False)
    pd.testing.assert_frame_equal(result, table)
    # Six copies suffisent pour contrôler la règle sur 90 couples.
    copies = pd.concat([scores.assign(category=f"toy{i}") for i in range(6)], ignore_index=True)
    decisions, b3 = analyze(copies)
    assert len(decisions) == 3 and set(b3.method) == set(scores.method)
    wide = result[result.family != "reference"].pivot(index="condition", columns="method", values="auroc")
    np.testing.assert_allclose(decisions.delta_auroc[1], (wide.target_add - wide.b2b).mean())


def test_target_vectors_enter_the_bank_when_they_are_far():
    base, target = torch.randn(10, 9, 5), 50 + torch.randn(2, 9, 5)
    bank, share = add_target(base, target, 9, 0)
    assert len(bank) == 9 and 0 < share < 1
    same, _ = add_target(base, target, 9, 0)
    torch.testing.assert_close(bank.bank, same.bank)


@pytest.mark.parametrize("values, expected", [
    ([1, 1, 1, 1, 0, 0], "première préférable"), ([5, 1, 1, -.1, -.1, -.1], "non tranché"),
    ([-1, -1, -1, -1, 0, 0], "seconde préférable"), ([.4] * 6, "non tranché")])
def test_rule(values, expected):
    assert verdict(pd.Series(values, dtype=float)) == expected
