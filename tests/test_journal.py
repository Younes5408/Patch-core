import json
import math

import pandas as pd
import pytest

from lightshift import journal
from lightshift.journal import SCORE_COLUMNS

CONFIG = {"run_name": "toy", "seed": 0, "categories": ["toy"]}


def _scores(category="toy"):
    f = pd.DataFrame({
        "category": category, "condition": "reference", "method": "vanilla", "seed": 0,
        "image_id": [f"{category}/test/x/{i:03d}" for i in range(4)],
        "role": "test", "label": [0, 0, 1, 1], "score": [0.1, 0.4, 0.35, 0.8],
    })
    return f[SCORE_COLUMNS]


def _pixel(category="toy", **overrides):
    r = {"category": category, "condition": "reference", "method": "vanilla", "seed": 0,
         "pixel_auroc": 0.9, "au_pro": 0.8, "bank_size": 10}
    r.update(overrides)
    return [r]


def test_new_run_dir_is_created_under_output_dir(tmp_path):
    rd = journal.new_run_dir(tmp_path / "results", "toy")
    assert rd.is_dir() and rd.parent == tmp_path / "results"
    assert rd.name.startswith("toy_")


def test_source_digest_normalizes_line_endings_and_detects_edits(tmp_path):
    package = tmp_path / "lightshift"
    package.mkdir()
    module = package / "example.py"
    module.write_bytes(b"x = 1\n")
    digest = journal.source_sha256(tmp_path)
    module.write_bytes(b"x = 1\r\n")
    assert digest == journal.source_sha256(tmp_path)
    module.write_bytes(b"x = 2\n")
    assert digest != journal.source_sha256(tmp_path)


def test_open_run_writes_config_and_one_session_per_start(tmp_path):
    journal.open_run(tmp_path, CONFIG, "cpu")
    journal.open_run(tmp_path, CONFIG, "cpu")
    mt = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert mt["seed"] == 0 and len(mt["sessions"]) == 2
    ss = mt["sessions"][0]
    assert ss["device"] == "cpu" and "torch" in ss["versions"]
    assert {"created_utc", "git_commit", "git_dirty", "platform"} <= set(ss)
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
    sc = pd.read_parquet(tmp_path / "scores.parquet")
    assert list(sc.columns) == SCORE_COLUMNS and len(sc) == 8
    assert len(json.loads((tmp_path / "pixel_metrics.json").read_text(encoding="utf-8"))) == 2
    sm = journal.summarize(tmp_path)
    assert list(sm["category"]) == ["toy", "toy2"]
    assert sm.loc[0, "image_auroc"] == pytest.approx(75.0)
    assert sm.loc[0, "average_precision"] == pytest.approx(100 * 5 / 6)
    assert sm.loc[0, "pixel_auroc"] == pytest.approx(90.0)
    assert sm.loc[1, "pixel_auroc"] == pytest.approx(70.0)
    assert sm.loc[0, "au_pro"] == pytest.approx(80.0)
    assert sm.loc[0, "bank_size"] == 10


def test_undefined_pixel_metric_is_stored_as_null(tmp_path):
    journal.write_category(tmp_path, "toy", _scores(), _pixel(au_pro=float("nan")))
    assert "NaN" not in (tmp_path / "parts" / "toy.json").read_text(encoding="utf-8")
    journal.consolidate(tmp_path)
    assert math.isnan(journal.summarize(tmp_path).loc[0, "au_pro"])


def test_redoing_a_category_replaces_stale_scores(tmp_path):
    (tmp_path / "parts").mkdir()
    st = _scores()
    st["score"] = 9.0
    st.to_parquet(tmp_path / "parts" / "toy.parquet", index=False)
    journal.write_category(tmp_path, "toy", _scores(), _pixel())
    assert list(pd.read_parquet(tmp_path / "parts" / "toy.parquet")["score"]) == [0.1, 0.4, 0.35, 0.8]


def test_invalid_scores_are_rejected(tmp_path):
    for v in (float("inf"), float("nan")):
        bd = _scores()
        bd.loc[0, "score"] = v
        with pytest.raises(ValueError, match="non finis"):
            journal.write_category(tmp_path, "toy", bd, _pixel())
    with pytest.raises(ValueError, match="Colonnes attendues"):
        journal.write_category(tmp_path, "toy", _scores().drop(columns="role"), _pixel())
    assert not journal.category_done(tmp_path, "toy")


def test_consolidate_needs_a_finished_category(tmp_path):
    with pytest.raises(ValueError, match="Aucune catégorie"):
        journal.consolidate(tmp_path)


def _stats(category="toy", **overrides):
    f = pd.DataFrame({
        "category": category, "condition": ["reference", "reference"], "representation": "layer2",
        "channel": [0, 1], "mean": [0.5, 0.2], "std": [0.1, 0.3],
    })
    for k, v in overrides.items():
        f[k] = v
    return f


def test_channel_stats_are_written_and_consolidated(tmp_path):
    journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"), _stats("a"))
    journal.write_category(tmp_path, "b", _scores("b"), _pixel("b"), _stats("b"))
    journal.consolidate(tmp_path)
    st = pd.read_parquet(tmp_path / "channel_stats.parquet")
    assert list(st.columns) == journal.STATS_COLUMNS
    assert sorted(st["category"].unique()) == ["a", "b"] and len(st) == 4


def test_resume_does_not_duplicate_channel_stats(tmp_path):
    journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"), _stats("a"))
    journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"), _stats("a"))
    journal.consolidate(tmp_path)
    assert len(pd.read_parquet(tmp_path / "channel_stats.parquet")) == 2


def test_run_without_stats_writes_no_stats_file(tmp_path):
    journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"), _stats("a"))
    journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"))
    journal.consolidate(tmp_path)
    assert not (tmp_path / "channel_stats.parquet").exists()


def test_invalid_channel_stats_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"),
                               _stats("a").rename(columns={"std": "sigma"}))
    with pytest.raises(ValueError):
        journal.write_category(tmp_path, "a", _scores("a"), _pixel("a"), _stats("a", std=math.nan))
