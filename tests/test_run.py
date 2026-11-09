import pandas as pd
import pytest
import yaml
from conftest import FakeExtractor, make_toy_category

from lightshift import journal
from lightshift.config import RunConfig
from lightshift.data import shifts
from lightshift.journal import SCORE_COLUMNS
from lightshift.run import main, run


def _config(toy_root, tmp_path, **overrides):
    values = dict(run_name="toy", data_root=str(toy_root), categories=("toy",), seed=0, reserve=0,
                  coreset_fraction=0.1, batch_size=4, conditions="reference",
                  output_dir=str(tmp_path / "results"))
    values.update(overrides)
    return RunConfig(**values)


def test_run_writes_the_journal(toy_root, tmp_path, fake_extractor):
    run_dir = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    for name in ("config.yaml", "meta.json", "scores.parquet", "pixel_metrics.json"):
        assert (run_dir / name).is_file()
    scores = pd.read_parquet(run_dir / "scores.parquet")
    assert list(scores.columns) == SCORE_COLUMNS
    assert len(scores) == 8 and set(scores["role"]) == {"test"} and set(scores["method"]) == {"vanilla"}
    summary = journal.summarize(run_dir)
    assert summary.loc[0, "image_auroc"] == pytest.approx(100.0)
    assert summary.loc[0, "pixel_auroc"] > 90  # les masques sont alignés sur les cartes
    assert summary.loc[0, "bank_size"] == int(12 * 28 * 28 * 0.1)


def test_reserve_and_shifted_conditions(toy_root, tmp_path, fake_extractor):
    config = _config(toy_root, tmp_path, reserve="auto", conditions="test")
    run_dir = run(config, extractor=fake_extractor)
    scores = pd.read_parquet(run_dir / "scores.parquet")
    # La réserve de calibration n'entre pas dans la banque : 8 images, pas 12.
    assert set(journal.summarize(run_dir)["bank_size"]) == {int(8 * 28 * 28 * 0.1)}
    # 12 images d'entraînement : réserve de 4 ; 16 conditions x (4 calibration + 8 test).
    assert len(scores) == 16 * 12 and scores["condition"].nunique() == 16
    calib = scores[scores["role"] == "calib"]
    assert len(calib) == 16 * 4 and set(calib["label"]) == {0}
    assert calib["image_id"].str.contains("/train/").all()
    assert scores[scores["role"] == "test"]["image_id"].str.contains("/test/").all()
    reference = calib[calib["condition"] == "reference"]["score"].mean()
    assert calib[calib["condition"] == "brightness_2"]["score"].mean() > reference


def test_seed_changes_the_calibration_reserve(toy_root, tmp_path, fake_extractor):
    def calibration_ids(seed, name):
        config = _config(toy_root, tmp_path, reserve="auto", seed=seed)
        scores = pd.read_parquet(run(config, run_dir=tmp_path / name, extractor=fake_extractor) / "scores.parquet")
        return set(scores[scores["role"] == "calib"]["image_id"])

    first, again, other = calibration_ids(0, "a"), calibration_ids(0, "b"), calibration_ids(1, "c")
    assert len(first) == 4 and first == again and first != other


class Flaky(FakeExtractor):
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def __call__(self, images):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("session interrompue")
        return super().__call__(images)


def test_interrupted_run_resumes_without_redoing_finished_categories(toy_root, tmp_path):
    make_toy_category(toy_root, category="toy2", seed=1)
    config = _config(toy_root, tmp_path, categories=("toy", "toy2"))
    run_dir = tmp_path / "resume"
    # Une catégorie coûte 5 appels (3 lots de banque, 2 lots de test) : l'arrêt tombe dans toy2.
    with pytest.raises(RuntimeError, match="interrompue"):
        run(config, run_dir=run_dir, extractor=Flaky(fail_after=6))
    assert journal.category_done(run_dir, "toy") and not journal.category_done(run_dir, "toy2")
    assert not (run_dir / "scores.parquet").exists()
    second = Flaky()
    run(config, run_dir=run_dir, extractor=second)
    assert second.calls == 5
    scores = pd.read_parquet(run_dir / "scores.parquet")
    assert set(scores["category"]) == {"toy", "toy2"} and len(scores) == 16


def test_shift_parameters_are_recorded_and_guard_the_resume(toy_root, tmp_path, monkeypatch):
    config = _config(toy_root, tmp_path, conditions="validation")
    run_dir = tmp_path / "shifted"
    with pytest.raises(RuntimeError, match="interrompue"):
        run(config, run_dir=run_dir, extractor=Flaky(fail_after=0))
    stored = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert stored["resolved_conditions"][0] == ["reference", 0.0]
    assert ["gamma", 1.25] in stored["resolved_conditions"] and len(stored["resolved_conditions"]) == 11
    monkeypatch.setitem(shifts.VALIDATION_PARAMS, "gamma", (1.3, 2.5))
    with pytest.raises(ValueError, match="Reprise refusée"):
        run(config, run_dir=run_dir, extractor=Flaky(fail_after=0))


def test_resuming_with_another_config_is_refused(toy_root, tmp_path, fake_extractor):
    run_dir = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    with pytest.raises(ValueError, match="Reprise refusée"):
        run(_config(toy_root, tmp_path, seed=1), run_dir=run_dir, extractor=fake_extractor)


def test_command_line_overrides(toy_root, tmp_path, monkeypatch):
    monkeypatch.setattr("lightshift.run.Extractor", FakeExtractor)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "run_name: cli\ndata_root: nowhere\ncategories: [toy]\nbatch_size: 4\n", encoding="utf-8"
    )
    out = tmp_path / "out"
    assert main(["--config", str(config_path), "--data-root", str(toy_root), "--output-dir", str(out)]) == 0
    run_dirs = list(out.iterdir())
    assert len(run_dirs) == 1 and run_dirs[0].name.startswith("cli_")
    assert (run_dirs[0] / "scores.parquet").is_file()


def test_pilot_run_writes_channel_stats(toy_root, tmp_path, fake_extractor):
    config = _config(toy_root, tmp_path, reserve=4, conditions="validation", channel_stats=True)
    run_dir = run(config, extractor=fake_extractor)
    stats = pd.read_parquet(run_dir / "channel_stats.parquet")
    assert list(stats.columns) == journal.STATS_COLUMNS
    assert stats["condition"].nunique() == 11 and set(stats["category"]) == {"toy"}
    assert set(stats["representation"]) == {"layer2", "layer3", "patch"}
    assert len(stats) == 11 * (3 + 3 + 1024)


def test_channel_stats_only_see_the_calibration_reserve(toy_root, tmp_path, fake_extractor, monkeypatch):
    import lightshift.run as run_module
    seen = []
    real = run_module.channel_stats

    def spy(samples, *args, **kwargs):
        seen.extend(s.image_id for s in samples)
        return real(samples, *args, **kwargs)

    monkeypatch.setattr(run_module, "channel_stats", spy)
    config = _config(toy_root, tmp_path, reserve=4, conditions="reference", channel_stats=True)
    run_dir = run(config, extractor=fake_extractor)
    scores = pd.read_parquet(run_dir / "scores.parquet")
    calib = set(scores.loc[scores["role"] == "calib", "image_id"])
    assert seen and set(seen) == calib and len(calib) == 4
