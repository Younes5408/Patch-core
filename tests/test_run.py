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
    v = dict(run_name="toy", data_root=str(toy_root), categories=("toy",), seed=0, reserve=0,
             coreset_fraction=0.1, batch_size=4, conditions="reference",
             output_dir=str(tmp_path / "results"))
    v.update(overrides)
    return RunConfig(**v)


def test_run_writes_the_journal(toy_root, tmp_path, fake_extractor):
    rd = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    for nm in ("config.yaml", "meta.json", "scores.parquet", "pixel_metrics.json"):
        assert (rd / nm).is_file()
    sc = pd.read_parquet(rd / "scores.parquet")
    assert list(sc.columns) == SCORE_COLUMNS
    assert len(sc) == 8 and set(sc["role"]) == {"test"} and set(sc["method"]) == {"vanilla"}
    sm = journal.summarize(rd)
    assert sm.loc[0, "image_auroc"] == pytest.approx(100.0)
    assert sm.loc[0, "pixel_auroc"] > 90  # les masques sont alignés sur les cartes
    assert sm.loc[0, "bank_size"] == int(12 * 28 * 28 * 0.1)


def test_reserve_and_shifted_conditions(toy_root, tmp_path, fake_extractor):
    rd = run(_config(toy_root, tmp_path, reserve="auto", conditions="test"), extractor=fake_extractor)
    sc = pd.read_parquet(rd / "scores.parquet")
    # La réserve de calibration n'entre pas dans la banque : 8 images, pas 12.
    assert set(journal.summarize(rd)["bank_size"]) == {int(8 * 28 * 28 * 0.1)}
    # 12 images d'entraînement : réserve de 4 ; 16 conditions x (4 calibration + 8 test).
    assert len(sc) == 16 * 12 and sc["condition"].nunique() == 16
    cb = sc[sc["role"] == "calib"]
    assert len(cb) == 16 * 4 and set(cb["label"]) == {0}
    assert cb["image_id"].str.contains("/train/").all()
    assert sc[sc["role"] == "test"]["image_id"].str.contains("/test/").all()
    rf = cb[cb["condition"] == "reference"]["score"].mean()
    assert cb[cb["condition"] == "brightness_2"]["score"].mean() > rf


def test_seed_changes_the_calibration_reserve(toy_root, tmp_path, fake_extractor):
    def ids(sd, nm):
        cf = _config(toy_root, tmp_path, reserve="auto", seed=sd)
        sc = pd.read_parquet(run(cf, run_dir=tmp_path / nm, extractor=fake_extractor) / "scores.parquet")
        return set(sc[sc["role"] == "calib"]["image_id"])

    a, b, c = ids(0, "a"), ids(0, "b"), ids(1, "c")
    assert len(a) == 4 and a == b and a != c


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
    cf = _config(toy_root, tmp_path, categories=("toy", "toy2"))
    rd = tmp_path / "resume"
    # Une catégorie coûte 5 appels (3 lots de banque, 2 lots de test) : l'arrêt tombe dans toy2.
    with pytest.raises(RuntimeError, match="interrompue"):
        run(cf, run_dir=rd, extractor=Flaky(fail_after=6))
    assert journal.category_done(rd, "toy") and not journal.category_done(rd, "toy2")
    assert not (rd / "scores.parquet").exists()
    fx = Flaky()
    run(cf, run_dir=rd, extractor=fx)
    assert fx.calls == 5
    sc = pd.read_parquet(rd / "scores.parquet")
    assert set(sc["category"]) == {"toy", "toy2"} and len(sc) == 16


def test_shift_parameters_are_recorded_and_guard_the_resume(toy_root, tmp_path, monkeypatch):
    cf = _config(toy_root, tmp_path, conditions="validation")
    rd = tmp_path / "shifted"
    with pytest.raises(RuntimeError, match="interrompue"):
        run(cf, run_dir=rd, extractor=Flaky(fail_after=0))
    st = yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))
    assert st["resolved_conditions"][0] == ["reference", 0.0]
    assert ["gamma", 1.25] in st["resolved_conditions"] and len(st["resolved_conditions"]) == 11
    monkeypatch.setitem(shifts.VALIDATION_PARAMS, "gamma", (1.3, 2.5))
    with pytest.raises(ValueError, match="Reprise refusée"):
        run(cf, run_dir=rd, extractor=Flaky(fail_after=0))


def test_resuming_with_another_config_is_refused(toy_root, tmp_path, fake_extractor):
    rd = run(_config(toy_root, tmp_path), extractor=fake_extractor)
    with pytest.raises(ValueError, match="Reprise refusée"):
        run(_config(toy_root, tmp_path, seed=1), run_dir=rd, extractor=fake_extractor)


def test_command_line_overrides(toy_root, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("lightshift.run.make_extractor", lambda bb: seen.append(bb) or FakeExtractor())
    cp = tmp_path / "config.yaml"
    cp.write_text("run_name: cli\ndata_root: nowhere\ncategories: [toy]\nbatch_size: 4\n", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--config", str(cp), "--data-root", str(toy_root), "--output-dir", str(out)]) == 0
    ds = list(out.iterdir())
    assert len(ds) == 1 and ds[0].name.startswith("cli_")
    assert (ds[0] / "scores.parquet").is_file()
    assert seen == ["wrn50"]


def test_backbone_from_the_config_builds_the_extractor(toy_root, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("lightshift.run.make_extractor", lambda bb: seen.append(bb) or FakeExtractor())
    rd = run(_config(toy_root, tmp_path, backbone="dinov2_vits14"))
    assert seen == ["dinov2_vits14"]
    assert yaml.safe_load((rd / "config.yaml").read_text(encoding="utf-8"))["backbone"] == "dinov2_vits14"


def test_preprocess_is_recorded_as_method_b0(toy_root, tmp_path, fake_extractor):
    rd = run(_config(toy_root, tmp_path, preprocess="grayworld_clahe"), extractor=fake_extractor)
    sc = pd.read_parquet(rd / "scores.parquet")
    assert set(sc["method"]) == {"b0"}
    assert set(journal.summarize(rd)["method"]) == {"b0"}


def test_pilot_run_writes_channel_stats(toy_root, tmp_path, fake_extractor):
    cf = _config(toy_root, tmp_path, reserve=4, conditions="validation", channel_stats=True)
    st = pd.read_parquet(run(cf, extractor=fake_extractor) / "channel_stats.parquet")
    assert list(st.columns) == journal.STATS_COLUMNS
    assert st["condition"].nunique() == 11 and set(st["category"]) == {"toy"}
    assert set(st["representation"]) == {"layer2", "layer3", "patch"}
    assert len(st) == 11 * (3 + 3 + 1024)


def test_channel_stats_only_see_the_calibration_reserve(toy_root, tmp_path, fake_extractor, monkeypatch):
    import lightshift.run as rm
    seen = []
    real = rm.channel_stats

    def spy(samples, *args, **kwargs):
        seen.extend(s.image_id for s in samples)
        return real(samples, *args, **kwargs)

    monkeypatch.setattr(rm, "channel_stats", spy)
    cf = _config(toy_root, tmp_path, reserve=4, conditions="reference", channel_stats=True)
    sc = pd.read_parquet(run(cf, extractor=fake_extractor) / "scores.parquet")
    cb = set(sc.loc[sc["role"] == "calib", "image_id"])
    assert seen and set(seen) == cb and len(cb) == 4
