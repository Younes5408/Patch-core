from pathlib import Path

import pytest

from lightshift.config import RunConfig, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ALL_CATEGORIES = ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
                  "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper")


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_load_with_defaults(tmp_path):
    cf = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: [bottle, carpet]\n"))
    assert cf == RunConfig("a", "data", ("bottle", "carpet"))
    assert (cf.seed, cf.reserve, cf.coreset_fraction, cf.conditions) == (0, 0, 0.1, "reference")
    assert (cf.backbone, cf.preprocess) == ("wrn50", "none")


def test_single_category_as_string(tmp_path):
    cf = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: bottle\n"))
    assert cf.categories == ("bottle",)


def test_to_dict_round_trips_through_yaml(tmp_path):
    import yaml

    cf = RunConfig("a", "data", ("bottle",), reserve="auto", conditions="test", backbone="dinov2_vits14",
                   preprocess="grayworld_clahe")
    assert load_config(_write(tmp_path, yaml.safe_dump(cf.to_dict()))) == cf
    assert cf.to_dict()["categories"] == ["bottle"]


def test_unknown_and_missing_keys_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="inconnues"):
        load_config(_write(tmp_path, "run_name: a\ndata_root: d\ncategories: [b]\ncoreset: 0.1\n"))
    with pytest.raises(ValueError, match="manquantes"):
        load_config(_write(tmp_path, "run_name: a\n"))
    with pytest.raises(ValueError, match="dictionnaire"):
        load_config(_write(tmp_path, "- a\n- b\n"))


@pytest.mark.parametrize("field,value", [
    ("reserve", -1), ("reserve", "many"), ("reserve", True), ("reserve", 1.5),
    ("coreset_fraction", 0), ("coreset_fraction", 1.5),
    ("batch_size", 0), ("conditions", "train"), ("categories", ()), ("run_name", ""),
    ("backbone", "resnet18"), ("preprocess", "clahe"),
])
def test_invalid_values_are_rejected(field, value):
    kw = dict(run_name="a", data_root="d", categories=("b",))
    kw[field] = value
    with pytest.raises(ValueError):
        RunConfig(**kw)


def test_existing_configs_still_load():
    for nm in ("vanilla_bottle_local.yaml", "vanilla_repro.yaml"):
        assert load_config(CONFIGS / nm).channel_stats is False


def test_pilot_configs():
    va, pl = load_config(CONFIGS / "pilot_validation.yaml"), load_config(CONFIGS / "pilot.yaml")
    assert va.categories == ("bottle", "carpet", "capsule") and va.conditions == "validation"
    assert pl.categories == ALL_CATEGORIES and pl.conditions == "test"
    for cf, nm in ((va, "pilot_validation"), (pl, "pilot")):
        assert cf.run_name == nm and cf.data_root == "data/mvtec_ad"
        assert (cf.seed, cf.reserve, cf.coreset_fraction, cf.batch_size) == (0, "auto", 0.1, 32)
        assert cf.channel_stats is True


def test_sp2b_and_b0_configs_change_one_thing_only():
    va = load_config(CONFIGS / "pilot_validation.yaml").to_dict()
    for nm, key, val in (("sp2b_dinov2.yaml", "backbone", "dinov2_vits14"),
                         ("b0_validation.yaml", "preprocess", "grayworld_clahe")):
        cf = load_config(CONFIGS / nm).to_dict()
        assert cf[key] == val
        df = {k for k in cf if cf[k] != va[k]}
        assert df == {"run_name", key}


def test_pilot_dinov2_config_changes_backbone_only():
    pl = load_config(CONFIGS / "pilot.yaml").to_dict()
    cf = load_config(CONFIGS / "pilot_dinov2.yaml").to_dict()
    assert cf["backbone"] == "dinov2_vits14"
    assert {k for k in cf if cf[k] != pl[k]} == {"run_name", "backbone"}


def test_channel_stats_needs_a_reserve(tmp_path):
    with pytest.raises(ValueError, match="réserve"):
        load_config(_write(tmp_path, "run_name: a\ndata_root: d\ncategories: [x]\nchannel_stats: true\n"))
