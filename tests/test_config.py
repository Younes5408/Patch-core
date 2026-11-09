import pytest

from lightshift.config import RunConfig, load_config


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_with_defaults(tmp_path):
    config = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: [bottle, carpet]\n"))
    assert config == RunConfig("a", "data", ("bottle", "carpet"))
    assert (config.seed, config.reserve, config.coreset_fraction, config.conditions) == (0, 0, 0.1, "reference")


def test_single_category_as_string(tmp_path):
    config = load_config(_write(tmp_path, "run_name: a\ndata_root: data\ncategories: bottle\n"))
    assert config.categories == ("bottle",)


def test_to_dict_round_trips_through_yaml(tmp_path):
    import yaml

    config = RunConfig("a", "data", ("bottle",), reserve="auto", conditions="test")
    path = _write(tmp_path, yaml.safe_dump(config.to_dict()))
    assert load_config(path) == config
    assert config.to_dict()["categories"] == ["bottle"]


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
])
def test_invalid_values_are_rejected(field, value):
    kwargs = dict(run_name="a", data_root="d", categories=("b",))
    kwargs[field] = value
    with pytest.raises(ValueError):
        RunConfig(**kwargs)


from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ALL_CATEGORIES = ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
                  "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper")


def test_existing_configs_still_load():
    for name in ("vanilla_bottle_local.yaml", "vanilla_repro.yaml"):
        assert load_config(CONFIGS / name).channel_stats is False


def test_pilot_configs():
    validation, pilot = load_config(CONFIGS / "pilot_validation.yaml"), load_config(CONFIGS / "pilot.yaml")
    assert validation.categories == ("bottle", "carpet", "capsule") and validation.conditions == "validation"
    assert pilot.categories == ALL_CATEGORIES and pilot.conditions == "test"
    for config, name in ((validation, "pilot_validation"), (pilot, "pilot")):
        assert config.run_name == name and config.data_root == "data/mvtec_ad"
        assert (config.seed, config.reserve, config.coreset_fraction, config.batch_size) == (0, "auto", 0.1, 32)
        assert config.channel_stats is True


def test_channel_stats_needs_a_reserve(tmp_path):
    with pytest.raises(ValueError, match="réserve"):
        load_config(_write(tmp_path, "run_name: a\ndata_root: d\ncategories: [x]\nchannel_stats: true\n"))
