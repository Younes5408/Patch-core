import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
LAUNCHER, ORACLE = "kaggle_vanilla_repro.ipynb", "kaggle_anomalib_oracle.ipynb"
PILOT = "kaggle_pilot.ipynb"


def _code_cells(name):
    notebook = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize("name", [LAUNCHER, ORACLE, PILOT])
def test_every_code_cell_compiles(name):
    for source in _code_cells(name):
        compile(source, name, "exec")


def test_launcher_keeps_the_token_out_of_the_saved_output():
    cells = _code_cells(LAUNCHER)
    settings = {}
    exec(cells[0].replace('REPO_URL = ""', 'REPO_URL = "https://example.org/depot.git"'), settings)
    # /kaggle/working est enregistré avec le notebook : le clone (et son .git/config) n'y va pas.
    assert not settings["SRC"].startswith("/kaggle/working")
    assert settings["OUT"].startswith("/kaggle/working")
    # L'URL du dépôt distant est remise sans jeton juste après le clone.
    assert '"remote", "set-url", "origin", REPO_URL' in cells[1]


def test_launcher_fails_clearly_when_the_branch_has_no_code():
    assert 'pathlib.Path(SRC, "pyproject.toml").is_file()' in _code_cells(LAUNCHER)[1]


def test_oracle_cross_checks_au_pro():
    source = "\n".join(_code_cells(ORACLE))
    assert "AUPRO(" in source and "evaluator=evaluator" in source


def test_pilot_launcher_targets_the_pilot_config_and_this_repository():
    cells = _code_cells(PILOT)
    settings = {}
    exec(cells[0], settings)
    assert settings["CONFIG"] == "configs/pilot_validation.yaml"
    assert settings["REPO_URL"] == "https://github.com/Younes5408/Patch-core.git"
    assert settings["GITHUB_TOKEN_SECRET"] == "GITHUB_TOKEN"
    assert not settings["SRC"].startswith("/kaggle/working") and settings["OUT"].startswith("/kaggle/working")
    source = "\n".join(cells)
    assert '"remote", "set-url", "origin", REPO_URL' in source and "make_archive" in source


def test_pilot_launcher_can_resume_a_previous_session():
    cells = _code_cells(PILOT)
    settings = {}
    exec(cells[0], settings)
    assert settings["RESUME_FROM"] == ""
    assert "--run-dir" in "\n".join(cells)
