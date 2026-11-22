import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
LAUNCHER, ORACLE = "kaggle_vanilla_repro.ipynb", "kaggle_anomalib_oracle.ipynb"
PILOT = "kaggle_pilot.ipynb"


def _code_cells(name):
    nb = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("name", [LAUNCHER, ORACLE, PILOT])
def test_every_code_cell_compiles(name):
    for src in _code_cells(name):
        compile(src, name, "exec")


def test_launcher_keeps_the_token_out_of_the_saved_output():
    cl = _code_cells(LAUNCHER)
    st = {}
    exec(cl[0].replace('REPO_URL = ""', 'REPO_URL = "https://example.org/depot.git"'), st)
    # /kaggle/working est enregistré avec le notebook : le clone (et son .git/config) n'y va pas.
    assert not st["SRC"].startswith("/kaggle/working")
    assert st["OUT"].startswith("/kaggle/working")
    # L'URL du dépôt distant est remise sans jeton juste après le clone.
    assert '"remote", "set-url", "origin", REPO_URL' in cl[1]


def test_launcher_fails_clearly_when_the_branch_has_no_code():
    assert 'pathlib.Path(SRC, "pyproject.toml").is_file()' in _code_cells(LAUNCHER)[1]


def test_oracle_cross_checks_au_pro():
    src = "\n".join(_code_cells(ORACLE))
    assert "AUPRO(" in src and "evaluator=evaluator" in src


def test_pilot_launcher_targets_the_pilot_config_and_this_repository():
    cl = _code_cells(PILOT)
    st = {}
    exec(cl[0], st)
    assert st["CONFIG"] == "configs/pilot_validation.yaml"
    assert st["REPO_URL"] == "https://github.com/Younes5408/Patch-core.git"
    assert st["GITHUB_TOKEN_SECRET"] == "GITHUB_TOKEN"
    assert not st["SRC"].startswith("/kaggle/working") and st["OUT"].startswith("/kaggle/working")
    src = "\n".join(cl)
    assert '"remote", "set-url", "origin", REPO_URL' in src and "make_archive" in src


def test_pilot_launcher_can_resume_a_previous_session():
    cl = _code_cells(PILOT)
    st = {}
    exec(cl[0], st)
    assert st["RESUME_FROM"] == ""
    assert "--run-dir" in "\n".join(cl)
