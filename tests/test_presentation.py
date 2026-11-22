"""Le notebook de présentation s'exécute de bout en bout sur un petit run de pilote synthétique."""
from pathlib import Path

import pytest
from conftest import FakeExtractor, make_toy_category

nbclient = pytest.importorskip("nbclient")
nbformat = pytest.importorskip("nbformat")

from lightshift.config import RunConfig  # noqa: E402
from lightshift.run import run  # noqa: E402

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "pilote_qr1_qr2.ipynb"


@pytest.fixture(scope="module")
def pilot_run(tmp_path_factory):
    """Un seul petit run de pilote (catégorie jouet, sévérités de validation) pour les deux tests."""
    rt = tmp_path_factory.mktemp("data")
    make_toy_category(rt)
    cf = RunConfig(run_name="pilot_validation", data_root=str(rt), categories=("toy",), seed=0,
                   reserve=4, coreset_fraction=0.1, batch_size=4, conditions="validation",
                   output_dir=str(rt / "results"), channel_stats=True)
    return run(cf, extractor=FakeExtractor()), rt


def _execute(run_dir, data_root, monkeypatch):
    monkeypatch.setenv("PILOT_RUN_DIR", str(run_dir))
    monkeypatch.setenv("PILOT_DATA_ROOT", str(data_root))
    monkeypatch.setenv("PILOT_N_BOOT", "50")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK.parent.parent)}}).execute()
    return "\n".join(
        o.get("text", "") for c in nb.cells if c.cell_type == "code"
        for o in c.get("outputs", []) if o.get("output_type") == "stream"
    )


def test_presentation_runs_end_to_end_without_the_images(pilot_run, monkeypatch):
    rd, rt = pilot_run
    pr = _execute(rd, rt / "absent", monkeypatch)
    assert "Images MVTec introuvables" in pr
    assert "Phase A" in pr and "Aucune image commune" in pr


def test_presentation_shows_examples_when_images_are_present(pilot_run, monkeypatch):
    rd, rt = pilot_run
    assert "Images MVTec introuvables" not in _execute(rd, rt, monkeypatch)
