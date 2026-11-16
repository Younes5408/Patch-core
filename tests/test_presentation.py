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
    root = tmp_path_factory.mktemp("data")
    make_toy_category(root)
    config = RunConfig(run_name="pilot_validation", data_root=str(root), categories=("toy",), seed=0,
                       reserve=4, coreset_fraction=0.1, batch_size=4, conditions="validation",
                       output_dir=str(root / "results"), channel_stats=True)
    return run(config, extractor=FakeExtractor()), root


def _execute(run_dir, data_root, monkeypatch):
    monkeypatch.setenv("PILOT_RUN_DIR", str(run_dir))
    monkeypatch.setenv("PILOT_DATA_ROOT", str(data_root))
    monkeypatch.setenv("PILOT_N_BOOT", "50")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(notebook, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(NOTEBOOK.parent.parent)}})
    client.execute()
    return "\n".join(
        output.get("text", "") for cell in notebook.cells if cell.cell_type == "code"
        for output in cell.get("outputs", []) if output.get("output_type") == "stream"
    )


def test_presentation_runs_end_to_end_without_the_images(pilot_run, monkeypatch):
    run_dir, root = pilot_run
    printed = _execute(run_dir, root / "absent", monkeypatch)
    assert "Images MVTec introuvables" in printed
    assert "Phase A" in printed and "Aucune image commune" in printed


def test_presentation_shows_examples_when_images_are_present(pilot_run, monkeypatch):
    run_dir, root = pilot_run
    printed = _execute(run_dir, root, monkeypatch)
    assert "Images MVTec introuvables" not in printed
