"""Lanceur Kaggle hors ligne ; joindre le code SP3, MVTec AD et les poids WRN-50 V1."""
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Activer le GPU dans Kaggle")
    inputs = Path("/kaggle/input")
    config, = inputs.rglob("configs/sp3_wrn.yaml")
    root = config.parent.parent
    bottles, = inputs.rglob("bottle/train/good")
    dataset = bottles.parents[2]
    weights, = inputs.rglob("wide_resnet50_2-95faca4d.pth")
    checkpoints = Path(torch.hub.get_dir(), "checkpoints")
    checkpoints.mkdir(parents=True, exist_ok=True)
    destination = checkpoints / weights.name
    if not destination.exists():
        shutil.copyfile(weights, destination)
    output = Path("/kaggle/working/results/sp3_wrn")
    resume = os.environ.get("RESUME_FROM")
    if resume and not output.exists():
        shutil.copytree(resume, output)
    command = [sys.executable, "-m", "lightshift.run", "--config", str(config),
               "--data-root", str(dataset), "--run-dir", str(output)]
    if not (output / "parts/bottle.json").exists():
        start = time.monotonic()
        subprocess.run([*command, "--only-category", "bottle"], cwd=root, check=True)
        hours = (time.monotonic() - start) * 15 / 3600
        print(f"Projection indicative sur 15 catégories à partir de bottle : {hours:.2f} h", flush=True)
        if hours > 11:
            raise RuntimeError("Projection supérieure à 11 h ; appliquer le repli documenté en section 6.4.")
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
