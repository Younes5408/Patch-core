"""Entrée Kaggle. Le lanceur joint le code du dépôt et fixe CATEGORY et STEPS."""
import os
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    source = Path(os.environ["LIGHTSHIFT_SOURCE"])
    category = os.environ["CATEGORY"]
    train, = Path("/kaggle/input").rglob(f"{category}/train/good")
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "anomalib[clip]==2.1.0"], check=True)
    # Garder poids et données auxiliaires hors de l'archive de sortie du kernel.
    os.chdir(source)
    subprocess.run([sys.executable, "-m", "lightshift.eval.efficientad", str(train.parents[2]),
                    category, os.environ["STEPS"], f"/kaggle/working/results/{category}"], check=True)
