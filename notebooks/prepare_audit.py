"""Crée des notebooks Kaggle autonomes à partir du code source, sans données ni jeton."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
WRN = "wide_resnet50_2-95faca4d.pth"
WRN_SHA = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
JOBS = {
    "ablation": "MVTec AD • Couches, coreset et B1 sur les quatre catégories restantes",
    "target_bank": "MVTec AD • Pièces cibles dans la banque et B1 + B2-b, règle du 26 décembre 2026",
    "efficientad": "MVTec AD • Réplication indépendante des sorties EfficientAD-S sur bottle",
    "ad2": "MVTec AD 2 • Préparation privée des cartes de la référence WRN, sans soumission",
}
SETUP = '''
import hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
import torch

inputs, working = Path("/kaggle/input"), Path("/kaggle/working")
if not (inputs.is_dir() and working.is_dir() and os.getenv("KAGGLE_KERNEL_RUN_TYPE")):
    raise RuntimeError("Ce notebook doit être lancé sur Kaggle.")
if not torch.cuda.is_available():
    raise RuntimeError("Activer un accélérateur GPU dans les paramètres Kaggle.")
source = Path(tempfile.mkdtemp(prefix="lightshift-", dir="/tmp"))
output = working / ("audit-" + job)
if output.exists():
    raise FileExistsError("Conserver les résultats précédents et repartir d'une session vierge.")

def unique(pattern):
    matches = sorted(inputs.rglob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Une seule entrée {pattern} attendue sous /kaggle/input, trouvé {len(matches)}.")
    return matches[0]

def execute(module, *args):
    subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=source, check=True)

if job != "efficientad":
    filename = "wide_resnet50_2-95faca4d.pth"
    weights = list(inputs.rglob(filename))
    if len(weights) > 1:
        raise ValueError("Plusieurs poids WRN joints. Ne conserver qu'une copie.")
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if weights:
        shutil.copyfile(weights[0], checkpoint)
    elif not checkpoint.exists():
        torch.hub.download_url_to_file("https://download.pytorch.org/models/" + filename, str(checkpoint))
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_weights:
        raise ValueError("Empreinte des poids WRN incorrecte.")
print(job, torch.cuda.get_device_name(), torch.__version__)
'''
TASKS = {
    "ablation": '''
categories = ["carpet", "cable", "leather", "wood"]
data = unique("carpet/train/good").parents[2]
for cat in categories:
    for part in ("train/good", "test/good", "ground_truth"):
        if not (data / cat / part).is_dir():
            raise FileNotFoundError(data / cat / part)
execute("lightshift.eval.complements", data, output, "--device", "cuda",
        "--severity2-only", "--seed", "0", "--batch-size", "4", "--categories", *categories)
folder = output / "ablation_severity2_s0"
execute("lightshift.eval.complements_summary", folder)
import pandas as pd
table = pd.read_csv(folder / "comparison.csv")
if table.groupby("category").size().to_dict() != dict.fromkeys(categories, 72):
    raise ValueError("Les quatre catégories doivent fournir 288 comparaisons.")
''',
    "target_bank": '''
categories = ["bottle", "carpet", "capsule", "cable", "leather", "wood"]
data = unique("carpet/train/good").parents[2]
execute("lightshift.eval.complements", data, output, "--device", "cuda", "--target-bank",
        "--seed", "0", "--batch-size", "4", "--categories", *categories)
folder = output / "target_bank_s0"
execute("lightshift.eval.complements_summary", folder)
execute("lightshift.eval.target_bank", folder)
''',
    "efficientad": '''
data = unique("bottle/train/good").parents[2]
execute("pip", "install", "--quiet", "anomalib[clip]==2.1.0", "lightning")
execute("lightshift.eval.efficientad", data, "bottle", 70000, output,
        "--maps-dir", output / "maps", "--weights-out", output / "calibrated.pt")
execute("lightshift.eval.efficientad_diagnostic", output, "--images", data)
''',
    "ad2": '''
data = unique("can/test_private_mixed").parents[1]
execute("pip", "install", "--quiet", "tifffile")
method = "vanilla"
maps = output / method
execute("lightshift.eval.ad2_private", "--device", "cuda", "--method", method,
        "--data-root", data, "--output", maps)
for suffix in ("*.tiff", "*.png"):
    if len(list(maps.rglob(suffix))) != 4090:
        raise ValueError("Export privé incomplet.")
print("Vérifier ce dossier avec l'utilitaire officiel MVTec avant toute soumission.")
''',
}
INSTRUCTIONS = {
    "ablation": "Joindre MVTec AD avec carpet, cable, leather et wood. Joindre le poids WRN officiel ou activer Internet. La sortie est limitée aux quatre nouvelles catégories. Graine 0 et sévérité 2.",
    "target_bank": "Joindre MVTec AD avec bottle, carpet, capsule, cable, leather et wood. Joindre le poids WRN officiel ou activer Internet. Graine 0, 15 conditions de test et référence.",
    "efficientad": "Joindre bottle de MVTec AD et activer Internet. Cette exécution entraîne un nouveau modèle pendant 70 000 étapes. Conserver les sorties privées, y compris les poids et la planche. Les scores historiques restent inchangés.",
    "ad2": "Utiliser uniquement une source privée autorisée déjà disponible sur Kaggle, avec les huit catégories extraites de MVTec AD 2, les deux tests privés et la validation. Activer Internet pour tifffile. Aucun envoi au serveur MVTec.",
}


def bundle():
    """Liste blanche et métadonnées ZIP fixes pour rendre le paquet reproductible."""
    buffer = io.BytesIO()
    files = [ROOT / "LICENSE", *sorted((ROOT / "lightshift").rglob("*.py"))]
    with ZipFile(buffer, "w") as archive:
        for path in files:
            info = ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"), compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def notebook(job, package):
    digest = hashlib.sha256(package).hexdigest()
    setup = f'job = {job!r}\nexpected_weights = {WRN_SHA!r}\n' + SETUP
    install = f'''import base64, io, zipfile
code_hash = "{digest}"
payload = base64.b64decode("{base64.b64encode(package).decode()}")
if hashlib.sha256(payload).hexdigest() != code_hash:
    raise ValueError("Code incomplet")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(source)
'''
    finish = '''
manifest = {"job": job, "source_sha256": code_hash, "torch": str(torch.__version__),
            "python": sys.version, "gpu": torch.cuda.get_device_name(),
            "wrn_sha256": expected_weights if job != "efficientad" else None,
            "files": {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted(output.rglob("*")) if p.is_file()}}
(output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Contrôles terminés", output)
'''
    intro = "# " + JOBS[job] + "\n\nNotebook privé avec GPU. " + INSTRUCTIONS[job]
    cells = [dict(cell_type="markdown", metadata={}, source=intro.splitlines(True))]
    for src in (setup, install, TASKS[job], finish):
        compile(src, job, "exec")
        cells.append(dict(cell_type="code", metadata={}, source=src.splitlines(True),
                          execution_count=None, outputs=[]))
    return dict(nbformat=4, nbformat_minor=4, cells=cells,
                metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    package = bundle()
    for job in JOBS:
        target = args.destination / f"lightshift-{job}.ipynb"
        target.write_text(json.dumps(notebook(job, package), ensure_ascii=False, indent=1), encoding="utf-8")
        print(target)
    print("SHA-256 du code", hashlib.sha256(package).hexdigest())


if __name__ == "__main__":
    main()
