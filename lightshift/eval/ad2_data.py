"""Découpage MVTec AD 2 et extraction sélective de l'archive de la campagne SP6."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

ARCHIVE_SHA256 = "c0ded99ef32bfc8e352d52beb44515e5b292b8598cb963aadfa91ca0763505e4"
# Version évaluée en décembre 2026. Par catégorie : normales train, normales validation,
# normales par éclairage public, nombre de variantes shift_i, images par lot privé.
COHORTS = {
    "can": (412, 46, 12, 3, 321),
    "fabric": (387, 43, 11, 3, 314),
    "fruit_jelly": (263, 37, 5, 1, 255),
    "rice": (313, 35, 7, 3, 277),
    "sheet_metal": (137, 19, 4, 3, 142),
    "vial": (291, 41, 5, 4, 276),
    "wallplugs": (293, 33, 10, 3, 232),
    "walnuts": (432, 48, 10, 3, 228),
}
CATEGORIES = tuple(COHORTS)


def public_ids(category: str) -> dict[str, tuple[str, int]]:
    """Identifiants sans extension, éclairages et classes du test public."""
    _, _, good, n_shifts, _ = COHORTS[category]
    lights = ["regular", "overexposed", "underexposed"] + [
        f"shift_{i}" for i in range(1, n_shifts + 1)
    ]
    return {f"test_public/{kind}/{i:03d}_{light}": (light, label)
            for kind, label, n in (("good", 0, good), ("bad", 1, 15))
            for light in lights for i in range(n)}


def expected_paths(category: str, *, private: bool = False) -> set[str]:
    """Chemins relatifs à une catégorie. Aucune image privée n'entre dans le pilote."""
    train, val, _, _, n_private = COHORTS[category]
    paths = {f"{split}/good/{i:03d}_regular.png"
             for split, n in (("train", train), ("validation", val)) for i in range(n)}
    if private:
        paths.update(f"{split}/{i:03d}_{light}.png"
                     for split, light in (("test_private", "regular"), ("test_private_mixed", "mixed"))
                     for i in range(n_private))
    else:
        for key, (_, label) in public_ids(category).items():
            paths.add(f"{key}.png")
            if label:
                paths.add(f"test_public/ground_truth/bad/{Path(key).name}_mask.png")
    return paths


def check_files(folder: Path, *, private: bool = False) -> list[str]:
    required = expected_paths(folder.name, private=private)
    splits = {p.split("/")[0] for p in required}
    found = {f.relative_to(folder).as_posix() for split in splits
             for f in (folder / split).rglob("*.png") if f.is_file()}
    if found != required:
        missing, extra = sorted(required - found), sorted(found - required)
        raise ValueError(f"{folder}: fichiers manquants {missing[:3]}, inattendus {extra[:3]}")
    return sorted(required)


def extract(archive: Path, destination: Path, *, include_private: bool = False) -> None:
    """Vérifier l'archive puis extraire uniquement les PNG spécifiés dans un nouveau dossier."""
    if destination.exists():
        raise FileExistsError(destination)
    allowed = {}
    for category in CATEGORIES:
        paths = expected_paths(category)
        if include_private:
            paths.update(expected_paths(category, private=True))
        for path in paths:
            allowed[f"mvtec_ad_2/{category}/{path}"] = Path(category) / path

    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as raw, TemporaryDirectory(dir=destination.parent) as stage:
        if hashlib.file_digest(raw, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Empreinte SHA-256 de l'archive MVTec AD 2 incorrecte")
        raw.seek(0)
        root = Path(stage) / "mvtec_ad_2"
        with tarfile.open(fileobj=raw, mode="r|gz") as tar:
            for member in tar:
                # Les chemins de sortie proviennent uniquement de la liste prédéfinie.
                relative = allowed.get(member.name.removeprefix("./"))
                if relative is None:
                    continue
                if not member.isfile():
                    raise ValueError(f"Entrée inattendue dans l'archive : {member.name}")
                image = root / relative
                image.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, image.open("xb") as target:
                    shutil.copyfileobj(source, target)
        for category in CATEGORIES:
            check_files(root / category)
            if include_private:
                check_files(root / category, private=True)
        (root / "archive.sha256").write_text(ARCHIVE_SHA256 + "\n", encoding="ascii")
        root.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path, help="Nouveau dossier contenant les huit catégories")
    parser.add_argument("--include-private", action="store_true", help="Extraire également les deux tests privés")
    args = parser.parse_args()
    extract(args.archive, args.destination, include_private=args.include_private)
    print(f"Archive et découpages vérifiés dans {args.destination}")


if __name__ == "__main__":
    main()
