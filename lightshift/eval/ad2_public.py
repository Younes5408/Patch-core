"""SP6 sur MVTec AD 2. Commandes run et summarize décrites dans docs/reproduction-ad2.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import torch

from lightshift.adapt.alignment import alignment, moments
from lightshift.adapt.bank import bank_views
from lightshift.config import RunConfig
from lightshift.data.mvtec import Sample
from lightshift.data.shifts import REFERENCE
from lightshift.eval.ad2_data import ARCHIVE_SHA256, CATEGORIES, check_files, public_ids
from lightshift.eval.metrics import au_pro, f1_at, fpr_at, image_auroc
from lightshift.features.extractor import Extractor
from lightshift.pipeline import build_bank, score_images
from lightshift.sp3 import _bank, _cache

SEED = 0
SIZE = 224
METHODS = ("vanilla", "b1", "b2b")
METRICS = ("image_auroc", "image_fpr", "image_tpr", "pixel_au_pro_005", "pixel_f1")
COUNTS = ("tp", "fp", "tn", "fn")
PROTOCOL = {
    "split": "test_public",
    "seed": SEED,
    "backbone": "wrn50_imagenet1k_v1",
    "image_size": [SIZE, SIZE],
    "resize": "full-frame bilinear",
    "mask_resize": "nonzero box reduction",
    "threshold_fit": "regular-light validation only, mean plus three population standard deviations",
}


def prepare(folder: Path, cache: Path, *, private: bool = False) -> dict[str, list[Sample]]:
    """Recopier les images entières dans un cache neuf, sans recadrage ni accès aux autres lots."""
    splits = {}
    for relative in check_files(folder, private=private):
        path = Path(relative)
        split, kind = path.parts[:2]
        if kind == "ground_truth":
            continue
        if split.startswith("test_private"):
            label, kind = -1, "unknown"
        else:
            label = int(kind == "bad")
        mask = folder / split / "ground_truth" / "bad" / f"{path.stem}_mask.png" if label == 1 else None
        resized = cache / path
        resized.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(folder / path) as image:
            image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR).save(resized)
        sample = Sample(path.with_suffix("").as_posix(), resized, split, label, kind, mask)
        splits.setdefault(split, []).append(sample)
    return splits


def mask_at_input_size(sample: Sample) -> np.ndarray:
    if sample.mask_path is None:
        return np.zeros((SIZE, SIZE), dtype=bool)
    with Image.open(sample.mask_path) as image:
        mask = np.asarray(image.convert("L").resize((SIZE, SIZE), Image.Resampling.BOX)) > 0
    if not mask.any():
        raise ValueError(f"Masque vide après réduction : {sample.mask_path}")
    return mask


def _threshold(values: np.ndarray) -> float:
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Scores de validation absents ou non finis")
    return float(values.mean() + 3 * values.std(ddof=0))


def fit(method: str, extractor, config: RunConfig, train: list[Sample], validation: list[Sample]):
    """Même budget de banque et seuils réglés exclusivement sur la validation saine."""
    if method not in METHODS:
        raise ValueError(f"Méthode inconnue : {method}")
    for part, samples in (("train", train), ("validation", validation)):
        if not samples or any(s.label or s.split != part or not s.image_id.endswith("_regular") for s in samples):
            raise ValueError(f"Attendu : normales en éclairage régulier dans {part}")
    transform = None
    if method == "b2b":
        features = _cache(train, extractor, REFERENCE, config)
        transform = alignment({key: moments(value) for key, value in features.items()}, None, "b2b")
        bank = _bank(features, transform, config)
        del features
    else:
        augment = bank_views(SEED) if method == "b1" else None
        fraction = config.coreset_fraction / 2 if augment else config.coreset_fraction
        bank = build_bank(train, extractor, fraction, SEED, bank_augment=augment)
    scores, maps = score_images(validation, bank, extractor, feature_transform=transform)
    thresholds = {"image": _threshold(scores), "pixel": _threshold(maps), "bank_vectors": len(bank)}
    return bank, transform, thresholds


def _result_name(category):
    return f"mvtec_ad2_{category}_public_pilot"


@torch.inference_mode()
def run_category(data_root: Path, results: Path, category: str, device=None) -> None:
    name = _result_name(category)
    final = results / name
    if final.exists():
        raise FileExistsError(final)
    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results) as tmp:
        splits = prepare(data_root / category, Path(tmp) / "cache")
        test = splits["test_public"]
        lights = np.array([s.path.stem.partition("_")[2] for s in test])
        labels = np.array([s.label for s in test])
        masks = np.stack([mask_at_input_size(s) for s in test])
        extractor = Extractor(device=device)
        extractor.resize = extractor.crop = SIZE
        config = RunConfig(name, str(data_root), (category,), seed=SEED)
        rows, metrics, thresholds = [], [], {}
        for method in METHODS:
            print(f"{category} / {method} sur {extractor.device}", flush=True)
            bank, transform, limits = fit(method, extractor, config, splits["train"], splits["validation"])
            thresholds[method] = limits
            if limits["bank_vectors"] != thresholds["vanilla"]["bank_vectors"]:
                raise ValueError(f"Budgets de banque différents pour {method}")
            scores, maps = score_images(test, bank, extractor, feature_transform=transform)
            del bank
            if not np.isfinite(scores).all() or not np.isfinite(maps).all():
                raise ValueError(f"Scores non finis pour {method}")
            for sample, light, score in zip(test, lights, scores, strict=True):
                rows.append(dict(method=method, lighting=light, image_id=sample.image_id,
                                 label=sample.label, score=score))
            for light in sorted(set(lights)):
                selected = lights == light
                y, s = labels[selected], scores[selected]
                metrics.append(dict(
                    method=method, lighting=light, images=int(selected.sum()), image_auroc=image_auroc(s, y),
                    image_fpr=fpr_at(s, y, limits["image"]), image_tpr=float((s[y == 1] > limits["image"]).mean()),
                    pixel_au_pro_005=au_pro(maps[selected], masks[selected], 0.05),
                    pixel_f1=f1_at(maps[selected].ravel(), masks[selected].ravel(), limits["pixel"]),
                ))

        stage = Path(tmp) / name
        stage.mkdir()
        pd.DataFrame(metrics).to_csv(stage / "comparison.csv", index=False)
        pd.DataFrame(rows).to_parquet(stage / "scores.parquet", index=False)
        receipt = data_root / "archive.sha256"
        verified = receipt.is_file() and receipt.read_text(encoding="ascii").strip() == ARCHIVE_SHA256
        metadata = {"category": category, **PROTOCOL, "archive_checksum_verified": verified,
                    "thresholds": thresholds, "device": str(extractor.device), "torch": str(torch.__version__)}
        (stage / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        category_table(stage, category)
        stage.rename(final)


def category_table(result: Path, category: str) -> list[dict]:
    """Contrôler les scores publiés sans les PNG et recalculer tous les indicateurs image."""
    config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    if config["category"] != category or any(config.get(k) != v for k, v in PROTOCOL.items()):
        raise ValueError(f"Protocole incohérent pour {category}")
    thresholds = config["thresholds"]
    sizes = {v["bank_vectors"] for v in thresholds.values()}
    if set(thresholds) != set(METHODS) or len(sizes) != 1 or min(sizes) <= 0:
        raise ValueError(f"Méthodes ou budgets de banque incorrects pour {category}")
    if not all(np.isfinite([v["image"], v["pixel"]]).all() for v in thresholds.values()):
        raise ValueError(f"Seuils non finis pour {category}")

    expected = public_ids(category)
    scores = pd.read_parquet(result / "scores.parquet")
    metrics = pd.read_csv(result / "comparison.csv").set_index(["method", "lighting"])
    groups = {light for light, _ in expected.values()}
    if not metrics.index.is_unique or set(metrics.index) != {(m, light) for m in METHODS for light in groups}:
        raise ValueError(f"Grille de comparaison incomplète ou répétée pour {category}")
    if not metrics[list(METRICS)].ge(0).all().all() or not metrics[list(METRICS)].le(1).all().all():
        raise ValueError(f"Métrique hors de [0, 1] pour {category}")
    if set(scores.method) != set(METHODS) or not np.isfinite(scores.score).all():
        raise ValueError(f"Scores manquants ou non finis pour {category}")

    output = []
    for method in METHODS:
        subset = scores[scores.method == method]
        found = {s.image_id: (s.lighting, s.label) for s in subset.itertuples()}
        if len(subset) != len(expected) or found != expected:
            raise ValueError(f"Identifiants, classes ou éclairages différents pour {category}/{method}")
        for light, images in subset.groupby("lighting"):
            actual = images.label.to_numpy(dtype=bool)
            flagged = images.score.to_numpy() > thresholds[method]["image"]
            tp, fp, tn, fn = (int(mask.sum()) for mask in
                              (actual & flagged, ~actual & flagged, ~actual & ~flagged, actual & ~flagged))
            recorded = metrics.loc[(method, light)]
            recalculated = [image_auroc(images.score, images.label), fp / (fp + tn), tp / (tp + fn)]
            if recorded.images != len(images) or not np.allclose(
                recorded[list(METRICS[:3])], recalculated, rtol=1e-9, atol=1e-10
            ):
                raise ValueError(f"Scores et métriques incompatibles pour {category}/{method}/{light}")
            output.append(dict(category=category, method=method, lighting=light, images=len(images),
                               **{key: recorded[key] for key in METRICS}, tp=tp, fp=fp, tn=tn, fn=fn))
    return output


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Moyenne par éclairage puis par catégorie. Précision, rappel et FPR groupés par image."""
    rows = []
    for subset, selected in (("regular", table[table.lighting.eq("regular")]),
                             ("shifted", table[table.lighting.ne("regular")]), ("all", table)):
        for method, group in selected.groupby("method"):
            per_category = group.groupby("category")[list(METRICS)].mean()
            tp, fp, tn, fn = group[list(COUNTS)].sum()
            rows.append(dict(subset=subset, method=method, images=int(group.images.sum()),
                             **{f"macro_{key}": value for key, value in per_category.mean().items()},
                             pooled_image_precision=tp / (tp + fp) if tp + fp else np.nan,
                             pooled_image_recall=tp / (tp + fn), pooled_image_fpr=fp / (fp + tn),
                             tp=tp, fp=fp, tn=tn, fn=fn))
    return pd.DataFrame(rows)


def analyze(results: Path, destination: Path) -> pd.DataFrame:
    table = pd.DataFrame([row for category in CATEGORIES
                          for row in category_table(results / _result_name(category), category)])
    summary = summarize(table)
    outputs = {"comparison.csv": table, "summary.csv": summary}
    if destination.exists():
        for name, frame in outputs.items():
            pd.testing.assert_frame_equal(pd.read_csv(destination / name), frame,
                                          check_dtype=False, rtol=1e-9, atol=1e-10)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp) / "tables"
            stage.mkdir()
            for name, frame in outputs.items():
                frame.to_csv(stage / name, index=False)
            stage.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="Construire les banques et évaluer le test public")
    run.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad_2_public"))
    run.add_argument("--results", type=Path, default=Path("results"))
    run.add_argument("--category", choices=CATEGORIES, help="Par défaut, les huit catégories")
    run.add_argument("--device", help="cpu, cuda ou cuda:N. Sélection automatique par défaut")
    analysis = commands.add_parser("summarize", help="Vérifier ou reconstruire les deux tables sur CPU")
    analysis.add_argument("--results", type=Path, default=Path("results"))
    analysis.add_argument("--output", type=Path, help="Par défaut, analyse_mvtec_ad2_public sous --results")
    args = parser.parse_args()
    if args.action == "run":
        for category in (args.category,) if args.category else CATEGORIES:
            run_category(args.data_root, args.results, category, args.device)
    else:
        frame = analyze(args.results, args.output or args.results / "analyse_mvtec_ad2_public")
        print(frame.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
