"""Comparateur SP6 sur WRN avec adaptation BatchNorm sur vingt normales cibles."""
import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn

from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, conditions_for
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.sp5 import DINO_CATEGORIES
from lightshift.features.extractor import Extractor
from lightshift.pipeline import _shifted, build_bank, score_images
from lightshift.sp3 import target_draws


@contextmanager
def adapted_batchnorm(extractor, images):
    """Estime les statistiques sur un seul lot cible puis restaure les statistiques source."""
    saved = []
    try:
        for bn in extractor.model.modules():
            if isinstance(bn, nn.BatchNorm2d):
                saved.append((bn, bn.running_mean.clone(), bn.running_var.clone(),
                              bn.num_batches_tracked.clone(), bn.momentum, bn.training))
                bn.train()
                bn.momentum = 1.0
        if not saved:
            raise ValueError("Le comparateur requiert un extracteur avec BatchNorm2d")
        with torch.no_grad():
            extractor(images)
        for bn, *_ in saved:
            bn.eval()
        yield
    finally:
        for bn, mean, variance, batches, momentum, training in saved:
            bn.running_mean.copy_(mean)
            bn.running_var.copy_(variance)
            bn.num_batches_tracked.copy_(batches)
            bn.momentum = momentum
            bn.train(training)


def cohort(data_root, category, seed):
    samples = index_category(data_root, category)
    by_id = {s.image_id: s for s in samples}
    size = reserve_size(sum(s.split == "train" for s in samples))
    split = make_split(samples, size, seed)
    calibration = [by_id[i] for i in split.calib_ids]
    test = [by_id[i] for i in split.test_ids]
    indices = target_draws(category, calibration, seed)[20, 0]
    target = [calibration[i] for i in indices]
    held_out = [s for i, s in enumerate(calibration) if i not in indices]
    return [by_id[i] for i in split.bank_ids], target, held_out, test


@torch.inference_mode()
def run(data_root, category, seed, matched):
    bank_samples, target, held_out, test = cohort(data_root, category, seed)
    scored = held_out + test
    extractor = Extractor()
    if matched:
        # Les mêmes 20 identifiants sont observés sous chaque éclairage.
        source = torch.stack(_shifted(target, extractor, REFERENCE, seed, None))
        with adapted_batchnorm(extractor, source):
            bank = build_bank(bank_samples, extractor, 0.1, seed)
    else:
        bank = build_bank(bank_samples, extractor, 0.1, seed)
    rows = []
    for condition in conditions_for("test"):
        if matched:
            print(category, condition.name, flush=True)
        batch = torch.stack(_shifted(target, extractor, condition, seed, None))
        with adapted_batchnorm(extractor, batch):
            scores, _ = score_images(scored, bank, extractor, condition, seed)
        for i, (sample, score) in enumerate(zip(scored, scores, strict=True)):
            rows.append(dict(category=category, condition=condition.name,
                             method="batchnorm_matched" if matched else "batchnorm",
                             seed=seed, n_target=20, draw=0, image_id=sample.image_id,
                             role="calib" if i < len(held_out) else "test",
                             label=sample.label, score=score))
    scores = pd.DataFrame(rows)
    if not np.isfinite(scores.score).all():
        raise ValueError("Scores non finis")
    config = dict(category=category, seed=seed, method=scores.method.iloc[0],
                  source_bn="reference" if matched else "imagenet", n_target=20, draw=0,
                  backbone="wide_resnet50_2_IMAGENET1K_V1", coreset_fraction=0.1,
                  bank_vectors=len(bank), bank_ids=[s.image_id for s in bank_samples],
                  adaptation_ids=[s.image_id for s in target],
                  threshold_ids=[s.image_id for s in held_out],
                  torch=str(torch.__version__), device=str(extractor.device),
                  hardware=torch.cuda.get_device_name(extractor.device)
                  if extractor.device.type == "cuda" else "cpu",
                  module_sha256=hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    return scores, config


def compare(data_root, category, seed=0):
    """Comparateur historique avec banque ImageNet, conservé pour réplication."""
    return run(data_root, category, seed, matched=False)[0]


def matched_campaign(data_root, output, categories):
    output.mkdir(parents=True, exist_ok=True)
    for category in categories:
        directory = output / category
        if directory.exists():
            if not all((directory / name).is_file() for name in ("scores.parquet", "config.json")):
                raise ValueError(f"Sortie partielle dans {directory}")
            print(f"{category} déjà calculée, conservée pour vérification", flush=True)
            continue
        print(f"{category} construction de la banque", flush=True)
        scores, config = run(data_root, category, 0, matched=True)
        staging = output / f".{category}-{uuid4().hex}"
        staging.mkdir()
        scores.to_parquet(staging / "scores.parquet", index=False)
        (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        staging.rename(directory)
        print(f"{category} {len(scores)} scores dans {directory}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--category")
    parser.add_argument("--matched", action="store_true",
                        help="Banque adaptée à la source, sortie par catégorie dans un répertoire")
    args = parser.parse_args()
    if args.matched:
        if args.category and args.category not in DINO_CATEGORIES:
            parser.error("Catégorie hors du périmètre SP6")
        matched_campaign(args.data_root, args.output, [args.category] if args.category else DINO_CATEGORIES)
    else:
        compare(args.data_root, args.category or "bottle").to_parquet(args.output, index=False)
