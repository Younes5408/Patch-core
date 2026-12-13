"""Comparateur SP6 sur WRN avec adaptation BatchNorm sur vingt normales cibles."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from lightshift.data.mvtec import index_category
from lightshift.data.shifts import conditions_for
from lightshift.data.splits import make_split, reserve_size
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


@torch.inference_mode()
def compare(data_root, category, seed=0):
    samples = index_category(data_root, category)
    by_id = {s.image_id: s for s in samples}
    size = reserve_size(sum(s.split == "train" for s in samples))
    split = make_split(samples, size, seed)
    calibration = [by_id[i] for i in split.calib_ids]
    test = [by_id[i] for i in split.test_ids]
    indices = target_draws(category, calibration, seed)[20, 0]
    target = [calibration[i] for i in indices]
    held_out = [s for i, s in enumerate(calibration) if i not in indices]
    scored = held_out + test
    extractor = Extractor()
    bank = build_bank([by_id[i] for i in split.bank_ids], extractor, 0.1, seed)
    rows = []
    for condition in conditions_for("test"):
        batch = torch.stack(_shifted(target, extractor, condition, seed, None))
        with adapted_batchnorm(extractor, batch):
            scores, _ = score_images(scored, bank, extractor, condition, seed)
        for i, (sample, score) in enumerate(zip(scored, scores, strict=True)):
            rows.append(dict(category=category, condition=condition.name, method="batchnorm",
                             seed=seed, n_target=20, draw=0, image_id=sample.image_id,
                             role="calib" if i < len(held_out) else "test",
                             label=sample.label, score=score))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--category", default="bottle")
    args = parser.parse_args()
    compare(args.data_root, args.category).to_parquet(args.output, index=False)
