"""Mesure QR5 en bout de chaîne sur bottle, à budget de banque égal et à lot unitaire."""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from lightshift.adapt.alignment import alignment, moments
from lightshift.adapt.bank import bank_views
from lightshift.config import RunConfig
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import REFERENCE, Condition
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.thresholds import conformal_threshold
from lightshift.features.extractor import Extractor
from lightshift.pipeline import build_bank, score_images
from lightshift.sp3 import _cache, _bank


@torch.inference_mode()
def measure(root, output, *, alignments=False):
    cat = "bottle"
    samples = index_category(root, cat)
    ids = {s.image_id: s for s in samples}
    split = make_split(samples, reserve_size(sum(s.split == "train" for s in samples)), 0)
    train = [ids[i] for i in split.bank_ids]
    calib = [ids[i] for i in split.calib_ids[:20]]
    test = [ids[i] for i in split.test_ids]
    ext = Extractor()
    cfg = RunConfig(run_name="cost", data_root=str(root), categories=(cat,), seed=0)
    condition = Condition("brightness", 1.5)

    def clock():
        if ext.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    banks, transforms, setup, thresholds, calibration = {}, {}, {}, {}, {}
    adaptation = {}
    for method in ("vanilla", "b1", "b2b"):
        start = clock()
        transforms[method] = None
        if method == "b2b":
            features = _cache(train, ext, REFERENCE, cfg)
            transforms[method] = alignment({k: moments(v) for k, v in features.items()}, None, "b2b")
            banks[method] = _bank(features, transforms[method], cfg)
            del features
        else:
            banks[method] = build_bank(train, ext, .05 if method == "b1" else .1, 0,
                                       bank_augment=bank_views(0) if method == "b1" else None)
        setup[method] = clock() - start
        for b3 in (False, True):
            start = clock()
            sc, _ = score_images(calib, banks[method], ext, condition if b3 else REFERENCE,
                                 feature_transform=transforms[method])
            thresholds[method, b3] = conformal_threshold(sc, .1)
            calibration[method, b3] = clock() - start

    if len({len(b) for b in banks.values()}) != 1:
        raise ValueError("Budgets de banque différents")
    arms = [("vanilla", False), ("b1", False), ("b2b", False), ("vanilla", True), ("b2b", True)]
    if alignments:
        # Les deux variantes réutilisent la banque et le seuil source de vanilla.
        # Les 20 normales de la cible sont distinctes des 20 normales de calibration.
        target = [ids[i] for i in split.calib_ids[20:40]]
        if len(target) != 20:
            raise ValueError("Réserve insuffisante pour mesurer B2-a et B2-c")
        for method in ("b2a", "b2c"):
            start = clock()
            source = {k: moments(v, covariance=method == "b2c")
                      for k, v in _cache(train, ext, REFERENCE, cfg).items()}
            setup[method] = setup["vanilla"] + clock() - start
            start = clock()
            target_stats = {k: moments(v, covariance=method == "b2c")
                            for k, v in _cache(target, ext, condition, cfg).items()}
            transforms[method] = alignment(source, target_stats, method)
            adaptation[method] = clock() - start
            banks[method] = banks["vanilla"]
            thresholds[method, False] = thresholds["vanilla", False]
            calibration[method, False] = calibration["vanilla", False]
            arms.append((method, False))
    rows = []
    rng = np.random.default_rng(0)
    for image in [test[0], *[test[i] for i in rng.permutation(len(test))]]:
        for i in rng.permutation(len(arms)):
            method, b3 = arms[i]
            start = clock()
            sc, _ = score_images([image], banks[method], ext, condition, feature_transform=transforms[method])
            decision = bool(sc[0] > thresholds[method, b3])
            elapsed = clock() - start
            bank = banks[method].bank
            rows.append(dict(method=method, b3=b3, image_id=image.image_id, decision=decision,
                             latency_ms=1000*elapsed, build_s=setup[method], calib_s=calibration[method,b3],
                             vectors=len(bank), bank_bytes=bank.numel()*bank.element_size(),
                             device=str(ext.device), hardware=(torch.cuda.get_device_name() if ext.device.type=="cuda"
                             else platform.processor()), threads=torch.get_num_threads(), torch=str(torch.__version__)))
    frame = pd.DataFrame(rows[len(arms):])
    if alignments:
        frame["adaptation_s"] = frame.method.map(adaptation).fillna(0.)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "latences.csv", index=False)
    summarize(frame).to_csv(output / "resume.csv", index=False)


def summarize(frame):
    """Surcoût médian apparié par image et IC percentile descriptif du banc de mesure."""
    paired = frame.pivot(index="image_id", columns=["method", "b3"], values="latency_ms")
    if paired.isna().any().any():
        raise ValueError("Mesures de latence incomplètes")
    baseline = paired["vanilla", False].to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(baseline), size=(1000, len(baseline)))
    rows = []
    for (method, b3), group in frame.groupby(["method", "b3"]):
        latency = paired[method, b3].to_numpy()
        change = 100*(latency/baseline - 1)
        low, high = np.percentile(np.median(change[draws], axis=1), [2.5, 97.5])
        row = group.iloc[0]
        rows.append(dict(method=method, b3=b3, images=len(group), median_ms=np.median(latency),
                         p95_ms=np.percentile(latency, 95), surcout_pct=np.median(change),
                         ic95_bas=low, ic95_haut=high, construction_s=row.build_s,
                         calibration_s=row.calib_s, vecteurs=row.vectors, octets_banque=row.bank_bytes))
    result = pd.DataFrame(rows)
    if "adaptation_s" in frame:
        result["adaptation_s"] = result.method.map(frame.groupby("method").adaptation_s.first())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alignments", action="store_true", help="Mesurer aussi B2-a et B2-c")
    args = parser.parse_args()
    measure(args.data_root, args.output, alignments=args.alignments)
