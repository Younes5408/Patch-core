"""Lanceur : une config YAML en entrée, un dossier de run en sortie."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift import journal
from lightshift.config import RunConfig, load_config
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import conditions_for
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.metrics import au_pro, pixel_auroc
from lightshift.features.extractor import Extractor
from lightshift.pipeline import build_bank, channel_stats, score_images

METHOD = "vanilla"


def run_category(config: RunConfig, category: str,
                 extractor) -> tuple[pd.DataFrame, list[dict], pd.DataFrame | None]:
    """Scores, métriques pixel et, si demandé, statistiques de canal d'une catégorie.

    Les statistiques de canal ne voient que la réserve de calibration, jamais le test.
    """
    samples = index_category(config.data_root, category)
    by_id = {s.image_id: s for s in samples}
    n_train = sum(s.split == "train" for s in samples)
    reserve = reserve_size(n_train) if config.reserve == "auto" else config.reserve
    split = make_split(samples, reserve, config.seed)
    bank = build_bank([by_id[i] for i in split.bank_ids], extractor, config.coreset_fraction,
                      config.seed, config.batch_size)
    roles = {"calib": [by_id[i] for i in split.calib_ids], "test": [by_id[i] for i in split.test_ids]}
    rows, pixel, stats = [], [], []
    for condition in conditions_for(config.conditions):
        if config.channel_stats:
            frame = channel_stats(roles["calib"], extractor, condition, config.seed, config.batch_size)
            stats.append(frame.assign(category=category, condition=condition.name)[journal.STATS_COLUMNS])
        for role, items in roles.items():
            scores, maps = score_images(items, bank, extractor, condition, config.seed, config.batch_size)
            rows += [
                {"category": category, "condition": condition.name, "method": METHOD, "seed": config.seed,
                 "image_id": s.image_id, "role": role, "label": s.label, "score": float(score)}
                for s, score in zip(items, scores)
            ]
            if role == "test" and items:
                masks = np.stack([load_mask(s.mask_path).numpy() for s in items])
                pixel.append({
                    "category": category, "condition": condition.name, "method": METHOD,
                    "seed": config.seed, "pixel_auroc": pixel_auroc(maps, masks),
                    "au_pro": au_pro(maps, masks, fpr_limit=0.3), "bank_size": len(bank),
                })
    scores = pd.DataFrame(rows, columns=journal.SCORE_COLUMNS)
    return scores, pixel, (pd.concat(stats, ignore_index=True) if stats else None)


def run(config: RunConfig, run_dir: Path | str | None = None, extractor=None) -> Path:
    """Lance ou reprend un run ; les catégories déjà terminées dans `run_dir` sont ignorées."""
    extractor = extractor or Extractor()
    run_dir = Path(run_dir) if run_dir else journal.new_run_dir(config.output_dir, config.run_name)
    # Les paramètres de décalage réellement appliqués sont consignés avec la config : une reprise
    # est refusée s'ils ont changé entre-temps.
    resolved = [[c.family, c.param] for c in conditions_for(config.conditions)]
    journal.open_run(run_dir, {**config.to_dict(), "resolved_conditions": resolved}, str(extractor.device))
    for category in config.categories:
        if journal.category_done(run_dir, category):
            print(f"[{category}] deja terminee, ignoree")
            continue
        print(f"[{category}] en cours...")
        scores, pixel, stats = run_category(config, category, extractor)
        journal.write_category(run_dir, category, scores, pixel, stats)
    journal.consolidate(run_dir)
    print(journal.summarize(run_dir).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Run ecrit dans {run_dir}")
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lance un run LightShift-PatchCore.")
    parser.add_argument("--config", required=True, help="chemin de la config YAML")
    parser.add_argument("--run-dir", help="dossier de run a creer ou a reprendre")
    parser.add_argument("--data-root", help="remplace data_root de la config")
    parser.add_argument("--output-dir", help="remplace output_dir de la config")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    overrides = {k: v for k, v in (("data_root", args.data_root), ("output_dir", args.output_dir)) if v}
    run(replace(config, **overrides), args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
