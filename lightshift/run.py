"""Lanceur : une config YAML en entrée, un dossier de run en sortie."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from lightshift import journal
from lightshift.adapt.photometric import get_preprocess
from lightshift.config import RunConfig, load_config
from lightshift.data.loading import load_mask
from lightshift.data.mvtec import index_category
from lightshift.data.shifts import conditions_for
from lightshift.data.splits import make_split, reserve_size
from lightshift.eval.metrics import au_pro, pixel_auroc
from lightshift.features.extractor import make_extractor
from lightshift.pipeline import build_bank, channel_stats, score_images

METHOD = "vanilla"
METHODS = {"none": METHOD, "grayworld_clahe": "b0"}


def run_category(config: RunConfig, category: str,
                 extractor) -> tuple[pd.DataFrame, list[dict], pd.DataFrame | None]:
    """Scores, métriques pixel et, si demandé, statistiques de canal d'une catégorie.

    Les statistiques de canal ne voient que la réserve de calibration, jamais le test.
    """
    sm = index_category(config.data_root, category)
    by = {s.image_id: s for s in sm}
    nt = sum(s.split == "train" for s in sm)
    rs = reserve_size(nt) if config.reserve == "auto" else config.reserve
    sp = make_split(sm, rs, config.seed)
    pp = get_preprocess(config.preprocess)
    mt = METHODS[config.preprocess]
    bk = build_bank([by[i] for i in sp.bank_ids], extractor, config.coreset_fraction,
                    config.seed, config.batch_size, preprocess=pp)
    rl = {"calib": [by[i] for i in sp.calib_ids], "test": [by[i] for i in sp.test_ids]}
    rw, px, st = [], [], []
    for cd in conditions_for(config.conditions):
        if config.channel_stats:
            fr = channel_stats(rl["calib"], extractor, cd, config.seed, config.batch_size, preprocess=pp)
            st.append(fr.assign(category=category, condition=cd.name)[journal.STATS_COLUMNS])
        for r, it in rl.items():
            sc, mp = score_images(it, bk, extractor, cd, config.seed, config.batch_size, preprocess=pp)
            rw += [
                {"category": category, "condition": cd.name, "method": mt, "seed": config.seed,
                 "image_id": s.image_id, "role": r, "label": s.label, "score": float(v)}
                for s, v in zip(it, sc)
            ]
            if r == "test" and it:
                mk = np.stack([load_mask(s.mask_path).numpy() for s in it])
                px.append({
                    "category": category, "condition": cd.name, "method": mt,
                    "seed": config.seed, "pixel_auroc": pixel_auroc(mp, mk),
                    "au_pro": au_pro(mp, mk, fpr_limit=0.3), "bank_size": len(bk),
                })
    return (pd.DataFrame(rw, columns=journal.SCORE_COLUMNS), px,
            pd.concat(st, ignore_index=True) if st else None)


def run(config: RunConfig, run_dir: Path | str | None = None, extractor=None) -> Path:
    """Lance ou reprend un run ; les catégories déjà terminées dans `run_dir` sont ignorées."""
    ex = extractor or make_extractor(config.backbone)
    rd = Path(run_dir) if run_dir else journal.new_run_dir(config.output_dir, config.run_name)
    # Les paramètres de décalage réellement appliqués sont consignés avec la config : une reprise
    # est refusée s'ils ont changé entre-temps.
    rc = [[c.family, c.param] for c in conditions_for(config.conditions)]
    journal.open_run(rd, {**config.to_dict(), "resolved_conditions": rc}, str(ex.device))
    for cat in config.categories:
        if journal.category_done(rd, cat):
            print(f"[{cat}] deja terminee, ignoree")
            continue
        print(f"[{cat}] en cours...")
        sc, px, st = run_category(config, cat, ex)
        journal.write_category(rd, cat, sc, px, st)
    journal.consolidate(rd)
    print(journal.summarize(rd).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Run ecrit dans {rd}")
    return rd


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lance un run LightShift-PatchCore.")
    ap.add_argument("--config", required=True, help="chemin de la config YAML")
    ap.add_argument("--run-dir", help="dossier de run a creer ou a reprendre")
    ap.add_argument("--data-root", help="remplace data_root de la config")
    ap.add_argument("--output-dir", help="remplace output_dir de la config")
    a = ap.parse_args(argv)
    cf = load_config(a.config)
    ov = {k: v for k, v in (("data_root", a.data_root), ("output_dir", a.output_dir)) if v}
    run(replace(cf, **ov), a.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
