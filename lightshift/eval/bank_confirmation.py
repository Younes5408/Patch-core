"""Consolide les trois comparaisons B1 à budget égal, chacune face au témoin de sa graine."""
import argparse
from pathlib import Path

import pandas as pd

from lightshift.data.mvtec import CATEGORIES
from lightshift.data.shifts import conditions_for


def summarize(results, output=None):
    folders = ["analyse_sp4_wrn_kaggle_v1", "analyse_sp4_wrn_b1_s1", "analyse_sp4_wrn_b1_s2"]
    grid = pd.MultiIndex.from_product([CATEGORIES, [c.name for c in conditions_for("test")]],
                                      names=["category", "condition"]).sort_values()
    frames = []
    for seed, folder in enumerate(folders):
        frame = pd.read_csv(results / folder / "comparaison.csv")
        if not frame.set_index(["category", "condition"]).index.sort_values().equals(grid):
            raise ValueError(f"Comparaison incomplète pour la graine {seed}")
        if not frame.bank_size_vanilla.eq(frame.bank_size_b1).all():
            raise ValueError(f"Budgets différents pour la graine {seed}")
        frames.append(frame.assign(seed=seed))
    combined = pd.concat(frames, ignore_index=True)
    metrics = [col for col in combined if col.startswith("delta_")]
    if combined[metrics].isna().any().any():
        raise ValueError("Mesures manquantes dans la comparaison B1")
    per_seed = combined.groupby(["augmentation", "seed"])[metrics].median()
    out = output if output is not None else results / "analyse_b1_confirmation"
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "comparaisons.csv", index=False)
    per_seed.to_csv(out / "medianes_par_graine.csv")
    per_seed.groupby(level="augmentation").std().to_csv(out / "ecarts_types_entre_graines.csv")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summarize(args.results, args.output)
