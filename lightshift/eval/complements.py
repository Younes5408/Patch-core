"""Lanceur des expériences complémentaires, une sortie distincte par protocole."""
import argparse
from functools import partial
from pathlib import Path

import pandas as pd
import torch

from lightshift.eval.complements_qr6 import qr6
from lightshift.features.extractor import make_extractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--categories", nargs="+", default=["bottle", "carpet", "capsule"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--severity2-only", action="store_true",
                        help="Référence et sévérité 2 de chaque famille du test")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--qr6-only", action="store_true")
    mode.add_argument("--dino", action="store_true")
    mode.add_argument("--dino-b0", action="store_true")
    mode.add_argument("--target-bank", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.categories)) != len(args.categories):
        parser.error("Les catégories doivent être uniques et le lot strictement positif")
    if args.severity2_only and (args.qr6_only or args.dino_b0 or args.target_bank):
        parser.error("La sévérité 2 ne concerne que les conditions photométriques de test")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA indisponible. Utiliser --device cpu pour un essai CPU.")
    if args.qr6_only:
        target, name = qr6, "qr6"
    elif args.target_bank:
        from lightshift.eval.target_bank import target_bank
        target, name = target_bank, "target_bank"
    else:
        from lightshift.eval.complements_ablations import ablations, dino
        if args.dino_b0:
            target, name = partial(dino, b0=True), "dino_b0"
        else:
            target, name = (dino, "dino") if args.dino else (ablations, "ablation")
            if args.severity2_only:
                target, name = partial(target, quick=True), name + "_severity2"
    extractor = make_extractor("dinov2_vits14" if args.dino or args.dino_b0 else "wrn50", args.device)
    directory = args.output / f"{name}_s{args.seed}"
    tables = []
    for category in args.categories:
        print(name, category, extractor.device, flush=True)
        table = target(args.data, directory, extractor, category, args.seed, args.batch_size)
        tables.append(table)
        pd.concat(tables, ignore_index=True).to_csv(directory / "comparison.csv", index=False)
        print("Terminé", category, len(table), flush=True)


if __name__ == "__main__":
    main()
