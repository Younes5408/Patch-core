"""Contrôles CPU des résultats du dépôt, sans images, entraînement ni modification des sorties."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from lightshift.eval import ad2_public, bank_confirmation, efficientad_compare, sp5, sp6_batchnorm_analysis
from lightshift.eval.complements_summary import regenerate
from lightshift.eval.cost import summarize as summarize_cost


def same(frame, path):
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_csv(path),
                                  check_dtype=False, rtol=1e-8, atol=1e-10)


def check_coverage(root):
    """Une campagne supprimée en entier ne doit pas disparaître du contrôle."""
    pilot = {"bottle", "carpet", "capsule"}
    expected = {"qr6_s0": pilot, "dino_severity2_s0": pilot, "dino_b0_s0": pilot,
                "ablation_severity2_s0": {"bottle", "capsule"}}
    for campaign, categories in expected.items():
        folder = root / "complements" / campaign
        missing = categories - {p.parent.name for p in folder.glob("*/config.json")}
        if missing:
            raise ValueError(f"{campaign} : catégories manquantes {sorted(missing)}")
    for device in ("cpu", "gpu", "rtx3060ti"):
        folder = root / f"cout_bottle_{device}"
        if not (folder / "resume.csv").is_file():
            raise ValueError(f"Coûts manquants dans {folder}")


def verify(root):
    check_coverage(root)
    # Chaque recalcul temporaire est indépendant de la table du dépôt à contrôler.
    with TemporaryDirectory() as work:
        tmp = Path(work)
        for module, folder in ((bank_confirmation, "analyse_b1_confirmation"),
                               (sp5, "analyse_sp5_confirmation")):
            actual = module.summarize(root, tmp / folder)
            for table in (tmp / folder).glob("*.csv"):
                same(pd.read_csv(table), root / folder / table.name)
            print(f"{folder} : {len(actual)} lignes vérifiées")
        ad2_public.analyze(root, tmp / "ad2")
        for name in ("comparison.csv", "summary.csv"):
            same(pd.read_csv(tmp / "ad2" / name), root / "analyse_mvtec_ad2_public" / name)
        print("AD 2 public : 141 lignes vérifiées")
        eff = efficientad_compare.compare(root, tmp / "eff")
        for name in ("comparaison.csv", "moyennes.csv"):
            same(pd.read_csv(tmp / "eff" / name), root / "analyse_efficientad_sp6" / name)
        print(f"EfficientAD : {len(eff)} lignes vérifiées")
    batchnorm = sp6_batchnorm_analysis.analyze(root, root / "sp6_batchnorm_matched")
    dest = root / "analyse_batchnorm_matched_sp6"
    same(batchnorm, dest / "comparaison.csv")
    same(sp6_batchnorm_analysis.summarize(batchnorm), dest / "moyennes.csv")
    same(sp6_batchnorm_analysis.bank_effect(root, root / "sp6_batchnorm_matched", batchnorm),
         dest / "effet_banque.csv")
    print(f"BatchNorm : {len(batchnorm)} lignes vérifiées, historique compris")

    # QR3 et QR4 sont évaluées séparément pour chaque graine.
    seeds = pd.read_csv(root / "analyse_sp5_confirmation" / "par_graine.csv")
    wrn = seeds[(seeds.scope == "perimetre_complet") & (seeds.backbone == "wrn50")]
    if sorted(wrn.seed) != [0, 1, 2]:
        raise ValueError("Graines WRN incomplètes")
    for row in wrn.itertuples():
        directory = "analyse_sp5_wrn50_s" + str(row.seed) if row.seed else "analyse_sp3_wrn_kaggle_v1"
        verdict = json.loads((root / directory / "verdicts.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(row.fpr_vanilla_b3_n20, verdict["qr3_b3"]["mean_fpr"])
        if verdict["qr3_b3"]["holds"] != (row.fpr_vanilla_b3_n20 <= .12):
            raise ValueError("Verdict QR3-B3 incohérent")
        for method in ("b2a", "b2b", "b2c"):
            expected = (verdict[method]["recovery"] >= .5) if verdict[method]["pairs"] else None
            if verdict[method]["holds"] != expected:
                raise ValueError(f"Verdict QR3 incohérent pour {method}")
        q4 = verdict["qr4"]
        expected = None if q4["gain50"] < .1 else q4["gain20"] >= .95 * q4["gain50"]
        if q4["holds"] != expected:
            raise ValueError("Verdict QR4 incohérent")
        ratio = "non estimable" if expected is None else f"{q4['gain20']/q4['gain50']:.2%}"
        print(f"Graine {row.seed} : FPR de B3 seul {row.fpr_vanilla_b3_n20:.2%}, "
              f"gain relatif QR4 {ratio}")
    directories = sorted((root / "complements").glob("*_s[0-9]*"))
    if not directories:
        raise ValueError("Aucun complément trouvé")
    for directory in directories:
        data, summary = regenerate(directory, write=False)
        same(data, directory / "comparison.csv")
        same(summary, directory / "summary.csv")
        print(f"{directory.name} : {len(data)} lignes vérifiées")
    for folder in sorted(root.glob("cout_bottle_*")):
        path, = folder.rglob("latences.csv")
        same(summarize_cost(pd.read_csv(path)), folder / "resume.csv")
        print(f"{folder.name} : coûts vérifiés")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, default=Path("results"), nargs="?")
    verify(parser.parse_args().results)
