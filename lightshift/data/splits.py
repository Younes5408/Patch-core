"""Découpage banque / calibration / test et garde-fou anti-fuite."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lightshift.data.mvtec import Sample


@dataclass(frozen=True)
class Split:
    bank_ids: tuple[str, ...]
    calib_ids: tuple[str, ...]
    test_ids: tuple[str, ...]


def reserve_size(n_train: int, cap: int = 50) -> int:
    """Taille de la réserve de calibration : min(cap, n_train // 3)."""
    return min(cap, n_train // 3)


def assert_disjoint(split: Split) -> None:
    """Lève ValueError si un identifiant apparaît deux fois ou dans deux groupes."""
    gr = {"banque": split.bank_ids, "calibration": split.calib_ids, "test": split.test_ids}
    for nm, ids in gr.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"Fuite de données : identifiants dupliqués dans {nm}")
    ks = list(gr)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            cm = set(gr[a]) & set(gr[b])
            if cm:
                raise ValueError(
                    f"Fuite de données : {len(cm)} image(s) partagée(s) entre {a} et {b}, "
                    f"par exemple {sorted(cm)[0]}"
                )


def make_split(samples: list[Sample], reserve: int, seed: int) -> Split:
    """Tire `reserve` images normales d'entraînement pour la calibration ; le reste forme la banque."""
    if any(s.label != 0 for s in samples if s.split == "train"):
        raise ValueError("Le jeu d'entraînement contient des images anormales")
    tr = sorted(s.image_id for s in samples if s.split == "train")
    te = sorted(s.image_id for s in samples if s.split == "test")
    if not 0 <= reserve < len(tr):
        raise ValueError(f"Réserve invalide : {reserve} pour {len(tr)} images d'entraînement")
    pm = np.random.default_rng(seed).permutation(len(tr))
    sp = Split(tuple(sorted(tr[i] for i in pm[reserve:])), tuple(sorted(tr[i] for i in pm[:reserve])),
               tuple(te))
    assert_disjoint(sp)
    return sp
