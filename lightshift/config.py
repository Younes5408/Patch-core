"""Configuration d'un run, lue depuis un fichier YAML et validée."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from lightshift.adapt.photometric import PREPROCESSES
from lightshift.data.shifts import conditions_for
from lightshift.features.extractor import BACKBONES


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    data_root: str
    categories: tuple[str, ...]
    seed: int = 0
    reserve: int | str = 0
    coreset_fraction: float = 0.1
    batch_size: int = 8
    conditions: str = "reference"
    output_dir: str = "results"
    channel_stats: bool = False
    backbone: str = "wrn50"
    preprocess: str = "none"
    protocol: str = "pilot"

    def __post_init__(self):
        if self.protocol not in ("pilot", "sp3", "sp4", "sp5"):
            raise ValueError(f"Protocole inconnu : {self.protocol}")
        if self.protocol == "sp4" and self.preprocess != "none":
            raise ValueError("La comparaison B1 utilise le prétraitement de référence")
        if self.protocol == "sp5" and (self.preprocess != "none" or self.channel_stats):
            raise ValueError("La confirmation SP5 utilise les cartes du backbone sans B0")
        if self.protocol == "sp3" and (self.backbone != "wrn50" or self.preprocess != "none" or self.channel_stats):
            raise ValueError("SP3 utilise WideResNet-50 sans B0 ni export des statistiques du pilote")
        if not self.run_name or not self.categories:
            raise ValueError("run_name et categories sont obligatoires")
        ok = self.reserve == "auto" or (
            isinstance(self.reserve, int) and not isinstance(self.reserve, bool) and self.reserve >= 0
        )
        if not ok:
            raise ValueError(f"reserve doit être un entier positif ou nul, ou « auto » ; reçu {self.reserve!r}")
        if not 0 < self.coreset_fraction <= 1:
            raise ValueError(f"coreset_fraction hors de ]0, 1] : {self.coreset_fraction}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size doit valoir au moins 1 ; reçu {self.batch_size}")
        conditions_for(self.conditions)
        if self.channel_stats and self.reserve == 0:
            raise ValueError("channel_stats demande une réserve de calibration (reserve > 0 ou auto)")
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone inconnu : {self.backbone!r} (attendu : {', '.join(BACKBONES)})")
        if self.preprocess not in PREPROCESSES:
            raise ValueError(f"preprocess inconnu : {self.preprocess!r} (attendu : {', '.join(PREPROCESSES)})")

    def to_dict(self) -> dict:
        data = {**asdict(self), "categories": list(self.categories)}
        if self.protocol == "pilot":
            del data["protocol"]  # Compatibilité avec les dossiers de phase B existants.
        return data


def load_config(path: Path | str) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config invalide (dictionnaire attendu) : {path}")
    uk = set(raw) - {f.name for f in fields(RunConfig)}
    if uk:
        raise ValueError(f"Clés de config inconnues : {sorted(uk)}")
    ms = {"run_name", "data_root", "categories"} - set(raw)
    if ms:
        raise ValueError(f"Clés de config manquantes : {sorted(ms)}")
    c = raw["categories"]
    raw["categories"] = (c,) if isinstance(c, str) else tuple(c)
    return RunConfig(**raw)
