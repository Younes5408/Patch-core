"""Moyenne et écart-type par canal, accumulés lot par lot."""
from __future__ import annotations

import pandas as pd
import torch

STATS_FIELDS = ["representation", "channel", "mean", "std"]


class ChannelStats:
    """Accumule sommes et sommes des carrés en float64 ; écart-type de population (ddof = 0)."""

    def __init__(self) -> None:
        self._sums: dict[str, list] = {}

    def update(self, representation: str, x: torch.Tensor, channel_dim: int) -> None:
        v = x.detach().to("cpu", torch.float64).movedim(channel_dim, -1)
        v = v.reshape(-1, v.shape[-1])
        s1, s2, n = self._sums.setdefault(representation, [0.0, 0.0, 0])
        self._sums[representation] = [s1 + v.sum(0), s2 + (v ** 2).sum(0), n + v.shape[0]]

    def to_frame(self) -> pd.DataFrame:
        rw = []
        for rp, (s1, s2, n) in self._sums.items():
            mu = s1 / n
            sd = (s2 / n - mu ** 2).clamp(min=0).sqrt()
            rw += [{"representation": rp, "channel": c, "mean": float(m), "std": float(s)}
                   for c, (m, s) in enumerate(zip(mu.tolist(), sd.tolist()))]
        return pd.DataFrame(rw, columns=STATS_FIELDS)
