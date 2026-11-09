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
        values = x.detach().to("cpu", torch.float64).movedim(channel_dim, -1)
        values = values.reshape(-1, values.shape[-1])
        total, squares, count = self._sums.setdefault(representation, [0.0, 0.0, 0])
        self._sums[representation] = [total + values.sum(0), squares + (values ** 2).sum(0),
                                      count + values.shape[0]]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for representation, (total, squares, count) in self._sums.items():
            mean = total / count
            std = (squares / count - mean ** 2).clamp(min=0).sqrt()
            rows += [{"representation": representation, "channel": c, "mean": float(m), "std": float(s)}
                     for c, (m, s) in enumerate(zip(mean.tolist(), std.tolist()))]
        return pd.DataFrame(rows, columns=STATS_FIELDS)
