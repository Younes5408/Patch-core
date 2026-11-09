import numpy as np
import torch

from lightshift.features.stats import ChannelStats


def test_accumulation_matches_numpy():
    gen = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 3, 4, 4, generator=gen), torch.randn(1, 3, 4, 4, generator=gen) + 2
    stats = ChannelStats()
    stats.update("layer2", a, channel_dim=1)
    stats.update("layer2", b, channel_dim=1)
    frame = stats.to_frame()
    both = torch.cat([a, b]).permute(1, 0, 2, 3).reshape(3, -1).double().numpy()
    assert list(frame.columns) == ["representation", "channel", "mean", "std"]
    assert list(frame["channel"]) == [0, 1, 2]
    np.testing.assert_allclose(frame["mean"], both.mean(axis=1), atol=1e-6)
    np.testing.assert_allclose(frame["std"], both.std(axis=1), atol=1e-6)


def test_patch_layout_uses_last_dim():
    stats = ChannelStats()
    x = torch.arange(70, dtype=torch.float32).reshape(2, 5, 7)
    stats.update("patch", x, channel_dim=-1)
    frame = stats.to_frame()
    assert list(frame["channel"]) == list(range(7))
    np.testing.assert_allclose(frame["mean"], x.reshape(-1, 7).double().mean(0).numpy())


def test_constant_channel_has_zero_std():
    stats = ChannelStats()
    stats.update("layer3", torch.full((2, 1, 3, 3), 0.7), channel_dim=1)
    frame = stats.to_frame()
    assert frame.loc[0, "std"] == 0.0
    assert abs(frame.loc[0, "mean"] - 0.7) < 1e-6
