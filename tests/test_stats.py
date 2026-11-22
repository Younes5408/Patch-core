import numpy as np
import torch

from lightshift.features.stats import ChannelStats


def test_accumulation_matches_numpy():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 3, 4, 4, generator=g), torch.randn(1, 3, 4, 4, generator=g) + 2
    cs = ChannelStats()
    cs.update("layer2", a, channel_dim=1)
    cs.update("layer2", b, channel_dim=1)
    fr = cs.to_frame()
    ab = torch.cat([a, b]).permute(1, 0, 2, 3).reshape(3, -1).double().numpy()
    assert list(fr.columns) == ["representation", "channel", "mean", "std"]
    assert list(fr["channel"]) == [0, 1, 2]
    np.testing.assert_allclose(fr["mean"], ab.mean(axis=1), atol=1e-6)
    np.testing.assert_allclose(fr["std"], ab.std(axis=1), atol=1e-6)


def test_patch_layout_uses_last_dim():
    cs = ChannelStats()
    x = torch.arange(70, dtype=torch.float32).reshape(2, 5, 7)
    cs.update("patch", x, channel_dim=-1)
    fr = cs.to_frame()
    assert list(fr["channel"]) == list(range(7))
    np.testing.assert_allclose(fr["mean"], x.reshape(-1, 7).double().mean(0).numpy())


def test_constant_channel_has_zero_std():
    cs = ChannelStats()
    cs.update("layer3", torch.full((2, 1, 3, 3), 0.7), channel_dim=1)
    fr = cs.to_frame()
    assert fr.loc[0, "std"] == 0.0
    assert abs(fr.loc[0, "mean"] - 0.7) < 1e-6
