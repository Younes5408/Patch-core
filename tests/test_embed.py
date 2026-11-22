import pytest
import torch
import torch.nn.functional as F

from lightshift.patchcore.embed import patch_embeddings


def official_embed(feats, dim, patchsize=3):
    """Transcription de PatchCore._embed (dépôt officiel), utilisée comme oracle."""
    def pfy(x):
        pd_ = int((patchsize - 1) / 2)
        u = torch.nn.Unfold(kernel_size=patchsize, stride=1, padding=pd_, dilation=1)(x)
        np_ = [int((s + 2 * pd_ - (patchsize - 1) - 1) / 1 + 1) for s in x.shape[-2:]]
        u = u.reshape(*x.shape[:2], patchsize, patchsize, -1)
        return u.permute(0, 4, 1, 2, 3), np_

    fs = [pfy(x) for x in feats]
    sh = [x[1] for x in fs]
    fs = [x[0] for x in fs]
    rf = sh[0]
    for i in range(1, len(fs)):
        f, dm = fs[i], sh[i]
        f = f.reshape(f.shape[0], dm[0], dm[1], *f.shape[2:])
        f = f.permute(0, -3, -2, -1, 1, 2)
        bs = f.shape
        f = f.reshape(-1, *f.shape[-2:])
        f = F.interpolate(f.unsqueeze(1), size=(rf[0], rf[1]), mode="bilinear", align_corners=False)
        f = f.squeeze(1).reshape(*bs[:-2], rf[0], rf[1])
        f = f.permute(0, -2, -1, 1, 2, 3)
        fs[i] = f.reshape(len(f), -1, *f.shape[-3:])
    fs = [x.reshape(-1, *x.shape[-3:]) for x in fs]
    pl = [F.adaptive_avg_pool1d(f.reshape(len(f), 1, -1), dim).squeeze(1) for f in fs]
    st = torch.stack(pl, dim=1).reshape(len(pl[0]), 1, -1)
    return F.adaptive_avg_pool1d(st, dim).reshape(len(st), -1)


def test_matches_the_official_implementation():
    # Mêmes rapports de réduction que le cas réel : 4,5 pour la première couche, 9 pour la seconde.
    g = torch.Generator().manual_seed(0)
    l2, l3 = torch.randn(2, 10, 8, 8, generator=g), torch.randn(2, 20, 4, 4, generator=g)
    o, gd = patch_embeddings({"layer2": l2, "layer3": l3}, dim=20)
    assert gd == (8, 8) and o.shape == (2, 64, 20)
    assert torch.allclose(o.reshape(-1, 20), official_embed([l2, l3], dim=20), atol=1e-5)


def test_real_shapes():
    ds, gd = patch_embeddings({"layer2": torch.zeros(1, 512, 28, 28), "layer3": torch.zeros(1, 1024, 14, 14)})
    assert ds.shape == (1, 784, 1024) and gd == (28, 28)


def test_single_layer():
    ds, gd = patch_embeddings({"layer2": torch.randn(2, 10, 6, 5)}, dim=16)
    assert ds.shape == (2, 30, 16) and gd == (6, 5)


def test_patches_are_row_major_with_a_3x3_neighbourhood():
    m = torch.zeros(1, 4, 6, 5)
    m[0, :, 2, 3] = 1.0
    ds, _ = patch_embeddings({"layer2": m}, dim=8)
    ac = set(torch.nonzero(ds[0].abs().sum(dim=1)).flatten().tolist())
    assert ac == {r * 5 + c for r in (1, 2, 3) for c in (2, 3, 4)}


def test_empty_features_are_rejected():
    with pytest.raises(ValueError, match="Aucune carte"):
        patch_embeddings({})
