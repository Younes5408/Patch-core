import pytest
import torch
import torch.nn.functional as F

from lightshift.patchcore.embed import patch_embeddings


def official_embed(feats, dim, patchsize=3):
    """Transcription de PatchCore._embed (dépôt officiel), utilisée comme oracle."""
    def patchify(features):
        padding = int((patchsize - 1) / 2)
        unfolded = torch.nn.Unfold(kernel_size=patchsize, stride=1, padding=padding, dilation=1)(features)
        n_patches = [int((s + 2 * padding - (patchsize - 1) - 1) / 1 + 1) for s in features.shape[-2:]]
        unfolded = unfolded.reshape(*features.shape[:2], patchsize, patchsize, -1)
        return unfolded.permute(0, 4, 1, 2, 3), n_patches

    features = [patchify(x) for x in feats]
    shapes = [x[1] for x in features]
    features = [x[0] for x in features]
    ref = shapes[0]
    for i in range(1, len(features)):
        _f, dims = features[i], shapes[i]
        _f = _f.reshape(_f.shape[0], dims[0], dims[1], *_f.shape[2:])
        _f = _f.permute(0, -3, -2, -1, 1, 2)
        base = _f.shape
        _f = _f.reshape(-1, *_f.shape[-2:])
        _f = F.interpolate(_f.unsqueeze(1), size=(ref[0], ref[1]), mode="bilinear", align_corners=False)
        _f = _f.squeeze(1).reshape(*base[:-2], ref[0], ref[1])
        _f = _f.permute(0, -2, -1, 1, 2, 3)
        features[i] = _f.reshape(len(_f), -1, *_f.shape[-3:])
    features = [x.reshape(-1, *x.shape[-3:]) for x in features]
    pooled = [F.adaptive_avg_pool1d(f.reshape(len(f), 1, -1), dim).squeeze(1) for f in features]
    stacked = torch.stack(pooled, dim=1).reshape(len(pooled[0]), 1, -1)
    return F.adaptive_avg_pool1d(stacked, dim).reshape(len(stacked), -1)


def test_matches_the_official_implementation():
    # Mêmes rapports de réduction que le cas réel : 4,5 pour la première couche, 9 pour la seconde.
    gen = torch.Generator().manual_seed(0)
    layer2, layer3 = torch.randn(2, 10, 8, 8, generator=gen), torch.randn(2, 20, 4, 4, generator=gen)
    ours, grid = patch_embeddings({"layer2": layer2, "layer3": layer3}, dim=20)
    assert grid == (8, 8) and ours.shape == (2, 64, 20)
    assert torch.allclose(ours.reshape(-1, 20), official_embed([layer2, layer3], dim=20), atol=1e-5)


def test_real_shapes():
    features = {"layer2": torch.zeros(1, 512, 28, 28), "layer3": torch.zeros(1, 1024, 14, 14)}
    descriptors, grid = patch_embeddings(features)
    assert descriptors.shape == (1, 784, 1024) and grid == (28, 28)


def test_single_layer():
    descriptors, grid = patch_embeddings({"layer2": torch.randn(2, 10, 6, 5)}, dim=16)
    assert descriptors.shape == (2, 30, 16) and grid == (6, 5)


def test_patches_are_row_major_with_a_3x3_neighbourhood():
    fmap = torch.zeros(1, 4, 6, 5)
    fmap[0, :, 2, 3] = 1.0
    descriptors, _ = patch_embeddings({"layer2": fmap}, dim=8)
    active = set(torch.nonzero(descriptors[0].abs().sum(dim=1)).flatten().tolist())
    assert active == {row * 5 + col for row in (1, 2, 3) for col in (2, 3, 4)}


def test_empty_features_are_rejected():
    with pytest.raises(ValueError, match="Aucune carte"):
        patch_embeddings({})
