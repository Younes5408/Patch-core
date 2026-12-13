import numpy as np
import torch
from torch import nn

from lightshift.eval.metrics import image_auroc
from lightshift.eval.sp3 import bootstrap_auroc
from lightshift.eval.sp6_batchnorm import adapted_batchnorm


def test_paired_bootstrap_respects_image_order_and_ties():
    scores = np.array([1., 0., 1., 2.])
    labels = np.array([0, 0, 1, 1])
    rng = np.random.default_rng(0)
    expected = []
    for _ in range(10):
        ids = np.r_[rng.choice(2, 2), 2 + rng.choice(2, 2)]
        expected.append(image_auroc(scores[ids], labels))
    np.testing.assert_allclose(bootstrap_auroc(scores, labels)[:10], expected)


def test_batchnorm_restores_source_state():
    class Extractor:
        model = nn.BatchNorm2d(1).eval()

        def __call__(self, batch):
            return self.model(batch)

    extractor = Extractor()
    state = {key: value.clone() for key, value in extractor.model.state_dict().items()}
    with adapted_batchnorm(extractor, torch.arange(8.).reshape(2, 1, 2, 2)):
        assert extractor.model.running_mean.item() == 3.5
        assert not extractor.model.training
    for key, value in extractor.model.state_dict().items():
        torch.testing.assert_close(value, state[key])
