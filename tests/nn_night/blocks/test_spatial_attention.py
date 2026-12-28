from random import randint, choice

import unittest
import pytest
import torch
import torch.nn.functional as F

from zae_engine.nn_night.blocks.spatial_attention import SE1d, CBAM1d


class TestSEBlock(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        pass

    def setUp(self) -> None:
        pass

    def tearDown(self) -> None:
        pass

    def test_build(self):
        ch_in = randint(1, 64)
        reduction = randint(1, 8)

        if ch_in % reduction:
            with self.assertRaises(AssertionError):
                model = SE1d(ch_in, reduction)
        else:
            model = SE1d(ch_in, reduction)

    def test_forward(self):
        random_ch = randint(1, 16)
        random_dim = randint(3, 2048)
        sample = torch.rand(size=(1, random_ch, random_dim), dtype=torch.float32)

        model = SE1d(ch_in=random_ch, reduction=1)
        out = model(sample)

        self.assertEqual(sample.shape, out.shape)


class TestCBAMBlock(unittest.TestCase):

    def test_build(self):
        ch_in = randint(1, 64)
        reduction = randint(1, 8)
        kernel_size = 1 + 2 * randint(1, 5)  # guarantee kernel_size is odd number
        conv_pool = conv_pool = choice([True, False])
        if ch_in % reduction:
            with self.assertRaises(AssertionError):
                model = CBAM1d(ch_in=ch_in, reduction=reduction, kernel_size=kernel_size, conv_pool=conv_pool)
        else:
            model = CBAM1d(ch_in=ch_in, reduction=reduction, kernel_size=kernel_size, conv_pool=conv_pool)

    def test_forward(self):
        # Padding keeps the length, so inputs shorter than the kernel are valid too.
        for dim, kernel_size in ((1, 11), (3, 11), (11, 11), (randint(12, 2048), 1 + 2 * randint(1, 5))):
            for conv_pool in (True, False):
                with self.subTest(dim=dim, kernel_size=kernel_size, conv_pool=conv_pool):
                    ch_in = randint(1, 16)
                    sample = torch.rand(size=(1, ch_in, dim), dtype=torch.float32)
                    model = CBAM1d(ch_in=ch_in, reduction=1, kernel_size=kernel_size, conv_pool=conv_pool)
                    self.assertEqual(sample.shape, model(sample).shape)


def test_cbam_keeps_the_sign_and_scale_of_its_input():
    model = CBAM1d(ch_in=8, reduction=2, bias=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()  # both attention maps are 0.5
        x = torch.randn(2, 8, 16)
        torch.testing.assert_close(model(x), x / 4)


@pytest.mark.parametrize("max_pool", [False, True])
@pytest.mark.parametrize("spatial_norm", [False, True])
def test_cbam_follows_the_formulas_of_the_paper(max_pool, spatial_norm):
    torch.manual_seed(0)
    model = CBAM1d(ch_in=8, reduction=2, bias=True, max_pool=max_pool, spatial_norm=spatial_norm)
    x = torch.randn(4, 8, 16)
    state = {name: value.clone() for name, value in model.state_dict().items()}

    def mlp(vector):
        hidden = F.linear(vector, state["se_module.fc.weight"][..., 0], state["se_module.fc.bias"]).relu()
        return F.linear(hidden, state["se_module.fc2.weight"][..., 0], state["se_module.fc2.bias"])

    channel = mlp(x.mean(2)) + (mlp(x.amax(2)) if max_pool else 0)
    y = x * channel.sigmoid()[..., None]
    pooled = torch.stack((y.amax(1), y.mean(1)), 1)
    spatial = F.conv1d(pooled, state["ch_pool.weight"], state.get("ch_pool.bias"), padding=3)
    if spatial_norm:
        spatial = (spatial - spatial.mean()) / (spatial.var(correction=0) + 1e-5).sqrt()
    torch.testing.assert_close(model(x), y * spatial.sigmoid())
    assert ("ch_pool.bias" in state) is not spatial_norm


def test_max_pooling_needs_no_other_weights():
    source, target = CBAM1d(8), CBAM1d(8, max_pool=True)
    target.load_state_dict(source.state_dict())


if __name__ == "__main__":
    unittest.main()
