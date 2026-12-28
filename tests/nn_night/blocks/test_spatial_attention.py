from random import randint, choice

import unittest
import torch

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


if __name__ == "__main__":
    unittest.main()
