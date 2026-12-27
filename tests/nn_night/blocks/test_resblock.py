from random import randint

import unittest
import torch

from zae_engine.nn_night.blocks.resblock import BasicBlock, Bottleneck


class TestBasicBlock(unittest.TestCase):

    def setUp(self) -> None:
        self.ch_in = 16
        self.ch_out = 32
        self.stride = 1
        self.group = 1
        self.dilation = 1

    def test_ch(self):
        ch_in = randint(1, 64)
        ch_out = randint(1, 64)
        model = BasicBlock(ch_in, ch_out, stride=self.stride, groups=self.group, dilation=self.dilation)

    def test_stride(self):
        stride = randint(1, 5)
        model = BasicBlock(self.ch_in, self.ch_out, stride=stride, groups=self.group, dilation=self.dilation)

    def test_group(self):
        group = randint(1, 4)
        if (self.ch_in % group) or (self.ch_out % group):
            with self.assertRaises(AssertionError):
                model = BasicBlock(self.ch_in, self.ch_out, stride=self.stride, groups=group, dilation=self.dilation)
        else:
            model = BasicBlock(self.ch_in, self.ch_out, stride=self.stride, groups=group, dilation=self.dilation)

    def test_dilation(self):
        for dilation in (2, 5):
            for stride in (1, 2):
                model = BasicBlock(self.ch_in, self.ch_out, stride=stride, groups=self.group, dilation=dilation)
                size = 11 // stride + 11 % stride
                self.assertEqual(model(torch.rand(2, self.ch_in, 11, 11)).shape, (2, self.ch_out, size, size))

    @torch.no_grad()
    def test_forward(self):
        for dim in (2, 5, randint(6, 256)):
            with self.subTest(dim=dim):
                ch = randint(1, 64)
                model = BasicBlock(ch, ch, stride=self.stride, groups=self.group, dilation=self.dilation)
                self.assertEqual(model(torch.rand(1, ch, dim, dim)).shape, (1, ch * BasicBlock.expansion, dim, dim))
        # BatchNorm needs more than one value per channel in training mode.
        with self.assertRaises(ValueError):
            model(torch.rand(1, ch, 1, 1))


class TestBottleneckBlock(unittest.TestCase):

    def setUp(self) -> None:
        self.ch_in = 16
        self.ch_out = 32
        self.stride = 1
        self.group = 1
        self.dilation = 1

    def test_ch(self):
        ch_in = randint(1, 64)
        ch_out = randint(1, 64)
        model = Bottleneck(ch_in, ch_out, stride=self.stride, groups=self.group, dilation=self.dilation)

    def test_stride(self):
        stride = randint(1, 5)
        model = Bottleneck(self.ch_in, self.ch_out, stride=stride, groups=self.group, dilation=self.dilation)

    def test_group(self):
        random_ch = randint(1, 64)
        group = randint(1, 4)
        if random_ch % group:
            with self.assertRaises(AssertionError):
                model = Bottleneck(random_ch, random_ch, stride=self.stride, groups=group, dilation=self.dilation)
        else:
            model = Bottleneck(random_ch, random_ch, stride=self.stride, groups=group, dilation=self.dilation)

    def test_dilation(self):
        for dilation in (2, 5):
            for stride in (1, 2):
                model = Bottleneck(self.ch_in, self.ch_out, stride=stride, groups=self.group, dilation=dilation)
                size = 11 // stride + 11 % stride
                self.assertEqual(model(torch.rand(2, self.ch_in, 11, 11)).shape, (2, self.ch_out * 4, size, size))

    @torch.no_grad()
    def test_forward(self):
        for dim in (2, 5, randint(6, 256)):
            with self.subTest(dim=dim):
                ch = randint(1, 64)
                model = Bottleneck(ch, ch, stride=self.stride, groups=self.group, dilation=self.dilation)
                self.assertEqual(model(torch.rand(1, ch, dim, dim)).shape, (1, ch * Bottleneck.expansion, dim, dim))
        # BatchNorm needs more than one value per channel in training mode.
        with self.assertRaises(ValueError):
            model(torch.rand(1, ch, 1, 1))


if __name__ == "__main__":
    unittest.main()
