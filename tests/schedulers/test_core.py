import unittest

import numpy as np
import torch
from random import randint, random

from zae_engine.models import DummyModel
from zae_engine.utils import EPS
from zae_engine.schedulers import scheduler, core


class TestScheduler(unittest.TestCase):
    model = None
    optimizer = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = DummyModel()
        a, b = random(), random()
        cls.eta_min, cls.eta_max = min(a, b), max(a, b)

    @classmethod
    def tearDownClass(cls) -> None:
        pass

    def setUp(self) -> None:
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.eta_max)

    def tearDown(self) -> None:
        pass

    def sweep_lrs(self, schedule: torch.optim.lr_scheduler) -> list:

        lrs = []
        for _ in range(schedule.total_iters):
            lrs.append(self.optimizer.param_groups[0]["lr"])
            self.optimizer.step()
            schedule.step()
        return lrs

    def test_base(self):

        with self.assertRaises(TypeError):
            base = core.SchedulerBase(self.optimizer, total_iters=randint(0, 1024), eta_min=self.eta_min)

    def test_chain_initialization_preserves_first_child(self):
        first = scheduler.WarmUpScheduler(self.optimizer, 4, eta_min=self.eta_min)
        initial = first.get_last_lr()
        second = scheduler.CosineAnnealingScheduler(self.optimizer, 4, eta_min=self.eta_min)
        epoch = first.last_epoch
        chain = core.SchedulerChain(first, second)
        self.assertEqual(first.last_epoch, epoch)
        self.assertEqual(chain.get_last_lr(), initial)
        self.assertEqual(self.optimizer.param_groups[0]["lr"], initial[0])
        self.optimizer.step()
        chain.step()
        self.assertEqual(first.last_epoch, epoch + 1)
        self.assertEqual(chain.get_last_lr(), first.get_last_lr())

    def test_chain(self):
        schedule0 = scheduler.WarmUpScheduler(self.optimizer, step1 := randint(3, 1024), eta_min=self.eta_min)
        schedule1 = scheduler.CosineAnnealingScheduler(self.optimizer, step2 := randint(1, 1024), eta_min=self.eta_min)
        schedule2 = scheduler.CosineAnnealingScheduler(self.optimizer, step3 := randint(1, 1024), eta_min=self.eta_min)
        chains = core.SchedulerChain(schedule0, schedule1, schedule2)
        lrs = self.sweep_lrs(chains)

        self.assertEqual(len(lrs), sum([step1, step2, step3]))

        # WarmUp
        self.assertLessEqual(lrs[chains.next_iters[0] - 2], self.eta_max + EPS)
        self.assertGreaterEqual(lrs[1], self.eta_min)
        self.assertTrue(np.all(np.diff(lrs[: chains.next_iters[0]]) > 0))
        self.assertLessEqual(np.mean(np.diff(np.diff(lrs[: chains.next_iters[0]]))), EPS)

        # Cosine 1
        self.assertLessEqual(lrs[chains.next_iters[0]], self.eta_max)
        self.assertGreaterEqual(lrs[chains.next_iters[1] - 1], self.eta_min)
        self.assertTrue(np.all(np.diff(lrs[step1 : chains.next_iters[1] - 1]) < 0))

        # Cosine 2
        self.assertLessEqual(lrs[chains.next_iters[1]], self.eta_max)
        self.assertGreaterEqual(lrs[-1], self.eta_min)
        self.assertTrue(np.all(np.diff(lrs[chains.next_iters[1] : -1]) < 0))


class TestChainSequence(unittest.TestCase):
    def test_all_rates_and_transitions_for_two_groups(self):
        optimizer = torch.optim.SGD([
            {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 1.0},
            {"params": [torch.nn.Parameter(torch.ones(1))], "lr": 0.5},
        ])
        chain = core.SchedulerChain(
            scheduler.WarmUpScheduler(optimizer, 2),
            scheduler.CosineAnnealingScheduler(optimizer, 3),
            scheduler.WarmUpScheduler(optimizer, 1, eta_min=0.1),
            scheduler.CosineAnnealingScheduler(optimizer, 1, eta_min=0.125),
        )
        expected = [
            (0, [0.5, 0.25]), (0, [1.0, 0.5]),
            (1, [0.75, 0.375]), (1, [0.25, 0.125]), (1, [0.0, 0.0]),
            (2, [1.0, 0.5]), (3, [0.125, 0.125]),
        ]
        self.assertEqual(chain.total_iters, len(expected))
        for child, rates in expected:
            self.assertEqual(chain.i_scheduler, child)
            np.testing.assert_allclose(chain.get_last_lr(), rates)
            np.testing.assert_allclose([group["lr"] for group in optimizer.param_groups], rates)
            optimizer.step()
            chain.step()
        np.testing.assert_allclose(chain.get_last_lr(), expected[-1][1])

    def test_single_one_step_schedule_keeps_its_only_rate(self):
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.5)
        child = scheduler.WarmUpScheduler(optimizer, 1)
        chain = core.SchedulerChain(child)
        self.assertEqual(chain.get_last_lr(), [0.5])
        optimizer.step()
        chain.step()
        self.assertEqual(chain.get_last_lr(), [0.5])
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.5)


if __name__ == "__main__":
    unittest.main()
