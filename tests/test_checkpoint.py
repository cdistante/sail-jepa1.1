"""Integration checks with synthetic observations and optional published checkpoints."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from sail_jepa_ph import ObservationBatch, build_predictor, load_selector
from sail_jepa_ph.projection import LOCAL_NODES
from sail_jepa_ph.sail_ph_pairrank import PairReadout
from sail_jepa_ph.selector_base import Selector


def example():
    telemetry = torch.zeros(1, 16, 24)
    telemetry[:, :, 6] = 1.
    obs = ObservationBatch(
        telemetry=telemetry, weather=torch.zeros(1, 9, 9, 9),
        bathymetry=torch.zeros(1, 3, 9, 9), ais=torch.zeros(1, 12, 8),
        ais_mask=torch.zeros(1, 12, dtype=torch.bool),
        ais_available=torch.tensor([False]))
    return dict(observation=obs, commands=np.radians(LOCAL_NODES * [7.5, 5.]),
                coordinates=LOCAL_NODES, direction=np.array([1., 0.]),
                valid=np.ones(9, dtype=bool), physical_cost=np.linspace(.15, .12, 9))


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old)

    def test_select_and_reject_incomplete(self):
        selector = Selector(build_predictor(42), (PairReadout(), PairReadout()))
        case = example()
        idx, info = selector.select(case)
        self.assertIn(idx, range(9))
        self.assertLessEqual(info["max_l1"], .12 + 1.e-12)
        self.assertEqual(case["commands"][idx, 0], case["commands"][info["first_idx"], 0])
        case["valid"][5] = False
        with self.assertRaises(ValueError):
            selector.select(case)

    @unittest.skipUnless(os.getenv("SAIL_JEPA_WEIGHTS"), "Set SAIL_JEPA_WEIGHTS to the off directory")
    def test_released_weight_bundle(self):
        for seed in (42, 43, 44):
            selector = load_selector(Path(os.environ["SAIL_JEPA_WEIGHTS"]) / str(seed))
            case = example()
            idx, info = selector.select(case)
            self.assertIn(idx, range(9))
            self.assertLessEqual(info["max_l1"], .12 + 1.e-12)
            self.assertEqual((idx, info), selector.select(case))
            with torch.inference_mode():
                z = selector.model.encode(case["observation"]).expand(9, -1)
                u = torch.tensor(case["commands"], dtype=z.dtype) / np.radians(15.)
                actions = u[:, None].expand(-1, 4, -1)
                fast = selector.model.dynamics(z, actions)
                full = selector.model.model.dynamics(z, actions).mean
                torch.testing.assert_close(fast, full, atol=1e-5, rtol=1e-5)
