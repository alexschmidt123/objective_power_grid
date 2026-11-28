from pathlib import Path
import unittest
import yaml
from src.research.moe_sboed.v6.contrast_schedule import contrast_plan

class ContrastScheduleTest(unittest.TestCase):
    def setUp(self):
        path = Path("configs/moe_sboed/v6/observed_precision_dense_seed101.yaml")
        self.settings = yaml.safe_load(path.read_text())["training"]

    def test_full_schedule(self):
        early, late, after = contrast_plan(self.settings, False)
        self.assertEqual(after, 10000)
        self.assertEqual(early, [(500, 8000)] * 4)
        self.assertEqual(sum(n for n, _ in late), 2000)
        self.assertEqual(sum(n for n, k in late if k == 64000), 250)
        self.assertEqual(sum(n*k for n,k in late), 30000000)
        self.assertLessEqual(max(n*k for n,k in late), 4000000)

    def test_smoke_exercises_both_phases(self):
        early, late, after = contrast_plan(self.settings, True)
        self.assertEqual(after, 1)
        self.assertEqual(early, [(4,16)]*2)
        self.assertEqual(late, [(4,16),(2,16),(1,128),(1,128)])

    def test_legacy_and_invalid(self):
        original = dict(self.settings)
        del original["dense_contrasts"]
        early, late, _ = contrast_plan(original, False)
        self.assertEqual(early, late)
        self.settings["dense_contrasts"]["episodes_per_update"] = 2001
        with self.assertRaises(ValueError):
            contrast_plan(self.settings, False)
