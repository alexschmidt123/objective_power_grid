import unittest

import numpy as np
import torch

from tools.moe_sboed.v6.expert_number_sensitivity import subsets, summarize
from tools.moe_sboed.v6.native_collaborative import CONFIG, build, digest, settings


class ExpertNumberSensitivityTests(unittest.TestCase):
    def test_all_masks_keep_four_slots_and_active_odds(self):
        torch.set_num_threads(1)
        cfg, _, _ = settings(CONFIG.with_name("native_joint_actor.yaml"))
        a, _ = build(cfg, 15, False)
        actor = a.actor_net.eval().requires_grad_(False)
        states = torch.randn(7, actor.encoder[0].in_features)
        noise = torch.randn(7, 3)
        features = actor.fusion_features(actor.encoder(states))
        for uniform in (False, True):
            actor.uniform = uniform
            actor.set_active_experts(range(4))
            initial = actor.action(states, noise)
            weights = actor.weighted_slots(states, noise).reshape_as(features).sum(-1) / features.sum(-1)
            self.assertTrue(weights.isfinite().all())
            fingerprint = digest(actor)
            for mask in subsets():
                actor.set_active_experts(mask)
                desired = torch.zeros_like(weights)
                desired[:, mask] = weights[:, mask] / weights[:, mask].sum(-1, keepdim=True)
                slots = actor.weighted_slots(states, noise).reshape_as(features)
                torch.testing.assert_close(slots, features * desired.unsqueeze(-1))
                inactive = [i for i in range(4) if i not in mask]
                self.assertEqual(torch.count_nonzero(slots[:, inactive]).item(), 0)
                torch.testing.assert_close(actor.action(states, noise),
                                           -4 + 8*actor.decode_slots(slots.flatten(-2)).sigmoid())
            actor.set_active_experts(range(4))
            torch.testing.assert_close(actor.action(states, noise), initial, rtol=0, atol=0)
            self.assertEqual(fingerprint, digest(actor))
        for invalid in ((), (0, 0), (4,), (-1,)):
            with self.assertRaises(ValueError):
                actor.set_active_experts(invalid)
        actor.train()
        with self.assertRaises(RuntimeError):
            actor.set_active_experts((0,))

    def test_paired_case_mcse_and_counts(self):
        cases = {m: np.arange(10, dtype=float)+len(m) for m in subsets()}
        result = summarize(cases)
        self.assertEqual([r['subsets'] for r in result], [4,6,4,1])
        for row in result:
            self.assertEqual(row['minus_all_four'], dict(mean=row['active']-4, case_mcse=0.))
