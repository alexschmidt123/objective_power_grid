import os
import unittest

import torch

from tools.moe_sboed.v6.native_collaborative import CONFIG, build, digest, settings, train


class JointActorTests(unittest.TestCase):
    def test_both_horizons_single_optimizer(self):
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        torch.set_num_threads(1)
        with torch.device(device):
            config, _, _ = settings(CONFIG.with_name("native_joint_actor.yaml"))
            config.update(updates=2, initial_replay=12, replay_batch=8, new_trajectories=6,
                          replay_capacity=32, critic_updates=1, posterior_updates=1,
                          auxiliary_prefix_batch=8)
            for horizon in (15, 30):
                with self.subTest(horizon=horizon):
                    a, logger = build(config, horizon, False)
                    actor = a.actor_net
                    initial = digest(actor)
                    uniform, _ = build(config, horizon, True)
                    self.assertEqual(initial, digest(uniform.actor_net))
                    self.assertFalse(hasattr(a, "route_optimizer"))
                    # Test the critic's design gradient alone, before expert auxiliary losses.
                    history = torch.randn(8, actor.encoder[0].in_features)
                    design = actor(history)
                    q = a.critic_net(torch.cat((history, design), -1)).mean()
                    modules = [actor.router, *actor.experts, actor.decision]
                    for module in modules:
                        grads = torch.autograd.grad(q, tuple(module.parameters()), retain_graph=True)
                        norm = torch.stack([g.norm() for g in grads]).norm()
                        self.assertTrue(torch.isfinite(norm) and norm > 0)
                    before = [digest(m) for m in modules]
                    train(a, logger, config)
                    self.assertEqual(a.update, 2)
                    self.assertEqual(a.route_steps, 0)
                    self.assertEqual(a.replay_likelihoods, 0)
                    self.assertEqual(a.replay_posterior_rows, 0)
                    for m, old in zip(modules, before):
                        self.assertNotEqual(digest(m), old)
                        self.assertTrue(all(a.actor_optimizer.state[p]["step"] == 2 for p in m.parameters()))
                    learned = digest(actor)
                    actor.uniform = True
                    feats = actor.fusion_features(actor.encoder(history))
                    expected = -4 + 8 * actor.decode_slots((feats * .25).flatten(-2)).sigmoid()
                    torch.testing.assert_close(actor(history), expected)
                    self.assertEqual(learned, digest(actor))


class NoPosteriorValidationTest(unittest.TestCase):
    def test_completed_ba_still_reaches_both_final_evaluations(self):
        import json
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch

        import numpy as np
        from tools.moe_sboed.v6 import native_collaborative as driver

        cfg, base, native = settings(CONFIG.with_name("native_joint_actor.yaml"))
        cfg.update(updates=2, initial_replay=12, replay_batch=8, new_trajectories=6,
                   replay_capacity=32, critic_updates=1, posterior_updates=1,
                   auxiliary_prefix_batch=8, validation_updates=[1, 2])
        modes = []
        def score(a, cfg, base, native, args, folder):
            modes.append(a.actor_net.uniform)
            np.save(folder/"canonical_curves.npy", np.zeros((8, 15)))
        with TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            args = SimpleNamespace(config=CONFIG.with_name("native_joint_actor.yaml"),
                                   uniform=False, shared_expert_critic=False,
                                   posterior_validation_mode="skip", experiments=root,
                                   receipt=root/"receipt", horizon=15, charged_seconds=0)
            stack.enter_context(patch.object(driver, "settings", return_value=(cfg,base,native)))
            stack.enter_context(patch.object(driver, "validate", side_effect=AssertionError("Unexpected validation")))
            stack.enter_context(patch.object(driver, "evaluate", side_effect=score))
            stack.enter_context(patch("torch.cuda.get_device_name", return_value="CPU test"))
            stack.enter_context(patch("torch.cuda.synchronize"))
            # Smoke test exercises a real actor/critic/posterior loop on CPU.
            driver.run(args)
            status = json.loads((Path(args.receipt.read_text().strip())/"status.json").read_text())
        self.assertEqual(modes, [False, True])
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["posterior_validation_mode"], "skip")
        self.assertEqual(status["validation_checks"], 0)
