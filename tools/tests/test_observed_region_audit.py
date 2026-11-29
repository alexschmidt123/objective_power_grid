import math
import tempfile
import unittest
from pathlib import Path

import torch

from src.research.benchmarks import Benchmark, LocationFinding
from src.research.moe_sboed.v6.observed_history import ObservedHistoryMoE
from tools.moe_sboed.v6.observed_region_audit import DEV_BANK, check_settings, load_models, verified
from tools.moe_sboed.v6.observed_regions import branch_values, readouts, rng, rollout_prefix, state_from_prefix
from tools.moe_sboed.v6.region_statistics import report


class Screening(Benchmark):
    sigma = 0.0
    obs_scale = action_scale = 1.

    def propagate(self, theta, state, action):
        return (theta == action).double(), None

    def log_likelihood(self, observation, mean):
        return torch.where(observation == mean, 0., -torch.inf).sum(-1).double()


class LinearSensor(Benchmark):
    sigma = 1.
    obs_scale = action_scale = 1.

    def propagate(self, theta, state, action):
        return theta * action, None


class EmptyPolicy:
    horizon = 1

    def start_history(self, observations):
        return None


class AuditTests(unittest.TestCase):
    def test_independent_readouts_replay_observations_and_feasibility(self):
        bench = LocationFinding({"location_finding": {"design_bounds": [-4, 4]}})
        for method in ("moe-sboed", "moe-sboed-uniform"):
            model = ObservedHistoryMoE(method, 3)
            truth = bench.sample((2,), rng(20))
            noise = torch.randn(2, 3, generator=rng(21), dtype=torch.double)
            actions, obs = rollout_prefix(model, bench, truth, noise, 2)
            physical, gate = readouts(model, bench, actions, obs)
            state = state_from_prefix(model, bench, actions, obs)
            torch.testing.assert_close(physical[:, 0], bench.feasible(model.design_logits(state, 2), (), 3))
            torch.testing.assert_close(gate.sum(-1), torch.ones(2, dtype=torch.double))
            self.assertTrue((physical.abs() <= 4).all())
            if method.endswith("uniform"):
                torch.testing.assert_close(physical[:, 0], physical[:, 1])
            # No access to latent truth or unobserved future noise in readout.
            noise[:, 2] += 100
            a, y = rollout_prefix(model, bench, truth, noise, 2)
            torch.testing.assert_close(physical, readouts(model, bench, a, y)[0])

    def test_screening_reverses_and_equal_designs_tie(self):
        empty = torch.empty(1, 0, 1, dtype=torch.double)
        actions = torch.tensor([[1.], [3.], [1.]], dtype=torch.double)
        for pair, expected in [([1., 2.], [math.log(2), 0.]), ([3., 4.], [0., math.log(2)])]:
            truth = torch.tensor(pair * 2, dtype=torch.double)[:, None]
            full, _ = branch_values(Screening(), EmptyPolicy(), empty, empty, actions, truth, truth, torch.zeros(4, 1))
            torch.testing.assert_close(full.mean(0)[:2], torch.tensor(expected, dtype=torch.double))
            torch.testing.assert_close(full[:, 0], full[:, 2])

    def test_gaussian_fusion(self):
        empty = torch.empty(1, 0, 1, dtype=torch.double)
        def normal(n, seed):
            return torch.randn(n, 1, dtype=torch.double, generator=rng(seed))
        full, _ = branch_values(LinearSensor(), EmptyPolicy(), empty, empty,
            torch.tensor([[-1.], [1.], [0.]]), normal(1024, 2), normal(512, 3), normal(1024, 4))
        q = full.mean(0)
        self.assertLess(abs(q[:2].mean().item() - 0.5*math.log(2)), 0.07)
        self.assertAlmostEqual(q[2].item(), 0., places=12)
        best = q.max()
        coverage = best - q[:2].max()
        selection = q[:2].max() - q[:2].mean()
        fusion = q[:2].mean() - q[2]
        torch.testing.assert_close(coverage + selection + fusion, best - q[2])

    def test_defensive_posterior_against_gaussian_solution(self):
        from tools.moe_sboed.v6.region_posterior import draw_defensive
        class VectorSensor(LinearSensor):
            def sample(self, shape, generator):
                return torch.randn(*shape, 2, generator=generator, dtype=torch.double)

            def propagate(self, theta, state, action):
                return (theta * action).sum(-1, keepdim=True), None

        bench = VectorSensor()
        actions = torch.eye(2, dtype=torch.double).repeat(12, 1)
        obs = (actions @ torch.tensor([1.2, -1.8], dtype=torch.double))[:, None]
        settings = dict(pilot_particles=1024, pilot_minimum_ess=64, fit_draws=512,
                        components=4, fit_iterations=6, prior_fraction=.1)
        posterior, ess = draw_defensive(bench, actions, obs, 8192, 4096, rng(32), settings)
        self.assertGreater(ess, 200)
        torch.testing.assert_close(posterior.mean(0), obs[:2, 0]*12/13, atol=.04, rtol=0)
        torch.testing.assert_close(posterior.var(0), torch.full((2,), 1/13, dtype=torch.double),
                                   atol=.012, rtol=0)

    def test_multistep_continuation_reacts_to_each_branch(self):
        class Feedback(EmptyPolicy):
            horizon = 2

            def update_history(self, state, token, stage):
                return token[:, -1:]

            def design_logits(self, state, stage):
                return state

        class Unconstrained(LinearSensor):
            def feasible(self, logits, past, horizon):
                return logits

        bench = Unconstrained()
        empty = torch.empty(1, 0, 1, dtype=torch.double)
        candidates = torch.tensor([[-1.], [.5]], dtype=torch.double)
        truth = torch.tensor([[.3], [-1.]], dtype=torch.double)
        inner = torch.tensor([[-.5], [0.], [.5], [1.]], dtype=torch.double)
        noise = torch.tensor([[.2, .1], [-.1, .3]], dtype=torch.double)
        values, _ = branch_values(bench, Feedback(), empty, empty, candidates, truth, inner, noise)
        for i, latent in enumerate(truth):
            for j, action in enumerate(candidates):
                first = action * latent + noise[i, 0]
                second = first * latent + noise[i, 1]
                joint = bench.log_likelihood(first, inner * action) + bench.log_likelihood(second, inner * first)
                positive = bench.log_likelihood(first, latent * action) + bench.log_likelihood(second, latent * first)
                torch.testing.assert_close(values[i, j], positive - joint.logsumexp(0) + math.log(len(inner)))

    def test_scope_guard_accepts_only_paired_diagnostic(self):
        from src.research.project_scope import guard
        cfg = "configs/moe_sboed/v6/observed_regions_seed101.yaml"
        base = ["--moe-sboed-v6", "--config", cfg]
        self.assertTrue(guard(base + ["--observed-region-audit"]))
        with self.assertRaises(ValueError):
            guard(base)
        with self.assertRaisesRegex(ValueError, "paired diagnostic config"):
            guard(["--moe-sboed-v6", "--observed-region-audit", "--config",
                   "configs/moe_sboed/v6/observed_history_seed101.yaml"])

    def test_reject_foreign_bank_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "model.pt"
            path.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verified(path, "bad")
            spec = {"checkpoints":{"moe-sboed":{"path":str(path), "sha256":"bad"}}}
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_models(spec, Path(name), {}, None)
        cfg = dict(architecture="observed_history_moe", system="location_finding",
                   training={"objective":"terminal_spce"}, development={"bank_sha256":"foreign"},
                   evaluation={"bank_sha256":DEV_BANK})
        with self.assertRaisesRegex(ValueError, "development bank"):
            check_settings({"stages":[29]}, cfg, 24)

    def test_selection_uses_separate_evaluation_and_omits_low_ess(self):
        spec = dict(anchors=2, stages=[1], seed=7, bootstrap_draws=50, permutations=9)
        rows = []
        methods = ["a", "b"]
        for i in range(5):
            s = [3., 0.] if i%2 == 0 else [0., 3.]
            e = s[::-1] + [0.]*12
            rows.append(dict(case=i, stage=1, usable=i<4, behavior=methods[i%2],
                weights=[[.25]*4]*2, ess=[50.]*4, folds=[dict(mean=s+[0.]*12), dict(mean=e, half_inner_mean=e)]))
        res = report(rows, spec, methods)["stages"]["1"]
        self.assertLess(res["context_vs_common_anchor"]["mean"], 0)
        self.assertEqual(res["excluded_low_ess"], [4])


if __name__ == "__main__":
    unittest.main()
