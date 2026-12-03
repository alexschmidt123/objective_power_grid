# Seed-101 query and Fisher repair

E2 and E3 query designs and the first E4 queries map normalized commander coordinates linearly onto the physical design box. E4 follow-ups are a bounded adjustment of a future command with its available coordinate margin. The terminal design still uses the original benchmark feasibility transform and the 128 → 32 → design dimension head.

The sensitivity query computes the exact original posterior-cubature Fisher matrix F at its physical probe. In the unit prior coordinates of this benchmark, E3 uses B = I − (I + F)⁻¹. Each Fisher eigenvalue λ maps to λ/(1+λ), preserving its eigenspace and permitting recovery of every finite eigenvalue in exact arithmetic. E3 reports its upper triangle, diagonal, directional quadratic and direction. This retains full matrix structure at four dimensions and operates on the projected Fisher for the existing high-dimensional approximation. Differentiation through the solve gives dB = (I+F)⁻¹ dF (I+F)⁻¹. In directions of high Fisher information this attenuates large derivatives. It gives no universal bound on derivatives of the full adaptive policy. Recalibration of the reference precision would be needed in benchmarks with other latent units.

CPU unit tests check exact box mapping, Fisher spectral coordinates, central differences, architecture and initialization, grouped adaptive replay, both training objectives and exact two-stage credit. The CPU replay in check_fisher.py uses the previous trained weights only to isolate the representation change on the first 128 historical cases. Original histories and physical probes are identical for both calculations, and the frozen historical network generates the observed states. fisher_check.json contains per-cell percentiles of the derivative norm through the Fisher packet at three decisions. These checks do not use scores for model selection.

Both production policies start from fresh seed-101 weights. The learned policy deploys with case-indexed stochastic routing at SD 0.15. The uniform policy always uses four quarters. The 14,000 plus 6,000 update schedule, 2,000 fresh episodes per update, sPCE contrasts and independent concurrent posterior fit match the preceding study. Posterior validation separately reports on-policy and broad-design histories. Training uses a single H100 per cell with a four-hour total cap inclusive of measured profiling and evaluation. The canonical bank and scorer use 2,000 cases, one million negatives and float64. The previous broad-design posterior weakness will be assessed with the same validation protocol.

The separate worktree at base 263964817e16147cbe39c60d88d6de5d305bc779 uses the five-file overlay recorded in source.sha256. Test from the worktree root with the command below.

```sh
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
python3 -m unittest -v tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment
```

The stored Slurm launcher and release.py specify the full CLI and charged memory/timing profiles. Indices 0, 1, 2 and 3 denote learned T=15, uniform T=15, learned T=30 and uniform T=30. Outputs use a new experiment stem. Prior runs are separate evidence and costs.
