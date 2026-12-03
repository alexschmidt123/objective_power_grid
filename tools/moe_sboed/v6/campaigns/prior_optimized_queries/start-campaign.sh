#!/bin/bash
set -euo pipefail
base="$HOME/evidence_specialists_1202"
q="$HOME/prior_optimized_queries_1203"
cd "$q"
tar -xzf launch-files.tgz
cp -a "$base/src" "$q/src"
cp "$base"/{release.py,evaluation.sha256,random_T30.npy,external_compute.json,baseline_bank_audit.json} .
cat "$base/previous_costs.txt" > previous_costs.txt
sacct -X -P -j 50748171,50748177,50748186,50748187,50748190 -o JobID,State,ElapsedRaw,AllocTRES >> previous_costs.txt
cd "$q/src"
sha256sum -c "$base/source.sha256"
git apply --check ../predecessor.patch
git apply ../predecessor.patch
git apply --check ../candidate.patch
git apply ../candidate.patch
sha256sum -c ../source.sha256
sha256sum -c ../evaluation.sha256
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python3 -m unittest -v tools.tests.test_information_experts tools.tests.test_channel_coordination.TestCoordination.test_exact_two_stage_posterior_experiment 2>&1 | tee ../unit-tests.log
profile=$(sbatch --parsable --job-name=v6-prior-profile --array=0-3 --time=00:05:00 --output="$q/batched/profile-%A_%a.log" scripts/slurm/information_experts.sbatch profile "$q/batched")
echo "$profile" > "$q/batched/profile.job"
cd "$q"
release=$(sbatch --parsable --dependency="afterany:${profile%%;*}" --output="$q/release-%j.log" submit_after_profile.sbatch)
echo "$release" > release.job
date
echo "profile $profile release $release"
