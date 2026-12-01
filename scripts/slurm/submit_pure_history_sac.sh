#!/bin/bash
# Two fresh runs and their dependent audits. Existing receipts prevent duplicate submission.
set -eu
base="$HOME/history_sac_1130_receipts"
out="$HOME/pure_history_sac_1201_receipts"
mkdir -p "$out/residual" "$out/pure" "$out/report"
exec 9>"$out/submit.lock"
flock -n 9
submit() {
    local name="$1"; shift
    if [[ ! -s "$out/$name.job" ]]; then
        sbatch --parsable --output="$out/$name-%j.log" "$@" > "$out/$name.job"
    fi
    cat "$out/$name.job"
}
a=$(submit residual-audit scripts/slurm/history_sac_bypass_audit.sbatch "$base" "$out/residual" 15-moe-sboed 15-moe-sboed-uniform 30-moe-sboed 30-moe-sboed-uniform)
p=$(submit learned scripts/slurm/pure_history_sac.sbatch moe-sboed "$out")
u=$(submit uniform scripts/slurm/pure_history_sac.sbatch moe-sboed-uniform "$out")
b=$(submit pure-audit --dependency="afterok:$p:$u" --kill-on-invalid-dep=yes scripts/slurm/history_sac_bypass_audit.sbatch "$out" "$out/pure" 30-moe-sboed 30-moe-sboed-uniform)
r=$(submit report --dependency="afterok:$a:$b" --kill-on-invalid-dep=yes --partition=batch -A jl3lab -n1 -c2 --mem=5G -t 00:10:00 --wrap="module load matplotlib/3.7.2-gfbf-2023a && python3 -m tools.moe_sboed.v6.pure_history_sac_report $base $out")
printf 'learned %s\nuniform %s\nresidual attribution %s\npure attribution %s\nreport %s\n' "$p" "$u" "$a" "$b" "$r"
