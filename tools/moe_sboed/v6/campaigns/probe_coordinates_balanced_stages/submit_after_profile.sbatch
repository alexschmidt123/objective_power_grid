#!/bin/bash
#SBATCH -J v6-repair-release
#SBATCH -A jl3lab
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 00:05:00
set -euo pipefail
q="$HOME/probe_coordinates_balanced_stages_1202"
cd "$q"
for attempt in {1..8}; do
    python3 release.py
    if [[ -f batched/job-full-0 && -f batched/job-full-1 && -f batched/job-full-2 && -f batched/job-full-3 ]]; then
        ids=()
        for i in 0 1 2 3; do read -r ident < "batched/job-full-$i"; ids+=("${ident%%;*}"); done
        deps=$(IFS=:; echo "${ids[*]}")
        if [[ ! -e report.job ]]; then
            sbatch --parsable --dependency="afterok:$deps" --output="$q/report-%j.log" finish.sbatch > report.job
        fi
        exit 0
    fi
    sleep 10
done
exit 1
