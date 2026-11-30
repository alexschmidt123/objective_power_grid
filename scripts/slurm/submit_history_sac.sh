#!/bin/bash
# Submit or continue the four-cell study from an existing passed smoke receipt set.
set -eu
schedule15=${1:?supply the T15 budget}
schedule30=${2:?supply the T30 budget}
bank=${3:?original bank directory}
experiments=${4:?experiment root}
receipts=${5:?receipt directory}
for profile in "$schedule15" "$schedule30"; do
    case "$profile" in v6-envelope|native-rl) ;; *) echo "Unknown SAC schedule: $profile" >&2; exit 2;; esac
done
for h in 15 30; do
    for method in moe-sboed moe-sboed-uniform; do
        out=$(cat "$receipts/smoke-$h-$method")
        test -s "$out/results.json"
    done
done
exec 9>"$receipts/submission.lock"
flock -n 9
ids=()
for h in 15 30; do
    budget="$schedule15"
    if [[ $h = 30 ]]; then budget="$schedule30"; fi
    wall=04:30:00
    if [[ $budget = native-rl ]]; then wall=12:00:00; fi
    for method in moe-sboed moe-sboed-uniform; do
        record="$receipts/job-$h-$method"
        if [[ ! -f $record ]]; then
            id=$(sbatch --parsable --time="$wall" --output="$receipts/train-%j.log" scripts/slurm/history_sac_train.sbatch \
                 "$h" "$method" "$budget" "$bank" "$experiments" "$receipts")
            printf '%s %s\n' "$id" "$budget" > "$record"
        fi
        read -r id submitted_budget < "$record"
        [[ $submitted_budget = "$budget" ]]
        ids+=("${id%%;*}")
        printf '%s %s %s %s\n' "$h" "$method" "$budget" "$id"
    done
done
if [[ ! -f "$receipts/report-job" ]]; then
    dependency=$(IFS=:; echo "${ids[*]}")
    sbatch --parsable --dependency="afterany:$dependency" --output="$receipts/report-%j.log" \
        scripts/slurm/history_sac_report.sbatch "$receipts" "$receipts/report" > "$receipts/report-job"
fi
