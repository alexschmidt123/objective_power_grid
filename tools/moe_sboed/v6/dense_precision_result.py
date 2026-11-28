"""Compare the two terminal checkpoints on their shared evaluation cases."""
import json
from pathlib import Path
import sys
import numpy as np
import yaml

from tools.moe_sboed.v6.precision_study_report import read_arm
from src.research.moe_sboed.v6.train import put_json, sha

def paired(x, y):
    d = x-y
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), case_ci95=[float(d.mean()-half), float(d.mean()+half)])

def main(study, previous, config=Path("configs/moe_sboed/v6/observed_precision_dense_seed101.yaml")):
    objective = yaml.safe_load(config.read_text())["training"]["objective"]
    old = json.loads((previous/"results.json").read_text())
    result = {"target_nats":13, "training_seed_count":1}
    for bank in ("development","canonical"):
        rows, vectors = [], []
        for i, arm in enumerate(("learned","uniform")):
            scores, receipt = read_arm(study,i,bank,objective=objective)
            run = Path(receipt["run"])
            manifest = json.loads((run/"manifest.json").read_text())
            if manifest["config_sha256"] != sha(config) or manifest["loaded_checkpoints"] != []:
                raise ValueError("Wrong paired training configuration")
            with np.load(Path(old[arm]["run"])/f"{bank}_evaluation.npz",allow_pickle=False) as data:
                ref = json.loads(str(data["receipt"]))
                if receipt["protocol"] != ref["protocol"]:
                    raise ValueError("Incompatible comparison banks")
                receipt["difference_from_previous"] = paired(scores,data["scores"])
            rows.append(receipt)
            vectors.append(scores)
        if rows[0]["protocol"] != rows[1]["protocol"]:
            raise ValueError("Incompatible routing comparison")
        gap = paired(*vectors)
        if bank == "canonical":
            result.update(learned=rows[0],uniform=rows[1], learned_over_13=rows[0]["eig_nats"]>13,
                          learned_minus_uniform=gap["mean"],paired_case_ci95=gap["case_ci95"])
        else:
            result["development"] = dict(learned=rows[0], uniform=rows[1], routing_gain=gap)
    put_json(study/"results.json",result)
    print(json.dumps(result),flush=True)

if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
