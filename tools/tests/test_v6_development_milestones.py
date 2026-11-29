import sys

import pytest

from src.research.moe_sboed.v6 import evaluate


@pytest.mark.parametrize("flags", [[], ["--development", "--development-update", "5001"]])
def test_milestone_cannot_access_primary_bank_or_undeclared_step(tmp_path, monkeypatch, flags):
    args = ["evaluate", "--moe-sboed-v6", "--evaluate", "--method", "moe-sboed",
            "--config", "configs/moe_sboed/v6/posterior_mixture_seed101.yaml",
            "--run-dir", str(tmp_path), "--development-update", "5000", *flags]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as failure:
        evaluate.main()
    assert failure.value.code == 2
