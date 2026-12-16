"""Retirement of withdrawn location-finding V6 training recipes."""
import json
from pathlib import Path

REGISTRY = Path(__file__).resolve().parents[2] / "configs/moe_sboed/v6/retired_no_restart.json"


def check_training(config_path, config, flags=()):
    registry = json.loads(REGISTRY.read_text())
    withdrawn_flag = set(registry["training_flags"]).intersection(flags)
    path = Path(config_path) if config_path else None
    is_v6 = config.get("implementation") == "moe_sboed_v6" or (
        path is not None and path.parent.name == "v6" and path.parent.parent.name == "moe_sboed"
    )
    if not withdrawn_flag and not is_v6:
        return
    if (withdrawn_flag or config.get("architecture") in registry["architectures"]
            or (path and path.stem in registry["config_stems"])):
        raise ValueError(f'{registry["status"]}: {config_path or sorted(withdrawn_flag)}')
