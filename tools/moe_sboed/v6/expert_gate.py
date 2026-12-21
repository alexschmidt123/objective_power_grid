"""Location entry point for the adaptive and stage-only gates."""
import os
from pathlib import Path

from src.research.moe_sboed.v6.expert_gate import LocationExpertGate
from tools.moe_sboed.v6.information_experts import main

ADAPTIVE = Path('configs/moe_sboed/v6/expert_gate_adaptive_16k.yaml')
STAGE = Path('configs/moe_sboed/v6/expert_gate_stage_16k.yaml')

if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(ADAPTIVE, LocationExpertGate, route_flag='--expert-gate', additional_configs=(STAGE,))
