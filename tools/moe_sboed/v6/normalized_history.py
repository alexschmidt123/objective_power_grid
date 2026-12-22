"""Training entry point for the isolated normalized-history runtime."""
import os
from pathlib import Path

from src.research.moe_sboed.v6.normalized_history import NormalizedHistoryPolicy
from tools.moe_sboed.v6.information_experts import main

CONFIGS = {mode: Path(f'configs/moe_sboed/v6/normalized_history_{mode}_16k.yaml')
           for mode in ('full', 'dispatch', 'combine', 'uniform')}

if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIGS['full'], NormalizedHistoryPolicy, route_flag='--normalized-history',
         additional_configs=tuple(CONFIGS.values())[1:])
