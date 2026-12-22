"""Matched location runs with detached keys, regular attention or fixed uniform."""
import os
from pathlib import Path

from src.research.moe_sboed.v6.key_gradient import location_policy
from tools.moe_sboed.v6.information_experts import main

DIR = Path('configs/moe_sboed/v6')
CONFIGS = tuple(DIR/f'key_{tag}_16k.yaml' for tag in ('detached','adaptive','uniform'))

if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIGS[0],location_policy,route_flag='--key-gradient',additional_configs=CONFIGS[1:])
