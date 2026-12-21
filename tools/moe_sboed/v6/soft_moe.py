"""Entry point for the full and matched uniform location experiments."""
import os
from pathlib import Path

from src.research.moe_sboed.v6.soft_moe import LocationSoftMoE
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path('configs/moe_sboed/v6/soft_moe_8k.yaml')
UNIFORM = CONFIG.with_name('soft_moe_uniform_8k.yaml')

if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIG, LocationSoftMoE, route_flag='--soft-moe', additional_configs=(UNIFORM,))
