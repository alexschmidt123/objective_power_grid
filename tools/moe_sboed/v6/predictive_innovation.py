"""Train independently initialized V6 with predictive-innovation routing credit."""
import os
from pathlib import Path

from src.research.moe_sboed.v6.predictive_innovation import PredictiveInnovationPolicy
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path('configs/moe_sboed/v6/predictive_innovation.yaml')

if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIG, PredictiveInnovationPolicy, route_flag='--predictive-innovation')
