"""Versioned entry point for V6 with routing as the only expert symmetry breaker."""
import os
from pathlib import Path


from src.research.moe_sboed.v6.routing_specialization import RoutingSpecialization
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path('configs/moe_sboed/v6/routing_specialization.yaml')


if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIG, RoutingSpecialization)
