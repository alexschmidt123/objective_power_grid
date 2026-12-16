"""Interleaved direct sPCE expert training and likelihood-based soft routing."""
from pathlib import Path

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path("configs/moe_sboed/v6/shared_feature_cycle_spce.yaml")

if __name__ == "__main__":
    main(CONFIG, CollaborativeSoft, route_flag="--shared-feature-cycle",
         additional_configs=(CONFIG.with_name("shared_feature_cycle_prefix15_spce.yaml"),
                             CONFIG.with_name("shared_feature_cycle_prefix15_spce_10k.yaml"),
                             CONFIG.with_name("shared_feature_cycle_t15_spce_10k.yaml"),
                             CONFIG.with_name("shared_feature_two_phase_t15_spce_10k.yaml"),
                             CONFIG.with_name("shared_feature_two_phase_t30_spce_10k.yaml")))
