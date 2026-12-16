"""Preserve the fresh history-only V6 policy at initialization; learn the four query projections."""
from pathlib import Path

from torch import nn

from tools.moe_sboed.v6.candidate_query_gate import CandidateQueryActor
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path("configs/moe_sboed/v6/native_zero_query_gate_spce.yaml")


class ZeroQueryActor(CandidateQueryActor):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__(model, horizon, uniform, cfg)
        if cfg["query_projection_initialization"] != "zeros":
            raise ValueError("This V6 configuration requires zero-initialized query projections")
        for projection in self.query_projections:
            nn.init.zeros_(projection.weight)
        self.initialization_receipt["query_projection_initialization"] = "zeros"


if __name__ == "__main__":
    main(CONFIG, ZeroQueryActor, route_flag="--zero-query-gate")
