"""From-scratch candidate-aware experts with the established two-phase gate."""
from pathlib import Path

import torch
from torch import nn

from src.research.moe_sboed.v6.candidate_design_queries import CandidateDesignQueries
from tools.moe_sboed.v6.information_experts import main
from tools.moe_sboed.v6.joint_direct_spce import DirectJointActor

CONFIG = Path('configs/moe_sboed/v6/native_candidate_query_gate_spce.yaml')


class CandidateQueryActor(DirectJointActor):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__(model, horizon, uniform, cfg)
        if not (cfg['candidate_design_queries'] and cfg['frozen_expert_gate']):
            raise ValueError('Candidate reads require the two-phase candidate query configuration')
        self.queries = CandidateDesignQueries(model)
        self.query_projections = nn.ModuleList()
        for width, seed in zip(self.queries.widths, cfg['expert_seeds']):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 1_000_000)
                self.query_projections.append(nn.Linear(width, self.encoder[-2].out_features, bias=False))

    def private_features(self, encoded, reads):
        return [expert(encoded + projection(read)) for expert, projection, read
                in zip(self.experts, self.query_projections, reads)]

    def expert_reads(self, state, history, t, encoded):
        nodes, logw = self.belief.integration(state[1], t)
        reads = self.queries(nodes, logw, history, t + 1 < self.horizon, self.calls)
        features = torch.stack(self.private_features(encoded, reads), -2)
        return features, {'candidate_reads': tuple(r.detach() for r in reads)}

    def auxiliary_losses(self, path, rows, stages, discount):
        records = path['records']
        encoded = torch.stack([r['encoded'].detach() for r in records], 1)[rows, stages]
        reads = [torch.stack([r['candidate_reads'][j] for r in records], 1)[rows, stages]
                 for j in range(len(self.experts))]
        return self.losses_from_features(self.private_features(encoded, reads), path, rows, stages, discount)


if __name__ == '__main__':
    main(CONFIG, CandidateQueryActor, route_flag='--candidate-query-gate')
