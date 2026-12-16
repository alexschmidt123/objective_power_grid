"""Likelihood-conditioned RL credit in route-specific predictive coordinates."""
from .collaborative_soft import CollaborativeSoft


class PredictiveInnovationPolicy(CollaborativeSoft):
    def predictive_center(self, hidden, stage, action):
        """A history-only reference for the scalar location observation."""
        nodes, log_weights = self.belief.integration(hidden, stage)
        predictions = self.model.mean(nodes, action[:, None])
        self.calls['router_center_model_queries'] += log_weights.numel()
        return (log_weights.exp().unsqueeze(-1) * predictions).sum(1)

    def replay_observation(self, observed, factual_hidden, factual_action,
                           alternate_hidden, alternate_action, stage):
        # Each center depends only on history and action up to this decision.
        # Translation preserves density, including across an adaptive suffix.
        factual = self.predictive_center(factual_hidden, stage, factual_action)
        alternate = self.predictive_center(alternate_hidden, stage, alternate_action)
        self.calls['router_translated_observations'] += len(observed)
        return observed + (alternate - factual)
