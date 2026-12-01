"""The pure actor and both pure critics decode only the gated expert features."""
from src.research.moe_sboed.v6.history_sac import Actor, Critic, Deployment, HistorySAC


class ExpertMixtureOnly:
    def head_input(self, context, mixture):
        return mixture


class PureActor(ExpertMixtureOnly, Actor):
    pass


class PureCritic(ExpertMixtureOnly, Critic):
    pass


class PureDeployment(Deployment):
    version = 'pure_soft_history_sac_v1'
    actor_type = PureActor


class PureHistorySAC(HistorySAC):
    critic_type = PureCritic


def policy_types(version):
    if version == 'dense_history_sac_v1':
        from src.research.moe_sboed.v6.dense_history_sac import DenseDeployment,DenseHistorySAC
        return DenseDeployment,DenseHistorySAC
    if version == 'pure_soft_history_sac_v1':
        return PureDeployment, PureHistorySAC
    if version == 'soft_history_sac_v1':
        return Deployment, HistorySAC
    raise ValueError(f'Unknown history SAC version {version}')
