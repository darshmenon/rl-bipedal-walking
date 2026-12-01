"""Critic warm-up for PPO fine-tuning of a copied actor."""
from stable_baselines3.common.callbacks import BaseCallback


def actor_parameters(policy):
    """Everything that decides the action: the actor MLP, the action layer and log_std."""
    return [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), policy.log_std]


class FreezeActor(BaseCallback):
    """
    Keep the actor fixed for the first warmup_steps timesteps, so only the critic
    learns on the actor's own data, then release it. A copied actor comes with an
    untrained critic, whose first updates would otherwise push the actor around.
    """

    def __init__(self, warmup_steps):
        super().__init__()
        self.warmup_steps, self.frozen = warmup_steps, False

    def _set(self, frozen):
        for p in actor_parameters(self.model.policy):
            p.requires_grad_(not frozen)
        self.frozen = frozen

    def _on_training_start(self):
        self._set(self.warmup_steps > 0)

    def _on_step(self):
        if self.frozen and self.num_timesteps >= self.warmup_steps:
            self._set(False)
        return True
