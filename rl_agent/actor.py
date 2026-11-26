import torch
from torch import nn
from torch.distributions import Categorical

class Actor(nn.Module):

    def __init__(self, obs_dim=4, action_dims=(2,)):
        super().__init__()
        self.action_dims = action_dims

        self.layers = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, sum(action_dims)),
        )


    def forward(self, obs):
        return self.layers(obs)

    def get_action(self, obs, deterministic=False):
        obs_logits = self(obs)
        logit_groups = obs_logits.split(self.action_dims, dim=-1)
        actions = []
        log_probs = []
        for group in logit_groups:
            distribution = Categorical(logits=group)
            component = group.argmax(dim=-1) if deterministic else distribution.sample()
            actions.append(component)
            log_probs.append(distribution.log_prob(component))

        action = torch.stack(actions, dim=-1)
        if len(self.action_dims) == 1:
            action = action.squeeze(-1)
        joint_log_prob = torch.stack(log_probs, dim=-1).sum(dim=-1)
        return action, joint_log_prob


    def get_log_prob(self, obs, action):
        obs_logits = self(obs)
        logit_groups = obs_logits.split(self.action_dims, dim=-1)
        if len(self.action_dims) == 1:
            action = action.unsqueeze(-1)

        log_probs = []
        for i, group in enumerate(logit_groups):
            distribution = Categorical(logits=group)
            log_probs.append(distribution.log_prob(action[..., i]))
        return torch.stack(log_probs, dim=-1).sum(dim=-1)
