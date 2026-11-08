import torch
from torch import nn
from torch.distributions import Categorical

class Actor(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(4, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 2),
        )


    def forward(self, obs):
        return self.layers(obs)

    def get_action(self, obs):

        obs_logits = self(obs)
        distribution = Categorical(logits=obs_logits)
        action = distribution.sample()
        log_prob = distribution.log_prob(action)

        return action, log_prob
