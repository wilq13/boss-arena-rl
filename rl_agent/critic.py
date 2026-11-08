import torch
from torch import nn

class Critic(nn.Module):
    
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(4, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )


    def forward(self, obs):
        return self.layers(obs)

