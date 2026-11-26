from pathlib import Path

import torch

from actor import Actor


CHECKPOINT_PATH = (
    Path(__file__).resolve().parent
    / "models/own_ppo_curriculum_20261126_234445/06_full_game/best.pt"
)


def load_checkpoint_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(105, (9, 16, 2, 2))
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()

    @torch.no_grad()
    def policy(obs):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
        action, _ = actor.get_action(obs_tensor, deterministic=True)
        return action.numpy()

    return policy, checkpoint["total_steps"]
