import torch

from actor import Actor
from cartpole_step import collect_rollout, compute_gae, compute_ppo_losses
from critic import Critic
from curriculum import make_easy_env


def main():
    torch.manual_seed(0)
    env = make_easy_env(include_tentacle_hit_done=True)
    try:
        obs_dim = env.observation_space.shape[0]
        action_dims = tuple(env.action_space.nvec.tolist())
        actor = Actor(obs_dim, action_dims)
        critic = Critic(obs_dim)

        obs, _ = env.reset(seed=0)
        obs = torch.as_tensor(obs, dtype=torch.float32)
        buffer, _ = collect_rollout(env, actor, critic, obs, n_steps=64)
    finally:
        env.close()

    observations = torch.stack([t["obs"] for t in buffer])
    next_observations = torch.stack([t["next_obs"] for t in buffer])
    actions = torch.stack([t["action"] for t in buffer])
    saved_log_probs = torch.tensor([t["log_prob"] for t in buffer], dtype=torch.float32)
    rewards = torch.tensor([t["reward"] for t in buffer], dtype=torch.float32)
    old_values = torch.tensor([t["value"] for t in buffer], dtype=torch.float32)
    terminateds = torch.tensor([t["terminated"] for t in buffer], dtype=torch.bool)
    truncateds = torch.tensor([t["truncated"] for t in buffer], dtype=torch.bool)
    assert observations.shape == (64, 105), observations.shape
    assert actions.shape == (64, 4), actions.shape

    with torch.no_grad():
        log_probs = actor.get_log_prob(observations, actions)
        next_values = critic(next_observations).squeeze(-1)
        advantages, returns = compute_gae(
            rewards, old_values, next_values, terminateds, truncateds, gamma=0.99, gae_lambda=0.95
        )
    torch.testing.assert_close(log_probs, saved_log_probs)
    max_error = (log_probs - saved_log_probs).abs().max().item()
    print(f"64 transitions checked. Maximum absolute log_prob difference: {max_error:.3g}")

    actor_loss, critic_loss = compute_ppo_losses(
        actor, critic, observations, actions, saved_log_probs, advantages, returns, clip_eps=0.2
    )
    max_norm = 0.5
    for name, model, loss in (("actor", actor, actor_loss), ("critic", critic, critic_loss)):
        assert loss.ndim == 0 and torch.isfinite(loss), f"Invalid {name} loss: {loss}"
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        before = {key: p.detach().clone() for key, p in model.named_parameters() if p.requires_grad}
        optimizer.zero_grad()
        loss.backward()

        grads = []
        for param_name, param in model.named_parameters():
            if param.requires_grad:
                grad = param.grad
                assert grad is not None, f"Missing gradient for {name}.{param_name}"
                assert grad.isfinite().all(), f"Non-finite gradient for {name}.{param_name}"
                grads.append(grad)
        norm_before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
        norm_after = torch.stack([grad.norm() for grad in grads]).norm()
        assert norm_before > 0, f"Zero {name} gradient norm"
        assert 0 < norm_after <= max_norm + 1e-6, f"Invalid clipped {name} gradient norm: {norm_after}"
        optimizer.step()

        max_change = 0.0
        with torch.no_grad():
            for key, param in model.named_parameters():
                assert param.isfinite().all(), f"Non-finite parameter {name}.{key}"
                if key in before:
                    change = (param - before[key]).abs().max().item()
                    max_change = max(max_change, change)
        assert max_change > 0, f"No {name} parameter changed"
        print(
            f"{name} loss: {loss.item():.6g}, gradient norm: {norm_before.item():.6g} -> "
            f"{norm_after.item():.6g}, max parameter change: {max_change:.6g}"
        )


if __name__ == "__main__":
    main()
