import torch

import baselines
from actor import Actor
from cartpole_step import collect_rollout, update_ppo
from critic import Critic
from curriculum import make_easy_env


def evaluate_easy(actor, seeds):
    """Evaluate the deterministic actor on the easy arena for the given episode seeds."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("Evaluation requires at least one episode seed")

    @torch.no_grad()
    def policy(obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        action, _ = actor.get_action(obs, deterministic=True)
        return action.cpu().numpy()

    return baselines.evaluate(
        env_factory=lambda: make_easy_env(include_tentacle_hit_done=True),
        policy_factory=lambda _: policy,
        seeds=seeds,
    )


def _report_evaluation(actor, seeds, stage, total_steps):
    metrics = evaluate_easy(actor, seeds)
    print(
        f"{stage} total_steps={total_steps} "
        f"win_rate={metrics['win_rate']:.2%} "
        f"win_steps={metrics['win_steps']:.1f} boss_dmg={metrics['boss_dmg']:.1f}"
    )


def train_easy(
    *, seed, n_iterations, rollout_steps, actor_lr, critic_lr,
    gamma, gae_lambda, n_epochs, batch_size, clip_eps, max_grad_norm,
    eval_seeds=None,
):
    """Train on the easy arena and optionally evaluate before and after training."""
    if min(n_iterations, rollout_steps, n_epochs, batch_size) < 1:
        raise ValueError("Iteration count, rollout length, epoch count and batch size must be positive")

    if eval_seeds is not None:
        eval_seeds = tuple(eval_seeds)

    env = make_easy_env(include_tentacle_hit_done=True)
    try:
        torch.manual_seed(seed)
        obs_dim = env.observation_space.shape[0]
        action_dims = tuple(env.action_space.nvec.tolist())
        actor = Actor(obs_dim, action_dims)
        critic = Critic(obs_dim)
        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)

        obs, _ = env.reset(seed=seed)
        obs = torch.as_tensor(obs, dtype=torch.float32)
        total_steps = 0
        if eval_seeds is not None:
            _report_evaluation(actor, eval_seeds, "before", total_steps)

        for iteration in range(1, n_iterations + 1):
            buffer, obs = collect_rollout(env, actor, critic, obs, n_steps=rollout_steps)
            epoch_losses = update_ppo(
                buffer, actor, critic, actor_optimizer, critic_optimizer,
                gamma=gamma, gae_lambda=gae_lambda, n_epochs=n_epochs,
                batch_size=batch_size, clip_eps=clip_eps, max_grad_norm=max_grad_norm,
            )
            total_steps += len(buffer)
            actor_loss, critic_loss = epoch_losses[-1]
            print(
                f"iteration: {iteration}, total_steps: {total_steps}, "
                f"actor_loss: {actor_loss}, critic_loss: {critic_loss}"
            )

        if eval_seeds is not None:
            _report_evaluation(actor, eval_seeds, "after", total_steps)
        return actor, critic
    finally:
        env.close()
