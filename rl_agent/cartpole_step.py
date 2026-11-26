import gymnasium
import torch
from actor import Actor
from critic import Critic
from pathlib import Path

def evaluate(actor, eval_env):
    episods_reward = []
    for seed in range(10000, 10020):
        eval_obs, _ = eval_env.reset(seed=seed)
        episode_reward = 0.0
        while True:
            eval_tensor = torch.as_tensor(eval_obs, dtype=torch.float32)

            with torch.no_grad():
                action, _ = actor.get_action(eval_tensor, deterministic=True)
                env_action = action.item() if action.ndim == 0 else action.cpu().numpy()
                eval_obs, reward, terminated, truncated, _ = eval_env.step(env_action)
                episode_reward += reward
                if (terminated or truncated):
                    break
        episods_reward.append(episode_reward)

    return sum(episods_reward) / len(episods_reward)


def collect_rollout(env, actor, critic, obs, n_steps):
    buffer = []
    for _ in range(n_steps):
        with torch.no_grad():
            action, log_prob = actor.get_action(obs)
            value = critic(obs)

        env_action = action.item() if action.ndim == 0 else action.cpu().numpy()
        next_obs, reward, terminated, truncated, _ = env.step(env_action)
        next_obs = torch.tensor(next_obs, dtype=torch.float32)
        buffer.append({
            "obs": obs,
            "action": action,
            "reward": reward,
            "next_obs": next_obs,
            "terminated": terminated,
            "truncated": truncated,
            "log_prob": log_prob.item(),
            "value": value.item(),
        })

        if terminated or truncated:
            reset_obs, _ = env.reset()
            obs = torch.tensor(reset_obs, dtype=torch.float32)
        else:
            obs = next_obs

    return buffer, obs


def compute_gae(rewards, old_values, next_values, terminateds, truncateds, gamma, gae_lambda):
    bootstrap_mask = (~terminateds).float()
    deltas = rewards + gamma * bootstrap_mask * next_values - old_values
    continuation_mask = (~(terminateds | truncateds)).float()
    advantages = torch.zeros_like(deltas)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        gae = deltas[t] + gae_lambda * continuation_mask[t] * gamma * gae
        advantages[t] = gae

    returns = advantages + old_values
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    return advantages, returns


def compute_ppo_losses(
    actor, critic, observations, actions, old_log_probs, advantages, returns, clip_eps
):
    new_log_probs = actor.get_log_prob(observations, actions)
    ratios = torch.exp(new_log_probs - old_log_probs)
    surrogate = ratios * advantages
    clipped_surrogate = ratios.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
    actor_loss = -torch.minimum(surrogate, clipped_surrogate).mean()

    values = critic(observations).squeeze(-1)
    critic_loss = ((values - returns) ** 2).mean()
    return actor_loss, critic_loss


def update_ppo(
    buffer, actor, critic, actor_optimizer, critic_optimizer, *,
    gamma, gae_lambda, n_epochs, batch_size, clip_eps, max_grad_norm,
):
    if not buffer or n_epochs < 1 or batch_size < 1:
        raise ValueError("PPO update requires a nonempty buffer and positive epoch and batch sizes")

    observations = torch.stack([t["obs"] for t in buffer])
    next_observations = torch.stack([t["next_obs"] for t in buffer])
    actions = torch.stack([t["action"] for t in buffer])
    rewards = torch.tensor([t["reward"] for t in buffer], dtype=torch.float32)
    terminateds = torch.tensor([t["terminated"] for t in buffer], dtype=torch.bool)
    truncateds = torch.tensor([t["truncated"] for t in buffer], dtype=torch.bool)
    old_log_probs = torch.tensor([t["log_prob"] for t in buffer], dtype=torch.float32)
    old_values = torch.tensor([t["value"] for t in buffer], dtype=torch.float32)

    with torch.no_grad():
        next_values = critic(next_observations).squeeze(-1)
        advantages, returns = compute_gae(
            rewards, old_values, next_values, terminateds, truncateds, gamma, gae_lambda
        )

    epoch_losses = []
    for _ in range(n_epochs):
        index_perm = torch.randperm(len(buffer))
        for index_batch in index_perm.split(batch_size):
            actor_loss, critic_loss = compute_ppo_losses(
                actor,
                critic,
                observations[index_batch],
                actions[index_batch],
                old_log_probs[index_batch],
                advantages[index_batch],
                returns[index_batch],
                clip_eps,
            )
            actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_optimizer.step()

            critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_optimizer.step()

        epoch_losses.append((actor_loss.item(), critic_loss.item()))
    return epoch_losses


def main():
    path = Path(__file__).resolve().parent / "models" / "cartpole_ppo" / "seed0"
    path.mkdir(parents=True, exist_ok=False)

    env = gymnasium.make("CartPole-v1")
    eval_env = gymnasium.make("CartPole-v1")
    torch.manual_seed(0)

    actor = Actor()
    critic = Critic()
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    obs, info = env.reset(seed=0)

    obs = torch.as_tensor(obs, dtype=torch.float32)
    best_reward = float("-inf")
    for iteration in range(500):
        buffer, obs = collect_rollout(env, actor, critic, obs, n_steps=1024)

        epoch_losses = update_ppo(
            buffer, actor, critic, actor_optimizer, critic_optimizer,
            gamma=0.99, gae_lambda=0.95, n_epochs=4, batch_size=64,
            clip_eps=0.2, max_grad_norm=0.5,
        )
        for epoch, (actor_loss, critic_loss) in enumerate(epoch_losses, start=1):
            print(f"iteration: {iteration+1}, epoch: {epoch}")
            print(f"actor_loss: {actor_loss}")
            print(f"critic_loss: {critic_loss}")

        checkpoint = {
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "actor_optimizer": actor_optimizer.state_dict(),
            "critic_optimizer": critic_optimizer.state_dict(),
            "iteration": iteration + 1,
            "total_steps": (iteration + 1) * 1024,
            "seed": 0,
        }
        torch.save(checkpoint, path / "last.pt")

        if (iteration + 1) % 10 == 0:
            mean_reward = evaluate(actor, eval_env)
            print(f"steps: {(iteration + 1) * 1024}, eval_mean_reward: {mean_reward}")
            if mean_reward > best_reward:
                best_reward = mean_reward
                checkpoint["eval_mean_reward"] = mean_reward
                torch.save(checkpoint, path / "best.pt")


    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
