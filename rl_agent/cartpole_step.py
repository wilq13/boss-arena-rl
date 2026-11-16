import gymnasium
import torch
from actor import Actor
from critic import Critic
from torch.distributions import Categorical
from pathlib import Path

def evaluate(actor, eval_env):
    episods_reward = []
    for seed in range(10000, 10020):
        eval_obs, _ = eval_env.reset(seed=seed)
        episode_reward = 0.0
        while True:
            eval_tensor = torch.as_tensor(eval_obs, dtype=torch.float32)

            with torch.no_grad():
                action = actor(eval_tensor).argmax(dim=-1).item()
                eval_obs, reward, terminated, truncated, _ = eval_env.step(action)
                episode_reward += reward
                if (terminated or truncated):
                    break
        episods_reward.append(episode_reward)

    return sum(episods_reward) / len(episods_reward)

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
    buffer = []
    for _ in range(1024):
        with torch.no_grad():
            action, log_prob = actor.get_action(obs)
            value = critic(obs)


        next_obs, reward, terminated, truncated, info = env.step(action.item())

        transition = {
                "obs" : obs, "action" : action.item(),
                "reward" : reward, "next_obs" : torch.tensor(next_obs, dtype=torch.float32),
                "terminated" : terminated, "truncated" : truncated,
                "log_prob" : log_prob.item(), "value" : value.item()
        }

        buffer.append(transition)

        if (terminated or truncated):
            obs, info = env.reset()
            obs = torch.as_tensor(obs, dtype=torch.float32)
        else:
            obs = transition["next_obs"]


    observations = torch.stack([transition["obs"] for transition in buffer])
    next_observations = torch.stack([transition["next_obs"] for transition in buffer])
    actions = torch.tensor(
        [transition["action"] for transition in buffer],
        dtype=torch.int64,
    )
    rewards = torch.tensor(
            [transition["reward"] for transition in buffer],
            dtype=torch.float32,
    )

    terminateds = torch.tensor(
            [transition["terminated"] for transition in buffer],
            dtype=torch.bool,
    )
    truncateds = torch.tensor(
            [transition["truncated"] for transition in buffer],
            dtype=torch.bool,
    )
    old_log_probs = torch.tensor(
            [transition["log_prob"] for transition in buffer],
            dtype=torch.float32,
    )

    old_values = torch.tensor(
            [transition["value"] for transition in buffer],
            dtype=torch.float32,
    )

    gamma = 0.99
    with torch.no_grad():
        next_values = critic(next_observations).squeeze(-1)
        mask = (~terminateds).float()
        deltas = rewards + gamma * mask * next_values - old_values
        gae_lambda = 0.95
        advantages = torch.zeros_like(deltas)
        mask_c = (~(terminateds | truncateds)).float()
        gae = 0.0
        for t in reversed(range(len(buffer))):
            gae = deltas[t] + gae_lambda * mask_c[t] * gamma * gae
            advantages[t] = gae

        returns = advantages + old_values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 10 **(-8))

    for epoch in range(4):
        index_perm = torch.randperm(len(buffer))
        for start in range(0, len(buffer), 64):
            index_batch = index_perm[start : start+64]
            logits = actor(observations[index_batch])
            distribution = Categorical(logits=logits)
            new_log_probs = distribution.log_prob(actions[index_batch])
            ratios = torch.exp(new_log_probs - old_log_probs[index_batch])
            clip_eps = 0.2

            surrogate = ratios * advantages[index_batch]
            clipped_surrogate = torch.clamp(
            ratios, 1.0 - clip_eps, 1.0 + clip_eps
            ) * advantages[index_batch]
            actor_loss = -torch.minimum(surrogate, clipped_surrogate).mean()

            values = critic(observations[index_batch]).squeeze(-1)
            critic_loss = ((values - returns[index_batch]) ** 2).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(), max_norm=0.5
            )
            actor_optimizer.step()

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
            critic.parameters(), max_norm=0.5
            )
            critic_optimizer.step()

        print(f"iteration: {iteration+1}, epoch: {epoch+1}")
        print(f"actor_loss: {actor_loss.item()}")
        print(f"critic_loss: {critic_loss.item()}")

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
