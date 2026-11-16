import gymnasium
import torch
from actor import Actor
from critic import Critic
from torch.distributions import Categorical

buffer = []

env = gymnasium.make("CartPole-v1")

actor = Actor()
critic = Critic()
actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
obs, info = env.reset(seed=0)

obs = torch.as_tensor(obs, dtype=torch.float32)

for _ in range(32):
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

print(len(buffer), buffer[0])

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

logits = actor(observations)
distribution = Categorical(logits=logits)
new_log_probs = distribution.log_prob(actions)
ratios = torch.exp(new_log_probs - old_log_probs)
clip_eps = 0.2

surrogate = ratios * advantages
clipped_surrogate = torch.clamp(
    ratios, 1.0 - clip_eps, 1.0 + clip_eps
) * advantages
actor_loss = -torch.minimum(surrogate, clipped_surrogate).mean()

values = critic(observations).squeeze(-1)
critic_loss = ((values - returns) ** 2).mean()


for name, tensor in (
    ("observations", observations),
    ("next_observations", next_observations),
    ("actions", actions),
    ("rewards", rewards),
    ("terminateds", terminateds),
    ("truncateds", truncateds),
    ("old_log_probs", old_log_probs),
    ("old_values", old_values),
    ("next_values", next_values),
    ("deltas", deltas),
    ("advantages", advantages),
    ("returns", returns),
    ("logits", logits),
    ("new_log_probs", new_log_probs),
    ("ratios", ratios),
):
    print(f"{name}: shape={tensor.shape}, dtype={tensor.dtype}")

print(f"deltas[:5]: {deltas[:5]}")
print(f"advantages[:5]: {advantages[:5]}")
print(f"returns[:5]: {returns[:5]}")

print(f"ratios: min={ratios.min().item()}, max={ratios.max().item()}")
for name, loss in (
    ("actor_loss", actor_loss),
    ("critic_loss", critic_loss),
):
    print(
        f"{name}: value={loss.item()}, shape={loss.shape}, "
        f"requires_grad={loss.requires_grad}"
    )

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

print(f"actor_grad_norm (before clipping): {actor_grad_norm.item()}")
print(f"critic_grad_norm (before clipping): {critic_grad_norm.item()}")

env.close()
