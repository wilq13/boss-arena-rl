import torch
import gymnasium
from pathlib import Path
from actor import Actor

def main():
    path = Path(__file__).resolve().parent / "models" / "cartpole_ppo" / "seed0" / "best.pt"

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor()
    actor.load_state_dict(checkpoint["actor"])
    env = gymnasium.make("CartPole-v1")
    actor.eval()

    episode_rewards = []
    try:
        for seed in range(20000, 20100):
            obs, _ = env.reset(seed=seed)
            episode_reward = 0.0
            while True:
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
                with torch.no_grad():
                    action = actor(obs_tensor).argmax(dim=-1).item()
                obs, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
                if terminated or truncated:
                    break
            episode_rewards.append(episode_reward)
    finally:
        env.close()

    print(f"Training steps: {checkpoint['total_steps']}")
    print(f"Mean reward: {sum(episode_rewards) / len(episode_rewards)}")
    print(f"Minimum reward: {min(episode_rewards)}")
    print(f"Episodes with reward 500: {episode_rewards.count(500.0)}/{len(episode_rewards)}")

if __name__ == "__main__":
    main()
