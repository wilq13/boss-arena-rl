from pathlib import Path

from stable_baselines3 import PPO

from watch_arena import run_viewer


DEFAULT_MODEL = (
    Path(__file__).resolve().parent
    / "models/full_game_floor2_tentacle15/seed1/best_target.zip"
)


def load_policy(path, env):
    model = PPO.load(path, env=env, device="cpu")

    def policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    return policy


def main():
    run_viewer(
        label="SB3",
        description="Просмотр игры обученного агента SB3",
        default_model=DEFAULT_MODEL,
        load_policy=load_policy,
    )


if __name__ == "__main__":
    main()
