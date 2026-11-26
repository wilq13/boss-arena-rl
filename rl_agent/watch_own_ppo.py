from own_ppo_policy import CHECKPOINT_PATH, load_checkpoint_policy
from watch_arena import run_viewer


def load_policy(path, _env):
    policy, _ = load_checkpoint_policy(path)
    return policy


def main():
    run_viewer(
        label="Own PPO",
        description="Просмотр игры агента со своей реализацией PPO",
        default_model=CHECKPOINT_PATH,
        load_policy=load_policy,
    )


if __name__ == "__main__":
    main()
