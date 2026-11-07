import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from curriculum import make_attacks_env
from eval_callback import WinRateEvalCallback


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hit-done", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Проверить загрузку и вход модели без обучения и сохранения",
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed должен быть неотрицательным")

    obs_size = 105 if args.hit_done else 104
    source = ROOT / "models" / (
        "attacks_2000_hit_done/initial_model.zip"
        if args.hit_done
        else "attacks_1750_curriculum/best_stage.zip"
    )
    run_dir = ROOT / "models/hit_done_comparison" / (
        f"obs{obs_size}_seed{args.seed}"
    )
    if run_dir.exists() and not args.check_only:
        raise FileExistsError(f"Каталог результатов уже существует: {run_dir}")

    def make_experiment_env():
        return make_attacks_env(include_tentacle_hit_done=args.hit_done)

    env = Monitor(make_experiment_env(), info_keywords=("is_success",))
    try:
        model = PPO.load(
            source,
            env=env,
            device="cpu",
            learning_rate=2e-5,
            gamma=0.999,
            target_kl=0.01,
            ent_coef=0.0,
            seed=args.seed,
        )
        # Повторный сброс после создания сети: стартовая случайность
        # не должна зависеть от количества её параметров.
        model.set_random_seed(args.seed)

        print(f"Seed: {args.seed}; признаков: {obs_size}")
        print(f"Исходная модель: {source}")
        print(f"Результаты: {run_dir}")

        if args.check_only:
            obs, _ = env.reset(seed=args.seed)
            assert obs.shape == model.observation_space.shape == (obs_size,)
            assert env.unwrapped.tentacle_shaping == 0.0
            model.predict(obs, deterministic=True)
            print("Проверка пройдена. Обучение и сохранение не выполнялись.")
            return

        model.set_logger(configure(str(run_dir / "logs"), ["stdout", "csv"]))
        checkpoint = CheckpointCallback(
            save_freq=25_000,
            save_path=str(run_dir / "checkpoints"),
            name_prefix="ppo",
        )
        target_evaluation = WinRateEvalCallback(
            eval_freq=10_000,
            best_model_path=str(run_dir / "best_target"),
            env_factory=make_experiment_env,
            label="target",
        )

        model.ep_info_buffer.clear()
        model.ep_success_buffer.clear()
        model.learn(
            total_timesteps=100_000,
            reset_num_timesteps=False,
            callback=[checkpoint, target_evaluation],
        )
        model.save(run_dir / "last_model")
    finally:
        env.close()


if __name__ == "__main__":
    main()
