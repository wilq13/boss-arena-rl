import argparse
import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import boss_arena_core as bac
import torch
from stable_baselines3 import PPO

from baselines import run_episode
from curriculum import make_full_env


ROOT = Path(__file__).resolve().parent
EVAL_SEEDS = range(160000, 160500)
RUNS = ROOT / "models/full_game_floor2_tentacle15"
MODELS = {
    "initial": ROOT / "models/attacks_2000_hit_done/initial_model.zip",
    **{f"seed{seed}": RUNS / f"seed{seed}/best_target.zip" for seed in (0, 1, 2)},
}
DEFAULT_OUTPUT = RUNS / "evaluation_160000_160499"
VIEWING_MODEL = "seed1"  # Выбрана по validation до независимой оценки.
EPISODE_FIELDS = (
    "model", "seed", "win", "steps", "reward", "terminated", "timeout",
    "boss_damage", "boss_hp_pct", "damage_taken",
    "damage_from_dark", "damage_from_goo", "damage_from_tentacle",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def check_environment(env):
    config = bac.Config()
    expected = {
        "bossHP": 2000.0,
        "bossShotFreq": 48,
        "bossTentacleFreq": 240,
        "bossTentaclePower": 15.0,
        "darkSquaresProportion": 0.25,
        "darkSquaresPower": 2.0,
        "maxSteps": 7200,
    }
    for name, value in expected.items():
        if getattr(config, name) != value:
            raise ValueError(f"Конфигурация изменилась: {name} != {value}")
    if env.observation_space.shape != (105,) or env.tentacle_shaping != 0.0:
        raise ValueError("Ожидалась полная среда: 105 признаков, shaping=0")
    if not env.include_tentacle_hit_done:
        raise ValueError("Признак hitDone должен быть включён")

    game = {
        name: getattr(config, name)
        for name in dir(config)
        if not name.startswith("_")
        and isinstance(getattr(config, name), (int, float))
    }
    rewards = {
        name: getattr(env, name)
        for name in ("c_time", "c_hit", "c_dmg", "r_win", "r_death",
                     "tentacle_shaping", "shaping_gamma")
    }
    return {"game": game, "rewards": rewards, "observation_size": 105}


def summarize(rows):
    wins = [row for row in rows if row["win"]]
    losses = [row for row in rows if not row["win"]]

    def average(group, key):
        return fmean(row[key] for row in group) if group else None

    return {
        "episodes": len(rows),
        "wins": len(wins),
        "win_rate": len(wins) / len(rows),
        "win_steps": average(wins, "steps"),
        "reward": average(rows, "reward"),
        "boss_dmg": average(rows, "boss_damage"),
        "deaths": sum(row["terminated"] for row in losses),
        "timeouts": sum(row["timeout"] for row in losses),
        "loss_steps": average(losses, "steps"),
        "loss_boss_hp_pct": average(losses, "boss_hp_pct"),
        "damage_taken": average(rows, "damage_taken"),
        "loss_damage_taken": average(losses, "damage_taken"),
        "damage_by_source": {
            source: average(rows, f"damage_from_{source}")
            for source in ("dark", "goo", "tentacle")
        },
        "loss_damage_by_source": {
            source: average(losses, f"damage_from_{source}")
            for source in ("dark", "goo", "tentacle")
        },
    }


def evaluate_model(name, model, writer, csv_file):
    env = make_full_env()
    rows = []
    try:
        def policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return action

        for seed in EVAL_SEEDS:
            steps, reward, terminated, info, boss_damage = run_episode(env, seed, policy)
            row = {
                "model": name,
                "seed": seed,
                "win": bool(info["is_success"]),
                "steps": steps,
                "reward": float(reward),
                "terminated": bool(terminated),
                "timeout": not bool(terminated),
                "boss_damage": float(boss_damage),
                "boss_hp_pct": float(env.world.observe()[6]) * 100,
                "damage_taken": float(info["episode_damage_taken"]),
                **{
                    f"damage_from_{source}": float(damage)
                    for source, damage in info["episode_damage_by_source"].items()
                },
            }
            rows.append(row)
            writer.writerow(row)
            csv_file.flush()
            if len(rows) % 50 == 0:
                print(f"{name}: {len(rows)}/{len(EVAL_SEEDS)} эпизодов", flush=True)
    finally:
        env.close()
    return summarize(rows)


def main():
    parser = argparse.ArgumentParser(description="Независимая оценка финальной серии SB3")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check-only", action="store_true",
        help="Проверить конфигурацию и загрузку всех моделей без оценки и сохранения",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.check_only:
        raise FileExistsError(f"Каталог результатов уже существует: {output}")

    torch.set_num_threads(1)
    models, checkpoints = {}, {}
    env = make_full_env()
    try:
        settings = check_environment(env)
        # Проверяем загрузку вне независимого набора; шаги среды не выполняем.
        obs, _ = env.reset(seed=0)
        for name, path in MODELS.items():
            checksum = sha256(path)
            model = PPO.load(path, env=env, device="cpu")
            model.predict(obs, deterministic=True)
            models[name] = model
            checkpoints[name] = {
                "path": str(path), "sha256_before": checksum,
                "num_timesteps": model.num_timesteps, "n_updates": model._n_updates,
                "ppo": {
                    key: getattr(model, key)
                    for key in ("learning_rate", "gamma", "gae_lambda", "n_steps",
                                "batch_size", "n_epochs", "target_kl", "ent_coef", "vf_coef")
                },
            }
            print(f"Загружена {name}: шаг {model.num_timesteps}", flush=True)
    finally:
        env.close()

    if args.check_only:
        print("Проверка пройдена. Оценка и сохранение не выполнялись.")
        return

    sources = (
        Path(__file__), Path(bac.__file__), ROOT / "boss_arena_env.py",
        ROOT / "curriculum.py", ROOT / "baselines.py", ROOT / "train_full_sb3.py",
        ROOT / "eval_callback.py", ROOT.parent / "game/Config.h",
        ROOT.parent / "game/World.cpp", ROOT.parent / "game/World.h",
        ROOT.parent / "game/bindings.cpp",
    )
    manifest = {
        "status": "running",
        "seed_start": EVAL_SEEDS.start, "seed_stop_exclusive": EVAL_SEEDS.stop,
        "episodes_per_model": len(EVAL_SEEDS),
        "deterministic": True, "device": "cpu", "torch_threads": torch.get_num_threads(),
        "viewing_model_selected_on_validation": VIEWING_MODEL,
        "environment": settings, "checkpoints": checkpoints,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("stable-baselines3", "gymnasium", "torch", "numpy")},
        },
        "source_sha256": {str(path.relative_to(ROOT.parent)): sha256(path) for path in sources},
    }
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "manifest.json", manifest)
    results = {}
    print(f"Результаты: {output}", flush=True)
    with (output / "episodes.csv").open("x", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        for name, model in models.items():
            results[name] = evaluate_model(name, model, writer, csv_file)
            save_json(output / "summary.json", results)
            print(f"{name}: {json.dumps(results[name], ensure_ascii=False)}", flush=True)

    for name, path in MODELS.items():
        checkpoints[name]["sha256_after"] = sha256(path)
    unchanged = all(c["sha256_before"] == c["sha256_after"] for c in checkpoints.values())
    manifest["status"] = "complete" if unchanged else "checkpoint_changed"
    save_json(output / "manifest.json", manifest)
    if not unchanged:
        raise RuntimeError("Файл чекпоинта изменился во время оценки; проверьте manifest.json")
    print("Оценка завершена. SHA-256 всех чекпоинтов до и после совпали.")


if __name__ == "__main__":
    main()
