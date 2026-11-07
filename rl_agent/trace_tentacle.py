from pathlib import Path
import torch

import boss_arena_core as bac
import numpy as np
from stable_baselines3 import PPO

from curriculum import make_attacks_env


MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models/attacks_1750_curriculum/best_stage.zip"
)
MOVES = ("stay", "up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left")
PHASES = ("idle", "warning", "strike")


def describe(obs, config):
    # Масштабы и индексы из World::getObservation.
    x = float(obs[0]) * 1920
    y = 360 + float(obs[1]) * 720
    phase = PHASES[int(np.argmax(obs[9:12]))]
    if phase == "idle":
        band = "-"
        inside = "-"
    else:
        left = float(obs[13]) * 1920
        right = float(obs[14]) * 1920
        band = f"[{x + left:.1f},{x + right:.1f}]"
        inside = "yes" if left < config.playerRadius and right > -config.playerRadius else "no"
    return {
        "pos": f"({x:.1f},{y:.1f})",
        "phase": phase,
        "band": band,
        "inside": inside,
        "mode": "S" if obs[3] > 0.5 else "G",
        "switch": round(float(obs[4]) * config.switchSteps),
    }


def critic_value(model, obs):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)

    with torch.no_grad():
        value = model.policy.predict_values(obs_tensor)

    return float(value.item())


def movement_probabilities(model, obs):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)

    with torch.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        probabilities = distribution.distribution[0].probs[0]

    return probabilities.cpu().numpy()


def compare_policies(obs):
    models_dir = Path(__file__).resolve().parent / "models"
    checkpoints = (
        ("Исходная", "attacks_1750_curriculum/best_stage.zip"),
        ("Без регуляризации", "attacks_2000_finetune/best_target.zip"),
        ("С регуляризацией", "attacks_2000_entropy/best_target.zip"),
    )

    print("\nПолитики на одном наблюдении:")
    print(f"{'model':<20} {'left':>12} {'into_band':>12} {'V':>8}")

    for name, path in checkpoints:
        candidate = PPO.load(models_dir / path, device="cpu")
        candidate.policy.set_training_mode(False)

        probabilities = movement_probabilities(candidate, obs)
        value = critic_value(candidate, obs)

        # В этой конкретной позиции все три левых движения
        # пересекают полосу: down-left, left, up-left.
        into_band = float(probabilities[[6, 7, 8]].sum())

        print(
            f"{name:<20} {probabilities[7]:12.4%} "
            f"{into_band:12.4%} {value:8.3f}"
        )


def compare_moves(model, seed, history, action, expected_obs):
    print("\nАльтернативы из одного состояния:")
    print(
        f"{'move':<8} {'reward':>8} {'dmg':>6} "
        f"{'dead':>6} {'V_next':>8} {'target':>8}"
    )

    for move in (7, 0, 3):  # left, stay, right
        branch = make_attacks_env()
        try:
            branch_obs, _ = branch.reset(seed=seed)

            for previous_action in history:
                branch_obs, _, _, _, _ = branch.step(previous_action)

            np.testing.assert_array_equal(branch_obs, expected_obs)

            alternative = action.copy()
            alternative[0] = move

            next_obs, reward, terminated, truncated, info = (
                branch.step(alternative)
            )
            next_value = (
                0.0 if terminated else critic_value(model, next_obs)
            )
            target = reward + model.gamma * next_value
            dead = terminated and not info["is_success"]

            print(
                f"{MOVES[move]:<8} {reward:8.3f} "
                f"{info['dmg_taken']:6.1f} {str(dead):>6} "
                f"{next_value:8.3f} {target:8.3f}"
            )
        finally:
            branch.close()


def main():
    model = PPO.load(MODEL_PATH, device="cpu")
    env = make_attacks_env()
    config = bac.Config()
    obs, _ = env.reset(seed=100010)
    history = []
    total_reward = 0.0
    total_damage = 0.0
    boss_damage = 0.0

    print(f"Модель: {MODEL_PATH}")
    print("G = оружие, S = щит. band и inside относятся к состоянию ДО действия.")
    print("pos, phase, mode, switch показаны ДО -> ПОСЛЕ шага; dmg — урон за этот шаг.")
    print("Вывод: шаги 1200-1278, переходы фаз и все попадания за один эпизод.")
    print(
        f"{'step':>4} {'phase':<17} {'pos':<36} {'band':<17} {'inside':<6} "
        f"{'move':<10} {'aim':>3} {'fire':>4} {'want':>4} {'mode':<4} {'switch':<6} {'dmg':>5}"
        f" {'reward':>8} {'V':>8} {'V_next':>8} {'delta':>9}"
    )

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            if env.world.step_count() == 1263:
                probabilities = movement_probabilities(model, obs)
                print("\nВероятности движений перед шагом 1264:")

                for name, probability in zip(MOVES, probabilities):
                    print(f"  {name:<10}: {probability:.2%}")

                compare_policies(obs)

                compare_moves(
                    model,
                    seed=100010,
                    history=history,
                    action=action,
                    expected_obs=obs,
                )

            before = describe(obs, config)
            value_before = critic_value(model, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            history.append(action.copy())
            value_after = 0.0 if terminated else critic_value(model, obs)
            td_error = reward + model.gamma * value_after - value_before
            after = describe(obs, config)
            step = env.world.step_count()
            total_reward += reward
            total_damage += info["dmg_taken"]
            boss_damage += info["dmg_to_boss"]

            if 1200 <= step <= 1278 or before["phase"] != after["phase"] or info["dmg_taken"] > 0:
                move, aim, shield, fire = (int(value) for value in action)
                print(
                    f"{step:4d} {before['phase'] + '->' + after['phase']:<17} "
                    f"{before['pos'] + '->' + after['pos']:<36} "
                    f"{before['band']:<17} {before['inside']:<6} "
                    f"{MOVES[move]:<10} {aim:3d} {fire:4d} {'S' if shield else 'G':>4} "
                    f"{before['mode'] + '->' + after['mode']:<4} "
                    f"{str(before['switch']) + '->' + str(after['switch']):<6} "
                    f"{info['dmg_taken']:5.1f}"
                    f" {reward:8.3f} {value_before:8.3f} {value_after:8.3f} {td_error:9.3f}"
                )

            if terminated or truncated:
                print("Итог:", {
                    "steps": step,
                    "seconds": round(step * config.dt, 2),
                    "win": info["is_success"],
                    "timeout": truncated,
                    "boss_hp_pct": round(float(obs[6]) * 100, 2),
                    "boss_damage": boss_damage,
                    "damage_taken": total_damage,
                    "reward": round(total_reward, 3),
                })
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
