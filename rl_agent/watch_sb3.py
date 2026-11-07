import argparse
import os
import time
from pathlib import Path

import boss_arena_core as bac
import torch
from stable_baselines3 import PPO

from curriculum import make_full_env


ROOT = Path(__file__).resolve().parent
GAME = ROOT.parent / "game"
DEFAULT_MODEL = ROOT / "models/full_game_floor2_tentacle15/seed1/best_target.zip"


def hold_result(viewer, world, seconds=2.0):
    deadline = time.perf_counter() + seconds
    while viewer.is_open() and time.perf_counter() < deadline:
        viewer.poll_events()
        if not viewer.is_open():
            return
        viewer.draw(world)
        time.sleep(0.005)


def watch(env, model, viewer, seed, episodes, dt):
    for episode in range(episodes):
        if not viewer.is_open():
            return
        episode_seed = seed + episode
        obs, _ = env.reset(seed=episode_seed)
        title = f"Boss Arena - SB3 | episode {episode + 1}/{episodes} | seed {episode_seed}"
        print(f"Эпизод {episode + 1}/{episodes}, seed {episode_seed}", flush=True)
        steps, reward_sum = 0, 0.0
        damage = {source: 0.0 for source in ("dark", "goo", "tentacle")}
        previous_time = time.perf_counter()
        accumulator = 0.0
        previous_pause = None
        done = False

        while viewer.is_open():
            viewer.poll_events()
            if not viewer.is_open():
                return

            now = time.perf_counter()
            elapsed = min(now - previous_time, 0.25)
            previous_time = now
            paused = viewer.is_paused()
            was_paused = previous_pause
            if paused != previous_pause:
                status = "PAUSED - Space to resume" if paused else "Space: pause | Esc: exit"
                viewer.set_title(f"{title} | {status}")
                previous_pause = paused

            if paused:
                accumulator = 0.0
            else:
                # Пауза не должна превращаться в накопленные шаги при продолжении.
                if was_paused is not True:
                    accumulator += elapsed
                while accumulator >= dt:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    reward_sum += reward
                    for source in damage:
                        damage[source] += info[f"dmg_from_{source}"]
                    accumulator -= dt
                    if terminated or truncated:
                        done = True
                        break

            viewer.draw(env.world)
            if done:
                outcome = "WIN" if info["is_success"] else "DEFEAT" if terminated else "TIMEOUT"
                viewer.set_title(f"{title} | {outcome} | {steps} steps")
                print(
                    f"{outcome}: {steps} шагов ({steps * dt:.1f} с игры), "
                    f"награда {reward_sum:.2f}; урон: пол {damage['dark']:.1f}, "
                    f"снаряды {damage['goo']:.1f}, щупальце {damage['tentacle']:.1f}",
                    flush=True,
                )
                hold_result(viewer, env.world)
                break
            # VSync обычно ограничивает отрисовку; этот sleep предотвращает
            # загрузку ядра на 100%, если VSync недоступен.
            time.sleep(0.001)


def main():
    parser = argparse.ArgumentParser(description="Просмотр игры обученного агента SB3")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=170000)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--check-only", action="store_true",
        help="Проверить загрузку без окна и шагов среды",
    )
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1:
        parser.error("--seed должен быть неотрицательным, --episodes — положительным")
    model_path = args.model.expanduser().resolve()
    torch.set_num_threads(1)

    try:
        from boss_arena_viewer import Viewer
    except ImportError as error:
        raise RuntimeError("Не удалось загрузить модуль просмотра. Выполни make viewer из game/.") from error

    if not all(hasattr(Viewer, name) for name in ("is_paused", "set_title")):
        raise RuntimeError("Пересобери модуль просмотра командой make viewer из game/.")

    config = bac.Config()
    if (config.bossHP != 2000.0 or config.darkSquaresPower != 2.0
            or config.bossTentaclePower != 15.0 or config.darkSquaresProportion != 0.25):
        raise ValueError("Ожидался финальный баланс: босс 2000 HP, пол 2 HP/с, щупальце 15 HP, тёмных клеток 25%")

    env = make_full_env()
    viewer = None
    original_directory = Path.cwd()
    try:
        model = PPO.load(model_path, env=env, device="cpu")
        obs, _ = env.reset(seed=args.seed)
        if obs.shape != (105,) or env.tentacle_shaping != 0.0:
            raise ValueError("Ожидались 105 признаков и shaping=0")
        model.predict(obs, deterministic=True)
        print(f"Модель: {model_path}", flush=True)
        print("Баланс: пол 2 HP/с, щупальце 15 HP, тёмных клеток 25%.", flush=True)
        if args.check_only:
            print("Проверка пройдена. Окно не открывалось, шаги среды не выполнялись.")
            return

        # Renderer использует assets/ относительно game/; путь модели уже абсолютный.
        os.chdir(GAME)
        viewer = Viewer()
        print("Обычная скорость игры. Space — пауза, Escape — выход.", flush=True)
        watch(env, model, viewer, args.seed, args.episodes, float(config.dt))
    except KeyboardInterrupt:
        print("Просмотр остановлен.", flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        env.close()
        os.chdir(original_directory)


if __name__ == "__main__":
    main()
