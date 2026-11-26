import csv
from statistics import fmean

from baselines import run_episode
from curriculum import make_full_env
from own_ppo_policy import CHECKPOINT_PATH, load_checkpoint_policy


EPISODES_PATH = CHECKPOINT_PATH.parents[1] / "evaluation_160000_160499" / "episodes.csv"
EVAL_SEEDS = range(160000, 160500)
EPISODE_FIELDS = ("seed", "win", "steps", "reward", "boss_damage", "damage_taken")


def main():
    if EPISODES_PATH.exists():
        raise FileExistsError(f"Evaluation already exists at {EPISODES_PATH}")

    policy, total_steps = load_checkpoint_policy(CHECKPOINT_PATH)
    rows = []
    env = make_full_env(include_tentacle_hit_done=True)
    try:
        for seed in EVAL_SEEDS:
            steps, reward, _, info, boss_damage = run_episode(env, seed=seed, policy=policy)
            rows.append({
                "seed": seed,
                "win": bool(info["is_success"]),
                "steps": steps,
                "reward": reward,
                "boss_damage": boss_damage,
                "damage_taken": info["episode_damage_taken"],
            })
    finally:
        env.close()

    EPISODES_PATH.parent.mkdir(exist_ok=True)
    with EPISODES_PATH.open("x", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    win_steps = [row["steps"] for row in rows if row["win"]]
    wins = len(win_steps)
    mean_win_steps = f"{fmean(win_steps):.1f}" if win_steps else "n/a"
    print(
        f"total_steps={total_steps} wins={wins}/{len(rows)} "
        f"win_rate={wins / len(rows):.2%} mean_win_steps={mean_win_steps}"
    )
    print(f"episodes_csv={EPISODES_PATH}")


if __name__ == "__main__":
    main()
