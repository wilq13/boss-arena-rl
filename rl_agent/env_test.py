import numpy as np
import boss_arena_core as bac
from gymnasium.utils.env_checker import check_env
from boss_arena_env import BossArenaEnv
from baselines import random_policy, run_episode


def stand(obs):
    return np.array([0, 12, 0, 0])

def stand_and_fire(obs):
    return np.array([0, 12, 0, 1])

check_env(BossArenaEnv(), skip_render_check=True)
check_env(
    BossArenaEnv(include_tentacle_hit_done=True),
    skip_render_check=True,
)

# смерть стоя: 540 шагов, награда = -12.64
steps, total, terminated, info, _ = run_episode(BossArenaEnv(), 42, stand)
assert terminated and not info["is_success"]
assert steps == 540, steps
assert abs(total - (-12.64)) < 1e-2, total


c = bac.Config()
c.bossShotFreq = 10**6
c.bossTentacleFreq = 10**6
c.darkSquaresProportion = 0.0
steps, total, terminated, info, dmg = run_episode(BossArenaEnv(config=c), 0, stand_and_fire)
assert terminated and info["is_success"]
assert steps == 2422, steps
assert abs(total - 27.578) < 1e-2, total
assert dmg == 2000, dmg

# детерминизм: одинаковые действия -> одинаковый эпизод
a = run_episode(BossArenaEnv(), 0, random_policy(1))
b = run_episode(BossArenaEnv(), 0, random_policy(1))
c2 = run_episode(BossArenaEnv(), 0, random_policy(2))

assert a[:2] == b[:2], (a[:2], b[:2])
assert a[:2] != c2[:2]
for result in (a, b, c2):
    info = result[3]
    assert np.isclose(
        sum(info["episode_damage_by_source"].values()), info["episode_damage_taken"]
    ), info


def check_damage_source(source, shield):
    config = bac.Config()
    config.bossShotFreq = 48 if source == "goo" else 10**6
    config.bossTentacleFreq = 240 if source == "tentacle" else 10**6
    config.darkSquaresProportion = 1.0 if source == "dark" else 0.0
    env = BossArenaEnv(config=config)
    env.reset(seed=42)
    try:
        # Включаем щит на безопасной стартовой клетке до первого попадания.
        for _ in range(config.switchSteps):
            env.step([0, 12, int(shield), 0])

        action = [7 if source == "dark" else 0, 12, int(shield), 0]
        for _ in range(600):
            _, _, terminated, truncated, info = env.step(action)
            parts = [info[f"dmg_from_{s}"] for s in ("goo", "tentacle", "dark")]
            assert np.isclose(sum(parts), info["dmg_taken"]), info
            if info["dmg_taken"] > 0:
                expected = {
                    "goo": config.bossShotPower,
                    "tentacle": config.bossTentaclePower,
                    "dark": config.darkSquaresPower * config.dt,
                }[source]
                if shield and source != "dark":
                    expected *= 1 - config.shieldBlock
                assert np.isclose(info[f"dmg_from_{source}"], expected), info
                for other in ("goo", "tentacle", "dark"):
                    if other != source:
                        assert info[f"dmg_from_{other}"] == 0, info
                return
            if terminated or truncated:
                break
        raise AssertionError(f"Нет попадания: source={source}, shield={shield}")
    finally:
        env.close()


for source in ("goo", "tentacle", "dark"):
    for shield in (False, True):
        check_damage_source(source, shield)


def check_potential_shaping(outcome):
    config = bac.Config()
    config.darkSquaresProportion = 0.0
    config.bossShotFreq = 10**6
    if outcome == "death":
        config.playerHP = 1.0
        config.bossTentacleFreq = 2
        config.bossTentacleWarning = 1
    elif outcome == "win":
        config.bossHP = 10.0
        config.bossTentacleFreq = 20
    else:
        config.maxSteps = 250  # ограничение времени во время Warning

    weight, gamma = 0.2, 0.999
    env = BossArenaEnv(config, tentacle_shaping=weight, shaping_gamma=gamma)
    original = BossArenaEnv(config)
    obs, _ = env.reset(seed=42)
    original_obs, _ = original.reset(seed=42)
    np.testing.assert_array_equal(obs, original_obs)
    initial_potential = env._tentacle_potential(obs)
    discounted_shaping, discount = 0.0, 1.0
    saw_danger = False
    try:
        for _ in range(config.maxSteps):
            action = stand_and_fire(obs) if outcome == "win" else stand(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            original_obs, original_reward, ot, otr, original_info = original.step(action)
            np.testing.assert_array_equal(obs, original_obs)
            assert (terminated, truncated) == (ot, otr)
            assert original_info["shaping_reward"] == 0.0
            assert original_reward == info["base_reward"]
            assert np.isclose(reward, original_reward + info["shaping_reward"])
            discounted_shaping += discount * info["shaping_reward"]
            discount *= gamma
            potential = env._tentacle_potential(obs)
            saw_danger |= potential < 0
            if terminated or truncated:
                assert saw_danger and potential < 0
                if outcome == "timeout":
                    assert truncated and not terminated
                    # TimeLimit сохраняет потенциал для согласованности с bootstrap PPO.
                    expected = weight * (discount * potential - initial_potential)
                else:
                    assert terminated and not truncated
                    assert info["is_success"] == (outcome == "win")
                    expected = -weight * initial_potential
                assert np.isclose(discounted_shaping, expected, atol=1e-10)
                return
        raise AssertionError(f"Эпизод не завершился: {outcome}")
    finally:
        env.close()
        original.close()


for outcome in ("death", "win", "timeout"):
    check_potential_shaping(outcome)


def check_hidden_tentacle_state(include_hit_done):
    config = bac.Config()
    config.darkSquaresProportion = 0.0
    config.bossShotFreq = 10**6
    config.shieldBlock = 1.0

    hit_env = BossArenaEnv(config, include_tentacle_hit_done=include_hit_done)
    avoided_env = BossArenaEnv(config, include_tentacle_hit_done=include_hit_done)

    try:
        hit_obs, _ = hit_env.reset(seed=42)
        avoided_obs, _ = avoided_env.reset(seed=42)
        expected_size = bac.World.OBS_SIZE + int(include_hit_done)
        assert hit_obs.shape == avoided_obs.shape == (expected_size,)
        assert hit_env.observation_space.contains(hit_obs)
        assert avoided_env.observation_space.contains(avoided_obs)
        if include_hit_done:
            assert hit_obs[-1] == avoided_obs[-1] == 0.0

        for step in range(1, 314):
            shield = int(240 <= step <= 300)

            # Первый игрок получает удар под полным щитом,
            # затем выходит вправо.
            hit_move = 3 if 301 <= step <= 313 else 0

            # Второй заранее выходит и не получает удар.
            avoided_move = 3 if 241 <= step <= 253 else 0

            hit_obs, *_ = hit_env.step([hit_move, 12, shield, 0])
            avoided_obs, *_ = avoided_env.step(
                [avoided_move, 12, shield, 0]
            )

        # Исходные признаки одинаковы; новый флаг различает истории.
        np.testing.assert_array_equal(
            hit_obs[:bac.World.OBS_SIZE], avoided_obs[:bac.World.OBS_SIZE]
        )
        assert hit_obs.dtype == avoided_obs.dtype == np.float32
        if include_hit_done:
            assert hit_obs[-1] == 1.0
            assert avoided_obs[-1] == 0.0
        assert hit_obs[11] == 1.0  # Strike
        assert hit_obs[4] > 0.0   # переключение: щит не блокирует

        action = [7, 12, 0, 0]  # оба возвращаются в полосу

        hit_obs, _, _, _, hit_info = hit_env.step(action)
        avoided_obs, _, _, _, avoided_info = avoided_env.step(action)
        if include_hit_done:
            assert hit_obs[-1] == avoided_obs[-1] == 1.0

        print(
            f"Формат {expected_size}: первые 104 признака совпали; "
            + ("hitDone различается." if include_hit_done else "hitDone скрыт.")
        )
        print(
            "Урон после одного действия:",
            hit_info["dmg_from_tentacle"],
            avoided_info["dmg_from_tentacle"],
        )

        assert hit_info["dmg_from_tentacle"] == 0.0
        assert avoided_info["dmg_from_tentacle"] == 30.0

        if include_hit_done:
            # Новый цикл атаки сбрасывает флаг без сброса эпизода.
            for _ in range(315, 481):
                avoided_obs, *_ = avoided_env.step([0, 12, 0, 0])
            assert avoided_obs[10] == 1.0
            assert avoided_obs[-1] == 0.0
            # В другой среде флаг ещё равен единице: проверяем reset.
            hit_obs, _ = hit_env.reset(seed=42)
            assert hit_obs[-1] == 0.0
    finally:
        hit_env.close()
        avoided_env.close()


for include_hit_done in (False, True):
    check_hidden_tentacle_state(include_hit_done)

print("env test OK")
