import gymnasium as gym
import numpy as np
import boss_arena_core as bac

class BossArenaEnv(gym.Env):
    def __init__(self, config=None, c_time=0.001, c_hit=0.01, c_dmg=0.02,
                 r_win=10.0, r_death=10.0, tentacle_shaping=0.0,
                 shaping_gamma=0.999, include_tentacle_hit_done=False):
        config = config if config is not None else bac.Config()
        self.world = bac.World(config)
        self.player_radius = float(config.playerRadius)

        # сохранить коэффициенты в self
        self.c_time = c_time
        self.c_hit = c_hit
        self.c_dmg = c_dmg
        self.r_win = r_win
        self.r_death = r_death
        self.include_tentacle_hit_done = bool(include_tentacle_hit_done)
        obs_size = bac.World.OBS_SIZE + int(self.include_tentacle_hit_done)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, (obs_size,), np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([9, 16, 2, 2])
        self.tentacle_shaping = tentacle_shaping
        self.shaping_gamma = shaping_gamma

    def _observe(self):
        obs = self.world.observe()

        if not self.include_tentacle_hit_done:
            return obs

        flag = np.array(
            [self.world.tentacle_hit_done()],
            dtype=np.float32,
        )
        return np.concatenate((obs, flag))

    def _tentacle_potential(self, obs):
        if obs[9] > 0.5:  # щупальце неактивно
            return 0.0

        width = 1920.0
        radius = self.player_radius
        x = float(obs[0]) * width
        left = x + float(obs[13]) * width
        right = x + float(obs[14]) * width

        if x + radius <= left or x - radius >= right:
            return 0.0  # весь круг игрока вне полосы

        distances = []

        if left - radius >= radius:
            distances.append(x + radius - left)

        if right + radius <= width - radius:
            distances.append(right + radius - x)

        if not distances:
            return -1.0  # безопасный выход за края полосы недоступен

        scale = right - left + 2 * radius
        return -min(distances) / scale

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        ep_seed = int(self.np_random.integers(2**31))
        self.world.reset(ep_seed)
        obs = self._observe()
        return (obs, {})

    def step(self, action):
        potential_before = self._tentacle_potential(self._observe())

        move, aim, shield, fire = (int(x) for x in action)
        r = self.world.step(move, aim, bool(shield), bool(fire))

        base_reward = (
            -self.c_time
            + self.c_hit * r.dmgToBoss
            - self.c_dmg * r.dmgTaken
            + self.r_win * r.bossKilled
            - self.r_death * r.playerDead
        )
        terminated = r.bossKilled or r.playerDead
        truncated = r.truncated and not terminated
        obs = self._observe()

        potential_after = (
            0.0 if terminated else self._tentacle_potential(obs)
        )
        shaping_reward = self.tentacle_shaping * (
            self.shaping_gamma * potential_after - potential_before
        )
        reward = base_reward + shaping_reward

        info = {
            "dmg_to_boss": r.dmgToBoss,
            "dmg_taken": r.dmgTaken,
            "dmg_from_goo": r.dmgFromGoo,
            "dmg_from_tentacle": r.dmgFromTentacle,
            "dmg_from_dark": r.dmgFromDark,
            "is_success": r.bossKilled,
            "base_reward": base_reward,
            "shaping_reward": shaping_reward,
        }
        return (obs, reward, terminated, truncated, info)
