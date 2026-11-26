import boss_arena_core as bac
from boss_arena_env import BossArenaEnv

def make_easy_env(include_tentacle_hit_done=False):
    config = bac.Config()

    config.bossHP = 200.0
    config.bossShotFreq = 10**6
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 1800

    return BossArenaEnv(
        config=config,
        include_tentacle_hit_done=include_tentacle_hit_done,
    )


def make_medium_env():
    config = bac.Config()
    config.bossHP = 500.0
    config.bossShotFreq = 10**6
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 1800

    return BossArenaEnv(config=config)


def make_projectiles_env():
    config = bac.Config()
    config.bossHP = 2000.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 7200

    return BossArenaEnv(config=config)


def make_projectiles_intro_env():
    config = bac.Config()
    config.bossHP = 1000.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 3600

    return BossArenaEnv(config=config)


def make_attacks_env(
    tentacle_shaping=0.0,
    include_tentacle_hit_done=False,
):
    config = bac.Config()
    config.darkSquaresProportion = 0.0

    return BossArenaEnv(
        config=config,
        tentacle_shaping=tentacle_shaping,
        shaping_gamma=0.999,
        include_tentacle_hit_done=include_tentacle_hit_done,
    )


def make_full_env(include_tentacle_hit_done=True):
    config = bac.Config()

    return BossArenaEnv(
        config=config,
        include_tentacle_hit_done=include_tentacle_hit_done,
    )



def make_attacks_intro_env():
    config = bac.Config()
    config.bossHP = 1000.0
    config.maxSteps = 3600
    config.darkSquaresProportion = 0.0

    return BossArenaEnv(config=config)


def make_tentacle_only_env():
    config = bac.Config()
    config.bossShotFreq = 10**6
    config.darkSquaresProportion = 0.0

    return BossArenaEnv(config=config)


def make_projectiles_500_env():
    config = bac.Config()
    config.bossHP = 500.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 1800

    return BossArenaEnv(config=config)


def make_projectiles_1500_env():
    config = bac.Config()
    config.bossHP = 1500.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 3600

    return BossArenaEnv(config=config)


def make_projectiles_1250_env():
    config = bac.Config()
    config.bossHP = 1250.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 10**6
    config.darkSquaresProportion = 0.0
    config.maxSteps = 3600

    return BossArenaEnv(config=config)


def make_attacks_1250_env():
    config = bac.Config()
    config.bossHP = 1250.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 240
    config.darkSquaresProportion = 0.0
    config.maxSteps = 7200

    return BossArenaEnv(config=config)


def make_attacks_1500_env():
    config = bac.Config()
    config.bossHP = 1500.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 240
    config.darkSquaresProportion = 0.0
    config.maxSteps = 7200

    return BossArenaEnv(config=config)


def make_attacks_1750_env():
    config = bac.Config()
    config.bossHP = 1750.0
    config.bossShotFreq = 48
    config.bossTentacleFreq = 240
    config.darkSquaresProportion = 0.0
    config.maxSteps = 7200

    return BossArenaEnv(config=config)
