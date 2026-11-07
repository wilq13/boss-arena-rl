from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

from curriculum import make_attacks_env
from eval_callback import WinRateEvalCallback

def make_hit_done_env():
    return make_attacks_env(include_tentacle_hit_done=True)

env = Monitor(
        make_hit_done_env(),
        info_keywords=("is_success",),
)

model = PPO.load(
        "models/attacks_2000_hit_done/initial_model",
        env=env,
        device="cpu",
        learning_rate=2e-5,
        gamma=0.999,
        target_kl=0.01,
        ent_coef=0.0,
)

model.set_logger(configure(
    "models/attacks_2000_hit_done/logs",
    ["stdout", "csv"],
))

checkpoint = CheckpointCallback(
        save_freq=25_000,
        save_path="models/attacks_2000_hit_done/checkpoints",
        name_prefix="ppo",
)


target_evaluation = WinRateEvalCallback(
    eval_freq=10_000,
    best_model_path="models/attacks_2000_hit_done/best_target",
    env_factory=make_hit_done_env,
    label="target",
)

model.ep_info_buffer.clear()
model.ep_success_buffer.clear()

model.learn(total_timesteps=100_000,
            reset_num_timesteps=False,
            callback=[
                checkpoint,
                target_evaluation,
            ],
)

model.save("models/attacks_2000_hit_done/last_model")
env.close()
