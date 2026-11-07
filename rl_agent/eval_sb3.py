from stable_baselines3 import PPO

from baselines import evaluate
from curriculum import make_attacks_env


def evaluate_model(name, path):
    model = PPO.load(path, device="cpu")

    def policy_factory(seed):
        def policy(obs):
            action, _ = model.predict(obs, deterministic=True)
            return action
        return policy

    environments = (
        ("2000 HP", make_attacks_env),
    )

    for level, env_factory in environments:
        print(f"\n{name}, {level}", flush=True)
        result = evaluate(
            env_factory,
            policy_factory,
            seeds=range(100000, 100500),
        )
        print(result, flush=True)


evaluate_model(
    "До дообучения на  2000 HP",
    "models/attacks_1750_curriculum/best_stage",
)

evaluate_model(
    "После 10 тысяч шагов на 2000 HP",
    "models/attacks_2000_finetune/best_target",
)
