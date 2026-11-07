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
            seeds=range(130000, 130500),
        )
        print(result, flush=True)


evaluate_model(
    "Исходная модель",
    "models/attacks_1750_curriculum/best_stage",
)

evaluate_model(
    "Дообучение без  shaping",
    "models/attacks_2000_finetune/best_target",
)

evaluate_model(
        "Дообучение с энтропийной регуляризацией",
        "models/attacks_2000_entropy/best_target",
)
