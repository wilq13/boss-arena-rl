from copy import deepcopy
from pathlib import Path

import torch
from stable_baselines3 import PPO

from curriculum import make_attacks_env


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "models/attacks_1750_curriculum/best_stage.zip"
TARGET = ROOT / "models/attacks_2000_hit_done/initial_model.zip"

INPUT_WEIGHTS = (
    "mlp_extractor.policy_net.0.weight",
    "mlp_extractor.value_net.0.weight",
)


def expand_input_weight(weight):
    if weight.ndim != 2 or weight.shape[1] != 104:
        raise ValueError(f"Неожиданная форма: {tuple(weight.shape)}")

    new_column = weight.new_zeros((weight.shape[0], 1))
    return torch.cat((weight, new_column), dim=1)


def expand_policy_state(state):
    expanded = deepcopy(state)

    for name in INPUT_WEIGHTS:
        expanded[name] = expand_input_weight(expanded[name])

    return expanded


def verify_equivalence(source_policy, target_policy):
    source_policy.set_training_mode(False)
    target_policy.set_training_mode(False)

    generator = torch.Generator().manual_seed(42)
    observations = torch.rand(128, 104, generator=generator) * 2 - 1

    with torch.no_grad():
        source_values = source_policy.predict_values(observations)
        source_distribution = source_policy.get_distribution(observations)
        source_probs = [
            distribution.probs.clone()
            for distribution in source_distribution.distribution
        ]

        for flag in (0.0, 1.0):
            extra = observations.new_full((128, 1), flag)
            extended = torch.cat((observations, extra), dim=1)

            target_values = target_policy.predict_values(extended)
            target_distribution = target_policy.get_distribution(extended)

            torch.testing.assert_close(
                target_values, source_values, rtol=1e-5, atol=1e-6
            )

            for expected, actual in zip(
                source_probs, target_distribution.distribution
            ):
                torch.testing.assert_close(
                    actual.probs, expected, rtol=1e-5, atol=1e-6
                )
                assert torch.equal(
                    actual.probs.argmax(dim=1),
                    expected.argmax(dim=1),
                )

    print("Вероятности действий и V совпадают при hitDone=0 и hitDone=1.")


def expand_optimizer_state(policy):
    expanded = deepcopy(policy.optimizer.state_dict())
    parameter_names = {
        id(parameter): name
        for name, parameter in policy.named_parameters()
    }

    for group, saved_group in zip(
        policy.optimizer.param_groups,
        expanded["param_groups"],
    ):
        for parameter, parameter_id in zip(
            group["params"],
            saved_group["params"],
        ):
            name = parameter_names[id(parameter)]

            if name not in INPUT_WEIGHTS:
                continue

            buffers = expanded["state"].get(parameter_id, {})

            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in buffers:
                    buffers[key] = expand_input_weight(buffers[key])

    return expanded


def main():
    if TARGET.exists():
        raise FileExistsError(f"Чекпоинт уже существует: {TARGET}")

    model = PPO.load(SOURCE, device="cpu")
    if model.observation_space.shape != (104,):
        raise ValueError("Ожидался исходный вход из 104 признаков")

    source_policy = model.policy
    policy_state = expand_policy_state(source_policy.state_dict())
    optimizer_state = expand_optimizer_state(source_policy)
    parameter_names = [
        name for name, _ in source_policy.named_parameters()
    ]

    env = make_attacks_env(include_tentacle_hit_done=True)

    try:
        model.observation_space = env.observation_space
        model.set_env(env)

        # Пересоздаём сеть и буфер под 105 признаков.
        model._setup_model()

        new_names = [
            name for name, _ in model.policy.named_parameters()
        ]
        if new_names != parameter_names:
            raise ValueError("Изменились имена или порядок параметров")

        model.policy.load_state_dict(policy_state)
        model.policy.optimizer.load_state_dict(optimizer_state)

        verify_equivalence(source_policy, model.policy)

        TARGET.parent.mkdir(parents=True, exist_ok=True)
        model.save(TARGET)

        # Проверяем также сохранение и повторную загрузку.
        restored = PPO.load(TARGET, env=env, device="cpu")
        verify_equivalence(source_policy, restored.policy)

        print(f"Сохранено: {TARGET}")
        print(f"Шагов обучения: {restored.num_timesteps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
