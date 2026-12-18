from __future__ import annotations

import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from src.env import BilliardEnv


def train_ppo(
    total_timesteps: int = 100_000,
    num_targets: int = 3,
    max_steps: int = 15,
    seed: int = 42,
    n_envs: int = 4,
) -> None:
    """Trenuje agenta PPO w środowisku BilliardEnv i zapisuje wytrenowany model"""
    torch.set_num_threads(1)

    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)

    env = make_vec_env(
        lambda: BilliardEnv(num_targets=num_targets, max_steps=max_steps),
        n_envs=n_envs,
        seed=seed,
        monitor_dir="results/logs",
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        seed=seed,
        learning_rate=3e-4,
        batch_size=256,
        gamma=0.99,
        device="cpu",
    )

    model.learn(total_timesteps=total_timesteps)
    model.save("results/models/ppo_billiard")
    print("Zapisano model w results/models/ppo_billiard.zip")


if __name__ == "__main__":
    train_ppo()