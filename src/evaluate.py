from __future__ import annotations

import json
import os
import numpy as np
from stable_baselines3 import PPO

from src.agents.greedy_agent import GreedyAgent
from src.agents.random_agent import RandomAgent
from src.env import BilliardEnv


def evaluate_agent(env: BilliardEnv, agent, episodes: int = 100, seed: int = 42):
    """Ocenia agenta na danej liczbie epizodów i zwraca średni zwrot, skuteczność i długość"""
    rewards = []
    successes = []
    lengths = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            if hasattr(agent, "predict"):  # model z stable-baselines3
                action, _ = agent.predict(obs, deterministic=True)
            else:
                action = agent.select_action(obs, env)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        rewards.append(total_reward)
        successes.append(1.0 if info["all_cleared"] else 0.0)
        lengths.append(steps)

    return {
        "mean_reward": float(np.mean(rewards)),
        "success_rate": float(np.mean(successes)) * 100.0,
        "mean_length": float(np.mean(lengths)),
    }


if __name__ == "__main__":
    env = BilliardEnv(num_targets=3, max_steps=15)

    rand_stats = evaluate_agent(env, RandomAgent(), episodes=100)
    print("Random baseline:", rand_stats)

    greedy_stats = evaluate_agent(env, GreedyAgent(), episodes=100)
    print("Greedy baseline:", greedy_stats)

    os.makedirs("results", exist_ok=True)
    with open("results/baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {"random": rand_stats, "greedy": greedy_stats},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print("Zapisano wyniki baseline'ów w results/baseline_results.json")

    model_path = "results/models/ppo_billiard.zip"
    if os.path.exists(model_path):
        ppo_model = PPO.load(model_path, device="cpu")
        ppo_stats = evaluate_agent(env, ppo_model, episodes=100)
        print("PPO agent:", ppo_stats)
    else:
        print(f"Pominięto ewaluację PPO (brak pliku {model_path}).")