from __future__ import annotations

import os
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.monitor import load_results


def plot_learning_curve(
    log_dir: str = "results/logs",
    output_path: str = "results/plots/ppo_learning_curve.png",
    window: int = 50,
) -> None:
    """Generuje i zapisuje wykres krzywej uczenia na podstawie logów Monitor"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = load_results(log_dir)
    rewards = df["r"].to_numpy()
    episodes = np.arange(1, len(rewards) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, rewards, alpha=0.25, label="Nagroda w danym epizodzie")

    if len(rewards) >= window:
        rolling = np.convolve(rewards, np.ones(window) / window, mode="valid")
        plt.plot(
            episodes[window - 1 :],
            rolling,
            linewidth=2,
            label=f"Średnia z {window} epizodów",
        )

    plt.xlabel("Epizod")
    plt.ylabel("Sumaryczna nagroda")
    plt.title("Proces uczenia agenta PPO")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"Zapisano wykres w {output_path}")


if __name__ == "__main__":
    plot_learning_curve()