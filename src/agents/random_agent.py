from __future__ import annotations

import numpy as np

from src.agents.base import BaseAgent
from src.env import BilliardEnv


class RandomAgent(BaseAgent):
    """Agent wybierający akcje losowo z przestrzeni akcji [-1, 1]^2"""

    def select_action(self, obs: np.ndarray, env: BilliardEnv | None = None) -> np.ndarray:
        """Zwraca losową akcję z przestrzeni akcji środowiska"""
        _ = obs
        if env is not None:
            return env.action_space.sample()
        return np.random.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)


if __name__ == "__main__":
    env = BilliardEnv(num_targets=3, max_steps=15)
    agent = RandomAgent()
    obs, _ = env.reset(seed=42)
    print("Rozmiar obserwacji:", obs.shape)

    done = False
    total_reward = 0.0
    while not done:
        action = agent.select_action(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        print(f"nagroda={reward:.1f}, info={info}")

    print("Suma nagród w epizodzie:", total_reward)
