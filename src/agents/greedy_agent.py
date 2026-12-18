from __future__ import annotations

import numpy as np

from src.agents.base import BaseAgent
from src.env import BilliardEnv


class GreedyAgent(BaseAgent):
    """Zachłanny agent bazowy celujący w najłatwiejsze wbicie przy użyciu metody ghost ball"""

    def __init__(self, default_force: float = 0.6) -> None:
        self.default_force = default_force

    def select_action(self, obs: np.ndarray, env: BilliardEnv) -> np.ndarray:
        assert env.cue_ball is not None
        cue_pos = env.cue_ball.pos
        r = env.physics.ball_radius
        pockets = env.physics.pockets

        best_score = -np.inf
        best_angle = 0.0

        for target in env.balls[1:]:
            if not target.active:
                continue

            for pocket in pockets:
                # Wektor od bili celowej do łuzy
                to_pocket = pocket - target.pos
                dist_tp = float(np.linalg.norm(to_pocket))
                if dist_tp < 1e-6:
                    continue
                dir_tp = to_pocket / dist_tp

                # Ghost ball, czyli gdzie musi się znaleźć środek białej bili w momencie uderzenia
                ghost_pos = target.pos - dir_tp * (2.0 * r)

                to_ghost = ghost_pos - cue_pos
                dist_cg = float(np.linalg.norm(to_ghost))
                if dist_cg < 1e-6:
                    continue
                dir_cg = to_ghost / dist_cg

                # Iloczyn skalarny: 1.0 = idealnie na wprost, <= 0 = strzał niemożliwy
                alignment = float(np.dot(dir_cg, dir_tp))
                if alignment <= 0.1:
                    continue

                # Ocena strzału: im większy alignment i im mniejsza łączna odległość, tym lepiej
                score = alignment / (dist_cg + dist_tp + 0.1)
                if score > best_score:
                    best_score = score
                    best_angle = float(np.arctan2(dir_cg[1], dir_cg[0]))

        # Jeśli nie ma dobrego strzału do łuzy, uderz prosto w najbliższą aktywną bilę
        if best_score == -np.inf:
            active_targets = [b for b in env.balls[1:] if b.active]
            if active_targets:
                nearest = min(
                    active_targets,
                    key=lambda b: float(np.linalg.norm(b.pos - cue_pos)),
                )
                diff = nearest.pos - cue_pos
                best_angle = float(np.arctan2(diff[1], diff[0]))

        u_theta = float(np.clip(best_angle / np.pi, -1.0, 1.0))
        u_f = float(np.clip(self.default_force, -1.0, 1.0))
        return np.array([u_theta, u_f], dtype=np.float32)


if __name__ == "__main__":
    env = BilliardEnv(num_targets=3, max_steps=15)
    agent = GreedyAgent()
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