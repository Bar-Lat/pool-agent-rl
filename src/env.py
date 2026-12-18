from __future__ import annotations

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.physics import Ball, BilliardPhysics, ShotResult


class BilliardEnv(gym.Env):
    """Środowisko RL dla uproszczonej symulacji gry w bilard"""

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_targets: int = 3,
        max_steps: int = 15,
        f_min: float = 0.1,
        f_max: float = 1.0,
        physics: BilliardPhysics | None = None,
    ) -> None:
        super().__init__()

        self.num_targets = num_targets
        self.max_steps = max_steps
        self.f_min = f_min
        self.f_max = f_max
        self.physics = physics if physics is not None else BilliardPhysics()

        # Przestrzeń akcji: [u_theta, u_F] w [-1, 1]^2
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Przestrzeń stanów: 2 + 11 * N wartości w [-1, 1]
        obs_dim = 2 + 11 * self.num_targets
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.balls: list[Ball] = []
        self.cue_ball: Ball | None = None
        self.current_step: int = 0

    def _sample_position(
        self,
        rng: np.random.Generator,
        existing_positions: list[np.ndarray],
        margin: float,
        min_pocket_dist: float,
        min_ball_dist: float,
        max_attempts: int = 1000,
    ) -> np.ndarray:
        """Losuje pozycję bili bez kolizji z bandami, łuzami i innymi bilami"""
        w, h = self.physics.width, self.physics.height

        for _ in range(max_attempts):
            pos = np.array(
                [
                    rng.uniform(margin, w - margin),
                    rng.uniform(margin, h - margin),
                ],
                dtype=np.float64,
            )

            # Zabezpieczenie przed pojawieniem się bili w łuzie
            pocket_dists = np.linalg.norm(self.physics.pockets - pos, axis=1)
            if np.any(pocket_dists < min_pocket_dist):
                continue

            # Zabezpieczenie przed nakładaniem się bil
            if any(
                np.linalg.norm(pos - other) < min_ball_dist
                for other in existing_positions
            ):
                continue

            return pos

        raise RuntimeError(
            "Nie udało się wylosować niepokrywającego się układu początkowego bil"
        )

    def _get_obs(self) -> np.ndarray:
        """Buduje wektor obserwacji o rozmiarze 2 + 11N"""
        assert self.cue_ball is not None
        w, h = self.physics.width, self.physics.height

        x_w = self.cue_ball.pos[0] / w
        y_w = self.cue_ball.pos[1] / h

        target_positions: list[float] = []
        active_flags: list[float] = []
        rel_vectors: list[float] = []
        pocket_angles: list[float] = []

        for target in self.balls[1:]:
            if target.active:
                x_i = target.pos[0] / w
                y_i = target.pos[1] / h

                target_positions.extend([x_i, y_i])
                active_flags.append(1.0)
                rel_vectors.extend([x_i - x_w, y_i - y_w])

                # Znormalizowane kąty kierunkowe od i-tej bili do 6 łuz
                diffs = self.physics.pockets - target.pos
                angles = np.arctan2(diffs[:, 1], diffs[:, 0]) / np.pi
                pocket_angles.extend(angles.tolist())
            else:
                target_positions.extend([0.0, 0.0])
                active_flags.append(0.0)
                rel_vectors.extend([0.0, 0.0])
                pocket_angles.extend([0.0] * 6)

        obs = np.array(
            [x_w, y_w, *target_positions, *active_flags, *rel_vectors, *pocket_angles],
            dtype=np.float32,
        )
        return np.clip(obs, -1.0, 1.0)

    def _compute_reward(self, result: ShotResult, all_cleared: bool) -> float:
        """Oblicza wzmocnienie r_t"""
        r_step = -1.0
        r_pot = result.potted_count * 15.0
        r_clear = 30.0 if all_cleared else 0.0
        r_hit = 0.5 if result.hit_target else 0.0

        r_foul = 0.0
        if not result.hit_target:
            r_foul -= 5.0
        if result.cue_potted:
            r_foul -= 20.0

        return r_step + r_pot + r_clear + r_hit + r_foul

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Resetuje środowisko i losuje nowy układ początkowy bil na stole"""
        super().reset(seed=seed)
        self.current_step = 0

        r = self.physics.ball_radius
        margin = r * 2.0
        min_pocket_dist = self.physics.pocket_radius + r * 2.0
        min_ball_dist = r * 2.5

        positions: list[np.ndarray] = []

        # Pozycja białej bili
        cue_pos = self._sample_position(
            self.np_random, positions, margin, min_pocket_dist, min_ball_dist
        )
        positions.append(cue_pos)
        self.cue_ball = Ball(pos=cue_pos, is_cue=True, active=True)
        self.balls = [self.cue_ball]

        # Pozycje bil celowych
        for _ in range(self.num_targets):
            target_pos = self._sample_position(
                self.np_random, positions, margin, min_pocket_dist, min_ball_dist
            )
            positions.append(target_pos)
            self.balls.append(Ball(pos=target_pos, is_cue=False, active=True))

        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Wykonuje uderzenie białą bilą i zwraca (obs, reward, terminated, truncated, info)"""
        assert self.cue_ball is not None, "Wywołaj reset() przed step()"

        u_theta = float(np.clip(action[0], -1.0, 1.0))
        u_f = float(np.clip(action[1], -1.0, 1.0))

        # Odwzorowanie akcji na kąt [-pi, pi] oraz siłę [F_min, F_max]
        angle_rad = u_theta * np.pi
        force = self.f_min + ((u_f + 1.0) * 0.5) * (self.f_max - self.f_min)

        self.physics.apply_shot(self.cue_ball, angle_rad, force)
        result = self.physics.step_until_stopped(self.balls)

        self.current_step += 1

        remaining_targets = sum(1 for b in self.balls[1:] if b.active)
        all_cleared = remaining_targets == 0

        reward = self._compute_reward(result, all_cleared)

        # Warunki zakończenia epizodu: sukces, porażka lub limit kroków
        terminated = all_cleared or result.cue_potted
        truncated = (not terminated) and (self.current_step >= self.max_steps)

        info = {
            "hit_target": result.hit_target,
            "potted_count": result.potted_count,
            "cue_potted": result.cue_potted,
            "remaining_targets": remaining_targets,
            "all_cleared": all_cleared,
            "physics_steps": result.steps,
        }

        return self._get_obs(), reward, terminated, truncated, info