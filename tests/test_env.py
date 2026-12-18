from __future__ import annotations

import unittest
import numpy as np
from stable_baselines3.common.env_checker import check_env

from src.env import BilliardEnv
from src.physics import Ball


class TestBilliardEnv(unittest.TestCase):
    def test_gymnasium_check_env(self) -> None:
        """Sprawdza zgodność środowiska z Gymnasium"""
        env = BilliardEnv(num_targets=3, max_steps=15)
        check_env(env, warn=True)

    def test_seed_reproducibility(self) -> None:
        """Sprawdza powtarzalność stanu początkowego i kroku dla tego samego ziarna"""
        env1 = BilliardEnv(num_targets=3, max_steps=15)
        env2 = BilliardEnv(num_targets=3, max_steps=15)

        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)
        np.testing.assert_allclose(obs1, obs2)

        action = np.array([0.25, 0.5], dtype=np.float32)
        next1, r1, term1, trunc1, _ = env1.step(action)
        next2, r2, term2, trunc2, _ = env2.step(action)

        np.testing.assert_allclose(next1, next2)
        self.assertEqual(r1, r2)
        self.assertEqual(term1, term2)
        self.assertEqual(trunc1, trunc2)

    def test_cue_potted_terminates_with_penalty(self) -> None:
        """Sprawdza przypadek brzegowy: wbicie białej bili kończy epizod karą"""
        env = BilliardEnv(num_targets=1, max_steps=15)
        env.reset(seed=42)

        # Ustawiamy białą bilę tuż obok narożnej łuzy (0, 0) i uderzamy w jej stronę
        env.cue_ball = Ball(pos=np.array([0.1, 0.1]), is_cue=True, active=True)
        target = Ball(pos=np.array([1.5, 0.5]), is_cue=False, active=True)
        env.balls = [env.cue_ball, target]

        # Kierunek -3*pi/4 -> u_theta = -0.75
        action = np.array([-0.75, 0.5], dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(action)

        self.assertTrue(info["cue_potted"])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        # Kara za krok (-1) + brak trafienia (-5) + wbicie białej (-20) = -26
        self.assertAlmostEqual(reward, -26.0, places=5)

    def test_all_cleared_terminates_with_bonus(self) -> None:
        """Sprawdza przypadek brzegowy: wbicie ostatniej bili kończy epizod bonusem"""
        env = BilliardEnv(num_targets=1, max_steps=15)
        env.reset(seed=42)

        # Ustawiamy białą bilę i jedyną bilę celową w linii do łuzy (1.0, 0.0)
        env.cue_ball = Ball(pos=np.array([1.0, 0.3]), is_cue=True, active=True)
        target = Ball(pos=np.array([1.0, 0.15]), is_cue=False, active=True)
        env.balls = [env.cue_ball, target]

        # Kierunek -pi/2 -> u_theta = -0.5
        action = np.array([-0.5, 0.5], dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(action)

        self.assertTrue(info["hit_target"])
        self.assertTrue(info["all_cleared"])
        self.assertFalse(info["cue_potted"])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        # -1 (krok) + 15 (wbicie) + 30 (wyczyszczenie) + 0.5 (trafienie) = 44.5
        self.assertAlmostEqual(reward, 44.5, places=5)

    def test_max_steps_truncation(self) -> None:
        """Sprawdza zakończenie epizodu po osiągnięciu limitu max_steps"""
        env = BilliardEnv(num_targets=1, max_steps=2)
        env.reset(seed=42)

        # Ustawiamy bile daleko od siebie i łuz, celujemy w pustą przestrzeń
        env.cue_ball = Ball(pos=np.array([0.5, 0.5]), is_cue=True, active=True)
        target = Ball(pos=np.array([1.5, 0.5]), is_cue=False, active=True)
        env.balls = [env.cue_ball, target]

        # Kierunek pi/2 z minimalną siłą
        action = np.array([0.5, -1.0], dtype=np.float32)

        _, _, term1, trunc1, _ = env.step(action)
        self.assertFalse(term1)
        self.assertFalse(trunc1)

        _, _, term2, trunc2, _ = env.step(action)
        self.assertFalse(term2)
        self.assertTrue(trunc2)

    def test_wall_bounce_stays_inside_table(self) -> None:
        """Sprawdza, czy bila po odbiciu od bandy pozostaje wewnątrz stołu"""
        env = BilliardEnv(num_targets=1, max_steps=15)
        env.reset(seed=42)

        action = np.array([0.0, 1.0], dtype=np.float32)
        env.step(action)

        r = env.physics.ball_radius
        for b in env.balls:
            if b.active:
                self.assertGreaterEqual(b.pos[0], r - 1e-6)
                self.assertLessEqual(b.pos[0], env.physics.width - r + 1e-6)
                self.assertGreaterEqual(b.pos[1], r - 1e-6)
                self.assertLessEqual(b.pos[1], env.physics.height - r + 1e-6)


if __name__ == "__main__":
    unittest.main()
