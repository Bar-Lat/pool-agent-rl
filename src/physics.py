from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Ball:
    pos: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    is_cue: bool = False
    active: bool = True

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64)
        self.vel = np.asarray(self.vel, dtype=np.float64)


@dataclass
class ShotResult:
    hit_target: bool = False
    potted_count: int = 0
    cue_potted: bool = False
    steps: int = 0


class BilliardPhysics:
    """Symulator 2D stołu bilardowego"""

    def __init__(
        self,
        width: float = 2.0,
        height: float = 1.0,
        ball_radius: float = 0.025,
        pocket_radius: float | None = None,
        friction_decel: float = 0.6,
        max_speed: float = 2.2,
        dt: float = 0.01,
        restitution_wall: float = 0.85,
        stop_eps: float = 1e-3,
        max_steps: int = 2000,
    ) -> None:
        self.width = width
        self.height = height
        self.ball_radius = ball_radius
        self.pocket_radius = (
            pocket_radius if pocket_radius is not None else ball_radius * 2.1
        )
        self.friction_decel = friction_decel
        self.max_speed = max_speed
        self.dt = dt
        self.restitution_wall = restitution_wall
        self.stop_eps = stop_eps
        self.max_steps = max_steps

        self.pockets: np.ndarray = np.array(
            [
                [0.0, 0.0],
                [width / 2.0, 0.0],
                [width, 0.0],
                [0.0, height],
                [width / 2.0, height],
                [width, height],
            ],
            dtype=np.float64,
        )

    def apply_shot(self, cue_ball: Ball, angle_rad: float, force: float) -> None:
        """Ustawia prędkość początkową białej bili na podstawie kąta i siły [0.1, 1.0]"""
        speed = float(np.clip(force, 0.0, 1.0)) * self.max_speed
        cue_ball.vel = np.array(
            [np.cos(angle_rad) * speed, np.sin(angle_rad) * speed],
            dtype=np.float64,
        )

    def all_stopped(self, balls: list[Ball]) -> bool:
        """Sprawdza, czy wszystkie aktywne bile na stole zatrzymały się"""
        eps_sq = self.stop_eps * self.stop_eps
        for b in balls:
            if b.active:
                vx, vy = float(b.vel[0]), float(b.vel[1])
                if vx * vx + vy * vy > eps_sq:
                    return False
        return True

    def _update_positions_and_walls(self, balls: list[Ball], dt: float) -> None:
        """Aktualizuje położenia bil, uwzględnia tarcie oraz odbicia od band"""
        r = self.ball_radius
        w = self.width
        h = self.height
        rw = self.restitution_wall
        decel = self.friction_decel * dt
        eps = self.stop_eps

        for b in balls:
            if not b.active:
                continue

            vx = float(b.vel[0])
            vy = float(b.vel[1])
            px = float(b.pos[0]) + vx * dt
            py = float(b.pos[1]) + vy * dt

            speed_sq = vx * vx + vy * vy
            if speed_sq > 0.0:
                speed = speed_sq ** 0.5
                new_speed = speed - decel
                if new_speed <= eps:
                    vx = 0.0
                    vy = 0.0
                else:
                    scale = new_speed / speed
                    vx *= scale
                    vy *= scale

            if px - r < 0.0:
                px = r
                vx = abs(vx) * rw
            elif px + r > w:
                px = w - r
                vx = -abs(vx) * rw

            if py - r < 0.0:
                py = r
                vy = abs(vy) * rw
            elif py + r > h:
                py = h - r
                vy = -abs(vy) * rw

            b.pos[0], b.pos[1] = px, py
            b.vel[0], b.vel[1] = vx, vy

    def _resolve_collisions(self, balls: list[Ball]) -> bool:
        """Rozwiązuje sprężyste zderzenia między bilami i wykrywa kontakt z białą bilą"""
        hit_target = False
        min_dist = self.ball_radius * 2.0
        min_dist_sq = min_dist * min_dist
        n = len(balls)

        for i in range(n):
            b1 = balls[i]
            if not b1.active:
                continue
            for j in range(i + 1, n):
                b2 = balls[j]
                if not b2.active:
                    continue

                dx = float(b1.pos[0] - b2.pos[0])
                dy = float(b1.pos[1] - b2.pos[1])
                dist_sq = dx * dx + dy * dy

                if 0.0 < dist_sq < min_dist_sq:
                    dist = dist_sq ** 0.5
                    nx = dx / dist
                    ny = dy / dist
                    overlap = (min_dist - dist) * 0.5

                    b1.pos[0] += nx * overlap
                    b1.pos[1] += ny * overlap
                    b2.pos[0] -= nx * overlap
                    b2.pos[1] -= ny * overlap

                    rvx = float(b1.vel[0] - b2.vel[0])
                    rvy = float(b1.vel[1] - b2.vel[1])
                    vel_along_normal = rvx * nx + rvy * ny

                    if vel_along_normal < 0.0:
                        ix = nx * vel_along_normal
                        iy = ny * vel_along_normal
                        b1.vel[0] -= ix
                        b1.vel[1] -= iy
                        b2.vel[0] += ix
                        b2.vel[1] += iy

                        if b1.is_cue or b2.is_cue:
                            hit_target = True

        return hit_target

    def _check_pockets(self, balls: list[Ball]) -> tuple[int, bool]:
        """Sprawdza wpadnięcie bil do łuz  zwraca liczbę wbitych bil celowych i flagę białej bili"""
        potted_count = 0
        cue_potted = False
        pr_sq = self.pocket_radius * self.pocket_radius
        pockets = [(float(p[0]), float(p[1])) for p in self.pockets]

        for b in balls:
            if not b.active:
                continue
            px, py = float(b.pos[0]), float(b.pos[1])
            for kx, ky in pockets:
                dx = px - kx
                dy = py - ky
                if dx * dx + dy * dy < pr_sq:
                    b.active = False
                    b.vel[0] = 0.0
                    b.vel[1] = 0.0
                    if b.is_cue:
                        cue_potted = True
                    else:
                        potted_count += 1
                    break

        return potted_count, cue_potted

    def step_substep(self, balls: list[Ball], dt: float) -> tuple[bool, int, bool]:
        """Wykonuje pojedynczy podkrok symulacji (ruch, zderzenia, sprawdzenie łuz)"""
        self._update_positions_and_walls(balls, dt)
        hit_target = self._resolve_collisions(balls)
        potted_count, cue_potted = self._check_pockets(balls)
        return hit_target, potted_count, cue_potted

    def step_until_stopped(
        self, balls: list[Ball], substeps: int = 2
    ) -> ShotResult:
        """
        Wykonuje symulację od momentu uderzenia do całkowitego zatrzymania bil.
        Parametr substeps dzieli krok dt=0.01s, aby zapobiec przenikaniu szybkich bil.
        """
        result = ShotResult()
        sub_dt = self.dt / max(1, substeps)

        for step in range(1, self.max_steps + 1):
            for _ in range(substeps):
                hit, potted, cue_potted = self.step_substep(balls, sub_dt)
                if hit:
                    result.hit_target = True
                result.potted_count += potted
                if cue_potted:
                    result.cue_potted = True

            result.steps = step

            if result.cue_potted or self.all_stopped(balls):
                break

        return result