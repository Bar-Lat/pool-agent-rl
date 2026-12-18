from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np


class BaseAgent(ABC):
    @abstractmethod
    def select_action(self, obs: np.ndarray, env=None) -> np.ndarray:
        """Zwraca akcję [u_theta, u_F] w zakresie [-1, 1]^2"""
        raise NotImplementedError