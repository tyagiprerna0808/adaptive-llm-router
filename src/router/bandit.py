"""LinUCB contextual bandit (Li et al., 2010), pure NumPy.

Each arm keeps ridge-regression sufficient statistics ``A`` and ``b``; the score is the predicted
reward plus an upper-confidence bonus that shrinks as the arm is pulled, balancing explore/exploit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LinUCB:
    n_arms: int
    dim: int
    alpha: float = 1.0
    _A: list[np.ndarray] = field(init=False)
    _b: list[np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self._A = [np.eye(self.dim) for _ in range(self.n_arms)]
        self._b = [np.zeros(self.dim) for _ in range(self.n_arms)]

    def scores(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(self.n_arms)
        for a in range(self.n_arms):
            a_inv = np.linalg.inv(self._A[a])
            theta = a_inv @ self._b[a]
            out[a] = theta @ x + self.alpha * np.sqrt(x @ a_inv @ x)
        return out

    def select(self, x: np.ndarray) -> int:
        return int(np.argmax(self.scores(x)))

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        self._A[arm] += np.outer(x, x)
        self._b[arm] += reward * x
