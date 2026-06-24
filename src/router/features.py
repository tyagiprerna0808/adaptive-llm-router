"""Featurize a request into the context vector the bandit conditions on.

Features are cheap and deterministic by design — routing must add negligible latency.
"""

from __future__ import annotations

import math
import re

import numpy as np

_CODE = re.compile(r"```|def |class |import |[{};]")

DIM = 5


def featurize(prompt: str) -> np.ndarray:
    """Map a prompt to a fixed 5-d feature vector: bias, length, code-ness, question, verbosity."""
    words = prompt.split()
    return np.array(
        [
            1.0,
            math.log1p(len(prompt)) / 10.0,
            1.0 if _CODE.search(prompt) else 0.0,
            1.0 if "?" in prompt else 0.0,
            min(len(words) / 100.0, 1.0),
        ],
        dtype=float,
    )
