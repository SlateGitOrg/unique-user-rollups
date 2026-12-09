"""64-bit splitmix64 finaliser, vectorised over uint64 ids.

All arithmetic is modulo 2**64 on fixed-width integers, so results do not depend on the
platform, the NumPy build or the byte order of the machine.
"""

from __future__ import annotations

import numpy as np

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
_MUL1 = 0xBF58476D1CE4E5B9
_MUL2 = 0x94D049BB133111EB


def splitmix64(values: np.ndarray | list[int]) -> np.ndarray:
    """Hash an array of uint64 values; returns a uint64 array of the same shape."""
    x = np.array(values, dtype=np.uint64, copy=True)
    with np.errstate(over="ignore"):
        x += np.uint64(GOLDEN)
        x ^= x >> np.uint64(30)
        x *= np.uint64(_MUL1)
        x ^= x >> np.uint64(27)
        x *= np.uint64(_MUL2)
        x ^= x >> np.uint64(31)
    return x


def splitmix64_int(value: int) -> int:
    """Scalar splitmix64 on a Python int; identical to `splitmix64` element for element."""
    z = (value + GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * _MUL1) & MASK64
    z = ((z ^ (z >> 27)) * _MUL2) & MASK64
    return z ^ (z >> 31)
