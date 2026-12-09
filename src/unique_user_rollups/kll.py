"""KLL quantile sketch with NumPy-batched updates and key-seeded compaction.

Items live in levels; an item at level h stands for 2**h original values. When the sketch holds
more items than its total capacity, the lowest over-full level is sorted and every second item
(starting at a random offset) is promoted to the next level. The offset is a pure function of the
sketch seed and the compaction counter, so a sketch rebuilt from the same stream in the same order
is byte-identical. Items are stored as float32.
"""

from __future__ import annotations

import hashlib
import math
import struct
import zlib

import numpy as np

from .hashing import GOLDEN, MASK64, splitmix64_int
from .hll import SketchFormatError

DEFAULT_K = 200
_DECAY = 2.0 / 3.0
_MIN_CAPACITY = 8

_MAGIC = b"SKKL"
_VERSION = 1
_HEADER = struct.Struct("<4sBBHQIQB")  # magic, version, flags, k, seed, compactions, n, levels


def seed_from_key(key: str) -> int:
    """Stable 64-bit seed derived from a sketch key such as 'day|country|platform'."""
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


class KLL:
    """Streaming quantile sketch; rank error shrinks in proportion to 1/k (tested at k = 200)."""

    def __init__(self, k: int = DEFAULT_K, key: str = "", seed: int | None = None) -> None:
        if not 8 <= k <= 65535:
            raise ValueError("k must be in [8, 65535]")
        self.k = k
        self.seed = seed_from_key(key) if seed is None else seed & MASK64
        self.compactions = 0
        self.n = 0
        self.levels: list[np.ndarray] = [np.empty(0, dtype=np.float32)]

    def _capacity(self, level: int) -> int:
        depth = len(self.levels) - 1 - level
        return max(_MIN_CAPACITY, math.ceil(self.k * _DECAY**depth))

    def add_many(self, values: np.ndarray | list[float]) -> None:
        arr = np.asarray(values, dtype=np.float32).ravel()
        if arr.size == 0:
            return
        if not np.all(np.isfinite(arr)):
            raise ValueError("KLL values must be finite")
        self.levels[0] = np.concatenate([self.levels[0], arr])
        self.n += int(arr.size)
        self._compress()

    def _compress(self) -> None:
        while True:
            total = sum(len(level) for level in self.levels)
            if total <= sum(self._capacity(h) for h in range(len(self.levels))):
                return
            for h in range(len(self.levels)):
                if len(self.levels[h]) > self._capacity(h):
                    self._compact(h)
                    break

    def _compact(self, h: int) -> None:
        items = np.sort(self.levels[h])
        leftover = items[:0]
        if len(items) % 2:
            leftover = items[-1:]
            items = items[:-1]
        offset = splitmix64_int((self.seed + self.compactions * GOLDEN) & MASK64) >> 63
        promoted = items[offset::2]
        self.compactions += 1
        if h + 1 == len(self.levels):
            self.levels.append(np.empty(0, dtype=np.float32))
        self.levels[h] = leftover
        self.levels[h + 1] = np.concatenate([self.levels[h + 1], promoted])

    def merge(self, other: KLL) -> KLL:
        """Return a new sketch of both streams; neither input is modified."""
        if other.k != self.k:
            raise ValueError(f"cannot merge k={self.k} with k={other.k}")
        out = KLL(self.k, seed=self.seed)
        out.compactions = self.compactions + other.compactions
        out.n = self.n + other.n
        depth = max(len(self.levels), len(other.levels))
        out.levels = []
        for h in range(depth):
            a = self.levels[h] if h < len(self.levels) else np.empty(0, dtype=np.float32)
            b = other.levels[h] if h < len(other.levels) else np.empty(0, dtype=np.float32)
            out.levels.append(np.concatenate([a, b]))
        out._compress()
        return out

    def _weighted(self) -> tuple[np.ndarray, np.ndarray]:
        items = np.concatenate(self.levels)
        weights = np.concatenate(
            [np.full(len(level), 1 << h, dtype=np.int64) for h, level in enumerate(self.levels)]
        )
        order = np.argsort(items, kind="stable")
        return items[order], weights[order]

    def quantile(self, q: float) -> float:
        """Value whose estimated rank first reaches q; monotone non-decreasing in q."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        if self.n == 0:
            raise ValueError("quantile of an empty sketch")
        items, weights = self._weighted()
        cumulative = np.cumsum(weights)
        index = int(np.searchsorted(cumulative, q * self.n, side="left"))
        return float(items[min(index, len(items) - 1)])

    def rank(self, x: float) -> float:
        """Estimated fraction of the stream that is <= x."""
        if self.n == 0:
            raise ValueError("rank on an empty sketch")
        items, weights = self._weighted()
        return float(weights[items <= np.float32(x)].sum() / self.n)

    def to_bytes(self) -> bytes:
        header = _HEADER.pack(
            _MAGIC, _VERSION, 0, self.k, self.seed, self.compactions, self.n, len(self.levels)
        )
        lengths = struct.pack(f"<{len(self.levels)}I", *(len(level) for level in self.levels))
        items = b"".join(level.astype("<f4").tobytes() for level in self.levels)
        body = header + lengths + items
        return body + struct.pack("<I", zlib.crc32(body))

    @classmethod
    def from_bytes(cls, data: bytes) -> KLL:
        if len(data) < _HEADER.size + 4:
            raise SketchFormatError("KLL blob is too short")
        body, (crc,) = data[:-4], struct.unpack("<I", data[-4:])
        if zlib.crc32(body) != crc:
            raise SketchFormatError("KLL blob failed its CRC32 check")
        magic, version, _flags, k, seed, compactions, n, nlevels = _HEADER.unpack_from(body)
        if magic != _MAGIC:
            raise SketchFormatError("not a KLL blob")
        if version != _VERSION:
            raise SketchFormatError(f"unsupported KLL format version {version}")
        if nlevels < 1 or not 8 <= k:
            raise SketchFormatError("invalid KLL header")
        pos = _HEADER.size
        if len(body) < pos + 4 * nlevels:
            raise SketchFormatError("KLL level table is truncated")
        lengths = struct.unpack_from(f"<{nlevels}I", body, pos)
        pos += 4 * nlevels
        if len(body) != pos + 4 * sum(lengths):
            raise SketchFormatError("KLL item payload has the wrong length")
        sketch = cls(k, seed=seed)
        sketch.compactions = compactions
        sketch.n = n
        sketch.levels = []
        for length in lengths:
            sketch.levels.append(np.frombuffer(body, dtype="<f4", count=length, offset=pos).copy())
            pos += 4 * length
        if sum(len(level) << h for h, level in enumerate(sketch.levels)) != n:
            raise SketchFormatError("KLL weights do not add up to n")
        return sketch
