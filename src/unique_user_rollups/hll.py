"""HyperLogLog with dense uint8 registers and a versioned, checksummed byte format.

The 64-bit hash is split into a `p`-bit register index (the top bits) and the remaining
`64 - p` bits, whose leading-zero count plus one is the rank stored in the register. Merging
is a register-wise maximum, which makes it exact: the merge of the sketches of two sets is the
sketch of their union, register for register.
"""

from __future__ import annotations

import math
import struct
import zlib

import numpy as np

from .hashing import splitmix64

MIN_P = 4
MAX_P = 16
DEFAULT_P = 12

_MAGIC = b"SKHL"
_VERSION = 1
_HEADER = struct.Struct("<4sBBB")  # magic, version, p, encoding
_DENSE = 0
_SPARSE = 1


class SketchFormatError(ValueError):
    """Raised when serialised sketch bytes are corrupt, truncated or of an unknown version."""


def _bit_length_u64(values: np.ndarray) -> np.ndarray:
    """Exact bit length of each uint64 value (0 for 0), without float rounding."""
    hi = (values >> np.uint64(32)).astype(np.float64)
    lo = (values & np.uint64(0xFFFFFFFF)).astype(np.float64)
    _, hi_exp = np.frexp(hi)
    _, lo_exp = np.frexp(lo)
    return np.where(hi > 0, hi_exp + 32, lo_exp).astype(np.int64)


def _alpha(m: int) -> float:
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


class HyperLogLog:
    """Cardinality sketch with `2**p` one-byte registers."""

    def __init__(self, p: int = DEFAULT_P, registers: np.ndarray | None = None) -> None:
        if not MIN_P <= p <= MAX_P:
            raise ValueError(f"precision p must be in [{MIN_P}, {MAX_P}], got {p}")
        self.p = p
        self.m = 1 << p
        if registers is None:
            self.registers = np.zeros(self.m, dtype=np.uint8)
        else:
            regs = np.asarray(registers, dtype=np.uint8)
            if regs.shape != (self.m,):
                raise ValueError(f"expected {self.m} registers, got shape {regs.shape}")
            if regs.size and int(regs.max()) > 64 - p + 1:
                raise ValueError("register value out of range for this precision")
            self.registers = regs.copy()

    @property
    def standard_error(self) -> float:
        return 1.04 / math.sqrt(self.m)

    def add_many(self, ids: np.ndarray | list[int]) -> None:
        """Add uint64 ids. Duplicates and ordering have no effect on the registers."""
        arr = np.asarray(ids, dtype=np.uint64)
        if arr.size == 0:
            return
        h = splitmix64(arr)
        index = (h >> np.uint64(64 - self.p)).astype(np.intp)
        rest = h & np.uint64((1 << (64 - self.p)) - 1)
        rank = ((64 - self.p) - _bit_length_u64(rest) + 1).astype(np.uint8)
        np.maximum.at(self.registers, index, rank)

    def merge(self, other: HyperLogLog) -> HyperLogLog:
        """Return a new sketch equal to the sketch of the union of both inputs."""
        if other.p != self.p:
            raise ValueError(f"cannot merge precision {self.p} with {other.p}")
        return HyperLogLog(self.p, np.maximum(self.registers, other.registers))

    def estimate(self) -> float:
        """Raw HLL estimate with linear counting below 2.5 m (64-bit hashes need no upper fix)."""
        m = self.m
        zeros = int(np.count_nonzero(self.registers == 0))
        harmonic = float(np.sum(np.exp2(-self.registers.astype(np.float64))))
        raw = _alpha(m) * m * m / harmonic
        if raw <= 2.5 * m and zeros > 0:
            return m * math.log(m / zeros)
        return raw

    def to_bytes(self) -> bytes:
        """Serialise: header, payload (sparse when smaller, else dense), CRC32 of all before it.

        The encoding choice depends only on the registers, so equal sketches always produce
        equal bytes.
        """
        nonzero = np.flatnonzero(self.registers)
        if len(nonzero) * 3 + 2 < self.m:
            encoding = _SPARSE
            payload = struct.pack("<H", len(nonzero)) + b"".join(
                struct.pack("<HB", int(i), int(self.registers[i])) for i in nonzero
            )
        else:
            encoding = _DENSE
            payload = self.registers.tobytes()
        body = _HEADER.pack(_MAGIC, _VERSION, self.p, encoding) + payload
        return body + struct.pack("<I", zlib.crc32(body))

    @classmethod
    def from_bytes(cls, data: bytes) -> HyperLogLog:
        if len(data) < _HEADER.size + 4:
            raise SketchFormatError("HLL blob is too short")
        body, (crc,) = data[:-4], struct.unpack("<I", data[-4:])
        if zlib.crc32(body) != crc:
            raise SketchFormatError("HLL blob failed its CRC32 check")
        magic, version, p, encoding = _HEADER.unpack_from(body)
        if magic != _MAGIC:
            raise SketchFormatError("not an HLL blob")
        if version != _VERSION:
            raise SketchFormatError(f"unsupported HLL format version {version}")
        if not MIN_P <= p <= MAX_P:
            raise SketchFormatError(f"invalid precision {p}")
        payload = body[_HEADER.size :]
        registers = np.zeros(1 << p, dtype=np.uint8)
        if encoding == _DENSE:
            if len(payload) != registers.size:
                raise SketchFormatError("dense HLL payload has the wrong length")
            registers[:] = np.frombuffer(payload, dtype=np.uint8)
        elif encoding == _SPARSE:
            (count,) = struct.unpack_from("<H", payload)
            if len(payload) != 2 + 3 * count:
                raise SketchFormatError("sparse HLL payload has the wrong length")
            for i in range(count):
                idx, val = struct.unpack_from("<HB", payload, 2 + 3 * i)
                if idx >= registers.size:
                    raise SketchFormatError("sparse HLL register index out of range")
                registers[idx] = val
        else:
            raise SketchFormatError(f"unknown HLL encoding {encoding}")
        try:
            return cls(p, registers)
        except ValueError as exc:
            raise SketchFormatError(str(exc)) from exc

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, HyperLogLog)
            and self.p == other.p
            and bool(np.array_equal(self.registers, other.registers))
        )

    __hash__ = None  # type: ignore[assignment]
