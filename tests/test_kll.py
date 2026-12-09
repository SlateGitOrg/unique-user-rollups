import numpy as np
import pytest

from unique_user_rollups.hll import SketchFormatError
from unique_user_rollups.kll import KLL


def rank_error(sorted_values: np.ndarray, x: float, q: float) -> float:
    lo = np.searchsorted(sorted_values, x, side="left") / len(sorted_values)
    hi = np.searchsorted(sorted_values, x, side="right") / len(sorted_values)
    return max(lo - q, q - hi, 0.0)


def stream(seed: int, n: int = 100_000) -> np.ndarray:
    return np.random.default_rng(seed).lognormal(6.0, 0.9, size=n).astype(np.float32)


def test_rank_error_single_sketch_over_20_streams():
    for seed in range(20):
        values = stream(seed)
        sk = KLL(200, key=f"s{seed}")
        for chunk in np.array_split(values, 7):
            sk.add_many(chunk)
        ordered = np.sort(values)
        for q in (0.5, 0.95, 0.99):
            assert rank_error(ordered, sk.quantile(q), q) <= 0.025


def test_rank_error_after_merging_30_daily_sketches():
    for seed in range(20):
        values = stream(100 + seed)
        parts = np.array_split(values, 30)
        merged = None
        for day, part in enumerate(parts):
            sk = KLL(200, key=f"day{day}")
            sk.add_many(part)
            merged = sk if merged is None else merged.merge(sk)
        assert merged.n == len(values)
        ordered = np.sort(values)
        for q in (0.5, 0.95, 0.99):
            assert rank_error(ordered, merged.quantile(q), q) <= 0.025


def test_quantiles_are_monotone_in_q():
    sk = KLL(200, key="mono")
    sk.add_many(stream(5, 20_000))
    qs = np.linspace(0, 1, 101)
    values = [sk.quantile(float(q)) for q in qs]
    assert values == sorted(values)


def test_small_stream_is_exact():
    sk = KLL(200, key="small")
    sk.add_many([5.0, 1.0, 3.0, 2.0, 4.0])
    assert sk.quantile(0.0) == 1.0
    assert sk.quantile(0.5) == 3.0
    assert sk.quantile(1.0) == 5.0
    assert sk.rank(3.0) == pytest.approx(0.6)


def test_rebuild_is_byte_identical_and_depends_on_the_key():
    values = stream(9, 30_000)
    first, second, other = KLL(200, key="a"), KLL(200, key="a"), KLL(200, key="b")
    for sk in (first, second, other):
        sk.add_many(values)
    assert first.to_bytes() == second.to_bytes()
    assert first.to_bytes() != other.to_bytes()


def test_sketch_stays_small():
    sk = KLL(200, key="size")
    sk.add_many(stream(1, 200_000))
    assert sum(len(level) for level in sk.levels) < 1000


def test_merge_leaves_inputs_untouched_and_adds_counts():
    a, b = KLL(200, key="a"), KLL(200, key="b")
    a.add_many(stream(1, 5000))
    b.add_many(stream(2, 7000))
    a_bytes, b_bytes = a.to_bytes(), b.to_bytes()
    merged = a.merge(b)
    assert merged.n == 12_000
    assert a.to_bytes() == a_bytes and b.to_bytes() == b_bytes


def test_serialise_round_trip_and_crc():
    sk = KLL(200, key="rt")
    sk.add_many(stream(4, 50_000))
    blob = sk.to_bytes()
    again = KLL.from_bytes(blob)
    assert again.to_bytes() == blob and again.quantile(0.95) == sk.quantile(0.95)
    damaged = bytearray(blob)
    damaged[len(blob) // 2] ^= 0x01
    with pytest.raises(SketchFormatError):
        KLL.from_bytes(bytes(damaged))


def test_input_validation():
    with pytest.raises(ValueError):
        KLL(2)
    sk = KLL(200)
    with pytest.raises(ValueError):
        sk.add_many([1.0, float("nan")])
    with pytest.raises(ValueError):
        sk.quantile(0.5)
    sk.add_many([1.0])
    with pytest.raises(ValueError):
        sk.quantile(1.5)
    with pytest.raises(ValueError):
        sk.merge(KLL(100))
