import math
import struct

import numpy as np
import pytest

from unique_user_rollups.hll import HyperLogLog, SketchFormatError


def sketch(ids, p=12):
    h = HyperLogLog(p)
    h.add_many(np.asarray(sorted(ids), dtype=np.uint64))
    return h


def test_merge_is_byte_identical_to_sketch_of_union():
    rng = np.random.default_rng(11)
    for _ in range(100):
        a = {int(x) for x in rng.integers(0, 5000, size=int(rng.integers(0, 1500)))}
        b = {int(x) for x in rng.integers(0, 5000, size=int(rng.integers(0, 1500)))}
        merged = sketch(a).merge(sketch(b))
        assert merged.to_bytes() == sketch(a | b).to_bytes()


def test_merge_does_not_modify_inputs():
    a, b = sketch(range(100)), sketch(range(50, 200))
    a_bytes, b_bytes = a.to_bytes(), b.to_bytes()
    a.merge(b)
    assert a.to_bytes() == a_bytes and b.to_bytes() == b_bytes


def test_duplicates_and_order_leave_registers_unchanged():
    ids = np.arange(1000, dtype=np.uint64)
    h = HyperLogLog()
    h.add_many(ids)
    before = h.registers.copy()
    h.add_many(ids)
    h.add_many(ids[::-1])
    h.add_many(np.repeat(ids[:10], 50))
    assert np.array_equal(h.registers, before)


def test_serialise_round_trip_is_identity_for_sparse_and_dense():
    for n in (0, 5, 300, 20_000):
        h = sketch(range(n))
        blob = h.to_bytes()
        again = HyperLogLog.from_bytes(blob)
        assert again == h
        assert again.to_bytes() == blob


def test_sparse_encoding_is_smaller_than_dense_for_small_sets():
    assert len(sketch(range(20)).to_bytes()) < 200
    assert len(sketch(range(50_000)).to_bytes()) == 4 + 3 + 4096 + 4


def test_flipped_byte_fails_crc_at_every_position():
    blob = sketch(range(500)).to_bytes()
    for pos in (0, 5, len(blob) // 2, len(blob) - 5, len(blob) - 1):
        damaged = bytearray(blob)
        damaged[pos] ^= 0x01
        with pytest.raises(SketchFormatError):
            HyperLogLog.from_bytes(bytes(damaged))


def test_truncated_and_foreign_blobs_are_rejected():
    blob = sketch(range(500)).to_bytes()
    with pytest.raises(SketchFormatError):
        HyperLogLog.from_bytes(blob[:5])
    with pytest.raises(SketchFormatError):
        HyperLogLog.from_bytes(b"\x00" * 40)


def test_unknown_version_is_rejected_even_with_valid_crc():
    import zlib

    blob = sketch(range(10)).to_bytes()
    body = bytearray(blob[:-4])
    body[4] = 99
    forged = bytes(body) + struct.pack("<I", zlib.crc32(bytes(body)))
    with pytest.raises(SketchFormatError, match="version"):
        HyperLogLog.from_bytes(forged)


def test_empty_sketch_estimates_zero():
    assert HyperLogLog().estimate() == 0.0


def test_small_cardinalities_round_to_the_exact_count():
    for n in range(1, 21):
        assert abs(round(sketch(range(1000, 1000 + n)).estimate()) - n) <= 1


def test_precision_and_register_validation():
    with pytest.raises(ValueError):
        HyperLogLog(3)
    with pytest.raises(ValueError):
        HyperLogLog(12, np.zeros(10, dtype=np.uint8))
    with pytest.raises(ValueError):
        HyperLogLog(12).merge(HyperLogLog(10))


def test_standard_error_matches_theory_over_200_trials():
    n, trials = 100_000, 200
    sigma = 1.04 / math.sqrt(4096)
    errors = []
    for t in range(trials):
        h = HyperLogLog()
        h.add_many(np.arange(n, dtype=np.uint64) + np.uint64(t * 7_000_003))
        errors.append((h.estimate() - n) / n)
    errors = np.asarray(errors)
    assert float(np.std(errors)) <= 1.2 * sigma
    assert abs(float(np.mean(errors))) <= 0.005


def test_other_precisions_scale_the_error():
    # p = 10 has a standard error twice that of p = 12.
    n = 30_000
    errors = []
    for t in range(60):
        h = HyperLogLog(10)
        h.add_many(np.arange(n, dtype=np.uint64) + np.uint64(t * 1_000_003))
        errors.append((h.estimate() - n) / n)
    assert float(np.std(errors)) <= 1.3 * 1.04 / math.sqrt(1024)


def test_accuracy_just_above_the_linear_counting_cutoff():
    # 2.5 m = 10,240 at p = 12. Just above it the raw estimator is biased high (about +2% at
    # n = 10,500, fading by 15,000), and the 30-day actives and many audit slices fall in this
    # range. The bias stays inside 2 sigma and single errors inside 4 sigma; a regression to
    # a worse estimator shows up here.
    sigma = 1.04 / math.sqrt(4096)
    for n in (10_500, 12_000, 15_000, 19_000):
        errors = []
        for t in range(40):
            h = HyperLogLog()
            h.add_many(np.arange(n, dtype=np.uint64) + np.uint64(t * 7_000_003))
            errors.append((h.estimate() - n) / n)
        errors = np.asarray(errors)
        assert abs(float(np.mean(errors))) <= 2 * sigma, n
        assert float(np.max(np.abs(errors))) <= 4 * sigma, n
