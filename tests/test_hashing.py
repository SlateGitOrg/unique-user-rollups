import numpy as np

from unique_user_rollups.hashing import splitmix64, splitmix64_int


def test_known_splitmix64_reference_values():
    # First outputs of the reference splitmix64 generator seeded with 0 and 1.
    out = splitmix64(np.array([0, 1], dtype=np.uint64))
    assert [int(v) for v in out] == [0xE220A8397B1DCDAF, 0x910A2DEC89025CC1]


def test_vector_and_scalar_agree():
    rng = np.random.default_rng(3)
    ids = rng.integers(0, 2**63, size=500, dtype=np.uint64)
    vector = splitmix64(ids)
    assert [int(v) for v in vector] == [splitmix64_int(int(i)) for i in ids]


def test_input_is_not_modified_and_shape_is_kept():
    ids = np.arange(12, dtype=np.uint64).reshape(3, 4)
    before = ids.copy()
    out = splitmix64(ids)
    assert out.shape == (3, 4) and out.dtype == np.uint64
    assert np.array_equal(ids, before)


def test_output_bits_are_balanced():
    out = splitmix64(np.arange(50_000, dtype=np.uint64))
    for bit in (0, 17, 40, 63):
        share = float(np.mean((out >> np.uint64(bit)) & np.uint64(1)))
        assert abs(share - 0.5) < 0.01
