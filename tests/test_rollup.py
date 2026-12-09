import polars as pl

from unique_user_rollups import rollup
from unique_user_rollups.generate import COUNTRIES, N_DAYS, N_PLAYERS, generate_events
from unique_user_rollups.hll import HyperLogLog
from unique_user_rollups.kll import KLL

from .conftest import d


def blobs(con, day=None):
    where = "" if day is None else f"WHERE day = DATE '{day}'"
    return con.execute(
        f"SELECT day, country, platform, sessions, hll, kll_session_sec "
        f"FROM daily_player_rollup {where} ORDER BY day, country, platform"
    ).fetchall()


def test_generator_matches_documented_shape(events):
    assert 250_000 <= events.height <= 350_000
    assert events["player_id"].n_unique() <= N_PLAYERS
    assert events["day"].n_unique() == N_DAYS
    assert set(events["country"].unique()) == set(COUNTRIES)
    assert set(events["platform"].unique()) == {"ios", "android"}


def test_generator_is_deterministic(events):
    assert generate_events().equals(events)


def test_retention_curve_is_close_to_documented(events):
    first = events.group_by("player_id").agg(pl.col("day").min().alias("install"))
    joined = events.join(first, on="player_id").with_columns(
        (pl.col("day") - pl.col("install")).dt.total_days().alias("age")
    )
    cohort = first.filter(pl.col("install") <= d("2026-03-10")).height
    for age, expected in ((1, 0.40), (7, 0.15)):
        returned = (
            joined.filter((pl.col("age") == age) & (pl.col("install") <= d("2026-03-10")))
            .select("player_id")
            .n_unique()
        )
        assert abs(returned / cohort - expected) < 0.06


def test_rollup_has_one_row_per_cell_and_sessions_add_up(ro_con, events):
    rows = blobs(ro_con)
    keys = [(r[0], r[1], r[2]) for r in rows]
    assert len(keys) == len(set(keys))
    assert sum(r[3] for r in rows) == events.height
    cells = events.select("day", "country", "platform").unique().height
    assert len(rows) == cells


def test_each_cell_sketch_counts_its_players_and_sessions(ro_con, events):
    row = blobs(ro_con, "2026-03-20")[0]
    day, country, platform, sessions, hll_blob, kll_blob = row
    cell = events.filter(
        (pl.col("day") == day) & (pl.col("country") == country) & (pl.col("platform") == platform)
    )
    assert sessions == cell.height
    assert abs(HyperLogLog.from_bytes(hll_blob).estimate() - cell["player_id"].n_unique()) <= 2
    assert KLL.from_bytes(kll_blob).n == cell.height


def test_rebuilding_any_day_gives_byte_identical_blobs(con, events):
    for day in (d("2026-03-01"), d("2026-03-22"), d("2026-04-14")):
        before = blobs(con, day)
        rollup.rebuild_day(con, events, day)
        assert blobs(con, day) == before


def test_rebuild_replaces_a_stale_day_without_touching_others(con, events):
    day = d("2026-03-10")
    con.execute("UPDATE daily_player_rollup SET sessions = -1 WHERE day = ?", [day])
    con.execute("DELETE FROM daily_player_rollup WHERE day = ? AND country = 'US'", [day])
    other_before = blobs(con, "2026-03-11")
    written = rollup.rebuild_day(con, events, day)
    assert written == len(blobs(con, day))
    assert all(r[3] > 0 for r in blobs(con, day))
    assert blobs(con, "2026-03-11") == other_before


def test_full_build_is_idempotent(con, events):
    before = blobs(con)
    rollup.build(con, events)
    assert blobs(con) == before
