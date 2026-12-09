import math
from datetime import timedelta

import duckdb
import numpy as np
import pytest

from unique_user_rollups import exact, query
from unique_user_rollups.hll import HyperLogLog

from .conftest import d

SIGMA = 1.04 / math.sqrt(4096)


def test_thirty_day_actives_is_within_three_sigma_and_naive_sum_overstates(ro_con, events_path):
    start, end = d("2026-03-15"), d("2026-04-13")
    truth = exact.actives(events_path, start, end)
    got = query.actives(ro_con, start, end)
    assert abs(got.estimate - truth) / truth <= 3 * SIGMA
    naive = query.naive_sum_dau(ro_con, start, end)
    assert naive / truth >= 2.5
    assert exact.sum_daily_actives(events_path, start, end) / truth >= 2.5


def test_actives_over_slices_match_exact(ro_con, events_path):
    cases = [
        (d("2026-03-01"), d("2026-03-07"), ["US"], None),
        (d("2026-03-10"), d("2026-04-01"), ["BR", "IN"], ["android"]),
        (d("2026-04-14"), d("2026-04-14"), None, ["ios"]),
    ]
    for start, end, countries, platforms in cases:
        truth = exact.actives(events_path, start, end, countries, platforms)
        got = query.actives(ro_con, start, end, countries, platforms).estimate
        assert abs(got - truth) / truth <= 3 * SIGMA


def test_merging_daily_sketches_equals_one_sketch_over_the_window(ro_con, events):
    start, end = d("2026-03-05"), d("2026-03-12")
    window = events.filter((events["day"] >= start) & (events["day"] <= end))
    direct = HyperLogLog()
    direct.add_many(window["player_id"].to_numpy())
    assert query.actives(ro_con, start, end).estimate == direct.estimate()


def test_empty_slices_raise_the_same_error_for_actives_and_quantile(ro_con):
    slices = [
        (d("2027-01-01"), d("2027-01-02"), None, None),  # outside the built days
        (d("2026-04-01"), d("2026-03-01"), None, None),  # start after end
        (d("2026-03-01"), d("2026-03-10"), ["XX"], None),  # unknown country
        (d("2026-03-01"), d("2026-03-10"), None, ["switch"]),  # unknown platform
    ]
    for start, end, countries, platforms in slices:
        with pytest.raises(ValueError, match="no rollup rows match"):
            query.actives(ro_con, start, end, countries, platforms)
        with pytest.raises(ValueError, match="no rollup rows match"):
            query.naive_sum_dau(ro_con, start, end, countries, platforms)
        with pytest.raises(ValueError, match="no rollup rows match"):
            query.quantile(ro_con, 0.5, start, end, countries, platforms)


def test_rows_read_counts_only_rollup_rows(ro_con):
    result = query.actives(ro_con, d("2026-03-01"), d("2026-03-01"), ["US"], ["ios"])
    assert result.rollup_rows_read == 1


def test_iso_week_parsing():
    assert query.parse_iso_week("2026-W14") == (d("2026-03-30"), d("2026-04-05"))
    with pytest.raises(ValueError):
        query.parse_iso_week("2026-14")


def test_android_p95_regression_is_recovered_and_ios_is_flat(ro_con, events_path):
    w11, w14 = query.parse_iso_week("2026-W11"), query.parse_iso_week("2026-W14")

    def p95(platform, week):
        sketch = query.quantile(ro_con, 0.95, *week, platforms=[platform]).value
        truth = exact.quantile(events_path, 0.95, *week, platforms=[platform])
        return sketch, truth

    a11, a14 = p95("android", w11), p95("android", w14)
    i11, i14 = p95("ios", w11), p95("ios", w14)
    assert a14[0] >= 1.30 * a11[0]
    assert a14[1] >= 1.30 * a11[1]
    assert abs(i14[0] / i11[0] - 1) < 0.05
    assert abs(i14[1] / i11[1] - 1) < 0.05


def test_android_median_moves_only_slightly(ro_con):
    w11, w14 = query.parse_iso_week("2026-W11"), query.parse_iso_week("2026-W14")
    before = query.quantile(ro_con, 0.5, *w11, platforms=["android"]).value
    after = query.quantile(ro_con, 0.5, *w14, platforms=["android"]).value
    assert 1.0 < after / before < 1.15


def test_brazil_campaign_lifts_daily_actives(ro_con):
    campaign = d("2026-03-15")
    prior = query.daily_actives(
        ro_con, campaign - timedelta(days=7), campaign - timedelta(days=1), ["BR"]
    )
    during = query.daily_actives(ro_con, campaign, campaign + timedelta(days=2), ["BR"])
    assert np.mean(list(during.values())) >= 1.6 * np.mean(list(prior.values()))


def test_other_countries_show_no_campaign_lift(ro_con):
    campaign = d("2026-03-15")
    prior = query.daily_actives(
        ro_con, campaign - timedelta(days=7), campaign - timedelta(days=1), ["IN"]
    )
    during = query.daily_actives(ro_con, campaign, campaign + timedelta(days=2), ["IN"])
    assert np.mean(list(during.values())) < 1.5 * np.mean(list(prior.values()))


def test_where_clause_is_parameterised():
    sql, params = query.where_clause(d("2026-03-01"), d("2026-03-02"), ["US", "BR"], ["ios"])
    assert sql == "day BETWEEN ? AND ? AND country IN (?, ?) AND platform IN (?)"
    assert params[2:] == ["US", "BR", "ios"]


def test_exact_oracle_predicate_matches_the_rollup_predicate(ro_con, events_path):
    """The oracle has its own predicate; both must select the same slice."""
    start, end = d("2026-03-10"), d("2026-03-20")
    for countries, platforms in ((None, None), (["US", "BR"], None), (["JP"], ["android"])):
        where, params = query.where_clause(start, end, countries, platforms)
        rollup_players = ro_con.execute(
            f"SELECT SUM(sessions) FROM daily_player_rollup WHERE {where}", params
        ).fetchone()[0]
        where_e, params_e = exact.where_clause(start, end, countries, platforms)
        raw = duckdb.execute(
            f"SELECT COUNT(*) FROM read_parquet(?) WHERE {where_e}", [str(events_path), *params_e]
        ).fetchone()[0]
        assert raw == rollup_players
