"""Exact answers computed with DuckDB on the raw events: the oracle the sketches are judged by."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

_EVENTS = "read_parquet(?)"


def where_clause(start: date, end: date, countries, platforms) -> tuple[str, list]:
    """Slice predicate written separately from `query.where_clause`, so the oracle does not
    share predicate code with the system it judges. An empty or missing filter means all values."""
    parts, params = ["day >= ?", "day <= ?"], [start, end]
    if countries:
        parts.append("list_contains(?, country)")
        params.append(list(countries))
    if platforms:
        parts.append("list_contains(?, platform)")
        params.append(list(platforms))
    return " AND ".join(parts), params


def _run(events_path, sql_select: str, start, end, countries, platforms, extra=()):
    where, params = where_clause(start, end, countries, platforms)
    con = duckdb.connect()
    try:
        return con.execute(
            f"SELECT {sql_select} FROM {_EVENTS} WHERE {where}",
            [*extra, str(Path(events_path)), *params],
        ).fetchone()
    finally:
        con.close()


def actives(events_path, start: date, end: date, countries=None, platforms=None) -> int:
    row = _run(events_path, "COUNT(DISTINCT player_id)", start, end, countries, platforms)
    return int(row[0])


def sum_daily_actives(events_path, start: date, end: date, countries=None, platforms=None) -> int:
    where, params = where_clause(start, end, countries, platforms)
    con = duckdb.connect()
    try:
        row = con.execute(
            "SELECT COALESCE(SUM(n), 0) FROM (SELECT COUNT(DISTINCT player_id) AS n "
            f"FROM {_EVENTS} WHERE {where} GROUP BY day)",
            [str(Path(events_path)), *params],
        ).fetchone()
    finally:
        con.close()
    return int(row[0])


def daily_actives(events_path, start: date, end: date, countries=None, platforms=None):
    where, params = where_clause(start, end, countries, platforms)
    con = duckdb.connect()
    try:
        rows = con.execute(
            f"SELECT day, COUNT(DISTINCT player_id) FROM {_EVENTS} WHERE {where} "
            "GROUP BY day ORDER BY day",
            [str(Path(events_path)), *params],
        ).fetchall()
    finally:
        con.close()
    return {day: int(n) for day, n in rows}


def quantile(events_path, q: float, start: date, end: date, countries=None, platforms=None):
    """Exact discrete quantile of session seconds (DuckDB quantile_disc)."""
    row = _run(events_path, "quantile_disc(session_sec, ?)", start, end, countries, platforms, [q])
    return float(row[0])


def rank_interval(events_path, x: float, start, end, countries=None, platforms=None):
    """(share strictly below x, share at or below x) of session seconds in the slice."""
    row = _run(
        events_path,
        "AVG((session_sec < ?)::INT), AVG((session_sec <= ?)::INT)",
        start,
        end,
        countries,
        platforms,
        [x, x],
    )
    return float(row[0]), float(row[1])


def rank_error(events_path, x: float, q: float, start, end, countries=None, platforms=None):
    """Distance from q to the exact rank interval of x; zero when q falls inside it."""
    below, at_or_below = rank_interval(events_path, x, start, end, countries, platforms)
    if q < below:
        return below - q
    if q > at_or_below:
        return q - at_or_below
    return 0.0
