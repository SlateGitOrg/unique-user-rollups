"""Answer actives and quantile questions by merging rollup BLOBs.

Nothing here can reach raw events: the functions take a connection to the warehouse file, which
holds only `daily_player_rollup`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb

from .hll import HyperLogLog
from .kll import KLL
from .rollup import TABLE


@dataclass(frozen=True)
class ActivesResult:
    estimate: float
    rollup_rows_read: int


@dataclass(frozen=True)
class QuantileResult:
    value: float
    sessions: int
    rollup_rows_read: int


def parse_iso_week(text: str) -> tuple[date, date]:
    """'2026-W14' -> (Monday, Sunday) of that ISO week."""
    year_text, _, week_text = text.partition("-W")
    if not (year_text.isdigit() and week_text.isdigit()):
        raise ValueError(f"expected an ISO week like 2026-W14, got {text!r}")
    monday = date.fromisocalendar(int(year_text), int(week_text), 1)
    return monday, monday + timedelta(days=6)


def where_clause(
    start: date,
    end: date,
    countries: list[str] | tuple[str, ...] | None,
    platforms: list[str] | tuple[str, ...] | None,
) -> tuple[str, list]:
    """SQL predicate and parameters for the rollup table (the oracle in `exact` has its own)."""
    parts, params = ["day BETWEEN ? AND ?"], [start, end]
    for column, values in (("country", countries), ("platform", platforms)):
        if values:
            parts.append(f"{column} IN ({', '.join('?' for _ in values)})")
            params.extend(values)
    return " AND ".join(parts), params


def _fetch(con, columns: str, start, end, countries, platforms) -> list[tuple]:
    where, params = where_clause(start, end, countries, platforms)
    sql = f"SELECT {columns} FROM {TABLE} WHERE {where} ORDER BY day, country, platform"
    rows = con.execute(sql, params).fetchall()
    if not rows:
        raise ValueError("no rollup rows match the requested slice")
    return rows


def actives(
    con: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    countries: list[str] | None = None,
    platforms: list[str] | None = None,
) -> ActivesResult:
    """Distinct players over the whole window: merge every HLL in the slice, estimate once.

    Raises ValueError when no rollup row matches (unknown country or platform, start after end,
    or a window outside the built days), as `quantile` does.
    """
    rows = _fetch(con, "hll", start, end, countries, platforms)
    merged = HyperLogLog.from_bytes(rows[0][0])
    for (blob,) in rows[1:]:
        merged = merged.merge(HyperLogLog.from_bytes(blob))
    return ActivesResult(merged.estimate(), len(rows))


def daily_actives(
    con: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    countries: list[str] | None = None,
    platforms: list[str] | None = None,
) -> dict[date, float]:
    """Distinct players per day, merging country and platform rows within each day."""
    per_day: dict[date, HyperLogLog] = {}
    for day, blob in _fetch(con, "day, hll", start, end, countries, platforms):
        sketch = HyperLogLog.from_bytes(blob)
        per_day[day] = per_day[day].merge(sketch) if day in per_day else sketch
    return {day: sketch.estimate() for day, sketch in sorted(per_day.items())}


def naive_sum_dau(
    con: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    countries: list[str] | None = None,
    platforms: list[str] | None = None,
) -> float:
    """The common wrong method: add up each day's actives, counting returning players again."""
    return sum(daily_actives(con, start, end, countries, platforms).values())


def quantile(
    con: duckdb.DuckDBPyConnection,
    q: float,
    start: date,
    end: date,
    countries: list[str] | None = None,
    platforms: list[str] | None = None,
) -> QuantileResult:
    """Session-length quantile over the slice: merge every KLL in it, then read the quantile."""
    rows = _fetch(con, "kll_session_sec", start, end, countries, platforms)
    merged = KLL.from_bytes(rows[0][0])
    for (blob,) in rows[1:]:
        merged = merged.merge(KLL.from_bytes(blob))
    return QuantileResult(merged.quantile(q), merged.n, len(rows))
