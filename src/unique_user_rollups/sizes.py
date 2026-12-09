"""Storage comparison between the sketch rollup and the raw player-id column it replaces."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from .query import actives
from .rollup import TABLE


@dataclass(frozen=True)
class SizeReport:
    rollup_rows: int
    hll_bytes: int
    kll_bytes: int
    raw_rows: int
    raw_player_id_bytes: int
    query_rollup_rows_read: int
    query_raw_rows_read: int

    @property
    def rollup_bytes(self) -> int:
        return self.hll_bytes + self.kll_bytes

    @property
    def ratio(self) -> float:
        if self.raw_player_id_bytes == 0:
            return 0.0
        return self.rollup_bytes / self.raw_player_id_bytes


def raw_rows_reachable(con: duckdb.DuckDBPyConnection) -> int:
    """Rows a query on this connection could read outside the rollup table.

    The warehouse is meant to hold only `daily_player_rollup`; every other table or view in it
    counts as reachable raw data, so this is 0 only while that structure holds.
    """
    names = [
        name
        for (name,) in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') AND table_name <> ?",
            [TABLE],
        ).fetchall()
    ]
    return sum(con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names)


def size_report(con: duckdb.DuckDBPyConnection, raw_rows: int) -> SizeReport:
    """Sizes are payload bytes: BLOB lengths for the rollup, 8 bytes per uint64 raw player id."""
    rows, hll_bytes, kll_bytes, first, last = con.execute(
        f"SELECT COUNT(*), SUM(octet_length(hll)), SUM(octet_length(kll_session_sec)), "
        f"MIN(day), MAX(day) FROM {TABLE}"
    ).fetchone()
    probe_rows = 0
    if rows:
        probe_rows = actives(con, first, last).rollup_rows_read
    return SizeReport(
        rollup_rows=int(rows),
        hll_bytes=int(hll_bytes or 0),
        kll_bytes=int(kll_bytes or 0),
        raw_rows=raw_rows,
        raw_player_id_bytes=raw_rows * 8,
        query_rollup_rows_read=probe_rows,
        query_raw_rows_read=raw_rows_reachable(con),
    )
