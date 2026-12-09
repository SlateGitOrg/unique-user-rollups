"""Build `daily_player_rollup` in a DuckDB file from raw session events.

One row per (day, country, platform) holds the session count, a HyperLogLog of the players
active in that cell and a KLL sketch of its session lengths. Rebuilding a day deletes its rows
and inserts them again inside one transaction, so a rebuild is idempotent and byte-identical.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from .hll import DEFAULT_P, HyperLogLog
from .kll import DEFAULT_K, KLL

TABLE = "daily_player_rollup"

_DDL = f"""
CREATE TABLE IF NOT EXISTS {TABLE} (
    day DATE NOT NULL,
    country VARCHAR NOT NULL,
    platform VARCHAR NOT NULL,
    sessions BIGINT NOT NULL,
    hll BLOB NOT NULL,
    kll_session_sec BLOB NOT NULL,
    PRIMARY KEY (day, country, platform)
)
"""


def connect(path: Path | str) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) a warehouse file with the rollup table."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(target))
    con.execute(_DDL)
    return con


def sketch_key(day: date, country: str, platform: str) -> str:
    """The key that seeds a cell's KLL compaction, so the same cell always compacts alike."""
    return f"{day.isoformat()}|{country}|{platform}"


def build_cell_rows(
    events: pl.DataFrame, p: int = DEFAULT_P, k: int = DEFAULT_K
) -> list[tuple[date, str, str, int, bytes, bytes]]:
    """Sketch every (day, country, platform) cell of `events`, in a fixed order."""
    rows = []
    ordered = events.sort(["day", "country", "platform", "session_id"])
    for (day, country, platform), cell in ordered.group_by(
        ["day", "country", "platform"], maintain_order=True
    ):
        hll = HyperLogLog(p)
        hll.add_many(cell["player_id"].to_numpy())
        kll = KLL(k, key=sketch_key(day, country, platform))
        kll.add_many(cell["session_sec"].to_numpy().astype(np.float32))
        rows.append((day, country, platform, cell.height, hll.to_bytes(), kll.to_bytes()))
    return rows


def rebuild_day(
    con: duckdb.DuckDBPyConnection,
    events: pl.DataFrame,
    day: date,
    p: int = DEFAULT_P,
    k: int = DEFAULT_K,
) -> int:
    """Replace the rollup rows of one day from the events of that day; returns the rows written."""
    rows = build_cell_rows(events.filter(pl.col("day") == day), p, k)
    con.execute("BEGIN")
    try:
        con.execute(f"DELETE FROM {TABLE} WHERE day = ?", [day])
        if rows:
            con.executemany(f"INSERT INTO {TABLE} VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(rows)


def build(
    con: duckdb.DuckDBPyConnection,
    events: pl.DataFrame,
    p: int = DEFAULT_P,
    k: int = DEFAULT_K,
) -> int:
    """Rebuild every day present in `events`; returns the total rows written."""
    days = sorted(events["day"].unique().to_list())
    return sum(rebuild_day(con, events, day, p, k) for day in days)
