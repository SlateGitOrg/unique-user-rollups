"""Command line interface: generate, build, query, audit, sizes."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import typer
from rich import box
from rich.console import Console
from rich.table import Table

from . import audit as audit_mod
from . import exact, query, rollup
from .generate import GeneratorConfig, write_events
from .sizes import size_report

app = typer.Typer(help="Mergeable HyperLogLog and KLL sketches in daily warehouse rollups.")
query_app = typer.Typer(help="Answer questions from the sketch rollup only.")
app.add_typer(query_app, name="query")

DEFAULT_EVENTS = Path("data/events.parquet")
DEFAULT_DB = Path("data/warehouse.duckdb")
EventsOpt = typer.Option(DEFAULT_EVENTS, "--events", help="Raw session events (Parquet).")
DbOpt = typer.Option(DEFAULT_DB, "--db", help="Warehouse DuckDB file holding the rollup.")


def _console() -> Console:
    return Console(highlight=False)


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got {text!r}") from exc


def _open(db: Path) -> duckdb.DuckDBPyConnection:
    if not db.exists():
        raise typer.BadParameter(f"{db} does not exist; run `unique-user-rollups build` first")
    return rollup.connect(db)


@app.command()
def generate(
    out: Path = typer.Option(DEFAULT_EVENTS, "--out", help="Where to write the Parquet file."),
    seed: int = typer.Option(7, help="Generator seed."),
    players: int = typer.Option(20_000, help="Number of players."),
) -> None:
    """Write seeded synthetic session events."""
    rows = write_events(out, GeneratorConfig(seed=seed, n_players=players))
    _console().print(f"wrote {rows:,} session rows to {out}")


@app.command()
def build(events: Path = EventsOpt, db: Path = DbOpt) -> None:
    """Build the daily rollup (one row per day, country and platform) from raw events."""
    frame = pl.read_parquet(events)
    con = rollup.connect(db)
    try:
        written = rollup.build(con, frame)
    finally:
        con.close()
    _console().print(f"built {written:,} rollup rows from {frame.height:,} sessions into {db}")


@query_app.command("actives")
def query_actives(
    from_: str = typer.Option(..., "--from", help="First day, YYYY-MM-DD."),
    to: str = typer.Option(..., "--to", help="Last day, YYYY-MM-DD."),
    country: list[str] = typer.Option([], "--country", help="Repeat to select several."),
    platform: list[str] = typer.Option([], "--platform", help="Repeat to select several."),
    db: Path = DbOpt,
    events: Path = EventsOpt,
    compare: bool = typer.Option(True, help="Also show the naive sum and the exact count."),
) -> None:
    """Distinct active players over a window, merged from daily sketches."""
    start, end = _date(from_), _date(to)
    countries, platforms = country or None, platform or None
    con = _open(db)
    try:
        try:
            result = query.actives(con, start, end, countries, platforms)
            naive = query.naive_sum_dau(con, start, end, countries, platforms)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    finally:
        con.close()
    table = Table(title=f"Actives {start} to {end}", title_justify="left")
    table.add_column("method")
    table.add_column("players", justify="right")
    table.add_row("merged HLL sketches", f"{result.estimate:,.0f}")
    if compare:
        table.add_row("sum of daily actives (wrong)", f"{naive:,.0f}")
        if events.exists():
            truth = exact.actives(events, start, end, countries, platforms)
            table.add_row("exact COUNT(DISTINCT)", f"{truth:,}")
    _console().print(table)
    _console().print(
        f"sketch query read {result.rollup_rows_read} rollup rows (warehouse file only)"
    )


@query_app.command("quantile")
def query_quantile(
    q: float = typer.Option(0.95, "--q", help="Quantile in [0, 1]."),
    from_: str | None = typer.Option(None, "--from", help="First day, YYYY-MM-DD."),
    to: str | None = typer.Option(None, "--to", help="Last day, YYYY-MM-DD."),
    week: str | None = typer.Option(None, "--week", help="ISO week such as 2026-W14."),
    country: list[str] = typer.Option([], "--country"),
    platform: list[str] = typer.Option([], "--platform"),
    db: Path = DbOpt,
    events: Path = EventsOpt,
) -> None:
    """Session length quantile over a window, merged from daily KLL sketches."""
    if week:
        try:
            start, end = query.parse_iso_week(week)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    elif from_ and to:
        start, end = _date(from_), _date(to)
    else:
        raise typer.BadParameter("give --week, or both --from and --to")
    countries, platforms = country or None, platform or None
    con = _open(db)
    try:
        try:
            result = query.quantile(con, q, start, end, countries, platforms)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    finally:
        con.close()
    line = f"p{q * 100:g} session seconds {start} to {end}: {result.value:.1f} (sketch)"
    if events.exists():
        truth = exact.quantile(events, q, start, end, countries, platforms)
        line += f", {truth:.1f} (exact)"
    _console().print(line)
    _console().print(
        f"sessions covered: {result.sessions:,}; rollup rows read: {result.rollup_rows_read}"
    )


@app.command()
def audit(
    slices: int = typer.Option(100, help="Number of random slices."),
    seed: int = typer.Option(2026, help="Seed for the slice sampler."),
    db: Path = DbOpt,
    events: Path = EventsOpt,
) -> None:
    """Compare sketch answers with exact DuckDB answers over random slices."""
    con = _open(db)
    try:
        rows = audit_mod.run_audit(con, events, slices, seed)
    finally:
        con.close()
    table = Table(
        title=f"Audit over {slices} seeded slices",
        title_justify="left",
        box=box.SIMPLE_HEAD,
        padding=(0, 1),
        pad_edge=False,
    )
    for name, just in (
        ("metric", "left"),
        ("slices", "right"),
        ("mean err", "right"),
        ("max err", "right"),
        ("sigma", "right"),
        ("<=3 sigma", "right"),
        ("rank avg", "right"),
        ("rank max", "right"),
    ):
        table.add_column(name, justify=just, no_wrap=name == "metric")  # type: ignore[arg-type]
    for r in rows:
        table.add_row(
            r.metric,
            str(r.slices),
            f"{r.mean_rel_error:.4f}",
            f"{r.max_rel_error:.4f}",
            "-" if r.sigma is None else f"{r.sigma:.4f}",
            "-" if r.within_3_sigma is None else f"{r.within_3_sigma:.0%}",
            "-" if r.mean_rank_error is None else f"{r.mean_rank_error:.4f}",
            "-" if r.max_rank_error is None else f"{r.max_rank_error:.4f}",
        )
    _console().print(table)


@app.command()
def sizes(db: Path = DbOpt, events: Path = EventsOpt) -> None:
    """Compare the rollup's storage with the raw player-id column it replaces."""
    raw_rows = int(pl.scan_parquet(events).select(pl.len()).collect().item())
    con = _open(db)
    try:
        report = size_report(con, raw_rows)
    finally:
        con.close()
    table = Table(title="Storage", title_justify="left")
    table.add_column("what")
    table.add_column("rows", justify="right")
    table.add_column("bytes", justify="right")
    table.add_row("HLL blobs", f"{report.rollup_rows:,}", f"{report.hll_bytes:,}")
    table.add_row("KLL blobs", f"{report.rollup_rows:,}", f"{report.kll_bytes:,}")
    table.add_row("rollup total", f"{report.rollup_rows:,}", f"{report.rollup_bytes:,}")
    table.add_row("raw player_id column", f"{report.raw_rows:,}", f"{report.raw_player_id_bytes:,}")
    _console().print(table)
    _console().print(
        f"rollup is {report.ratio:.1%} of the raw player-id column; a full-window actives "
        f"query read {report.query_rollup_rows_read} rollup rows and "
        f"{report.query_raw_rows_read} raw rows"
    )
