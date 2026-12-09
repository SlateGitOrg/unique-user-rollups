"""Compare sketch answers with exact DuckDB answers over seeded random slices."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np

from . import exact, query
from .generate import COUNTRIES, N_DAYS, PLATFORMS, START_DAY
from .hll import DEFAULT_P

QUANTILES = (0.5, 0.95, 0.99)
RANK_TOLERANCE = 0.025


@dataclass(frozen=True)
class Slice:
    start: date
    end: date
    countries: tuple[str, ...]
    platforms: tuple[str, ...]


@dataclass(frozen=True)
class AuditRow:
    metric: str
    slices: int
    mean_rel_error: float
    max_rel_error: float
    sigma: float | None
    within_3_sigma: float | None
    mean_rank_error: float | None
    max_rank_error: float | None


def random_slices(n: int, seed: int) -> list[Slice]:
    """`n` slices: a random date range, and a random subset of countries and platforms."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        length = int(rng.integers(1, N_DAYS + 1))
        first = int(rng.integers(0, N_DAYS - length + 1))
        start = START_DAY + timedelta(days=first)
        countries: tuple[str, ...] = ()
        if rng.random() < 0.6:
            pick = rng.choice(len(COUNTRIES), size=int(rng.integers(1, 4)), replace=False)
            countries = tuple(sorted(COUNTRIES[i] for i in pick))
        platforms: tuple[str, ...] = ()
        if rng.random() < 0.4:
            platforms = (PLATFORMS[int(rng.integers(0, 2))],)
        out.append(Slice(start, start + timedelta(days=length - 1), countries, platforms))
    return out


def _rel(estimate: float, truth: float) -> float:
    return abs(estimate - truth) / truth if truth else 0.0


def run_audit(
    con: duckdb.DuckDBPyConnection,
    events_path,
    slices: int = 100,
    seed: int = 2026,
    p: int = DEFAULT_P,
) -> list[AuditRow]:
    """Run the audit and return one row for distinct counts and one per audited quantile."""
    sigma = 1.04 / math.sqrt(1 << p)
    count_errors: list[float] = []
    value_errors = {q: [] for q in QUANTILES}
    rank_errors = {q: [] for q in QUANTILES}
    for s in random_slices(slices, seed):
        countries, platforms = list(s.countries) or None, list(s.platforms) or None
        truth = exact.actives(events_path, s.start, s.end, countries, platforms)
        got = query.actives(con, s.start, s.end, countries, platforms).estimate
        count_errors.append(_rel(got, truth))
        for q in QUANTILES:
            value = query.quantile(con, q, s.start, s.end, countries, platforms).value
            truth_q = exact.quantile(events_path, q, s.start, s.end, countries, platforms)
            value_errors[q].append(_rel(value, truth_q))
            rank_errors[q].append(
                exact.rank_error(events_path, value, q, s.start, s.end, countries, platforms)
            )
    rows = [
        AuditRow(
            "HLL count",
            slices,
            float(np.mean(count_errors)),
            float(np.max(count_errors)),
            sigma,
            float(np.mean(np.asarray(count_errors) <= 3 * sigma)),
            None,
            None,
        )
    ]
    for q in QUANTILES:
        rows.append(
            AuditRow(
                f"p{round(q * 100)} KLL",
                slices,
                float(np.mean(value_errors[q])),
                float(np.max(value_errors[q])),
                None,
                None,
                float(np.mean(rank_errors[q])),
                float(np.max(rank_errors[q])),
            )
        )
    return rows
