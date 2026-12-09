"""Seeded synthetic session events for a mobile game studio.

Properties (all synthetic):
- 20,000 players install over 45 days from 2026-03-01 (daily installs ramp up 0.6x to 1.4x of
  the mean, organic growth after launch), in six countries with skewed shares
  and two platforms whose mix differs by country.
- A player is active on install day, then returns with a probability that decays with days
  since install (about 40% on D1, 15% on D7, 6% on D30); 2% of players are heavy and play daily.
- Sessions per active day are 1 + Poisson; session seconds are lognormal per platform.

Planted patterns the analysis must recover:
1. From 2026-03-22 Android session lengths are stretched by a monotone factor of the underlying
   normal draw z: 1.05 + 0.1663 * max(z, 0)^2, so the median rises about 5% and the p95 about 50%
   (a loading-screen regression with a heavy tail).
2. A campaign on 2026-03-15 doubles Brazilian installs for three days.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from .hashing import splitmix64

START_DAY = date(2026, 3, 1)
N_DAYS = 45
N_PLAYERS = 20_000
COUNTRIES = ("US", "BR", "IN", "DE", "JP", "ID")
COUNTRY_SHARE = (0.28, 0.18, 0.22, 0.10, 0.09, 0.13)
IOS_SHARE = (0.60, 0.25, 0.10, 0.50, 0.62, 0.15)
PLATFORMS = ("ios", "android")
REGRESSION_DAY = date(2026, 3, 22)
CAMPAIGN_DAY = date(2026, 3, 15)
CAMPAIGN_DAYS = 3
HEAVY_SHARE = 0.02
INSTALL_RAMP = (0.6, 1.4)
SESSION_MEAN_EXTRA = 2.2
HEAVY_MEAN_EXTRA = 4.0
_LOGNORMAL = {"ios": (np.log(420.0), 0.80), "android": (np.log(380.0), 0.90)}
_TAIL_COEF = 0.1663
_TAIL_BASE = 1.05


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 7
    n_players: int = N_PLAYERS


def day_list() -> list[date]:
    return [START_DAY + timedelta(days=i) for i in range(N_DAYS)]


def _return_probability(age: np.ndarray) -> np.ndarray:
    """Log-linear interpolation through (D1, 40%), (D7, 15%), (D30, 6%); flat after D30."""
    ages = np.array([1.0, 7.0, 30.0])
    logp = np.log(np.array([0.40, 0.15, 0.06]))
    return np.exp(np.interp(age, ages, logp))


def generate_events(config: GeneratorConfig | None = None) -> pl.DataFrame:
    """Return session events: session_id, player_id, day, country, platform, session_sec."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_players

    country = rng.choice(len(COUNTRIES), size=n, p=COUNTRY_SHARE)
    ios = rng.random(n) < np.asarray(IOS_SHARE)[country]
    heavy = rng.random(n) < HEAVY_SHARE

    campaign_start = (CAMPAIGN_DAY - START_DAY).days
    install = np.zeros(n, dtype=np.int64)
    for c, name in enumerate(COUNTRIES):
        weights = np.linspace(INSTALL_RAMP[0], INSTALL_RAMP[1], N_DAYS)
        if name == "BR":
            weights[campaign_start : campaign_start + CAMPAIGN_DAYS] *= 2.0
        members = np.flatnonzero(country == c)
        install[members] = rng.choice(N_DAYS, size=len(members), p=weights / weights.sum())

    day_index = np.arange(N_DAYS)[:, None]
    age = day_index - install[None, :]
    probability = np.where(age == 0, 1.0, _return_probability(np.maximum(age, 1)))
    probability = np.where(heavy[None, :], 1.0, probability)
    active = (age >= 0) & (rng.random((N_DAYS, n)) < probability)

    extra_mean = np.where(heavy, HEAVY_MEAN_EXTRA, SESSION_MEAN_EXTRA)
    sessions = np.where(active, 1 + rng.poisson(np.broadcast_to(extra_mean, active.shape)), 0)

    day_of_row, player_of_row = np.nonzero(sessions)
    repeats = sessions[day_of_row, player_of_row]
    day_of_row = np.repeat(day_of_row, repeats)
    player_of_row = np.repeat(player_of_row, repeats)
    rows = len(day_of_row)

    is_ios = ios[player_of_row]
    mu = np.where(is_ios, _LOGNORMAL["ios"][0], _LOGNORMAL["android"][0])
    sigma = np.where(is_ios, _LOGNORMAL["ios"][1], _LOGNORMAL["android"][1])
    z = rng.standard_normal(rows)
    seconds = np.exp(mu + sigma * z)
    regressed = ~is_ios & (day_of_row >= (REGRESSION_DAY - START_DAY).days)
    stretch = _TAIL_BASE + _TAIL_COEF * np.maximum(z, 0.0) ** 2
    seconds = np.where(regressed, seconds * stretch, seconds)
    seconds = np.maximum(np.round(seconds, 1), 1.0).astype(np.float32)

    player_ids = splitmix64(np.arange(n, dtype=np.uint64) + np.uint64(0x5EED))
    epoch_start = (START_DAY - date(1970, 1, 1)).days
    return pl.DataFrame(
        {
            "session_id": pl.Series(np.arange(rows, dtype=np.int64)),
            "player_id": pl.Series(player_ids[player_of_row], dtype=pl.UInt64),
            "day": pl.Series((day_of_row + epoch_start).astype(np.int32)).cast(pl.Date),
            "country": pl.Series(np.asarray(COUNTRIES)[country[player_of_row]]),
            "platform": pl.Series(np.where(is_ios, "ios", "android")),
            "session_sec": pl.Series(seconds, dtype=pl.Float32),
        }
    )


def write_events(path: Path | str, config: GeneratorConfig | None = None) -> int:
    """Write the events to a Parquet file and return the row count."""
    frame = generate_events(config)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out, compression="zstd")
    return frame.height
