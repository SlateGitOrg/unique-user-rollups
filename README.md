# unique-user-rollups

[![CI](https://github.com/SlateGitOrg/unique-user-rollups/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/unique-user-rollups/actions/workflows/ci.yml)

![unique-user-rollups](assets/hero.png)

unique-user-rollups stores a HyperLogLog sketch (distinct players) and a KLL sketch (session length quantiles) in every row of a daily warehouse rollup keyed by day, country and platform. Because both sketches merge, monthly actives, weekly actives and p95 session length come out of the rollup for any date range and any country group, without rescanning raw session events. An audit command checks the sketch answers against exact DuckDB answers on the raw events. All data is synthetic.

## The problem

A mobile game studio's warehouse keeps daily rollups by country and platform. Product asks for monthly actives, weekly actives and p95 session length for arbitrary date ranges and country groups. Summing daily active users counts every returning player again each day, and percentiles cannot be averaged, so analysts either rescan raw session events for every question or publish numbers that are wrong by a factor of several. On the bundled data the 30-day sum of DAU is 3.6 times the true number of distinct players.

## How it works

```mermaid
flowchart LR
    A[Raw session events<br/>player_id, day, country,<br/>platform, session_sec] --> B[splitmix64 hash<br/>per player id]
    B --> C[HLL and KLL sketch<br/>per day, country, platform]
    C --> D[(DuckDB rollup<br/>daily_player_rollup<br/>BLOB columns)]
    D --> E[Query: merge BLOBs<br/>across the requested slice]
    E --> F[Actives and quantiles]
    A --> G[Exact DuckDB answers<br/>COUNT DISTINCT, quantile_disc]
    F --> H[Audit: sketch vs exact<br/>over seeded random slices]
    G --> H
```

- `unique_user_rollups.hashing` is a vectorised 64-bit splitmix64 finaliser over uint64 ids, plain modular arithmetic on fixed-width integers.
- `unique_user_rollups.hll` is HyperLogLog (default p = 12, 4096 one-byte registers) with the raw estimator, linear counting for small ranges and a versioned byte format with a CRC32. Merging is a register-wise maximum, so the merge of two sketches is byte-for-byte the sketch of the union of the two id sets.
- `unique_user_rollups.kll` is a KLL quantile sketch (default k = 200) with batched NumPy updates. Compaction picks its even/odd offset from a seeded hash of the sketch key and a compaction counter, so rebuilding a cell gives identical bytes.
- `unique_user_rollups.rollup` builds `daily_player_rollup(day, country, platform, sessions, hll, kll_session_sec)`; rebuilding a day deletes and reinserts its rows in one transaction.
- `unique_user_rollups.query` merges the BLOBs of the requested slice. It only receives a connection to the warehouse file, which holds no raw events. `naive_sum_dau` reproduces the wrong method for comparison.
- `unique_user_rollups.exact` and `unique_user_rollups.audit` compute the oracle answers on raw events and compare them over seeded random slices.

## Quick start

Python 3.12 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

unique-user-rollups generate                       # data/events.parquet, seeded synthetic sessions
unique-user-rollups build                          # data/warehouse.duckdb, one rollup row per day/country/platform
unique-user-rollups query actives --from 2026-03-15 --to 2026-04-13
unique-user-rollups query actives --from 2026-03-01 --to 2026-03-31 --country BR --country US
unique-user-rollups query quantile --q 0.95 --platform android --week 2026-W14
unique-user-rollups audit --slices 100
unique-user-rollups sizes

pytest
```

Every command takes `--events` and `--db` to point at other files. `query actives` also prints the naive DAU sum and the exact distinct count when the events file exists (`--no-compare` skips them).

## Example output

The data: 20,000 players, 282,970 session rows over 2026-03-01 to 2026-04-14, six countries, two platforms, generated with seed 7.

`unique-user-rollups query actives --from 2026-03-15 --to 2026-04-13` (30 days, all countries):

```text
Actives 2026-03-15 to 2026-04-13
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┓
┃ method                       ┃ players ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━┩
│ merged HLL sketches          │  19,056 │
│ sum of daily actives (wrong) │  69,083 │
│ exact COUNT(DISTINCT)        │  19,141 │
└──────────────────────────────┴─────────┘
sketch query read 360 rollup rows (warehouse file only)
```

The merged estimate is 0.4% below the exact count; the naive sum is 3.6 times too high.

`unique-user-rollups audit --slices 100` (each slice is a random date range with a random subset of countries and platforms; for the HLL row the errors are relative errors of the distinct count, for the KLL rows they are relative errors of the returned value plus the rank error of that value against the exact slice):

```text
Audit over 100 seeded slices

                         mean                          <=3      rank
 metric      slices       err   max err    sigma     sigma       avg   rank max
 ──────────────────────────────────────────────────────────────────────────────
 HLL count      100    0.0090    0.0308   0.0163      100%         -          -
 p50 KLL        100    0.0035    0.0123        -         -    0.0016     0.0067
 p95 KLL        100    0.0143    0.0696        -         -    0.0014     0.0049
 p99 KLL        100    0.0713    0.2591        -         -    0.0017     0.0049
```

`sigma` is 1.04/sqrt(4096). KLL bounds rank error, not value error: p99 sits in the heavy tail where values are sparse, so a small rank error can be a large relative error in seconds.

Weekly p95 session length, from `unique-user-rollups query quantile --q 0.95 --platform <p> --week <w>` (sketch value, exact value in parentheses). Android picks up the loading-screen regression from 2026-03-22; iOS does not:

```text
week       android p95 (s)       ios p95 (s)
2026-W10   1620.5 (1638.1)       1567.7 (1566.9)
2026-W11   1643.8 (1641.8)       1538.9 (1546.1)
2026-W12   1776.9 (1769.4)       1543.9 (1531.3)
2026-W13   2527.1 (2484.0)       1553.3 (1595.2)
2026-W14   2573.0 (2533.4)       1546.1 (1570.1)
2026-W15   2580.7 (2547.4)       1556.4 (1551.7)
```

`unique-user-rollups sizes`:

```text
Storage
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━┓
┃ what                 ┃    rows ┃     bytes ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━┩
│ HLL blobs            │     540 │   251,265 │
│ KLL blobs            │     540 │   437,992 │
│ rollup total         │     540 │   689,257 │
│ raw player_id column │ 282,970 │ 2,263,760 │
└──────────────────────┴─────────┴───────────┘
rollup is 30.4% of the raw player-id column; a full-window actives query read
540 rollup rows and 0 raw rows
```

## Design decisions

- **Merge by register maximum, estimate once.** Distinct counts are merged as sketches and only the final sketch is estimated. Adding per-day estimates would reproduce the DAU-sum mistake. The tests check that `merge(hll(A), hll(B))` equals `hll(A | B)` byte for byte on 100 random set pairs.
- **A hand-written, versioned byte format.** Both sketches serialise with a magic number, a format version and a trailing CRC32, so a corrupted or foreign BLOB fails loudly instead of producing a wrong count. The HLL encoder writes a sparse form when that is smaller than 4096 bytes and a dense form otherwise; the choice depends only on the registers, so equal sketches have equal bytes.
- **Seeded compaction.** KLL's random compaction offset is derived from the sketch key (`day|country|platform`) and a counter. Rebuilding a day is idempotent and byte-identical, at the price of a fixed, non-secret random sequence per cell; the error guarantee is statistical over keys, not per cell.
- **KLL values are float32.** This halves the BLOB size. float32 keeps about seven significant digits, enough for session seconds with one decimal. The exact oracle reads the same float32 column, so both sides compare identical values.
- **Merged KLL sketches are re-compacted.** Merging 540 cells in the audit stays inside the 0.025 rank bound (largest rank error in the run above: 0.0067); the bound is on rank, not on value, which is why the p99 value error is large.
- **Known limitation: HLL bias just above the linear-counting cutoff.** The raw estimator is used above 2.5 m = 10,240 distinct ids (p = 12) with no empirical bias correction, so estimates for 10,000 to 15,000 distinct players read about 2% high at the low end (measured +2.2% at 10,500, +0.4% at 15,000). That is inside the 3-sigma bound the audit checks, but the error is not zero-centred there.
- **Empty slices are errors.** `actives` and `quantile` raise (the CLI reports it) when no rollup row matches, for example an unknown country or platform, `--from` after `--to`, or days outside the built range, instead of returning 0.
- **The query module cannot see raw events.** It is handed only the warehouse connection, and `sizes` counts the rows in every other table of the warehouse file (0 while it holds only `daily_player_rollup`) next to the rollup rows read. The `exact COUNT(DISTINCT)` row above reads the raw Parquet file, outside the sketch path.

## Testing

```bash
pytest
```

56 tests, under a minute, output pristine (warnings are errors in `pyproject.toml`). They cover the splitmix64 reference values, HLL merge equality, CRC failures, the standard deviation of HLL error over 200 seeded trials at n = 100,000 (at most 1.2 x 1.04/sqrt(4096), absolute mean error at most 0.5%), KLL rank error over 20 streams of 100,000 values with and without merging 30 daily sketches, byte-identical rebuilds, 30-day actives against the exact distinct count, the planted Android regression and Brazil campaign, HLL accuracy just above the linear-counting cutoff, empty-slice errors, an oracle predicate cross-check, the audit thresholds, and the CLI.

## Project layout

```text
src/unique_user_rollups/
  hashing.py   splitmix64, vectorised and scalar
  hll.py       HyperLogLog and its byte format
  kll.py       KLL sketch and its byte format
  generate.py  seeded synthetic session events
  rollup.py    daily_player_rollup builder
  query.py     actives and quantiles by merging BLOBs
  exact.py     DuckDB oracle on raw events
  audit.py     sketch vs exact over random slices
  sizes.py     storage comparison
  cli.py       typer commands
tests/         pytest suites per module
.github/workflows/ci.yml
```

## License

MIT, see `LICENSE`.
