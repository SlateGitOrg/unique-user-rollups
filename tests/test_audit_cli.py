from datetime import date

from typer.testing import CliRunner

from unique_user_rollups import audit, rollup
from unique_user_rollups.cli import app
from unique_user_rollups.generate import N_DAYS, START_DAY
from unique_user_rollups.sizes import size_report

from .conftest import clean

runner = CliRunner()


def test_audit_within_three_sigma_and_rank_error_bounded(ro_con, events_path):
    rows = audit.run_audit(ro_con, events_path, slices=100)
    hll = rows[0]
    assert hll.slices == 100
    assert hll.within_3_sigma * 100 >= 97
    assert abs(hll.sigma - 1.04 / 64) < 1e-12
    p95 = next(r for r in rows if r.metric.startswith("p95"))
    assert p95.max_rank_error <= 0.025
    assert all(r.max_rank_error <= 0.025 for r in rows[1:])


def test_random_slices_are_seeded_and_valid():
    first = audit.random_slices(50, seed=5)
    assert first == audit.random_slices(50, seed=5)
    assert first != audit.random_slices(50, seed=6)
    last = date.fromordinal(START_DAY.toordinal() + N_DAYS - 1)
    assert all(START_DAY <= s.start <= s.end <= last for s in first)


def test_sizes_reports_rollup_smaller_than_raw_ids_and_no_raw_reads(ro_con, events):
    report = size_report(ro_con, events.height)
    assert report.rollup_bytes < report.raw_player_id_bytes
    assert report.raw_player_id_bytes == events.height * 8
    assert report.query_raw_rows_read == 0
    assert report.query_rollup_rows_read == report.rollup_rows


def test_raw_rows_read_is_measured_from_the_warehouse_contents(con, events):
    assert size_report(con, events.height).query_raw_rows_read == 0
    con.execute("CREATE TABLE leaked_events AS SELECT * FROM range(7) t(player_id)")
    assert size_report(con, events.height).query_raw_rows_read == 7


def test_sizes_on_an_empty_rollup_does_not_crash(tmp_path):
    con = rollup.connect(tmp_path / "empty.duckdb")
    report = size_report(con, 0)
    con.close()
    assert (report.rollup_rows, report.rollup_bytes, report.query_rollup_rows_read) == (0, 0, 0)
    assert report.ratio == 0.0


def test_cli_end_to_end(tmp_path):
    ev, db = tmp_path / "e.parquet", tmp_path / "w.duckdb"
    out = runner.invoke(app, ["generate", "--out", str(ev), "--players", "1500"])
    assert out.exit_code == 0 and "session rows" in clean(out.output)
    out = runner.invoke(app, ["build", "--events", str(ev), "--db", str(db)])
    assert out.exit_code == 0 and "rollup rows" in clean(out.output)
    out = runner.invoke(
        app,
        [
            "query",
            "actives",
            "--from",
            "2026-03-15",
            "--to",
            "2026-04-13",
            "--country",
            "US",
            "--db",
            str(db),
            "--events",
            str(ev),
        ],
    )
    text = clean(out.output)
    assert out.exit_code == 0
    assert "merged HLL sketches" in text and "sum of daily actives (wrong)" in text
    assert "exact COUNT(DISTINCT)" in text and "rollup rows (warehouse file only)" in text
    out = runner.invoke(
        app,
        [
            "query",
            "quantile",
            "--q",
            "0.95",
            "--platform",
            "android",
            "--week",
            "2026-W14",
            "--db",
            str(db),
            "--events",
            str(ev),
        ],
    )
    assert out.exit_code == 0 and "p95 session seconds 2026-03-30 to 2026-04-05" in clean(
        out.output
    )
    out = runner.invoke(app, ["audit", "--slices", "5", "--db", str(db), "--events", str(ev)])
    assert out.exit_code == 0 and "Audit over 5 seeded slices" in clean(out.output)
    out = runner.invoke(app, ["sizes", "--db", str(db), "--events", str(ev)])
    assert out.exit_code == 0 and "of the raw player-id column" in clean(out.output)


def test_cli_errors_are_clear(tmp_path):
    missing = tmp_path / "none.duckdb"
    out = runner.invoke(
        app,
        ["query", "actives", "--from", "2026-03-01", "--to", "2026-03-02", "--db", str(missing)],
    )
    assert out.exit_code != 0 and "build" in clean(out.output)
    out = runner.invoke(app, ["query", "quantile", "--db", str(missing)])
    assert out.exit_code != 0
    assert "give --week, or both --from and --to" in clean(out.output)


def test_cli_empty_slice_is_an_error_for_actives_and_quantile(tmp_path):
    ev, db = tmp_path / "e.parquet", tmp_path / "w.duckdb"
    assert runner.invoke(app, ["generate", "--out", str(ev), "--players", "300"]).exit_code == 0
    assert runner.invoke(app, ["build", "--events", str(ev), "--db", str(db)]).exit_code == 0
    window = ["--from", "2026-03-01", "--to", "2026-03-10", "--country", "XX", "--db", str(db)]
    for args in (["query", "actives", *window], ["query", "quantile", *window]):
        out = runner.invoke(app, args)
        assert out.exit_code != 0
        assert "no rollup rows match the requested slice" in clean(out.output)


def test_cli_default_paths_work_from_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert runner.invoke(app, ["generate", "--players", "800"]).exit_code == 0
    assert (tmp_path / "data" / "events.parquet").exists()
    assert runner.invoke(app, ["build"]).exit_code == 0
    assert (tmp_path / "data" / "warehouse.duckdb").exists()
    out = runner.invoke(app, ["sizes"])
    assert out.exit_code == 0 and "rollup total" in clean(out.output)
