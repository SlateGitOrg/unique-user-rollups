from __future__ import annotations

import re
import shutil
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from unique_user_rollups import rollup
from unique_user_rollups.generate import generate_events

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace so CLI assertions do not depend on the terminal."""
    return " ".join(ANSI.sub("", text).split())


@pytest.fixture(scope="session")
def events() -> pl.DataFrame:
    return generate_events()


@pytest.fixture(scope="session")
def events_path(tmp_path_factory, events) -> Path:
    path = tmp_path_factory.mktemp("data") / "events.parquet"
    events.write_parquet(path)
    return path


@pytest.fixture(scope="session")
def warehouse_path(tmp_path_factory, events) -> Path:
    path = tmp_path_factory.mktemp("wh") / "warehouse.duckdb"
    con = rollup.connect(path)
    rollup.build(con, events)
    con.close()
    return path


@pytest.fixture()
def con(warehouse_path, tmp_path):
    """A private copy of the warehouse so tests that rewrite days cannot disturb each other."""
    copy = tmp_path / "wh.duckdb"
    shutil.copy(warehouse_path, copy)
    connection = rollup.connect(copy)
    yield connection
    connection.close()


@pytest.fixture(scope="session")
def ro_con(warehouse_path):
    connection = rollup.connect(warehouse_path)
    yield connection
    connection.close()


def d(text: str) -> date:
    return date.fromisoformat(text)
