import asyncio
import json
import os
import sys
from datetime import UTC, datetime

import pytest

from cassandra import tmv_job
from cassandra.batch import manifest


def test_every_call_reads_the_snapshot_and_recruits_and_some_the_summaries():
    chain = tmv_job.inputs("womens", "chain")
    assert chain == {
        "ten-minute-version/work/stints/league=womens/": "stints/league=womens/",
        "ten-minute-version/work/chain-weeks/league=womens/": (
            "chain-weeks/league=womens/"
        ),
        "so-high-school/ncaabb/womens/recruits.csv": "recruits/womens/recruits.csv",
    }
    backfill = tmv_job.inputs("mens", "team_ratings")
    assert backfill["summaries/ncaabb/mens/"] == "summaries/mens/"
    kit = tmv_job.inputs(
        "mens", "live_kit", {"staged/mens.csv": "team-ratings/mens_player_ratings.csv"}
    )
    assert kit["staged/mens.csv"] == "team-ratings/mens_player_ratings.csv"


def test_a_child_runs_its_grid_entry_over_the_shared_kwargs():
    grid = [{"conference_penalty": 1000.0}, {"conference_penalty": 3000.0, "gap": 3}]
    base = {"write_ratings": False, "gap": 2}
    assert tmv_job.child_kwargs(base, grid, 1, "womens") == {
        "league": "womens",
        "write_ratings": False,
        "conference_penalty": 3000.0,
        "gap": 3,
    }
    # no grid: the kwargs, and the league unless they name one
    assert tmv_job.child_kwargs({}, None, None, "mens") == {"league": "mens"}
    with pytest.raises(ValueError):
        tmv_job.child_kwargs(base, grid, 2, "womens")
    with pytest.raises(ValueError):
        tmv_job.child_kwargs(base, grid, None, "womens")


def test_a_child_stages_under_its_index():
    assert tmv_job.staging_prefix("r1", None) == "ten-minute-version/staging/r1/"
    assert tmv_job.staging_prefix("r1", 3) == "ten-minute-version/staging/r1/3/"


def test_what_a_call_wrote_is_what_is_new_or_changed(tmp_path):
    (tmp_path / "chain-weeks").mkdir()
    kept = tmp_path / "chain-weeks" / "season=2025.pkl"
    kept.write_bytes(b"cache")
    touched = tmp_path / "old.csv"
    touched.write_text("a")
    before = tmv_job.snapshot(tmp_path)
    (tmp_path / "chain-weeks" / "womens-errors.parquet").write_bytes(b"new")
    touched.write_text("ab")
    os.utime(touched, ns=(1, 1))
    after = tmv_job.snapshot(tmp_path)
    assert tmv_job.changed(before, after) == [
        "chain-weeks/womens-errors.parquet",
        "old.csv",
    ]


def test_a_rev_installs_from_githubs_archive_without_dependencies():
    command = tmv_job.install_command("0d32cec")
    assert command[:3] == ["uv", "pip", "install"]
    assert "--no-deps" in command
    assert command[-1] == (
        "ten-minute-version @ https://github.com/NathanDeMaria/"
        "ten-minute-version/archive/0d32cec.tar.gz"
    )


def test_the_call_runs_a_build_function_with_its_kwargs():
    command = tmv_job.call_command("chain", {"league": "womens", "gap": 3})
    assert command[0] == sys.executable and command[1] == "-c"
    assert command[3] == "chain"
    assert json.loads(command[4]) == {"league": "womens", "gap": 3}


def test_the_job_command_round_trips_through_the_containers_flags():
    command = tmv_job.job_command(
        "chain",
        "womens",
        {"write_ratings": False},
        "r1",
        grid=[{"gap": 1}, {"gap": 3}],
        rev="abc",
        extra={"k": "team-ratings/x.csv"},
    )
    assert command[0] == "tmv"
    flags = dict(zip(command[1::2], command[2::2]))
    assert flags["--call"] == "chain" and flags["--run"] == "r1"
    assert json.loads(flags["--kwargs"]) == {"write_ratings": False}
    assert json.loads(flags["--grid"]) == [{"gap": 1}, {"gap": 3}]
    assert flags["--rev"] == "abc"
    assert json.loads(flags["--extra"]) == {"k": "team-ratings/x.csv"}


def test_a_run_is_named_by_when_what_and_which_league():
    when = datetime(2026, 11, 30, 15, 4, 5, tzinfo=UTC)
    assert tmv_job.default_run_name("team_ratings", "mens", when) == (
        "20261130-150405-team_ratings-mens"
    )


def test_a_lone_job_is_pinned_to_index_zero_and_a_grid_is_an_array(capsys):
    asyncio.run(tmv_job.submit("def", "queue", ["tmv"], "n", 1, dry_run=True))
    lone = json.loads(capsys.readouterr().out)
    assert "arrayProperties" not in lone
    assert {"name": manifest.PINNED_INDEX_ENV_VAR, "value": "0"} in lone[
        "containerOverrides"
    ]["environment"]
    asyncio.run(tmv_job.submit("def", "queue", ["tmv"], "n", 4, dry_run=True))
    array = json.loads(capsys.readouterr().out)
    assert array["arrayProperties"] == {"size": 4}


class _FakeS3:
    def __init__(self):
        self.put: dict[str, bytes] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def put_object(self, Bucket, Key, Body):
        self.put[Key] = Body


def test_a_run_stages_only_what_the_call_wrote_with_its_settings(monkeypatch):
    s3 = _FakeS3()

    class _Session:
        def create_client(self, name):
            return s3

    async def copy_down(client, bucket, key, dest):
        target = dest / "cache.pkl" if key.endswith("/") else dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"input")
        return 1

    def call_command(call, kwargs):
        code = (
            "import json, pathlib, sys; a = json.loads(sys.argv[1]); "
            "pathlib.Path('out').mkdir(); "
            "pathlib.Path('out', a['league'] + '.csv').write_text(str(a['gap']))"
        )
        return [sys.executable, "-c", code, json.dumps(kwargs)]

    monkeypatch.setattr(tmv_job, "get_session", lambda: _Session())
    monkeypatch.setattr(tmv_job, "_copy_down", copy_down)
    monkeypatch.setattr(tmv_job, "call_command", call_command)
    staged = asyncio.run(
        tmv_job.run(
            "bucket", "chain", "womens", {"gap": 2}, "r1", [{"gap": 3}], index=0
        )
    )
    prefix = "ten-minute-version/staging/r1/0/"
    assert staged == [prefix + "settings.json", prefix + "out/womens.csv"]
    assert s3.put[prefix + "out/womens.csv"] == b"3"
    settings = json.loads(s3.put[prefix + "settings.json"])
    assert settings["kwargs"] == {"league": "womens", "gap": 3}
    assert settings["files"] == ["out/womens.csv"]
    # the inputs it copied down aren't staged
    assert not any(key.endswith("cache.pkl") for key in s3.put)


def test_a_push_syncs_the_checkouts_two_tables_for_the_league(tmp_path):
    commands = tmv_job.push_commands("b", "mens", tmp_path)
    assert [c[3] for c in commands] == [
        str(tmp_path / "stints" / "league=mens"),
        str(tmp_path / "chain-weeks" / "league=mens"),
    ]
    assert commands[1][4] == "s3://b/ten-minute-version/work/chain-weeks/league=mens/"
