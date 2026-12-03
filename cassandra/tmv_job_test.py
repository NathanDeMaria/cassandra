import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime

import pytest

from cassandra import tmv_job
from cassandra.batch import manifest

WORK = "ten-minute-version/work/"


def test_a_chain_test_reads_the_snapshot_and_the_recruits():
    assert tmv_job.inputs("womens", [("chain", {})]) == {
        f"{WORK}stints/league=womens/": "stints/league=womens/",
        f"{WORK}chain-weeks/league=womens/": "chain-weeks/league=womens/",
        "so-high-school/ncaabb/womens/recruits.csv": "recruits/womens/recruits.csv",
    }


def test_a_backfill_reads_the_summaries_too_and_a_kit_its_extra():
    backfill = tmv_job.inputs("mens", [("team_ratings", {})])
    assert backfill["summaries/ncaabb/mens/"] == "summaries/mens/"
    kit = tmv_job.inputs(
        "mens",
        [("live_kit", {})],
        extra={"staged/mens.csv": "team-ratings/mens_player_ratings.csv"},
    )
    assert kit["staged/mens.csv"] == "team-ratings/mens_player_ratings.csv"


def test_a_seasons_tables_come_from_its_plays_and_summaries_alone():
    # `estimated` and `events` read the tables `stints` made, not the snapshot's
    assert tmv_job.inputs("mens", tmv_job.SEASON_STEPS, season=2024) == {
        "processed/basketball_plays/league=mens/season=2024/": (
            "plays/league=mens/season=2024/"
        ),
        "summaries/ncaabb/mens/2024/": "summaries/mens/2024/",
    }


def test_the_league_steps_read_every_seasons_tables_and_make_the_cache():
    found = tmv_job.inputs("womens", tmv_job.league_steps(2013, 2025))
    assert set(found) == {f"{WORK}stints/league=womens/", "summaries/ncaabb/womens/"}
    steps = dict(tmv_job.league_steps(2013, 2025))
    assert steps["chain_weeks"] == {"first": 2013, "last": 2025, "weeks": 24}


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


def test_to_work_sends_the_tables_to_the_snapshot_and_the_rest_to_staging():
    files = ["stints/league=mens/season=2024/stints.parquet", "out/log.txt"]
    assert tmv_job.destinations(files, "s/r1/", to_work=True) == {
        files[0]: f"{WORK}stints/league=mens/season=2024/stints.parquet",
        files[1]: "s/r1/out/log.txt",
    }
    assert tmv_job.destinations(files, "s/r1/", to_work=False) == {
        f: "s/r1/" + f for f in files
    }


def test_what_a_step_wrote_is_what_is_new_or_changed(tmp_path):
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


def _fake_build(tmp_path) -> dict[str, str]:
    """An environment whose `ten_minute_version.build` is two functions that
    write what they were called with, for the steps' subprocess to import."""
    package = tmp_path / "fake" / "ten_minute_version"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "build.py").write_text(
        "import json, pathlib\n"
        "def first(league, season, out='out'):\n"
        "    pathlib.Path(out).mkdir(exist_ok=True)\n"
        "    pathlib.Path(out, 'first.json').write_text(json.dumps([league, season]))\n"
        "def second(league, gap=2, out='out'):\n"
        "    pathlib.Path(out, 'second.json').write_text(json.dumps([league, gap]))\n"
    )
    return {**os.environ, "PYTHONPATH": str(tmp_path / "fake")}


def test_each_step_gets_the_shared_kwargs_it_takes_then_its_own(tmp_path):
    env = _fake_build(tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    command = tmv_job.steps_command(
        [("first", {}), ("second", {"gap": 5})], {"league": "mens", "season": 2024}
    )
    subprocess.run(command, cwd=work, env=env, check=True)
    assert json.loads((work / "out" / "first.json").read_text()) == ["mens", 2024]
    assert json.loads((work / "out" / "second.json").read_text()) == ["mens", 5]


def test_a_shared_kwarg_no_step_takes_stops_the_run(tmp_path):
    env = _fake_build(tmp_path)
    command = tmv_job.steps_command([("second", {})], {"league": "m", "gpa": 3})
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True)
    assert result.returncode != 0 and b"gpa" in result.stderr


def test_the_job_command_round_trips_through_the_containers_flags():
    command = tmv_job.job_command(
        [("chain", {})],
        "womens",
        {"write_ratings": False},
        "r1",
        grid=[{"gap": 1}, {"gap": 3}],
        rev="abc",
        extra={"k": "team-ratings/x.csv"},
        to_work=True,
    )
    assert command[0] == "tmv" and command[-1] == "--to-work"
    flags = dict(zip(command[1:-1:2], command[2:-1:2]))
    assert json.loads(flags["--steps"]) == [["chain", {}]]
    assert flags["--run"] == "r1" and flags["--league"] == "womens"
    assert json.loads(flags["--kwargs"]) == {"write_ratings": False}
    assert flags["--grid-key"] == "ten-minute-version/staging/r1/grid.json"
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
    assert "arrayProperties" not in lone and "dependsOn" not in lone
    assert {"name": manifest.PINNED_INDEX_ENV_VAR, "value": "0"} in lone[
        "containerOverrides"
    ]["environment"]
    asyncio.run(
        tmv_job.submit("def", "queue", ["tmv"], "n", 4, dry_run=True, depends_on=["j"])
    )
    array = json.loads(capsys.readouterr().out)
    assert array["arrayProperties"] == {"size": 4}
    assert array["dependsOn"] == [{"jobId": "j"}]


def test_a_push_syncs_the_checkouts_two_tables_for_the_league(tmp_path):
    commands = tmv_job.push_commands("b", "mens", tmp_path)
    assert [c[3] for c in commands] == [
        str(tmp_path / "stints" / "league=mens"),
        str(tmp_path / "chain-weeks" / "league=mens"),
    ]
    assert commands[1][4] == f"s3://b/{WORK}chain-weeks/league=mens/"


class _FakeS3:
    def __init__(self):
        self.put: dict[str, bytes] = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def put_object(self, Bucket, Key, Body):
        self.put[Key] = Body


def _stub_s3(monkeypatch) -> _FakeS3:
    s3 = _FakeS3()

    class _Session:
        def create_client(self, name):
            return s3

    async def copy_down(client, bucket, key, dest):
        target = dest / "cache.pkl" if key.endswith("/") else dest
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"input")
        return 1

    monkeypatch.setattr(tmv_job, "get_session", lambda: _Session())
    monkeypatch.setattr(tmv_job, "_copy_down", copy_down)
    return s3


def _writes(*paths: str):
    """A steps command that writes each path under the work dir, with the
    shared kwargs' `gap` as its text."""

    def command(steps, shared):
        code = (
            "import json, pathlib, sys; a = json.loads(sys.argv[1])\n"
            "for p in sys.argv[2:]:\n"
            "    pathlib.Path(p).parent.mkdir(parents=True, exist_ok=True)\n"
            "    pathlib.Path(p).write_text(str(a.get('gap')))\n"
        )
        return [sys.executable, "-c", code, json.dumps(dict(shared)), *paths]

    return command


def test_a_run_stages_only_what_the_steps_wrote_with_its_settings(monkeypatch):
    s3 = _stub_s3(monkeypatch)
    monkeypatch.setattr(tmv_job, "steps_command", _writes("out/womens.csv"))
    written = asyncio.run(
        tmv_job.run(
            "bucket", [("chain", {})], "womens", {"gap": 2}, "r1", [{"gap": 3}], 0
        )
    )
    prefix = "ten-minute-version/staging/r1/0/"
    assert written == [prefix + "settings.json", prefix + "out/womens.csv"]
    assert s3.put[prefix + "out/womens.csv"] == b"3"
    settings = json.loads(s3.put[prefix + "settings.json"])
    assert settings["kwargs"] == {"league": "womens", "gap": 3}
    assert settings["steps"] == [["chain", {}]]
    # the inputs it copied down aren't uploaded
    assert not any(key.endswith("cache.pkl") for key in s3.put)


def test_a_rebuild_child_writes_its_tables_to_the_snapshot(monkeypatch):
    s3 = _stub_s3(monkeypatch)
    table = "stints/league=mens/season=2024/stints.parquet"
    monkeypatch.setattr(tmv_job, "steps_command", _writes(table, "out/checks.txt"))
    asyncio.run(
        tmv_job.run(
            "bucket",
            tmv_job.SEASON_STEPS,
            "mens",
            {},
            "r2",
            [{"season": 2024}],
            0,
            to_work=True,
        )
    )
    assert f"{WORK}{table}" in s3.put
    assert "ten-minute-version/staging/r2/0/out/checks.txt" in s3.put


def test_a_step_that_takes_a_checkpoint_gets_one_under_the_save_dir(tmp_path):
    package = tmp_path / "fake" / "ten_minute_version"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "build.py").write_text(
        "import pathlib\n"
        "def saves(league, checkpoint=None):\n"
        "    pathlib.Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)\n"
        "    pathlib.Path(checkpoint).write_text(league)\n"
        "def plain(league):\n"
        "    pass\n"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "fake")}
    work = tmp_path / "work"
    work.mkdir()
    command = tmv_job.steps_command([("plain", {}), ("saves", {})], {"league": "m"})
    subprocess.run(command, cwd=work, env=env, check=True)
    assert (work / "checkpoint" / "1-saves.pkl").read_text() == "m"


class _SavesS3(_FakeS3):
    def __init__(self, held=None):
        super().__init__()
        self.put.update(held or {})
        self.deleted: list[str] = []

    async def list_objects_v2(self, Bucket, Prefix):
        return {"Contents": [{"Key": k} for k in self.put if k.startswith(Prefix)]}

    async def delete_object(self, Bucket, Key):
        self.deleted.append(Key)


def _saves_s3(monkeypatch, s3):
    class _Session:
        def create_client(self, name):
            return s3

    async def copy_down(client, bucket, key, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(s3.put.get(key, b"input"))
        return 1

    monkeypatch.setattr(tmv_job, "get_session", lambda: _Session())
    monkeypatch.setattr(tmv_job, "_copy_down", copy_down)


def test_saves_come_back_from_the_temp_bucket_and_go_up_when_they_change(
    tmp_path, monkeypatch
):
    prefix = "cassandra/checkpoints/tmv-job-1/"
    s3 = _SavesS3({prefix + "0-team_ratings.pkl": b"season 2019"})
    _saves_s3(monkeypatch, s3)
    saves = tmv_job.Saves(tmp_path, "temp", prefix)
    assert asyncio.run(saves.restore()) == ["0-team_ratings.pkl"]
    save = tmp_path / "checkpoint" / "0-team_ratings.pkl"
    assert save.read_bytes() == b"season 2019"
    s3.put.clear()
    asyncio.run(saves.sync())
    assert s3.put == {}  # nothing changed since the restore
    save.write_bytes(b"season 2020")
    (tmp_path / "checkpoint" / "0-team_ratings.pkl.partial").write_bytes(b"half")
    asyncio.run(saves.sync())
    assert s3.put == {prefix + "0-team_ratings.pkl": b"season 2020"}


def test_a_finished_job_clears_its_saves_and_never_stages_them(monkeypatch):
    s3 = _SavesS3()
    _saves_s3(monkeypatch, s3)
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "abc:3")
    monkeypatch.setenv("CASSANDRA_TEMP_BUCKET", "temp")
    monkeypatch.setattr(
        tmv_job, "steps_command", _writes("checkpoint/0-team_ratings.pkl", "out/x.csv")
    )
    monkeypatch.setattr(tmv_job, "_SYNC_SECONDS", 0)
    written = asyncio.run(
        tmv_job.run("bucket", [("team_ratings", {})], "mens", {}, "r3")
    )
    assert not any("checkpoint" in key for key in written)
    assert "ten-minute-version/staging/r3/out/x.csv" in written
    save = "cassandra/checkpoints/tmv-abc-3/0-team_ratings.pkl"
    assert save in s3.put  # synced while the steps ran
    assert s3.deleted == [save]


def test_only_a_season_steps_job_reads_just_its_season():
    assert tmv_job.by_season(tmv_job.SEASON_STEPS)
    # a kit names its season, and reads every season before it
    assert not tmv_job.by_season([("live_kit", {})])
    assert not tmv_job.by_season([("stints", {}), ("chain_weeks", {})])


def test_a_grid_is_staged_for_its_children_to_read(monkeypatch):
    class _Body:
        def __init__(self, data):
            self.data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def read(self):
            return self.data

    class _GridS3(_FakeS3):
        async def get_object(self, Bucket, Key):
            return {"Body": _Body(self.put[Key])}

    s3 = _GridS3()

    class _Session:
        def create_client(self, name):
            return s3

    monkeypatch.setattr(tmv_job, "get_session", lambda: _Session())
    grid = [{"gap": 1}, {"gap": 3, "box_sd": 2.5}]
    key = asyncio.run(tmv_job.stage_grid("b", "r9", grid))
    assert key == "ten-minute-version/staging/r9/grid.json"
    assert asyncio.run(tmv_job.read_grid("b", key)) == grid
