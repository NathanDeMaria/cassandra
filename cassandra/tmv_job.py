"""ten-minute-version's slow steps, as Batch jobs: `jobs.py tmv`.

ten-minute-version's backfill of a league's team ratings (`team_ratings`, one
to four hours), its live kit (`live_kit`) and its chain test of a setting
(`chain`, minutes) all ran on a laptop: two at a time at most, the shared box's
memory the limit, and a laptop moved halfway lost the run. A search over more
than a setting or two at once wasn't practical, so the chain's settings were
mostly tuned one at a time.

Here each is one `cassandra-tmv` job, or one child of an array:

    python jobs.py tmv_submit --call team_ratings --league womens
    python jobs.py tmv_submit --call chain --league womens \\
        --grid '[{"conference_penalty": 1000}, {"conference_penalty": 3000}]'
    python jobs.py tmv_submit --call chain --league mens --rev <commit>
    python jobs.py tmv_rebuild --league mens        # the work snapshot, from plays

A job runs `steps`, one or more `ten_minute_version.build` functions in order
in one work dir (`--call` is a step of one). It

1. installs ten-minute-version at `rev`, if one is given, over the image's
   pinned one -- `--no-deps`, so what the two share stays at cassandra's pins
   -- which is how a branch is tested before cassandra pins it;
2. copies down what its steps read (`inputs`, by `READS`), less what an earlier
   step makes (`MAKES`), into a work dir laid out as ten-minute-version's own
   checkout is -- just the child's season, when its arguments name one;
3. runs the steps in a subprocess, so the installed rev is the one imported,
   each with the job's arguments (`--kwargs`, then the child's grid entry)
   that its signature takes, then its own;
4. uploads every file the steps wrote or changed under the work dir to
   `ten-minute-version/staging/<run>/` (`<run>/<index>/` for an array child),
   with the settings it ran (`settings.json`) -- or, with `to_work`, the stints
   and chain-weeks tables among them to the work snapshot instead.

The work snapshot (`WORK_PREFIX`) is the stints and chain-weeks tables every
other job reads. `tmv_rebuild` makes it from endgame's plays and summaries in
s3: one child per season builds that season's tables (`SEASON_STEPS`), then
one job, waiting on all of them, rates every season and caches the chain's
weeks (`league_steps`). `make tmv-push` still syncs a laptop's instead.

Nothing here writes a key anything live reads. A kit or a player-ratings file
goes live when a person copies it from staging to `ten-minute-version/live/`
or `cassandra/predictor/data/`; the work snapshot is read by these jobs alone.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from aiobotocore.session import get_session

logger = logging.getLogger(__name__)

REPOSITORY = "NathanDeMaria/ten-minute-version"
WORK_PREFIX = "ten-minute-version/work/"
STAGING_PREFIX = "ten-minute-version/staging/"

# A step: a `ten_minute_version.build` function and its own keyword arguments.
Step = tuple[str, Mapping]

# What each step reads, as the input groups `_group` lays out. A step not here
# reads everything but the plays.
READS: dict[str, frozenset[str]] = {
    "stints": frozenset({"plays", "summaries"}),
    "context": frozenset({"summaries"}),
    "estimated": frozenset({"plays", "summaries", "tables"}),
    "events": frozenset({"plays", "summaries", "tables"}),
    "minutes": frozenset({"summaries"}),
    "season_ratings": frozenset({"tables", "summaries"}),
    "chain_weeks": frozenset({"tables", "summaries"}),
    "chain": frozenset({"tables", "chain-weeks", "recruits"}),
}
_EVERYTHING = frozenset({"tables", "chain-weeks", "recruits", "summaries"})
# What each step makes, which a later step in the same job reads from the work
# dir rather than from s3.
MAKES: dict[str, frozenset[str]] = {
    "stints": frozenset({"tables"}),
    "chain_weeks": frozenset({"chain-weeks"}),
}
# What `to_work` sends to the work snapshot instead of staging.
_WORK_FOLDERS = ("stints/", "chain-weeks/")

# A season's tables, from its plays and summaries: `make seasons` in
# ten-minute-version, one season.
SEASON_STEPS: tuple[Step, ...] = tuple(
    (name, {}) for name in ("stints", "context", "estimated", "events", "minutes")
)

_SEASON_STEP_NAMES = frozenset(name for name, _ in SEASON_STEPS)

# What a season's tables need: a few GB at most (women's 2013 took under one
# locally), so the rebuild's children ask for this, not the definition's 14 GiB.
SEASON_MEMORY = 6144

_CONCURRENCY = 64

# Where a step's saves go in the work dir, and how often `run` copies them to
# the temp bucket while the steps run.
CHECKPOINT_DIR = "checkpoint/"
_SYNC_SECONDS = 60
_CHUNK = 8 * 1024 * 1024


def by_season(steps: Sequence[Step]) -> bool:
    """Whether a job's inputs are its season's alone: only when every step
    builds one season's tables (`SEASON_STEPS`). A `live_kit` names a season
    too, and reads every one before it."""
    return all(name in _SEASON_STEP_NAMES for name, _ in steps)


def league_steps(first: int, last: int, weeks: int = 24) -> tuple[Step, ...]:
    """Every season's ratings and the chain's weekly cache, after each season's
    tables. `weeks` 24, not `chain_weeks`'s 16: `team_ratings` needs the cuts
    to reach a season's end."""
    span = {"first": first, "last": last}
    return (("season_ratings", span), ("chain_weeks", {**span, "weeks": weeks}))


def _group(name: str, league: str, season: int | None) -> tuple[str, str]:
    """An input group's s3 key and its path in the work dir; one season's
    part of it if `season` is given and the group is by season."""
    by_season = season is not None
    match name:
        case "plays":
            key = f"processed/basketball_plays/league={league}/"
            local = f"plays/league={league}/"
            suffix = f"season={season}/"
        case "summaries":
            key, local, suffix = (
                f"summaries/ncaabb/{league}/",
                f"summaries/{league}/",
                f"{season}/",
            )
        case "tables":
            key = f"{WORK_PREFIX}stints/league={league}/"
            local = f"stints/league={league}/"
            suffix = f"season={season}/"
        case "chain-weeks":
            key = f"{WORK_PREFIX}chain-weeks/league={league}/"
            local, suffix, by_season = f"chain-weeks/league={league}/", "", False
        case "recruits":
            return (
                f"so-high-school/ncaabb/{league}/recruits.csv",
                f"recruits/{league}/recruits.csv",
            )
        case _:
            raise ValueError(f"no input group {name}")
    return (key + suffix, local + suffix) if by_season else (key, local)


def inputs(
    league: str,
    steps: Sequence[Step],
    season: int | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Each s3 key the steps read -- a prefix if it ends in "/" -- and where under
    the work dir it goes, as ten-minute-version's checkout has it; what an
    earlier step makes isn't copied. `extra` adds to them: a `live_kit` reads
    the league's player-ratings file under `team-ratings/`, from staging when
    it's a new backfill's."""
    groups: list[str] = []
    made: set[str] = set()
    for name, _ in steps:
        for group in sorted(READS.get(name, _EVERYTHING) - made):
            if group not in groups:
                groups.append(group)
        made |= MAKES.get(name, frozenset())
    found = dict(_group(g, league, season) for g in groups)
    return found | dict(extra or {})


def child_kwargs(
    kwargs: Mapping, grid: Sequence[Mapping] | None, index: int | None, league: str
) -> dict:
    """The keyword arguments one job runs with: `kwargs`, then the grid's
    `index`th entry over them, and the league unless either names one."""
    found = {"league": league, **kwargs}
    if grid:
        if index is None or not 0 <= index < len(grid):
            raise ValueError(f"index {index} is outside a grid of {len(grid)}")
        found |= grid[index]
    return found


def staging_prefix(run: str, index: int | None) -> str:
    """Where a job's outputs go: the run's, or its child's within an array."""
    return f"{STAGING_PREFIX}{run}/" + ("" if index is None else f"{index}/")


def destinations(files: Sequence[str], prefix: str, to_work: bool) -> dict[str, str]:
    """Each written file's key: under `prefix`, or the work snapshot's for the
    stints and chain-weeks tables when `to_work`."""
    return {
        f: (WORK_PREFIX + f if to_work and f.startswith(_WORK_FOLDERS) else prefix + f)
        for f in files
    }


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    """Every file under `root`, by path relative to it: (size, mtime in ns)."""
    found = {}
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            found[str(path.relative_to(root))] = (stat.st_size, stat.st_mtime_ns)
    return found


def changed(
    before: Mapping[str, tuple[int, int]], after: Mapping[str, tuple[int, int]]
) -> list[str]:
    """The files `after` has that `before` didn't, or has with a new size or
    time: what the steps wrote."""
    return sorted(p for p, seen in after.items() if before.get(p) != seen)


def install_command(rev: str) -> list[str]:
    """`uv pip install` of ten-minute-version at `rev` into this interpreter,
    from GitHub's archive of the commit (the image has no git), without its
    dependencies."""
    url = f"https://github.com/{REPOSITORY}/archive/{rev}.tar.gz"
    return [
        "uv",
        "pip",
        "install",
        "--python",
        sys.executable,
        "--no-deps",
        "--reinstall-package",
        "ten-minute-version",
        f"ten-minute-version @ {url}",
    ]


# Run in the subprocess: each step gets the shared arguments its signature
# takes, then its own; one the steps can't take at all is a mistake to stop on,
# not to drop. A step that takes a `checkpoint` (`team_ratings`) saves under
# `checkpoint/`, which `run` keeps in the temp bucket for a retry.
_RUN_STEPS = """
import inspect, json, sys
from ten_minute_version import build
print("ten-minute-version from", build.__file__, flush=True)
shared, steps = json.loads(sys.argv[1]), json.loads(sys.argv[2])
taken = set()
for name, own in steps:
    taken |= set(inspect.signature(getattr(build, name)).parameters)
unused = sorted(set(shared) - taken)
if unused:
    sys.exit(f"no step takes {unused}")
for number, (name, own) in enumerate(steps):
    function = getattr(build, name)
    takes = inspect.signature(function).parameters
    kwargs = {k: v for k, v in shared.items() if k in takes} | own
    if "checkpoint" in takes and "checkpoint" not in kwargs:
        kwargs["checkpoint"] = f"checkpoint/{number}-{name}.pkl"
    print(f"=== {name}({kwargs})", flush=True)
    function(**kwargs)
"""


def steps_command(steps: Sequence[Step], shared: Mapping) -> list[str]:
    """The subprocess that runs the steps (`_RUN_STEPS`)."""
    return [
        sys.executable,
        "-c",
        _RUN_STEPS,
        json.dumps(dict(shared)),
        json.dumps([[name, dict(own)] for name, own in steps]),
    ]


async def _copy_down(client, bucket: str, key: str, dest: Path) -> int:
    """`key`, or every object under it if it ends in "/", to `dest` plus its
    key past the prefix, streamed in chunks: a chain-weeks season is up to a
    GB, and many of them at once in memory is more than a job has. 64 at a
    time, for the summaries: a league's are ~75,000 files of a few KB, and
    each is a request."""
    keys = [key]
    if key.endswith("/"):
        keys = []
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=bucket, Prefix=key):
            keys += [
                i["Key"] for i in page.get("Contents", []) if not i["Key"].endswith("/")
            ]
    semaphore = asyncio.Semaphore(_CONCURRENCY)

    async def get(found: str) -> None:
        path = dest / found.removeprefix(key) if key.endswith("/") else dest
        path.parent.mkdir(parents=True, exist_ok=True)
        async with semaphore:
            response = await client.get_object(Bucket=bucket, Key=found)
            async with response["Body"] as stream:
                with path.open("wb") as file:
                    async for chunk in stream.iter_chunks(_CHUNK):
                        file.write(chunk)

    await asyncio.gather(*(get(k) for k in keys))
    return len(keys)


async def _copy_up(client, bucket: str, root: Path, keys: Mapping[str, str]):
    semaphore = asyncio.Semaphore(4)

    async def put(relative: str, key: str) -> None:
        async with semaphore:
            await client.put_object(
                Bucket=bucket, Key=key, Body=(root / relative).read_bytes()
            )

    await asyncio.gather(*(put(f, k) for f, k in keys.items()))


def _threads() -> dict[str, str]:
    """One BLAS thread per vCPU the job reserved (`cassandra-tmv`'s 2), set
    explicitly: unset, every library takes the instance's cores, and a job
    shares its instance."""
    count = os.environ.get("CASSANDRA_TMV_THREADS", "2")
    return {
        name: count
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }


class Saves:
    """A job's step saves (`CHECKPOINT_DIR`), kept in the temp bucket under
    `cassandra/checkpoints/tmv-<job id>/`, beside the searches' saves
    (`cassandra.checkpoint`): a retry is the same job id, so it finds what the
    reclaimed attempt saved. The temp bucket expires everything after a week,
    so a job that spends every attempt leaves nothing lasting; one that
    finishes clears its own."""

    def __init__(self, work: Path, bucket: str, prefix: str) -> None:
        self._dir = work / CHECKPOINT_DIR
        self._bucket = bucket
        self._prefix = prefix
        self._synced: dict[str, tuple[int, int]] = {}

    @classmethod
    def for_this_job(cls, work: Path) -> Saves | None:
        """The job's saves, or None outside Batch (no job id), as for a search."""
        from cassandra.checkpoint import CHECKPOINT_PREFIX
        from cassandra.constants import temp_bucket

        job_id = os.environ.get("AWS_BATCH_JOB_ID")
        if not job_id:
            return None
        safe = job_id.replace(":", "-")
        return cls(work, temp_bucket(), f"{CHECKPOINT_PREFIX}tmv-{safe}/")

    async def _names(self, client) -> list[str]:
        response = await client.list_objects_v2(
            Bucket=self._bucket, Prefix=self._prefix
        )
        return [
            o["Key"].removeprefix(self._prefix) for o in response.get("Contents", [])
        ]

    async def restore(self) -> list[str]:
        """Copy down what an earlier attempt saved; the names it found."""
        self._dir.mkdir(parents=True, exist_ok=True)
        async with get_session().create_client("s3") as client:
            names = await self._names(client)
            for name in names:
                await _copy_down(
                    client, self._bucket, self._prefix + name, self._dir / name
                )
        self._synced = snapshot(self._dir)
        return names

    async def sync(self) -> None:
        """Copy up every save that's new or changed since the last sync; a
        half-written one (`.partial`) waits for its rename."""
        if not self._dir.exists():
            return
        now = snapshot(self._dir)
        fresh = [n for n in changed(self._synced, now) if not n.endswith(".partial")]
        if not fresh:
            return
        async with get_session().create_client("s3") as client:
            for name in fresh:
                await client.put_object(
                    Bucket=self._bucket,
                    Key=self._prefix + name,
                    Body=(self._dir / name).read_bytes(),
                )
                self._synced[name] = now[name]
                print(f"saved {name} for a retry", flush=True)

    async def clear(self) -> None:
        """Drop the saves once the steps have finished; a failure is printed,
        not raised -- the temp bucket expires what this leaves."""
        try:
            async with get_session().create_client("s3") as client:
                for name in await self._names(client):
                    await client.delete_object(
                        Bucket=self._bucket, Key=self._prefix + name
                    )
        except Exception as error:  # noqa: BLE001
            print(f"could not clear the saves under {self._prefix}: {error}")


async def run(
    bucket: str,
    steps: Sequence[Step],
    league: str,
    kwargs: Mapping,
    run_name: str,
    grid: Sequence[Mapping] | None = None,
    index: int | None = None,
    rev: str | None = None,
    extra: Mapping[str, str] | None = None,
    to_work: bool = False,
) -> list[str]:
    """One job: see the module's docstring. The keys it wrote, settings first."""
    shared = child_kwargs(kwargs, grid, index, league)
    if rev:
        subprocess.run(install_command(rev), check=True)
    prefix = staging_prefix(run_name, index)
    season = shared.get("season") if by_season(steps) else None
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        async with get_session().create_client("s3") as client:
            for key, local in inputs(league, steps, season, extra).items():
                found = await _copy_down(client, bucket, key, work / local)
                logger.info("%d objects from %s", found, key)
                if not found:
                    raise FileNotFoundError(f"nothing in s3://{bucket}/{key}")
        saves = Saves.for_this_job(work)
        if saves is not None:
            restored = await saves.restore()
            if restored:
                print(f"resuming from {restored}", flush=True)
        before = snapshot(work)
        environment = os.environ | _threads()
        command = steps_command(steps, shared)
        process = subprocess.Popen(command, cwd=work, env=environment)
        while process.poll() is None:
            await asyncio.sleep(_SYNC_SECONDS if saves is not None else 1)
            if saves is not None:
                await saves.sync()
        if process.returncode:
            if saves is not None:
                await saves.sync()
            raise subprocess.CalledProcessError(process.returncode, command)
        if saves is not None:
            await saves.clear()
        written = [
            f
            for f in changed(before, snapshot(work))
            if not f.startswith(CHECKPOINT_DIR)
        ]
        keys = destinations(written, prefix, to_work)
        settings = {
            "steps": [[name, dict(own)] for name, own in steps],
            "kwargs": shared,
            "rev": rev,
            "index": index,
            "finished": datetime.now(UTC).isoformat(),
            "files": keys,
        }
        async with get_session().create_client("s3") as client:
            await client.put_object(
                Bucket=bucket,
                Key=prefix + "settings.json",
                Body=json.dumps(settings, indent=2).encode(),
            )
            await _copy_up(client, bucket, work, keys)
    return [prefix + "settings.json", *keys.values()]


def job_command(
    steps: Sequence[Step],
    league: str,
    kwargs: Mapping,
    run_name: str,
    grid: Sequence[Mapping] | None = None,
    rev: str | None = None,
    extra: Mapping[str, str] | None = None,
    to_work: bool = False,
) -> list[str]:
    """The container command for a job that runs `steps` (`jobs.py tmv`)."""
    command = [
        "tmv",
        "--steps",
        json.dumps([[name, dict(own)] for name, own in steps]),
        "--league",
        league,
        "--run",
        run_name,
        "--kwargs",
        json.dumps(dict(kwargs)),
    ]
    if grid:
        # By key, not inline: Batch caps a job's container overrides at 8,192
        # bytes, and a 40-point grid of nine settings is nearly that alone.
        command += ["--grid-key", grid_key(run_name)]
    if rev:
        command += ["--rev", rev]
    if extra:
        command += ["--extra", json.dumps(dict(extra))]
    if to_work:
        command += ["--to-work"]
    return command


def grid_key(run_name: str) -> str:
    """Where a run's grid is staged for its children to read."""
    return f"{STAGING_PREFIX}{run_name}/grid.json"


async def stage_grid(bucket: str, run_name: str, grid: Sequence[Mapping]) -> str:
    """Put a run's grid where its children read it (`grid_key`); the key."""
    key = grid_key(run_name)
    async with get_session().create_client("s3") as client:
        await client.put_object(
            Bucket=bucket, Key=key, Body=json.dumps([dict(g) for g in grid]).encode()
        )
    return key


async def read_grid(bucket: str, key: str) -> list[dict]:
    async with get_session().create_client("s3") as client:
        response = await client.get_object(Bucket=bucket, Key=key)
        async with response["Body"] as stream:
            return json.loads(await stream.read())


def push_commands(bucket: str, league: str, checkout: Path) -> list[list[str]]:
    """What `make tmv-push` runs: the checkout's stints and chain-weeks tables
    for `league` up to the work snapshot. The AWS CLI's sync, since it skips
    what's unchanged and splits a GB pickle into parts; a laptop has it, and
    nothing in a job pushes."""
    return [
        [
            "aws",
            "s3",
            "sync",
            str(checkout / folder / f"league={league}"),
            f"s3://{bucket}/{WORK_PREFIX}{folder}/league={league}/",
            "--only-show-errors",
        ]
        for folder in ("stints", "chain-weeks")
    ]


def default_run_name(what: str, league: str, now: datetime | None = None) -> str:
    return f"{(now or datetime.now(UTC)):%Y%m%d-%H%M%S}-{what}-{league}"


async def submit(
    job_definition: str,
    job_queue: str,
    command: Sequence[str],
    name: str,
    size: int,
    dry_run: bool = False,
    depends_on: Sequence[str] = (),
    memory: int | None = None,
) -> str:
    """Submit one job, an array of `size` if more than one, after `depends_on`
    (an array's id waits for all its children), at `memory` MiB if given;
    its job id."""
    from cassandra.batch import manifest

    request: dict = {
        "jobName": name,
        "jobQueue": job_queue,
        "jobDefinition": job_definition,
        "containerOverrides": {"command": list(command), "environment": []},
    }
    if size > 1:
        request["arrayProperties"] = {"size": size}
    else:
        # As the DAG's submitter does: a lone child has no array index from
        # Batch, and a grid of one still needs to know it's entry 0.
        request["containerOverrides"]["environment"].append(
            {"name": manifest.PINNED_INDEX_ENV_VAR, "value": "0"}
        )
    if depends_on:
        request["dependsOn"] = [{"jobId": job_id} for job_id in depends_on]
    if memory:
        # Less than the definition's 14 GiB, for a step that needs less: a
        # chain test is 4-7 GB, and at 14 GiB each job holds a whole m*.xlarge,
        # four at a time on the queue's 16 vCPUs.
        request["containerOverrides"]["resourceRequirements"] = [
            {"type": "MEMORY", "value": str(memory)}
        ]
    if dry_run:
        print(json.dumps(request, indent=2))
        return f"dry-run-{name}"
    async with get_session().create_client("batch") as client:
        response = await client.submit_job(**request)
    return response["jobId"]
