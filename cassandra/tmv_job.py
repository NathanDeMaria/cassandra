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

A job

1. installs ten-minute-version at `rev`, if one is given, over the image's
   pinned one -- `--no-deps`, so what the two share stays at cassandra's pins
   -- which is how a branch is tested before cassandra pins it;
2. copies its inputs down into a work dir laid out as ten-minute-version's
   own checkout is (`inputs`);
3. calls `ten_minute_version.build.<call>(**kwargs)` there, in a subprocess, so
   the installed rev is the one imported;
4. uploads every file the call wrote or changed under the work dir to
   `ten-minute-version/staging/<run>/` (`<run>/<index>/` for an array child),
   with the settings it ran (`settings.json`).

Nothing here writes a key anything live reads. A kit or a player-ratings file
goes live when a person copies it from staging to `ten-minute-version/live/`
or `cassandra/predictor/data/`.

The work snapshot under `WORK_PREFIX` is the laptop checkout's stints and
chain-weeks tables, pushed by `make tmv-push` whenever they're rebuilt:
building them from the plays is a few hours of its own, and not yet a job.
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

# What a call reads besides the stints and chain-weeks tables and the recruits,
# which every call gets: the summaries (thousands of small files a league, the
# slowest copy) only for the calls that read them.
_NEEDS_SUMMARIES = frozenset({"team_ratings", "live_kit", "morning", "live", "luck"})

_CONCURRENCY = 16
_CHUNK = 8 * 1024 * 1024


def inputs(
    league: str, call: str, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Each s3 key a call reads -- a prefix if it ends in "/" -- and where under
    the work dir it goes, as ten-minute-version's checkout has it. `extra` adds
    to them: a `live_kit` reads the league's player-ratings file under
    `team-ratings/`, from staging when it's a new backfill's."""
    found = {
        f"{WORK_PREFIX}stints/league={league}/": f"stints/league={league}/",
        f"{WORK_PREFIX}chain-weeks/league={league}/": f"chain-weeks/league={league}/",
        f"so-high-school/ncaabb/{league}/recruits.csv": (
            f"recruits/{league}/recruits.csv"
        ),
    }
    if call in _NEEDS_SUMMARIES:
        found[f"summaries/ncaabb/{league}/"] = f"summaries/{league}/"
    return found | dict(extra or {})


def child_kwargs(
    kwargs: Mapping, grid: Sequence[Mapping] | None, index: int | None, league: str
) -> dict:
    """The keyword arguments one job calls with: `kwargs`, then the grid's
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
    time: what the call wrote."""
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


_CALL = (
    "import json, sys; from ten_minute_version import build; "
    "print('ten-minute-version from', build.__file__, flush=True); "
    "getattr(build, sys.argv[1])(**json.loads(sys.argv[2]))"
)


def call_command(call: str, kwargs: Mapping) -> list[str]:
    """The subprocess that runs `ten_minute_version.build.<call>(**kwargs)`."""
    return [sys.executable, "-c", _CALL, call, json.dumps(kwargs)]


async def _copy_down(client, bucket: str, key: str, dest: Path) -> int:
    """`key`, or every object under it if it ends in "/", to `dest` plus its
    key past the prefix, streamed in chunks: a chain-weeks season is up to a
    GB, and sixteen of them at once in memory is more than a job has."""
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


async def _copy_up(client, bucket: str, root: Path, files: Sequence[str], prefix: str):
    semaphore = asyncio.Semaphore(4)

    async def put(relative: str) -> None:
        async with semaphore:
            await client.put_object(
                Bucket=bucket,
                Key=prefix + relative,
                Body=(root / relative).read_bytes(),
            )

    await asyncio.gather(*(put(f) for f in files))


def _threads() -> dict[str, str]:
    """One BLAS thread per vCPU the job reserved (`cassandra-tmv`'s 2), set
    explicitly: unset, every library takes the instance's cores, and a job
    shares its instance."""
    count = os.environ.get("CASSANDRA_TMV_THREADS", "2")
    return {
        name: count
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }


async def run(
    bucket: str,
    call: str,
    league: str,
    kwargs: Mapping,
    run_name: str,
    grid: Sequence[Mapping] | None = None,
    index: int | None = None,
    rev: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> list[str]:
    """One job: see the module's docstring. The staged keys, settings first."""
    args = child_kwargs(kwargs, grid, index, league)
    if rev:
        subprocess.run(install_command(rev), check=True)
    prefix = staging_prefix(run_name, index)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        async with get_session().create_client("s3") as client:
            for key, local in inputs(league, call, extra).items():
                found = await _copy_down(client, bucket, key, work / local)
                logger.info("%d objects from %s", found, key)
                if not found:
                    raise FileNotFoundError(f"nothing in s3://{bucket}/{key}")
        before = snapshot(work)
        environment = os.environ | _threads()
        subprocess.run(call_command(call, args), cwd=work, env=environment, check=True)
        written = changed(before, snapshot(work))
        settings = {
            "call": call,
            "kwargs": args,
            "rev": rev,
            "index": index,
            "finished": datetime.now(UTC).isoformat(),
            "files": written,
        }
        async with get_session().create_client("s3") as client:
            await client.put_object(
                Bucket=bucket,
                Key=prefix + "settings.json",
                Body=json.dumps(settings, indent=2).encode(),
            )
            await _copy_up(client, bucket, work, written, prefix)
    return [prefix + "settings.json", *(prefix + f for f in written)]


def job_command(
    call: str,
    league: str,
    kwargs: Mapping,
    run_name: str,
    grid: Sequence[Mapping] | None = None,
    rev: str | None = None,
    extra: Mapping[str, str] | None = None,
) -> list[str]:
    """The container command for a job that runs `call` (`jobs.py tmv`)."""
    command = [
        "tmv",
        "--call",
        call,
        "--league",
        league,
        "--run",
        run_name,
        "--kwargs",
        json.dumps(dict(kwargs)),
    ]
    if grid:
        command += ["--grid", json.dumps([dict(g) for g in grid])]
    if rev:
        command += ["--rev", rev]
    if extra:
        command += ["--extra", json.dumps(dict(extra))]
    return command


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


def default_run_name(call: str, league: str, now: datetime | None = None) -> str:
    return f"{(now or datetime.now(UTC)):%Y%m%d-%H%M%S}-{call}-{league}"


async def submit(
    job_definition: str,
    job_queue: str,
    command: Sequence[str],
    name: str,
    size: int,
    dry_run: bool = False,
) -> str:
    """Submit one job, an array of `size` if more than one; its job id."""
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
    if dry_run:
        print(json.dumps(request, indent=2))
        return "dry-run"
    async with get_session().create_client("batch") as client:
        response = await client.submit_job(**request)
    return response["jobId"]
