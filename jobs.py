"""The container entrypoint: one subcommand per node in the Batch DAG.

    python jobs.py manifest                       # what would run, in order
    python jobs.py anchors --league ncaafb        # fit division anchors
    python jobs.py optimize --index 3             # one array child
    python jobs.py optimize --league mens --model elo
    python jobs.py evaluate --league mens
    python jobs.py publish --league mens
    python jobs.py submit --league mens           # launch the whole DAG
    python jobs.py picks                          # email new Kalshi picks
    python jobs.py tmv_submit --call chain --league womens   # a TMV step
    python jobs.py tmv_rebuild --league mens      # TMV's tables, from plays

Every stage is independently runnable, which is the point: a job definition
per stage means "re-publish mens without re-optimizing anything" is a job
submission rather than a code change. The stages hand off through s3 (see
`cassandra.batch.artifacts`) because they don't share a disk.

Every stage also runs locally, which is how a change gets tested before it
costs a queue slot: `--download=False --upload=False` leaves s3 alone entirely
and writes only to `~/.cassandra`. There is deliberately no local "run
everything" driver -- `submit` is the only thing that knows the whole DAG, and
a second copy of that ordering is a second thing to keep in step.

`game_control` and `epa` are the exceptions to the first line: subcommands
with no node behind them. They are kept runnable -- `python jobs.py
game-control --league nfl`, `python jobs.py epa --league nfl` -- because the
signals they feed are ones worth measuring, and a stage nobody can run is a
stage nobody will revive. Control has been measured and didn't help (see
`cassandra.predictor.control`); EPA is the sweep that hasn't been run yet, and
`models/*/margin_blend.json` is what would read it.
"""

import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import fire
from endgame_aws import Config

from cassandra.batch import artifacts, dag, manifest
from cassandra.constants import CASSANDRA_HOME
from cassandra.predictor import (
    ANCHOR_LEAGUES,
    CONTROL_LEAGUES,
    EPA_LEAGUES,
    anchor_path,
)
from cassandra.predictor.player_ratings import PLAYER_RATING_LEAGUES
from cassandra.predictor.qb_out import QB_LEAGUES

# When this process started, which is as close as it can see to when Batch
# started the attempt's clock.
_STARTED = time.monotonic()

# The job definition's per-attempt timeout, set beside it in terraform. Unset
# outside Batch, where nothing kills a search and it runs to the end.
ATTEMPT_TIMEOUT_ENV = "CASSANDRA_ATTEMPT_TIMEOUT_SECONDS"

# What a search leaves itself between stopping and the kill: the result
# written and uploaded, which is seconds, and the container's start before
# this process, which is seconds more. Ten minutes is for being wrong about
# both.
DEADLINE_MARGIN_SECONDS = 600


def _search_deadline() -> float | None:
    """The `time.monotonic()` reading a search has to be done by, if any."""
    timeout = os.environ.get(ATTEMPT_TIMEOUT_ENV)
    if not timeout:
        return None
    return _STARTED + float(timeout) - DEADLINE_MARGIN_SECONDS


def _host_line() -> str:
    """What this search is running on, for comparing probe times across runs.

    Per-probe time moved 0.67x-2.5x between two runs a day apart with no
    config change, and Batch forgets an instance's type once it's gone. The
    CPU model says which generation and vendor; siblings against cores says
    whether the two vCPUs a .large search shares are one core's
    hyperthreads.
    """
    fields: dict[str, str] = {}
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            for line in cpuinfo:
                name, _, value = line.partition(":")
                fields.setdefault(name.strip(), value.strip())
    except OSError:
        return "[host] cpuinfo unavailable"
    return (
        f"[host] {fields.get('model name', '?')}, "
        f"{fields.get('siblings', '?')} threads on {fields.get('cpu cores', '?')} "
        f"cores per socket, {os.cpu_count()} vCPU visible"
    )


def _bucket() -> str:
    """The batch bucket, from the config terraform writes.

    Same resolution the rest of the repo uses, so a job reads the same bucket
    a laptop does.
    """
    return Config.init_from_file().bucket


def manifest_command() -> None:
    """Print the work list, in the order the array job indexes it."""
    work = manifest.load_manifest()
    width = max((len(item.name) for item in work), default=0)
    for index, item in enumerate(work):
        print(
            f"{index:>3}  {item.name:<{width}}  {item.predictor_class}  "
            f"n_iter={item.n_iter}"
        )
    print(f"\n{len(work)} configs")


async def _anchors(
    leagues: list[str] | None, index: int | None, if_missing: bool, upload: bool
) -> None:
    # Same late import as the optimize path below: the fit pulls in
    # call_it_what_you_want and every stored season, and `jobs.py submit` has
    # no reason to pay for either.
    from division_anchors import _build

    # An array child gets its league from the list the launcher pinned, by the
    # index Batch set on it. A hand-run job gets it from --league, and one
    # given neither does every anchored league.
    if leagues is None:
        child = manifest.array_index(index)
        leagues = (
            [dag.anchor_league(child)] if child is not None else list(ANCHOR_LEAGUES)
        )

    bucket = _bucket()
    # `--if-missing` has to mean "missing in the bucket", not "missing on this
    # disk": a fresh container never has an anchor file, so the local check
    # `division_anchors.main` does would refit every league on every run --
    # and refitting moves every rating the downstream models produce.
    if if_missing:
        await artifacts.download_predictor_data(bucket)

    for league in leagues:
        path = anchor_path(league)
        if if_missing and path.exists():
            print(f"{league}: anchors already in s3://{bucket}, leaving them alone")
            continue

        print(f"=== {league} / division anchors ===")
        await _build(league, write=True)

        if upload:
            keys = await artifacts.upload(bucket, artifacts.anchors_for(league))
            for key in keys:
                print(f"  uploaded s3://{bucket}/{key}")


async def _game_control(
    leagues: list[str] | None,
    index: int | None,
    rebuild: bool,
    upload: bool,
) -> None:
    # Late, like the anchors fit above: this pulls pyarrow and `lucky_ones`,
    # and `jobs.py submit` -- which runs on a laptop to launch the DAG -- has
    # no reason to import a fitting stack to send a SubmitJob.
    from endgame_aws.pbp_parquet import get_processed_plays_store
    from lucky_ones.arrow import StorePlaySource

    from cassandra.game_control_build import build
    from cassandra.save_predictions import read_all_seasons

    # An array child gets its league from the list the launcher pinned, by the
    # index Batch set on it. A hand-run job gets it from --league, and one
    # given neither sweeps every football league.
    if leagues is None:
        child = manifest.array_index(index)
        leagues = (
            [dag.control_league(child)] if child is not None else list(CONTROL_LEAGUES)
        )

    bucket = _bucket()
    # Whether there is anything to do is a question about the *stored* index,
    # and a fresh container has no files at all -- so the decision can only be
    # made after this. It also drops the cached reads that resolving anything
    # above may have populated.
    await artifacts.download_predictor_data(bucket)

    source = StorePlaySource(get_processed_plays_store())
    for league in leagues:
        print(f"=== {league} / game control ===")
        seasons = [s async for s in read_all_seasons(league, bucket)]
        await build(league, seasons, source, rebuild=rebuild)

        if upload:
            keys = await artifacts.upload(bucket, artifacts.game_control_for(league))
            for key in keys:
                print(f"  uploaded s3://{bucket}/{key}")


async def _qb_out(
    leagues: list[str] | None,
    index: int | None,
    upload: bool,
    latest: bool = False,
) -> None:
    # Late, like the sweeps above: this pulls pyarrow, and `jobs.py submit`
    # runs on a laptop to send a SubmitJob and has no reason to import a
    # fitting stack.
    from endgame_aws.pbp_parquet import get_processed_plays_store

    from cassandra.predictor.qb_out import load_qb_out, read_qb_out_file
    from cassandra.qb_out_build import build_all, with_season, write
    from cassandra.qb_starts import write_qb_starts
    from cassandra.save_predictions import read_all_seasons

    if leagues is None:
        child = manifest.array_index(index)
        leagues = [dag.qb_out_league(child)] if child is not None else list(QB_LEAGUES)

    bucket = _bucket()
    await artifacts.download_predictor_data(bucket)

    store = get_processed_plays_store()

    class _Weeks:
        async def load_week(self, league: str, season: int, week: int):
            return await store.load_week_or_empty(league, season, week)

    for league in leagues:
        print(f"=== {league} / quarterback availability ===")
        seasons = [s async for s in read_all_seasons(league, bucket)]
        # With nothing stored to keep (a new league, a deleted file) the
        # other seasons would be lost, so that rebuilds whole.
        if latest and read_qb_out_file(league) is not None:
            season = max(seasons, key=lambda s: s.year)
            built = await build_all(league, [season], _Weeks())
            missing = with_season(load_qb_out(league), season, built.missing)
        else:
            built = await build_all(league, seasons, _Weeks())
            missing = built.missing
        write(league, missing)
        flagged = sum(len(teams) for teams in missing.values())
        print(f"  {len(missing):,} games with somebody out, {flagged:,} team-games")
        # The season being played, game by game, for `picks.py` to read
        # whose starter is in doubt for the next one (`cassandra.qb_starts`).
        if built.starts is not None:
            write_qb_starts(built.starts)
            print(
                f"  {built.starts.season} quarterbacks: "
                f"{len(built.starts.games):,} games"
            )

        if upload:
            keys = await artifacts.upload(bucket, artifacts.qb_out_for(league))
            for key in keys:
                print(f"  uploaded s3://{bucket}/{key}")


async def _player_ratings(
    leagues: list[str] | None, index: int | None, today: str | None
) -> None:
    # Late, like the sweeps above: ten-minute-version brings scipy and
    # pyarrow, and `jobs.py submit` has no reason to import them.
    from datetime import date

    from cassandra.player_ratings_build import refresh

    if leagues is None:
        child = manifest.array_index(index)
        leagues = (
            [dag.player_ratings_league(child)]
            if child is not None
            else list(PLAYER_RATING_LEAGUES)
        )
    bucket = _bucket()
    day = date.fromisoformat(today) if today else None
    for league in leagues:
        print(f"=== {league} / player ratings ===")
        done = await refresh(bucket, league, day)
        print("  refreshed" if done else "  no kit for the season; left as it was")


async def _epa(
    leagues: list[str] | None,
    index: int | None,
    rebuild: bool,
    upload: bool,
) -> None:
    # Late, for the reason `_game_control` says: this pulls pyarrow and
    # `lucky_ones`, and `jobs.py submit` has no reason to import a fitting
    # stack to send a SubmitJob.
    from endgame_aws.pbp_parquet import get_processed_plays_store
    from lucky_ones.arrow import StorePlaySource

    from cassandra.epa_build import build
    from cassandra.save_predictions import read_all_seasons

    # Same as `_game_control` above: the launcher pins the league list it
    # sized the array against, and this child reads its own out by index.
    if leagues is None:
        child = manifest.array_index(index)
        leagues = [dag.epa_league(child)] if child is not None else list(EPA_LEAGUES)

    bucket = _bucket()
    # Whether there is anything to do is a question about the *stored* index,
    # and a fresh container has no files at all -- so the decision can only be
    # made after this. It also drops the cached reads that resolving anything
    # above may have populated.
    await artifacts.download_predictor_data(bucket)

    source = StorePlaySource(get_processed_plays_store())
    for league in leagues:
        print(f"=== {league} / epa ===")
        seasons = [s async for s in read_all_seasons(league, bucket)]
        await build(league, seasons, source, rebuild=rebuild)

        if upload:
            keys = await artifacts.upload(bucket, artifacts.epa_for(league))
            for key in keys:
                print(f"  uploaded s3://{bucket}/{key}")


async def _optimize(
    index: int | None,
    league: str | None,
    model: str | None,
    download: bool,
    upload: bool,
    rebuild: bool = False,
) -> None:
    # Import here rather than at module scope: `optimize.py` pulls in
    # bayes_opt and sklearn, and `jobs.py submit` runs in the same image but
    # has no reason to pay for loading them.
    from optimize import _run_optimization

    if league and model:
        work = manifest.find(league, model)
    elif league or model:
        raise ValueError("--league and --model have to be given together")
    else:
        work = manifest.resolve_index(index)

    print(f"=== {work.name} ({work.predictor_class}, n_iter={work.n_iter}) ===")
    print(_host_line())

    # The anchors decide what a rating means, so they have to be on disk
    # before the search starts: without them every team regresses toward
    # MEAN_RATING, and the parameters that come out are fit to a different
    # scale than the ones the last run produced. The same download brings the
    # game control `glicko_control` blends in, and drops the cached reads that
    # resolving the manifest just populated.
    if download:
        pulled = await artifacts.download_predictor_data(_bucket())
        print(f"  {len(pulled)} predictor data file(s) from s3://{_bucket()}")
        # And the last fit of this config, which `optimize.py` puts in front
        # of the search so it can't end up below where the last one did. Just
        # this model's result: the rest of `models/` is what evaluate reads,
        # and a search has no use for it.
        previous = await artifacts.download(
            _bucket(), f"models/{work.league}/{work.model}_result.json"
        )
        if previous:
            print(f"  previous fit: {previous[0]}")
        else:
            print(f"  no previous fit for {work.name} in s3://{_bucket()}")

    # `optimize.py` does a warm-up pass with post_callbacks=True to build the
    # opponent priors the search starts from, and OpponentPriorManager refuses
    # to overwrite an existing file. A fresh container has none, but a rerun
    # in a warm one (or a local invocation) does, and an uncleared file is an
    # instant ValueError rather than a search.
    if work.prior_path is not None and work.prior_path.exists():
        print(f"  clearing stale priors: {work.prior_path}")
        work.prior_path.unlink()

    await _run_optimization(
        str(work.config_path), rebuild=rebuild, deadline=_search_deadline()
    )

    if upload:
        keys = await artifacts.upload(
            _bucket(), artifacts.results_for(work.league, work.model)
        )
        for key in keys:
            print(f"  uploaded s3://{_bucket()}/{key}")


async def _evaluate(leagues: list[str] | None, download: bool, upload: bool) -> None:
    from evaluate_models import _main as evaluate_main

    bucket = _bucket()
    if download:
        paths = await artifacts.download(bucket, "models/")
        print(f"Pulled {len(paths)} result files from s3://{bucket}")
        if not paths:
            raise FileNotFoundError(
                f"Nothing under s3://{bucket}/{artifacts.ARTIFACT_PREFIX}/models/; "
                "optimize has to run before evaluate has anything to score."
            )
        # A result file carries the fitted parameters but not the anchors --
        # `PredictorConfig.params` is float|str, and a per-team mapping isn't
        # one. So replaying a model here rebuilds its anchors from the file,
        # and a container without the file scores every model against a scale
        # the model was never fit on.
        await artifacts.download_predictor_data(bucket)

    await evaluate_main(leagues)

    if upload:
        # Just what evaluate produces: the timestamped metrics csv, and a
        # calibration per model/fitter. Deliberately not everything under
        # models/, which at this point is mostly the results this job just
        # downloaded -- echoing those back would rewrite optimize's output
        # with a copy of itself on every run.
        produced = [
            *(CASSANDRA_HOME / "evaluations").glob("*.csv"),
            *(CASSANDRA_HOME / "models").rglob("*_calibration.json"),
        ]
        keys = await artifacts.upload(bucket, produced)
        print(f"Uploaded {len(keys)} files to s3://{bucket}")


async def _publish(
    leagues: list[str] | None, index: int | None, download: bool, upload: bool
) -> None:
    from publish import _publish as publish_main

    # An array child gets its league from the list the launcher pinned, by the
    # index Batch set on it -- read from the environment, because the command
    # the job definition carries is just `publish` with no index in it. A
    # hand-run job gets it from --league, and one given neither publishes
    # every league.
    if leagues is None:
        child = manifest.array_index(index)
        if child is not None:
            leagues = [dag.publish_league(child)]

    bucket = _bucket()
    if download:
        paths = await artifacts.download(bucket, "models/")
        print(f"Pulled {len(paths)} result files from s3://{bucket}")
        if not paths:
            raise FileNotFoundError(
                f"Nothing under s3://{bucket}/{artifacts.ARTIFACT_PREFIX}/models/; "
                "optimize has to run before there is anything to publish."
            )
        # Same reason as evaluate: the replay behind a release reads the
        # anchors off disk, and publishing without them ships ratings on a
        # different scale than the ones the models were fit on.
        await artifacts.download_predictor_data(bucket)

    failures = await publish_main(None, leagues or [], Path("releases"), upload=upload)
    if failures:
        # Publish keeps going past a bad model so the other nineteen still get
        # releases; the job still has to fail, or a broken model looks green.
        print(f"\n{len(failures)} failed:")
        print("\n".join(f"  {failure}" for failure in failures))
        sys.exit(1)


def _kalshi_key(secret_id: str | None) -> bool:
    """Put the Kalshi key where `KalshiClient.from_env` reads it, from Secrets
    Manager. False when there's no secret or it has no value yet: the run
    then can't read the account, place, or say what it did."""
    if not secret_id:
        return False
    from botocore.exceptions import ClientError

    from cassandra.picks_job import client

    try:
        value = client("secretsmanager").get_secret_value(SecretId=secret_id)
    except ClientError as error:
        print(f"no Kalshi key ({error.response['Error']['Code']})")
        return False
    key = json.loads(value["SecretString"])
    pem = CASSANDRA_HOME / "kalshi" / "private_key.pem"
    pem.parent.mkdir(parents=True, exist_ok=True)
    pem.touch(mode=0o600)
    pem.write_text(key["private_key"])
    os.environ["KALSHI_KEY_ID"] = key["key_id"]
    os.environ["KALSHI_KEY_FILE"] = str(pem)
    return True


def _polymarket_us_key(secret_id: str | None) -> bool:
    """Put the Polymarket US key where `PolymarketUsClient.from_env` reads it,
    from Secrets Manager: `{"key_id": ..., "secret_key": ...}`. False when
    there's no secret or it has no value yet; the run then prices and places
    on Kalshi alone (`picks.run_venues`)."""
    if not secret_id:
        return False
    from botocore.exceptions import ClientError

    from cassandra.picks_job import client

    try:
        value = client("secretsmanager").get_secret_value(SecretId=secret_id)
    except ClientError as error:
        print(f"no Polymarket US key ({error.response['Error']['Code']})")
        return False
    try:
        key = json.loads(value["SecretString"])
        key_id, secret_key = key["key_id"], key["secret_key"]
    except (KeyError, TypeError, ValueError) as error:
        # A key that can't be read is no key: the run goes on with Kalshi.
        print(f"Polymarket US key unreadable ({error!r}): Kalshi alone this run")
        return False
    secret = CASSANDRA_HOME / "polymarket_us" / "secret_key"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.touch(mode=0o600)
    secret.write_text(secret_key)
    os.environ["POLYMARKET_US_KEY_ID"] = key_id
    os.environ["POLYMARKET_US_SECRET_FILE"] = str(secret)
    return True


def picks_script_leagues() -> list[str]:
    """The leagues `picks.py --league` takes."""
    from cassandra.picks import PICK_LEAGUES

    return sorted(PICK_LEAGUES)


def _picks(espn: bool, league: str) -> None:
    import logging
    import uuid

    import picks as picks_script
    from cassandra import picks_job
    from cassandra.constants import temp_bucket
    from cassandra.placing import CENTRAL

    logging.getLogger("endgame_aws.pbp_transform").setLevel(logging.ERROR)
    s3 = picks_job.client("s3")
    bucket, scratch = _bucket(), temp_bucket()
    owner = f"{league} {os.environ.get('AWS_BATCH_JOB_ID', uuid.uuid4())}"
    if not picks_job.wait_for(s3, scratch, owner):
        print(
            f"another picks run held the lock for {picks_job.LOCK_WAIT}: "
            f"{league} waits for its next run"
        )
        return
    # After the wait: the files this run writes are the ones kept.
    now = picks_job.now_utc()
    try:
        try:
            found = s3.get_object(Bucket=bucket, Key=picks_job.OVERRIDES_KEY)
            picks_script.OVERRIDES.parent.mkdir(parents=True, exist_ok=True)
            picks_script.OVERRIDES.write_bytes(found["Body"].read())
        except s3.exceptions.NoSuchKey:
            print(f"no s3://{bucket}/{picks_job.OVERRIDES_KEY}: no lasting overrides")

        # A rehearsal: the real key reads the account, the orders are
        # printed rather than sent, and nothing is emailed or recorded.
        rehearsal = bool(os.environ.get("CASSANDRA_PICKS_DRY_RUN"))
        # Each venue's key, where there is one. A run places on the venues it
        # can reach, so one missing key leaves the other venue to run alone.
        keys = rehearsal or any(
            [
                _kalshi_key(os.environ.get("CASSANDRA_KALSHI_SECRET")),
                _polymarket_us_key(os.environ.get("CASSANDRA_POLYMARKET_US_SECRET")),
            ]
        )
        if not keys:
            print("no venue key: nothing to place with, and nothing to email")
            return
        rules = picks_job.autobet(s3, bucket)
        print(rules.describe())
        placing = rules.placing(league)
        found = rules.leagues.get(league)
        if found is None:
            # No bar to price it by, and nothing to place.
            print(f"no autobet rules for {league}: nothing priced or placed")
            return
        argv = ["--place", "--league", league, *found.argv()]
        if not placing:
            # Priced on the real account, nothing placed; the rungs already
            # resting still come off when the model stops backing them.
            argv += ["--notify", "--dry-run"] + (
                [] if rehearsal else ["--cancel-rungs"]
            )
        else:
            # The cash on hand is the budget, and a pick on QB news or with its
            # starter in doubt (`cassandra.qb_starts`) waits for a person: the
            # model doesn't read a starter out unless told.
            argv += ["--yes", "--hold-qb"]
            if rehearsal:
                argv.append("--dry-run")
        if not espn:
            argv.append("--no-espn")

        args = picks_script.parse(argv)
        outcome = picks_script.run(args)
        for line in outcome.unavailable:
            print(f"sat this run out: {line}")

        # Every run's prices go up for `make ledger` and the morning summary,
        # so a bet is read against the run that made it; the orders only
        # when they were really sent.
        if not rehearsal:
            for key in picks_job.keep(s3, bucket, now, orders=placing):
                print(f"kept s3://{bucket}/{key}")

        # The emails a run sends: an order Kalshi rejected and a hold, each if
        # no email has carried it. Placements and cancelled rungs go in the
        # morning summary. A rejection doesn't fail the run: a retry could
        # place twice, and the other picks went through.
        sent, _ = picks_job.read_json(s3, bucket, picks_job.SENT_KEY)
        sent = sent or {}
        rejected = picks_job.unreported(picks_job.rejected_orders(outcome.placed), sent)
        if not rejected.empty:
            subject, text = picks_job.rejected_email(rejected, now.astimezone(CENTRAL))
            _email(subject, text, rehearsal)
            if not rehearsal:
                sent = picks_job.record_rejected(sent, rejected, now)
                picks_job.write_json(s3, bucket, picks_job.SENT_KEY, sent)
        if outcome.held is None:
            return
        held = picks_job.unsent(outcome.held, sent, held=True)
        if held.empty:
            print(f"{len(outcome.held)} held, all emailed already: no email")
            return
        subject, text = picks_job.hold_email(
            held, now.astimezone(CENTRAL), args.slippage
        )
        _email(subject, text, rehearsal)
        if not rehearsal:
            picks_job.write_json(
                s3,
                bucket,
                picks_job.SENT_KEY,
                picks_job.record(sent, held, now, subject),
            )
    finally:
        picks_job.release(s3, scratch)


def _email(subject: str, text: str, rehearsal: bool) -> None:
    """Send to the picks topic; a rehearsal, or a run with no topic, prints."""
    from cassandra import picks_job

    topic = os.environ.get("CASSANDRA_PICKS_TOPIC_ARN")
    if topic and not rehearsal:
        picks_job.client("sns").publish(
            TopicArn=topic, Subject=subject, Message=text[:250_000]
        )
        print(f"emailed: {subject}")
    else:
        print(f"would have emailed: {subject}\n{text}")


def _picks_summary() -> None:
    import io

    import pandas as pd

    from cassandra import picks_job
    from cassandra.kalshi_venue import KALSHI_VENUE
    from cassandra.placing import CENTRAL
    from cassandra.polymarket_us import POLYMARKET_US

    rehearsal = bool(os.environ.get("CASSANDRA_PICKS_DRY_RUN"))
    if not rehearsal:
        _kalshi_key(os.environ.get("CASSANDRA_KALSHI_SECRET"))
        _polymarket_us_key(os.environ.get("CASSANDRA_POLYMARKET_US_SECRET"))
    venues = [v for v in (KALSHI_VENUE, POLYMARKET_US) if v.has_key()]
    if not venues:
        print("no venue key: no account to summarize")
        return
    s3, bucket = picks_job.client("s3"), _bucket()
    now = picks_job.now_utc()
    last, _ = picks_job.read_json(s3, bucket, picks_job.SUMMARY_KEY)
    since = datetime.fromisoformat(last["at"]) if last else now - picks_job.SUMMARY_DAY
    # The orders logs that can hold these fills: a rung rests until kickoff,
    # so its order can be a week older than its fill.
    logs = []
    pages = s3.get_paginator("list_objects_v2").paginate(
        Bucket=bucket, Prefix=picks_job.ORDERS_PREFIX
    )
    for page in pages:
        for found in page.get("Contents", []):
            if found["LastModified"] >= since - timedelta(days=8):
                body = s3.get_object(Bucket=bucket, Key=found["Key"])["Body"].read()
                logs.append(pd.read_csv(io.BytesIO(body), dtype={"order_id": str}))
    orders = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()
    # Every account's history since the last summary, through `cassandra.venues`.
    # One that can't be read is left out, and the email says so.
    trades, settled_now, resting, balances, notes = [], [], [], [], []
    for venue in venues:
        try:
            account = venue.account(dry_run=True)
            found_trades = [(venue, t) for t in account.trades(since)]
            found_settled = [(venue, s) for s in account.settled(since)]
            found_resting = account.resting()
            money = account.balance()
            credit = account.credits(since)
        except Exception as error:
            print(f"!! {venue.label} left out of the summary: {error!r}")
            notes.append(f"{venue.label} couldn't be read this time: {error}"[:300])
            continue
        trades += found_trades
        settled_now += found_settled
        resting += found_resting
        balances.append((venue.label, money))
        if credit:
            notes.append(f"{venue.label} fee rebates paid: ${credit:,.2f}")
    if not balances:
        print("no account could be read: nothing to summarize")
        return
    bets = picks_job.placed_bets(trades, orders)
    rejected = picks_job.rejected_orders(orders)
    if not rejected.empty:
        # The logs reach back past `since`, for a rung's old order; a
        # rejection is only news since the last summary.
        placed = pd.to_datetime(rejected["placed_at"], utc=True, errors="coerce")
        rejected = rejected[placed >= since]
    settled = picks_job.settled_games(settled_now)
    venue_of = {venue.event_of(s.ticker): venue for venue, s in settled_now}
    titles = {}
    for event in settled["event"]:
        venue = venue_of[event]
        try:
            titles[event] = venue.read_game(venue.fetch_game(event)).title or event
        except Exception as error:  # a title is a nicety; the P&L isn't
            print(f"no title for {event}: {error}")
    sent, _ = picks_job.read_json(s3, bucket, picks_job.SENT_KEY)
    subject, text = picks_job.summary_email(
        bets,
        resting,
        settled,
        picks_job.holds_since(sent or {}, since),
        balances,
        titles,
        picks_job.autobet(s3, bucket),
        since.astimezone(CENTRAL),
        now.astimezone(CENTRAL),
        rejected,
        notes,
    )
    _email(subject, text, rehearsal)
    if not rehearsal:
        picks_job.write_json(s3, bucket, picks_job.SUMMARY_KEY, {"at": now.isoformat()})


class Jobs:
    """Subcommands, one per node in the DAG."""

    def manifest(self) -> None:
        """Print the work list, in array-index order."""
        manifest_command()

    def anchors(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        if_missing: bool = True,
        upload: bool = True,
    ) -> None:
        """Fit a league's division anchors. Defaults to this child's index.

        `--if-missing` is on by default, and checks the bucket rather than
        this container's disk. Refitting changes the rating every downstream
        model produces, so it is something you ask for -- with
        `--if-missing=False`, or by deleting the file from s3 -- not something
        a scheduled run does to itself weekly.
        """
        asyncio.run(_anchors(_as_list(league), index, if_missing, upload))

    def game_control(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        rebuild: bool = False,
        upload: bool = True,
    ) -> None:
        """Sweep play-by-play into a league's game control index, by hand.

        No longer a stage of the submitted DAG -- nothing in the run reads
        what it writes. It is here for the next look at the play-by-play; see
        `cassandra.predictor.control` for why there isn't one today.

        Idempotent on the win probability fit rather than on the file: a
        league whose stored index was built by the `lucky_ones` this image
        has re-sweeps only the season still being played, which is the
        weekly case and about twenty weeks of reads. A league whose index
        came from a different fit -- a retrain, or a bumped pin -- is rebuilt
        from scratch, because an index holding two models' numbers is one
        nobody can reproduce.

        `--rebuild` forces the full sweep for a league that is already
        current. Unlike the anchors, that is not a decision that re-rates
        anything on its own: the same fit over the same plays produces the
        same numbers, so this costs queue time rather than changing results.
        """
        asyncio.run(_game_control(_as_list(league), index, rebuild, upload))

    def epa(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        rebuild: bool = False,
        upload: bool = True,
    ) -> None:
        """Sweep play-by-play into a league's EPA index, by hand.

        Not a stage of the submitted DAG, for the same reason `game_control`
        isn't: a sweep is an hour of reads, and it earns a node once a
        scheduled model reads what it writes. `models/*/margin_blend.json` is
        the config that would, and it needs this to have run at least once --
        until then `BlendedMarginEloPredictor` holds an empty index and rates
        every game on its final margin alone.

        Idempotent on the two fits rather than on the file: a league whose
        stored index was built by the win probability and expected points
        models this image has re-sweeps only the season still being played,
        which is the weekly case. A league whose index came from a different
        fit -- a retrain of either, or a bumped pin -- is rebuilt from
        scratch, because an index holding two models' numbers is one nobody
        can reproduce.

        `--rebuild` forces the full sweep for a league that is already
        current. Like `game_control`, that is not a decision that re-rates
        anything on its own: the same fits over the same plays produce the
        same numbers, so it costs queue time rather than changing results.
        """
        asyncio.run(_epa(_as_list(league), index, rebuild, upload))

    def qb_out(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        upload: bool = True,
        latest: bool = False,
    ) -> None:
        """Sweep play-by-play into a league's quarterback availability index.

        Rebuilt whole every time rather than topped up. Unlike the two sweeps
        above there is no model fit behind this to key idempotency on -- the
        input is a regex over play text -- and the parse is cheap next to the
        read, so "what does the current parser say about every game" is the
        only question worth answering. Merging two parsers' opinions into one
        file is the thing to avoid, and that has already bitten once: a
        format the parser could not read left the 2026 index empty and half
        of 2025 missing, and only a full rebuild fixed it.

        `models/{ncaafb,nfl}/glicko_full.json` and their siblings search
        `qb_out_penalty`, so this has to have run at least once or that
        parameter is a dimension over an empty index -- the search would
        spend probes on a term that is always zero.

        `--latest` is the exception, for the run after a final: it rebuilds
        the season being played and keeps the stored copy's others
        (`qb_out_build.with_season`). Thirteen seconds against minutes --
        the whole rebuild reads 750 weeks of plays to change one season.
        """
        asyncio.run(_qb_out(_as_list(league), index, upload, latest))

    def player_ratings(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        today: str | None = None,
    ) -> None:
        """Add today's rows to a basketball league's players' team ratings
        (`cassandra.player_ratings_build`), which `glicko_players` blends in.

        Every morning, before publish: a row stands for the games on or after
        its day, so one that missed a morning leaves the model reading the day
        before's. `--today` refits as of another day (ISO), replacing that
        day's rows.
        """
        asyncio.run(_player_ratings(_as_list(league), index, today))

    def tmv(
        self,
        league: str,
        run: str,
        call: str | None = None,
        steps: str | list | None = None,
        kwargs: str | dict | None = None,
        grid: str | list | None = None,
        grid_key: str | None = None,
        rev: str | None = None,
        extra: str | dict | None = None,
        to_work: bool = False,
        index: int | None = None,
    ) -> None:
        """Run ten-minute-version steps (`ten_minute_version.build`, `--call`
        for one, `--steps` a JSON list of [name, kwargs] for several) on what
        they read in s3, and stage what they write under
        `ten-minute-version/staging/<run>/` -- the stints and chain-weeks
        tables to the work snapshot instead with `--to-work`. An array child
        runs the grid's entry at its index over `--kwargs`. See
        `cassandra.tmv_job`. Submitted by `tmv_submit` and `tmv_rebuild`;
        runnable by hand with credentials, as any stage is."""
        from cassandra import tmv_job

        if grid_key:
            grid = asyncio.run(tmv_job.read_grid(_bucket(), grid_key))
        written = asyncio.run(
            tmv_job.run(
                _bucket(),
                _tmv_steps(call, steps),
                league,
                _json_arg(kwargs) or {},
                run,
                grid=_json_arg(grid),
                index=manifest.array_index(index) if grid else None,
                rev=rev,
                extra=_json_arg(extra),
                to_work=to_work,
            )
        )
        for key in written:
            print(f"wrote s3://{_bucket()}/{key}")

    def tmv_submit(
        self,
        league: str,
        call: str | None = None,
        steps: str | list | None = None,
        kwargs: str | dict | None = None,
        grid: str | list | None = None,
        rev: str | None = None,
        extra: str | dict | None = None,
        to_work: bool = False,
        depends_on: list[str] | str | None = None,
        memory: int | None = None,
        run: str | None = None,
        dry_run: bool = False,
        job_queue: str | None = None,
        job_definition: str | None = None,
    ) -> None:
        """Submit `tmv` to Batch: one job, or an array of one child per entry
        of `--grid` (a JSON list of keyword arguments, each over `--kwargs`).
        `--rev` runs a ten-minute-version commit instead of the pinned one;
        `--extra` is a JSON map of more s3 keys to copy down (key -> path in
        the work dir); `--depends-on` waits for other jobs (comma-separated
        ids); `--memory` asks for that many MiB instead of the definition's
        14336, so more jobs fit at once (a chain test needs 4096 womens,
        8192 mens). See `cassandra.tmv_job`."""
        from cassandra import tmv_job

        parsed = _json_arg(grid)
        chosen = _tmv_steps(call, steps)
        name = run or tmv_job.default_run_name(chosen[-1][0], league)
        if parsed and not dry_run:
            asyncio.run(tmv_job.stage_grid(_bucket(), name, parsed))
        job_id = asyncio.run(
            tmv_job.submit(
                _job_definition("TMV", job_definition),
                job_queue or _default_queue(),
                tmv_job.job_command(
                    chosen,
                    league,
                    _json_arg(kwargs) or {},
                    name,
                    grid=parsed,
                    rev=rev,
                    extra=_json_arg(extra),
                    to_work=to_work,
                ),
                f"cassandra-tmv-{chosen[-1][0].replace('_', '-')}-{league}",
                len(parsed) if parsed else 1,
                dry_run,
                _as_list(depends_on) or (),
                memory,
            )
        )
        print(f"{job_id}  run {name}: s3://{_bucket()}/{tmv_job.STAGING_PREFIX}{name}/")

    def tmv_rebuild(
        self,
        league: list[str] | str | None = None,
        first: int = 2013,
        last: int = 2025,
        weeks: int = 24,
        rev: str | None = None,
        dry_run: bool = False,
        job_queue: str | None = None,
        job_definition: str | None = None,
    ) -> None:
        """Rebuild a league's work snapshot from endgame's plays and summaries:
        an array of one child per season from `first` to `last` making its
        stints, context, estimated, events and minutes tables, then one job,
        after all of them, rating every season and caching the chain's
        `weeks` weeks. Both write to the work snapshot, which the other `tmv`
        jobs read; nothing live reads it. Prints each job's id."""
        from cassandra import tmv_job

        definition = _job_definition("TMV", job_definition)
        queue = job_queue or _default_queue()
        for one in _as_list(league) or ["mens", "womens"]:
            name = tmv_job.default_run_name("rebuild", one)
            seasons = [{"season": s} for s in range(first, last + 1)]
            if not dry_run:
                asyncio.run(tmv_job.stage_grid(_bucket(), f"{name}-seasons", seasons))
            tables = asyncio.run(
                tmv_job.submit(
                    definition,
                    queue,
                    tmv_job.job_command(
                        tmv_job.SEASON_STEPS,
                        one,
                        {},
                        f"{name}-seasons",
                        grid=seasons,
                        rev=rev,
                        to_work=True,
                    ),
                    f"cassandra-tmv-seasons-{one}",
                    len(seasons),
                    dry_run,
                    memory=tmv_job.SEASON_MEMORY,
                )
            )
            chain = asyncio.run(
                tmv_job.submit(
                    definition,
                    queue,
                    tmv_job.job_command(
                        tmv_job.league_steps(first, last, weeks),
                        one,
                        {},
                        f"{name}-chain-weeks",
                        rev=rev,
                        to_work=True,
                    ),
                    f"cassandra-tmv-chain-weeks-{one}",
                    1,
                    dry_run,
                    (tables,),
                )
            )
            print(f"{one}: seasons {tables} ({len(seasons)}), then chain weeks {chain}")

    def tmv_summary(
        self, run: str, league: str, holdout: int = 2022, base: int | None = 0
    ) -> None:
        """Score every child of a chain grid staged under `run` -- weeks 1-10
        rmse before and from `holdout`, week 0, non-conference, the power
        miss, and each child's mse change against child `base` -- and write
        the table to the run's `summary.csv` (`cassandra.tmv_search`)."""
        import pandas as pd

        from cassandra import tmv_search

        table = asyncio.run(tmv_search.summarize(_bucket(), run, league, holdout, base))
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(table.sort_values("rmse_train").round(4).to_string())

    def tmv_push(
        self,
        league: list[str] | str | None = None,
        checkout: str = str(
            Path.home() / ".cassandra" / "repos" / "ten-minute-version"
        ),
    ) -> None:
        """From a laptop: sync a ten-minute-version checkout's stints and
        chain-weeks tables up to the work snapshot the `tmv` jobs read. Run it
        after rebuilding them (`make seasons`, `chain_weeks` there)."""
        import subprocess

        from cassandra import tmv_job

        for one in _as_list(league) or ["mens", "womens"]:
            for command in tmv_job.push_commands(_bucket(), one, Path(checkout)):
                print(" ".join(command), flush=True)
                subprocess.run(command, check=True)

    def sweeps(self, league: str) -> None:
        """Both play-by-play sweeps a bet reads, EPA then quarterbacks, in one
        container: what a final submits.

        The quarterbacks rebuild only the season being played (`qb_out
        --latest`); the daily publish still rebuilds every season.

        One job rather than two, because the picks run that follows has to
        wait for both, and EventBridge can only start it off one. Two jobs
        also meant two queue waits, and on a busy queue Batch ran them one
        after the other anyway -- on 2026-10-20 the EPA sweep finished seven
        seconds after the picks run had started off the quarterbacks'.
        """
        asyncio.run(_epa([league], None, rebuild=False, upload=True))
        asyncio.run(_qb_out([league], None, upload=True, latest=True))

    def picks(self, espn: bool = True, league: str = "ncaafb") -> None:
        """Price `league`'s Kalshi books and place the picks, by its autobet
        rules in s3 (`make pause` / `make resume` / `make autobet`); email
        only a pick held for a person's OK. See `cassandra.picks_job`. One
        league a run: they share the account, so they share a lock, and a
        run waits its turn (`picks_job.wait_for`).

        `--espn=False` skips the season's top-up from ESPN (`picks.py
        --no-espn`). The run after a final passes it: the chain that wrote
        that final to s3 finished minutes ago, and the top-up is 54
        scoreboard reads that would only say it again. The hourly runs keep
        it, since they're the ones that catch a final no chain has written.
        """
        if league not in picks_script_leagues():
            raise SystemExit(f"--league {league}: not one of {picks_script_leagues()}")
        _picks(espn, league)

    def picks_summary(self) -> None:
        """Email the morning summary: the Kalshi bets placed since the last
        one, what still rests, what settled, and the holds waiting on a
        person. The 8am schedule runs it. See `cassandra.picks_job`."""
        _picks_summary()

    def optimize(
        self,
        index: int | None = None,
        league: str | None = None,
        model: str | None = None,
        download: bool = True,
        upload: bool = True,
        rebuild: bool = False,
    ) -> None:
        """Optimize one config. Defaults to this array child's index.

        `--upload` is on by default because the only reason to run this in a
        container is to get the result somewhere the next stage can read it;
        pass `--upload=False` for a local dry run. `--download=False` likewise
        leaves the anchors already on this disk alone.

        `--rebuild` searches even when nothing the last fit was found against
        has changed, which is otherwise a skip -- see `cassandra.fingerprint`.
        The escape hatch for when the fingerprint is wrong, or for proving it
        isn't.
        """
        asyncio.run(_optimize(index, league, model, download, upload, rebuild))

    def evaluate(
        self,
        league: list[str] | str | None = None,
        download: bool = True,
        upload: bool = True,
    ) -> None:
        """Score every model in scope and write the metrics csv."""
        asyncio.run(_evaluate(_as_list(league), download, upload))

    def publish(
        self,
        league: list[str] | str | None = None,
        index: int | None = None,
        download: bool = True,
        upload: bool = True,
    ) -> None:
        """Build releases for a league and push them to the artifacts bucket."""
        asyncio.run(_publish(_as_list(league), index, download, upload))

    def submit(
        self,
        league: list[str] | str | None = None,
        model: list[str] | str | None = None,
        skip_anchors: bool = False,
        rebuild_anchors: bool = False,
        skip_sweeps: bool = False,
        rebuild_sweeps: bool = False,
        skip_optimize: bool = False,
        rebuild_optimize: bool = False,
        skip_evaluate: bool = False,
        skip_publish: bool = False,
        dry_run: bool = False,
        wait: bool = False,
        job_queue: str | None = None,
        anchors_job_definition: str | None = None,
        game_control_job_definition: str | None = None,
        epa_job_definition: str | None = None,
        qb_out_job_definition: str | None = None,
        player_ratings_job_definition: str | None = None,
        optimize_job_definition: str | None = None,
        evaluate_job_definition: str | None = None,
        publish_job_definition: str | None = None,
    ) -> None:
        """Submit the DAG to Batch and print what went out.

        `--rebuild-anchors` refits the division anchors even though s3
        already has some, and overwrites them. That re-rates every model in
        the league against a new scale, so it is deliberately not what a
        scheduled run does -- see `Jobs.anchors`.

        `--skip-sweeps` drops the two play-by-play jobs for a run whose
        indexes are already current, and `--rebuild-sweeps` forces the full
        historical sweep rather than a refresh of the season in progress.
        Neither changes what a rating means on its own; see `dag.submit`.
        """
        queue = job_queue or _default_queue()
        submitted = asyncio.run(
            dag.submit(
                anchors_job_definition=_job_definition(
                    "ANCHORS", anchors_job_definition
                ),
                game_control_job_definition=_job_definition(
                    "GAME_CONTROL", game_control_job_definition
                ),
                epa_job_definition=_job_definition("EPA", epa_job_definition),
                qb_out_job_definition=_job_definition("QB_OUT", qb_out_job_definition),
                # No conventional fallback, unlike the others: until terraform
                # puts this in the launcher's environment there is no such
                # definition, and the run goes ahead without the sweep.
                player_ratings_job_definition=player_ratings_job_definition
                or os.environ.get("CASSANDRA_PLAYER_RATINGS_JOB_DEFINITION"),
                optimize_job_definition=_job_definition(
                    "OPTIMIZE", optimize_job_definition
                ),
                evaluate_job_definition=_job_definition(
                    "EVALUATE", evaluate_job_definition
                ),
                publish_job_definition=_job_definition(
                    "PUBLISH", publish_job_definition
                ),
                job_queue=queue,
                leagues=_as_list(league),
                models=_as_list(model),
                skip_anchors=skip_anchors,
                rebuild_anchors=rebuild_anchors,
                skip_sweeps=skip_sweeps,
                rebuild_sweeps=rebuild_sweeps,
                skip_optimize=skip_optimize,
                rebuild_optimize=rebuild_optimize,
                skip_evaluate=skip_evaluate,
                skip_publish=skip_publish,
                dry_run=dry_run,
            )
        )
        for job in submitted:
            suffix = f" (array of {job.size})" if job.size > 1 else ""
            print(f"{job.job_id}  {job.name}{suffix}")
        if dry_run:
            print("\nDry run: nothing was submitted.")
            return
        if wait:
            statuses = asyncio.run(dag.wait([j.job_id for j in submitted]))
            failed = [job_id for job_id, s in statuses.items() if s != "SUCCEEDED"]
            for job in submitted:
                print(f"{statuses[job.job_id]:<10} {job.name}")
            if failed:
                sys.exit(1)


def _as_list(value: list[str] | str | None) -> list[str] | None:
    """fire hands back a str for one value and a tuple for `--league a,b`.

    Comma-separated, not repeated: `--league a --league b` keeps only `b`,
    silently, which is how a two-league run once came out nfl-only.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return list(value)


def _tmv_steps(call: str | None, steps) -> list:
    """`tmv`'s steps: `--steps` as given, or `--call` as a step of one."""
    if (call is None) == (steps is None):
        raise SystemExit("pass one of --call or --steps")
    if call is not None:
        return [(call, {})]
    return [(name, own) for name, own in _json_arg(steps)]


def _json_arg(value):
    """A JSON argument as fire hands it over: already parsed, when it reads
    the text as a Python literal, or still a string when it doesn't."""
    if value is None or not isinstance(value, str):
        return value
    return json.loads(value)


def _job_definition(stage: str, override: str | None) -> str:
    """Which definition a stage submits to.

    Terraform is the source of truth and puts these in the launcher's
    environment, so renaming a definition doesn't need a matching change here.
    The literal fallback is for running the launcher from a laptop against the
    conventional names. Underscores become hyphens on the way because the two
    conventions differ: an environment variable is
    `CASSANDRA_GAME_CONTROL_JOB_DEFINITION` and a job definition is
    `cassandra-game-control`. `game_control` is back in the DAG, so the
    conversion is load-bearing again rather than waiting for the next stage
    with a two-word name.
    """
    if override is not None:
        return override
    default = f"cassandra-{stage.lower().replace('_', '-')}"
    return os.environ.get(f"CASSANDRA_{stage}_JOB_DEFINITION", default)


def _default_queue() -> str:
    """The queue name, from terraform's environment or its config file."""
    from_env = os.environ.get("CASSANDRA_JOB_QUEUE")
    if from_env:
        return from_env

    for candidate in (
        os.environ.get("BATCH_CONFIG_FILE_PATH"),
        str(Path.home() / ".aws-batch" / "config.json"),
    ):
        if candidate and Path(candidate).exists():
            raw = json.loads(Path(candidate).read_text())
            if "job_queue_name" in raw:
                return raw["job_queue_name"]["value"]
    raise FileNotFoundError(
        "No job queue found; pass --job-queue, set CASSANDRA_JOB_QUEUE, or put "
        "the terraform output at ~/.aws-batch/config.json (`make outputs` in "
        "aws-batch-optimization)."
    )


if __name__ == "__main__":
    fire.Fire(Jobs)
