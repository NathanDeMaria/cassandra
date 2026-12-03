"""One table for a grid of ten-minute-version chain tests: `jobs.py tmv_summary`.

A grid (`jobs.py tmv_submit --call chain --grid ...`) stages each child's
`chain-weeks/<league>-...-errors.parquet` -- every week-by-week prediction's
error, predicted minus actual home margin -- beside its `settings.json`.
`summarize` reads them all and scores each child the same way:

- **rmse** over weeks 1-10, split at `holdout`: the seasons before it are the
  ones to tune on, the ones from it the check. A setting that wins only on
  the seasons it was picked on, or only in 2014-2017, isn't one to ship;
- **week 0**, which only the carried priors predict;
- **non-conference Division I** games, from the season's `context.parquet`;
- **power miss**: the points per step of power conference over not that a
  non-conference game's home margin came out above its prediction -- the
  miss conference columns were built for (ten-minute-version #45).

Each child's row has the grid entry it ran and its mse change against the
child named `base` (its index), paired by game, with a standard error.
"""

import io
import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

# The power conferences as the season's context.parquet files them: ESPN's slugs.
POWER = frozenset(
    {
        "atlantic-coast-conference",
        "big-ten-conference",
        "big-12-conference",
        "southeastern-conference",
        "big-east-conference",
        "pac-12-conference",
    }
)


def game_labels(context: pd.DataFrame) -> pd.DataFrame:
    """Per game: whether it's non-conference between two Division I teams,
    and its power step (+1 a power home team against a non-power visitor,
    -1 the other way round, 0 otherwise)."""
    home = context.home_conference.isin(POWER).astype(int)
    away = context.away_conference.isin(POWER).astype(int)
    d1 = context.home_division_one.fillna(False) & context.away_division_one.fillna(
        False
    )
    return pd.DataFrame(
        {
            "game_id": context.game_id.astype(str),
            "nonconf": d1 & ~context.conference_game.fillna(False),
            "power_step": home - away,
        }
    )


def _rmse(e: pd.Series) -> float:
    return float(np.sqrt(np.mean(e**2))) if len(e) else float("nan")


def _slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.all(x == x[0]):
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return float(b[1]), float(np.sqrt(np.linalg.inv(X.T @ X)[1, 1] * np.mean(r**2)))


def score(
    errors: Mapping[int, pd.DataFrame],
    labels: pd.DataFrame,
    holdout: int,
    base: int | None = None,
) -> pd.DataFrame:
    """One row per child of `errors` (index -> its errors file: season, week,
    game_id, error), scored as the module's docstring says."""
    rows = []
    for index, e in errors.items():
        e = e.assign(game_id=e.game_id.astype(str)).merge(
            labels, on="game_id", how="left"
        )
        weeks = e[e.week >= 1]
        nonconf = weeks[weeks.nonconf.fillna(False).astype(bool)]
        slope, se = _slope(
            nonconf.power_step.to_numpy(float), -nonconf.error.to_numpy()
        )
        rows.append(
            {
                "index": index,
                "rmse_train": _rmse(weeks[weeks.season < holdout].error),
                "rmse_holdout": _rmse(weeks[weeks.season >= holdout].error),
                "rmse_week0": _rmse(e[e.week == 0].error),
                "rmse_nonconf": _rmse(nonconf.error),
                "power_miss": slope,
                "power_miss_se": se,
                "games": len(weeks),
            }
        )
    table = pd.DataFrame(rows).set_index("index")
    if base is not None and base in errors:
        key = ["season", "week", "game_id"]
        reference = errors[base].assign(game_id=errors[base].game_id.astype(str))
        for split, keep in (
            ("train", lambda s: s < holdout),
            ("holdout", lambda s: s >= holdout),
        ):
            changes, ses = {}, {}
            for index, e in errors.items():
                m = e.assign(game_id=e.game_id.astype(str)).merge(
                    reference, on=key, suffixes=("", "_base")
                )
                m = m[(m.week >= 1) & keep(m.season)]
                d = m.error**2 - m.error_base**2
                changes[index] = float(d.mean()) if len(d) else float("nan")
                ses[index] = (
                    float(d.std() / np.sqrt(len(d))) if len(d) > 1 else float("nan")
                )
            table[f"dmse_{split}"] = pd.Series(changes)
            table[f"dmse_{split}_se"] = pd.Series(ses)
    return table


async def summarize(
    bucket: str,
    run: str,
    league: str,
    holdout: int = 2022,
    base: int | None = 0,
) -> pd.DataFrame:
    """Score every child staged under `run` (`score`), with the grid entry
    each ran, and write the table to `<run>/summary.csv` beside them."""
    from aiobotocore.session import get_session

    from cassandra.tmv_job import STAGING_PREFIX, WORK_PREFIX

    prefix = f"{STAGING_PREFIX}{run}/"
    async with get_session().create_client("s3") as client:

        async def read(key: str) -> bytes:
            response = await client.get_object(Bucket=bucket, Key=key)
            async with response["Body"] as stream:
                return await stream.read()

        keys: list[str] = []
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            keys += [o["Key"] for o in page.get("Contents", [])]
        errors: dict[int, pd.DataFrame] = {}
        settings: dict[int, dict] = {}
        for key in keys:
            parts = key.removeprefix(prefix).split("/")
            if not parts[0].isdigit():
                continue
            index = int(parts[0])
            if key.endswith("-errors.parquet"):
                errors[index] = pd.read_parquet(io.BytesIO(await read(key)))
            elif key.endswith("settings.json"):
                settings[index] = json.loads(await read(key))
        seasons = sorted({int(s) for e in errors.values() for s in e.season.unique()})
        contexts = []
        for season in seasons:
            key = f"{WORK_PREFIX}stints/league={league}/season={season}/context.parquet"
            contexts.append(pd.read_parquet(io.BytesIO(await read(key))))
        table = score(errors, game_labels(pd.concat(contexts)), holdout, base)
        grid_keys: Sequence[str] = sorted(
            {k for s in settings.values() for k in s.get("kwargs", {})} - {"league"}
        )
        for k in grid_keys:
            table.insert(
                0, k, pd.Series({i: s["kwargs"].get(k) for i, s in settings.items()})
            )
        await client.put_object(
            Bucket=bucket, Key=prefix + "summary.csv", Body=table.to_csv().encode()
        )
    return table
