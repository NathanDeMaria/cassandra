import numpy as np
import pandas as pd
import pytest

from cassandra import tmv_search


def _context():
    return pd.DataFrame(
        {
            "game_id": ["g1", "g2", "g3"],
            "conference_game": [False, True, False],
            "home_conference": [
                "big-ten-conference",
                "big-ten-conference",
                "horizon-league",
            ],
            "away_conference": [
                "horizon-league",
                "big-ten-conference",
                "southeastern-conference",
            ],
            "home_division_one": [True, True, True],
            "away_division_one": [True, True, False],
        }
    )


def test_a_game_is_non_conference_only_between_two_division_i_teams():
    labels = tmv_search.game_labels(_context()).set_index("game_id")
    assert labels.nonconf.tolist() == [True, False, False]
    assert labels.power_step.tolist() == [1, 0, -1]


def _errors(rows):
    return pd.DataFrame(rows, columns=["season", "week", "game_id", "error"])


def test_each_child_is_scored_before_and_from_the_holdout_and_against_base():
    labels = tmv_search.game_labels(_context())
    base = _errors([(2020, 1, "g1", 4.0), (2023, 1, "g1", 2.0), (2023, 0, "g2", 6.0)])
    better = _errors([(2020, 1, "g1", 2.0), (2023, 1, "g1", 2.0), (2023, 0, "g2", 6.0)])
    table = tmv_search.score({0: base, 1: better}, labels, holdout=2022, base=0)
    assert table.loc[0, "rmse_train"] == pytest.approx(4.0)
    assert table.loc[1, "rmse_train"] == pytest.approx(2.0)
    assert table.loc[1, "rmse_holdout"] == pytest.approx(2.0)
    assert table.loc[0, "rmse_week0"] == pytest.approx(6.0)
    assert table.loc[1, "dmse_train"] == pytest.approx(4.0 - 16.0)
    assert table.loc[1, "dmse_holdout"] == pytest.approx(0.0)


def test_the_power_miss_is_points_per_step_the_stronger_side_beat_its_prediction():
    rng = np.random.default_rng(0)
    n = 400
    games = [f"g{i}" for i in range(n)]
    step = rng.choice([-1, 0, 1], n)
    context = pd.DataFrame(
        {
            "game_id": games,
            "conference_game": False,
            "home_conference": np.where(
                step == 1, "big-ten-conference", "horizon-league"
            ),
            "away_conference": np.where(
                step == -1, "big-ten-conference", "horizon-league"
            ),
            "home_division_one": True,
            "away_division_one": True,
        }
    )
    # predicted minus actual: the power side does 2 points better than said
    error = -2.0 * step + rng.normal(0, 0.1, n)
    e = pd.DataFrame({"season": 2020, "week": 1, "game_id": games, "error": error})
    table = tmv_search.score({0: e}, tmv_search.game_labels(context), holdout=2022)
    assert table.loc[0, "power_miss"] == pytest.approx(2.0, abs=0.05)
