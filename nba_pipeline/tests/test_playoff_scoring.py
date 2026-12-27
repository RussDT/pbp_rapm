"""Playoff scoring: opponent adjustment, turnover allowances and formula closure."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_playoff_scoring as playoff  # noqa: E402


def league_games(defense: dict[int, float]) -> pd.DataFrame:
    """Every team hosts every other; only the defenses differ."""
    rows = []
    for home in defense:
        for away in defense:
            if home == away:
                continue
            for team, opponent in ((home, away), (away, home)):
                for player in range(5):
                    rows.append(
                        {
                            "game_id": f"{home}-{away}", "player_id": team * 10 + player,
                            "team": float(team), "opponent": float(opponent),
                            "home": team == home, "poss": 100, "tsa": 20.0,
                            "pts": 0.4 * (55 + defense[opponent]),
                            "sc": 2.0 * (1 + defense[opponent] / 10), "bp": 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_defenses_are_recovered_and_centred():
    truth = {1: -3.0, 2: 0.0, 3: 1.0, 4: 2.0}
    found, league = playoff.team_defenses(league_games(truth))
    assert found["d_ts"].tolist() == pytest.approx(list(truth.values()), abs=0.02)
    assert found["d_bp"].abs().max() < 1e-6
    assert league["ts"] == pytest.approx(55)
    # 5 players with 2 scoring turnovers each on 100 team possessions.
    assert league["sc"] == pytest.approx(10)
    assert found["d_sc"].tolist() == pytest.approx([-3.0, 0.0, 1.0, 2.0], abs=0.02)


def test_opponents_are_weighted_by_the_players_own_shots():
    games = pd.DataFrame(
        {"player_id": [7, 7], "opponent": [1.0, 2.0], "tsa": [30.0, 10.0], "poss": [50, 50]}
    )
    defenses = pd.DataFrame(
        {"opponent": [1.0, 2.0], "d_ts": [-4.0, 0.0], "d_sc": [1.0, 0.0], "d_bp": [0.0, 0.0]}
    )
    faced = playoff.opponents_faced(games, defenses, {"ts": 55, "sc": 10.0, "bp": 5.0}).loc[7]
    assert faced["opp_ts"] == pytest.approx(-3.0)
    assert faced["opp_sc"] == pytest.approx(0.05)


def test_break_evens_come_back_from_published_rows():
    rng = np.random.default_rng(3)
    own, assisted, passes = rng.uniform(2, 20, (3, 40))
    rows = pd.DataFrame(
        {"season": 2015, "turnover_source": "observed", "self_created": own, "assisted": assisted,
         "potential_ast": passes, "count_sc": rng.uniform(1, 4, 40), "count_bp": rng.uniform(1, 4, 40)}
    )
    rows["sc_excess"] = rows["count_sc"] - (0.1 + 0.11 * own + 0.06 * assisted)
    rows["bp_excess"] = rows["count_bp"] - (-0.05 + 0.14 * passes)
    found = playoff.recover_break_evens(rows)
    assert found.loc[(2015, "sc"), ["centre", "be_first", "be_second"]].tolist() == pytest.approx([0.1, 0.11, 0.06])
    assert found.loc[(2015, "bp"), ["centre", "be_first"]].tolist() == pytest.approx([-0.05, 0.14])
    rows["sc_excess"] += rng.normal(0, 1, 40)
    with pytest.raises(ValueError, match="not linear"):
        playoff.recover_break_evens(rows)


def test_priced_rows_close():
    row = pd.DataFrame(
        [{"rts": 2.0, "role": 1.0, "tsa100": 25.0, "count_sc": 2.0, "count_bp": 1.5, "sc_allow": 3.0,
          "bp_allow": 1.0, "sc_price": 1.1, "bp_price": 0.9, "self_created": 15.0, "assisted": 10.0,
          "potential_ast": 12.0}]
    )
    out = playoff.price_rows(row).iloc[0]
    assert out["sv"] == pytest.approx(-1.211295 + 0.800618 * 2 * 25 * 7 / 100)
    assert out["impact"] == pytest.approx(out["sv"] + 1.1)
    assert out["security"] == pytest.approx(out["impact"] - 0.45)
    assert out["allowance"] - out["actual"] == pytest.approx(0.5)
    assert out["rztov"] == pytest.approx(100 * -0.5 / 40.5)


def test_putbacks_need_the_shooters_own_rebound_in_the_same_period():
    raw = pd.DataFrame(
        {
            "game_id": "0040000001", "period": [1, 1, 1, 1, 2],
            "minute_remaining_quarter": [5, 5, 4, 0, 11], "seconds_remaining_quarter": [2, 1, 0, 1, 59],
            "event_num": range(5), "event_type": [4, 2, 1, 4, 1], "player1_id": [9, 9, 9, 8, 8],
        }
    )
    assert playoff.putbacks(raw).to_dict() == {9: 1}


def test_teams_read_as_todays_franchise_except_the_first_hornets():
    assert playoff.team_code(1610612747.0, 2010) == "LAL"
    assert playoff.team_code(1610612760.0, 1998) == "OKC"
    assert playoff.team_code(1610612766.0, 2002) == "CHH"
    assert playoff.team_code(1610612766.0, 2016) == "CHA"
    assert playoff.team_code(float("nan"), 2016) is None
