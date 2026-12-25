"""Free throw lineups and possession corrections cannot spill into a new game."""

import pandas as pd
import pytest

from nba_pipeline.scripts.process_rapm_blocks.common import (
    ft_off_check_py,
    propagate_player_values_py,
)


def shots(same_game, rebound):
    rows = []
    for i, event in enumerate(["Foul", "FreeThrow", "Rebound"]):
        rows.append({
            "game_id": "0020000001" if same_game or i < 2 else "0020000002",
            "event_type": event,
            "PotentialFoul": i == 0,
            "End_of_Possession": i == 2 and not rebound,
            "offensive_FT_Rebound": i == 2 and rebound,
            **{f"{team}{j}": j + 10 * side + 100 * i
               for side, team in enumerate("ah") for j in range(1, 6)},
        })
    return pd.DataFrame(rows, index=[2, 6, 9])


@pytest.mark.parametrize("rebound", [True, False])
def test_processing_games_together_matches_processing_each_separately(rebound):
    combined = shots(same_game=False, rebound=rebound)
    for fn in [propagate_player_values_py, ft_off_check_py]:
        one_game_at_a_time = pd.concat(fn(group) for _, group in combined.groupby("game_id"))
        pd.testing.assert_frame_equal(fn(combined), one_game_at_a_time)


def test_within_game_corrections_are_preserved():
    for external in (False, True):
        made = shots(same_game=True, rebound=False)
        missed = shots(same_game=True, rebound=True)
        if external:
            made = made.drop(columns="game_id")
            missed = missed.drop(columns="game_id")
        assert propagate_player_values_py(made).loc[9, "h2"] == made.loc[2, "h2"]
        assert ft_off_check_py(missed).loc[6, "End_of_Possession"]
