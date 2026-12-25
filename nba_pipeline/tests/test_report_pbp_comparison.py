"""The offline comparison shows only checked aggregates and player examples."""

import json

import pandas as pd
import pytest
from nba_pipeline.scripts import report_pbp_comparison as report


def test_markup_is_inert_in_an_offline_file():
    data = {"a": "</script><img onload='bad()'>", "name": "Jokić"}
    page = report.render(data)
    raw = page.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in raw and json.loads(raw) == data
    assert report.SENTINEL not in page


def test_cannot_show_a_different_comparison_or_mixed_people(tmp_path):
    path = tmp_path / "players.csv"
    log = pd.DataFrame(
        {
            "GAME_DATE": ["2026-10-27"],
            "PLAYER_ID": [1],
            "PLAYER_NAME": ["A"],
            "TEAM_ABBREVIATION": ["A"],
        }
    )
    ratings = {"nba_id": 1, "off_possessions": 40, "def_possessions": 39}
    for side, before, after in [("off", 1, 1.2), ("def", 1, 0.9), ("net", 2, 2.1)]:
        ratings["terminal_" + side] = before
        ratings["event_" + side] = after
        ratings["delta_" + side] = after - before
    stats = {"players": 1, "net_moved_at_least_0_10": 1, "max_abs_net_change": 0.1}
    pd.DataFrame([ratings]).to_csv(path, index=False)
    people = report.estimate_rows(path, log, stats)
    assert people["1"]["exposure"] == 79
    with pytest.raises(ValueError, match="Incomplete"):
        report.estimate_rows(path, log.assign(PLAYER_ID=3), stats)
    with pytest.raises(ValueError, match="Sensitivity"):
        report.estimate_rows(path, log, {**stats, "max_abs_net_change": 0.5})
    pd.DataFrame([{**ratings, "terminal_def": 0}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="components"):
        report.estimate_rows(path, log, stats)


def test_count_attempts_and_makes_independently(tmp_path):
    first = "0022600001"
    second = "0022600002"
    folder = tmp_path
    (folder / report.RAW).parent.mkdir()
    data = []
    changes = []
    logs = []
    obs = []
    for game, amount in ((first, 1), (second, 0)):
        changes.append(
            {
                "game_id": game,
                "score_event": 3,
                "end_event": 4,
                "nba_id": 9,
                "points": amount,
                "ft": True,
                "different_team": True,
                "different_five": False,
            }
        )
        data.append(
            {
                "game_id": game,
                "event_num": 3,
                "period": 4,
                "minute_remaining_quarter": 0,
                "seconds_remaining_quarter": 0.1,
                "home_description": "Free Throw Technical",
                "visitor_description": None,
                "player1_id": 9,
                **dict(zip(report.SLOTS, range(1, 11))),
            }
        )
        obs.append(
            {
                "game_id": game,
                "event_num": 4,
                **dict(zip(report.OBS_COLUMNS, range(1, 11))),
            }
        )
        for pid in range(1, 11):
            logs.append(
                {
                    "GAME_ID": game,
                    "GAME_DATE": "2026-10-28",
                    "PLAYER_ID": pid,
                    "TEAM_ABBREVIATION": "A" if pid <= 5 else "B",
                }
            )
    pd.DataFrame(data).to_parquet(folder / report.RAW)
    pd.DataFrame(obs).to_parquet(folder / report.OBSERVED)
    pd.DataFrame(changes).to_csv(folder / "score_assignment.csv", index=False)
    summary = {
        "affected_events": 2,
        "different_team_points": 1,
        "different_team_events": 2,
        "different_five_events": 0,
    }
    result = report.play_examples(folder, pd.DataFrame(logs), summary)
    assert len(result) == 2 and sum(row["points"] for row in result) == 1
    assert all(
        row["at"] == "0:00.1" and row["shot"] == "B" and row["terminal"] == "A"
        for row in result
    )
    with pytest.raises(ValueError, match="inventory"):
        report.play_examples(
            folder, pd.DataFrame(logs), {**summary, "different_team_points": 2}
        )
