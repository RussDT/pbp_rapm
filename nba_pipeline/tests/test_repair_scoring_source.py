"""Offline tests of a V3 correction with only synthetic season files."""

import json
import socket

import pandas as pd
import pytest
from nba_pipeline.scripts.vpm_daily import repair_scoring_source as helper

GAME = "0022600265"


def frames():
    lineup = {
        f"{side}_player{i}": n + i
        for side, n in (("home", 0), ("away", 5))
        for i in range(1, 6)
    }
    rows = []
    plays = []
    for n, actor, code, name, kind, subtype, description, old in [
        (
            1,
            2,
            5,
            "Beta",
            "Turnover",
            "Traveling",
            "Beta Traveling Turnover (P1.T1)",
            "Beta Traveling Turnover (P1.T1)",
        ),
        (
            2,
            1,
            1,
            "Alpha",
            "Made Shot",
            "Jump Shot",
            "Alpha 3PT Jump Shot (3 PTS) (Beta 1 AST)",
            "Jump Shot",
        ),
    ]:
        rows.append(
            {
                "game_id": GAME,
                "event_num": n,
                "event_type": code,
                "event_action_type": 0,
                "period": 1,
                "time_quarter": f"11:{60 - n:02d}",
                "minute_remaining_quarter": 11,
                "seconds_remaining_quarter": 60 - n,
                "minute_game": n / 60,
                "home_score": float((n - 1) * 3),
                "away_score": 0.0,
                "score": f"{(n - 1) * 3} - 0",
                "score_margin": float((n - 1) * 3),
                "home_description": old,
                "visitor_description": None,
                "neutral_description": None,
                "player1_id": actor,
                "player1_name": name,
                "player1_team_id": 100,
                "game_date": pd.Timestamp("2026-11-18"),
                **lineup,
            }
        )
        plays.append(
            {
                "actionNumber": n,
                "personId": actor,
                "teamId": 100,
                "playerName": name,
                "location": "h",
                "scoreHome": str((n - 1) * 3),
                "scoreAway": "0",
                "period": 1,
                "clock": f"PT11M{60 - n:02d}.00S",
                "actionType": kind,
                "description": description,
                "subType": subtype,
                "shotValue": 3 if code == 1 else 0,
            }
        )
    processed = pd.DataFrame(
        [
            {
                "game_id": int(GAME),
                **{f"O{i}": float(i) for i in range(1, 6)},
                **{f"D{i}": float(i + 5) for i in range(1, 6)},
                "score": "0 - 0",
                "period": 1,
                "time_quarter": "11:59",
                "away_score": 0.0,
                "home_score": 0.0,
                "score_margin": "TIE",
                "event_num": 1,
                "Net_Diff": 0.0,
                "Off_Diff": 0.0,
                "Def_Diff": 0.0,
                "game_date": pd.Timestamp("2026-11-18"),
                "Season": 2027,
            }
        ]
    )
    return pd.DataFrame(rows), processed, {"gameId": GAME, "actions": plays}


def test_repair_replays_only_affected_game_and_carries_through(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        raise AssertionError("Network access attempted")

    monkeypatch.setattr(socket.socket, "connect", offline)
    raw, processed, game = frames()
    source = tmp_path / "official.json"
    source.write_text(json.dumps({"game": game}))
    inputs = tmp_path / "source"
    inputs.mkdir()
    for frame, name in [(raw, "NBA27"), (processed, "RAPM27")]:
        season = pd.concat(
            [
                frame.assign(game_id=type(frame.game_id.iloc[0])("0022600264")),
                frame,
                frame.assign(game_id=type(frame.game_id.iloc[0])("0022600266")),
            ],
            ignore_index=True,
        )
        season.to_parquet(inputs / f"{name}.parquet", index=False)
    dest = tmp_path / "candidate"
    receipt = helper.repair(
        2027,
        GAME,
        source,
        inputs / "NBA27.parquet",
        inputs / "RAPM27.parquet",
        dest,
        helper.sha(source),
    )
    assert receipt["status"] == "repaired"
    assert receipt["counts"]["changed_rows"] == 1
    assert receipt["assists"]["resolved_tags"] == 1
    assert receipt["old_possessions"] == 1 and receipt["new_possessions"] == 2
    assert receipt["input_sha256"]["raw"] == helper.sha(inputs / "NBA27.parquet")
    assert receipt["input_sha256"]["processed"] == helper.sha(inputs / "RAPM27.parquet")
    games = pd.read_parquet(dest / "processed/RAPM27.parquet")
    assert games.game_id.tolist() == [22600264, 22600265, 22600265, 22600266]
    assert games.Net_Diff.tolist() == [0.0, 0.0, 3.0, 0.0]
    carry = helper.repair(
        2027,
        GAME,
        source,
        dest / "raw_data/NBA27.parquet",
        dest / "processed/RAPM27.parquet",
        tmp_path / "next",
    )
    assert carry["status"] == "unchanged"
    assert carry["output_sha256"] == receipt["output_sha256"]
    assert (tmp_path / "next/receipt.json").is_file()


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("personId", 9),
        ("actionNumber", 3),
        ("clock", "PT10M58.00S"),
        ("scoreAway", "2"),
        ("description", "Jump Shot"),
        ("description", "Alpha 3PT Shot (3 PTS) (Beta 2 AST)"),
        ("description", "Alpha 3PT Shot (3 PTS)"),
        ("shotValue", 2),
    ],
)
def test_reject_changed_game_or_incomplete_official_description(key, bad):
    raw, _, game = frames()
    game["actions"][-1][key] = bad
    with pytest.raises(ValueError):
        helper.recover_descriptions(raw, game)


def test_reject_duplicate_action_damaged_lineup_or_unrelated_source_difference():
    raw, _, game = frames()
    with pytest.raises(ValueError, match="duplicate"):
        helper.recover_descriptions(raw, {**game, "actions": game["actions"] * 2})
    with pytest.raises(ValueError, match="lineup"):
        helper.recover_descriptions(raw.assign(away_player1=1), game)
    raw.loc[1, "home_description"] = "Other play"
    with pytest.raises(ValueError, match="Unexpected description"):
        helper.recover_descriptions(raw, game)


def test_refuse_to_overwrite_or_use_the_wrong_source(tmp_path):
    f = tmp_path / "source"
    f.write_text("original")
    with pytest.raises(ValueError, match="empty private"):
        helper.repair(2027, GAME, f, f, f, tmp_path)
    with pytest.raises(ValueError, match="SHA-256"):
        helper.repair(2027, GAME, f, f, f, tmp_path / "bad", "0" * 64)
    assert f.read_text() == "original"


def test_ft_rates_must_agree_and_exclude_the_repaired_game():
    raw = pd.DataFrame(
        {
            "game_id": [1, 1, 2, 2, int(GAME)],
            "event_num": [1, 2, 1, 2, 1],
            "event_type": [3] * 5,
            "player1_id": [10] * 5,
        }
    )
    processed = pd.DataFrame(
        {
            "game_id": [1, 2, int(GAME)],
            "event_num": [2, 2, 1],
            **{k: [1.612, 1.612, 0.123] for k in helper.TARGETS},
        }
    )
    expected = {10: {"rate": 0.806, "possessions": 2}}
    assert helper.free_throw_evidence(raw, processed, GAME, {10}) == expected
    processed.loc[0, "Net_Diff"] = 1.8
    with pytest.raises(ValueError, match="Inconsistent"):
        helper.free_throw_evidence(raw, processed, GAME, {10})
    with pytest.raises(ValueError, match="Insufficient"):
        helper.free_throw_evidence(raw, processed, GAME, {12})
