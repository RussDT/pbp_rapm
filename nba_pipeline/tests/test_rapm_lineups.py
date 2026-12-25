"""Synthetic scoring events for the offline RAPM lineup check."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from nba_pipeline.scripts import audit_rapm_lineups as audit

GAME = "0022600001"
DAY = "2026-10-20"


def data():
    # First five home players, sixth home player did not score or register +/-.
    lines = [
        (
            GAME,
            DAY,
            p,
            11 if p <= 6 else 12,
            {1: 3, 7: 1}.get(p, 0),
            2 if p <= 5 else 0 if p == 6 else -2,
        )
        for p in range(1, 12)
    ]
    events = []
    for i, (kind, side, actor, description) in enumerate(
        [
            (1, "home", 1, "Player 3PT Jump Shot (3 PTS)"),
            (3, "visitor", 7, "MISS Player Free Throw 1 of 2"),
            (3, "visitor", 7, "Player Free Throw 2 of 2 (1 PTS)"),
        ]
    ):
        events.append(
            {
                "game_id": GAME,
                "game_date": pd.Timestamp(DAY),
                "event_num": i + 1,
                "event_type": kind,
                "player1_id": actor,
                "player1_team_id": lines[actor - 1][3],
                "home_description": description if side == "home" else None,
                "visitor_description": description if side == "visitor" else None,
                "period": 1,
                "minute_game": [7078, 7190, 7190][i] / 600,
                "minute_remaining_quarter": 0,
                "seconds_remaining_quarter": [12.2, 1.0, 1.0][i],
                **dict(zip(audit.SLOTS, [7, 8, 9, 10, 11, 1, 2, 3, 4, 5])),
            }
        )
    logs = pd.DataFrame(
        lines,
        columns=["GAME_ID", "GAME_DATE", "PLAYER_ID", "TEAM_ID", "PTS", "PLUS_MINUS"],
    )
    return pd.DataFrame(events), logs


def test_makes_only_and_missing_zero_is_not_an_error():
    events, logs = data()
    q = audit.reconcile(events, logs)
    assert q["status"] == "match"
    assert q["points"] == 4 and q["makes"] == 2 and q["fractional_clocks"] == 1
    assert q["player_games"] == 11 and q["disagreements"] == []
    assert q["through"] == DAY and q["games"] == 1


def test_bad_substitution_even_with_exact_player_and_team_points():
    events, logs = data()
    events.loc[0, "home_player1"] = 6
    q = audit.reconcile(events, logs)
    assert q["status"] == "review"
    assert q["plus_minus"] == 2 and q["scorer_absent"] == 1
    assert q["team_points"] == q["player_points"] == 0
    assert q["largest_margin_gap"] == 3
    assert q["disagreements"][0]["game"] == GAME
    assert q["disagreements"][0]["missing_scorer_events"] == [1]


def test_wrong_scorer_still_on_floor_and_score_balanced():
    events, logs = data()
    events.loc[0, "player1_id"] = 3
    q = audit.reconcile(events, logs)
    assert q["player_points"] == 2 and q["team_points"] == 0
    assert q["status"] == "review" and q["plus_minus"] == q["scorer_absent"] == 0


@pytest.mark.parametrize(
    "field, value",
    [
        ("home_player1", 2),
        ("home_player1", 999),
        ("player1_team_id", 12),
        ("player1_id", 999),
        ("home_description", "Jump Shot"),
        ("visitor_description", "Player 3PT Jump Shot (3 PTS)"),
        ("seconds_remaining_quarter", -1),
        ("game_date", pd.Timestamp("2026-10-22")),
    ],
)
def test_refuse_ambiguous_or_mixed_source(field, value):
    events, logs = data()
    events.loc[0, field] = value
    with pytest.raises(ValueError):
        audit.reconcile(events, logs)


def test_wrong_team_even_if_no_missing_ids():
    events, logs = data()
    events.loc[0, ["home_player5", "away_player5"]] = [11, 5]
    with pytest.raises(ValueError, match="Mixed"):
        audit.reconcile(events, logs)


def test_no_duplicate_scoring_key():
    events, logs = data()
    with pytest.raises(ValueError, match="Duplicate"):
        audit.reconcile(pd.concat([events, events.iloc[[0]]], ignore_index=True), logs)


def test_whole_day_prefix_only():
    events, logs = data()
    additional = logs.assign(GAME_ID="0022600002", GAME_DATE="2026-10-21")
    extended = pd.concat([logs, additional], ignore_index=True)
    assert audit.reconcile(events, extended)["games"] == 1
    extended.loc[extended.GAME_ID == "0022600002", "GAME_DATE"] = DAY
    with pytest.raises(ValueError, match="games"):
        audit.reconcile(events, extended)


def test_reject_drift_and_label_the_input(tmp_path, monkeypatch):
    events, logs = data()
    path = tmp_path / "input.parquet"
    events.to_parquet(path, index=False)
    pointer = tmp_path / "release.json"
    pin = audit.file_hash(path)
    ref = {"season": 2027, "game_through": DAY, "games": 1, "scoring_source": pin}
    pointer.write_text(json.dumps(ref))
    monkeypatch.setattr(
        audit, "Snapshot", lambda folder, digest: SimpleNamespace(logs=logs)
    )
    q = audit.run(path, tmp_path, "a" * 64, release=pointer)
    assert q["source"] == "release_input" and q["raw_sha256"] == pin
    assert audit.run(path, tmp_path, "a" * 64, raw_sha256=pin)["source"] == "comparison"
    with pytest.raises(ValueError):
        audit.run(path, tmp_path, "a" * 64, raw_sha256="0" * 64)
    pointer.write_text(json.dumps({**ref, "games": 2}))
    with pytest.raises(ValueError):
        audit.run(path, tmp_path, "a" * 64, release=pointer)
    pointer.write_text(json.dumps(ref))

    def updated(*args):
        pointer.write_text(json.dumps({**ref, "games": 3}))
        return SimpleNamespace(logs=logs)

    monkeypatch.setattr(audit, "Snapshot", updated)
    with pytest.raises(ValueError, match="changed"):
        audit.run(path, tmp_path, "a" * 64, release=pointer)


def test_plus_minus_flag_even_with_scorer_on_floor():
    events, logs = data()
    events.loc[0, "home_player5"] = 6
    q = audit.reconcile(events, logs)
    assert q["status"] == "review" and q["plus_minus"] == 2
    assert q["team_points"] == q["player_points"] == q["scorer_absent"] == 0


def test_shooting_reclassification_changes_team_and_player_checks():
    events, logs = data()
    events.loc[0, "home_description"] = "Player Jump Shot (2 PTS)"
    q = audit.reconcile(events, logs)
    assert q["team_points"] == 1 and q["player_points"] == 1
    assert q["plus_minus"] == 10 and q["points"] == 3


def test_wrong_log_margin_not_credited_as_model_error():
    events, logs = data()
    logs.loc[0, "PLUS_MINUS"] = 1
    with pytest.raises(ValueError, match="balance"):
        audit.reconcile(events, logs)


def test_exclude_missed_free_throw_from_absent_scorer_counts():
    events, logs = data()
    events.loc[1, "away_player1"] = 6
    events.loc[1, "minute_game"] = 7199 / 600
    events.loc[1, "seconds_remaining_quarter"] = 0.1
    q = audit.reconcile(events, logs)
    assert q["status"] == "match" and q["fractional_clocks"] == 2


def test_snapshot_and_file_hash_are_both_required(tmp_path):
    raw = tmp_path / "old.parquet"
    raw.write_bytes(b"invalid data")
    pin = audit.file_hash(raw)
    with pytest.raises(ValueError, match="exactly one"):
        audit.run(raw, tmp_path, "a" * 64)
    with pytest.raises(ValueError, match="exactly one"):
        audit.run(
            raw, tmp_path, "a" * 64, raw_sha256=pin, release=tmp_path / "release.json"
        )
    (tmp_path / "index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="hash"):
        audit.run(raw, tmp_path, "a" * 64, raw_sha256=pin)


def test_precision_loss_with_an_exact_score_needs_review():
    events, logs = data()
    events.loc[0, "seconds_remaining_quarter"] = 12
    single = audit.reconcile(events, logs)
    assert single["status"] == "review"
    assert single["disagreements"] == [] and single["fractional_clocks"] == 0
    assert single["lost_tenths_events"] == 1 and single["lost_tenths_games"] == 1
    assert events.loc[0, "seconds_remaining_quarter"] == 12
    events["seconds_remaining_quarter"] = audit.elapsed_seconds(events)
    full = audit.reconcile(events, logs)
    assert full["status"] == "match" and full["lost_tenths_events"] == 0
    assert full["fractional_clocks"] == 1 and full["lost_tenths_games"] == 0


@pytest.mark.parametrize(
    "period,tick,minutes,seconds,expected",
    [
        (1, 0, 12, 0, 0),
        (1, 1, 11, 59, 59.9),
        (2, 7200, 12, 0, 0),
        (4, 28799, 0, 0, 0.1),
        (4, 28800, 0, 0, 0),
        (5, 28800, 5, 0, 0),
        (5, 31789, 0, 1.1, 1.1),
        (6, 31801, 4, 59, 59.9),
        (6, 34800, 0, 0, 0),
    ],
)
def test_period_clock_boundaries(period, tick, minutes, seconds, expected):
    raw, _ = data()
    raw = raw.iloc[[0]].copy()
    raw["period"] = period
    raw["minute_game"] = tick / 600
    raw["minute_remaining_quarter"] = minutes
    raw["seconds_remaining_quarter"] = seconds
    assert audit.elapsed_seconds(raw).tolist() == [expected]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("period", 0.0),
        ("period", 1.5),
        ("period", 2),
        ("minute_game", -1.0),
        ("minute_game", float("nan")),
        ("minute_game", 7078.5 / 600),
        ("minute_game", 7201 / 600),
        ("minute_remaining_quarter", 1),
        ("seconds_remaining_quarter", 11),
        ("seconds_remaining_quarter", 12.3),
        ("seconds_remaining_quarter", float("nan")),
    ],
)
def test_clock_must_independently_agree(field, bad):
    events, _ = data()
    events[field] = events[field].astype(float)
    events.loc[0, field] = bad
    with pytest.raises(ValueError, match="clock"):
        audit.elapsed_seconds(events)
