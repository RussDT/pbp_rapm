"""Period-boundary comparisons must conserve value and leave the baseline intact."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from nba_pipeline.scripts import audit_rapm_periods as runner
from nba_pipeline.scripts import rapm_periods as p


def sample():
    # A two-shot miss before halftime, a make, then an unassigned miss at game end.
    raw = pd.DataFrame(
        {
            "game_id": ["0022600001"] * 10,
            "event_num": range(1, 11),
            "event_type": [5, 2, 4, 2, 4, 13, 1, 2, 4, 13],
            "period": [2] * 6 + [3] + [4] * 3,
            "home_description": [
                "Turnover",
                "MISS player",
                "Team Rebound",
                "MISS player",
                "Team Rebound",
                None,
                None,
                None,
                None,
                None,
            ],
            "visitor_description": [None] * 6
            + ["Shot (2 PTS)", "MISS opponent", "Team Rebound", None],
            "player1_id": [7, 6, 6, 7, 7, 0, 2, 4, 4, 0],
            "time_quarter": ["00:01"] * 10,
            "game_date": pd.Timestamp("2026-12-21"),
            "score": ["9 - 6"] + [None] * 5 + ["9 - 8"] + [None] * 3,
            "away_score": [6] + [np.nan] * 5 + [8] + [np.nan] * 3,
            "home_score": [9] + [np.nan] * 5 + [9] + [np.nan] * 3,
            "score_margin": ["3"] * 6 + ["1"] * 4,
        }
    )
    raw[p.SLOTS] = np.tile(np.arange(1, 11), (len(raw), 1))
    obs = raw.loc[
        [0, 6],
        [
            "game_id",
            "event_num",
            "period",
            "time_quarter",
            "game_date",
            "score",
            "away_score",
            "home_score",
            "score_margin",
        ],
    ].reset_index(drop=True)
    obs["Season"] = 2027
    obs[p.OBS_COLUMNS] = [list(range(6, 11)) + list(range(1, 6)), list(range(1, 11))]
    obs[p.DIFFS] = [[0.0, 0.0, 0.0], [3.75, 3.75, -3.75]]
    parent = obs.copy()
    parent.loc[1, p.DIFFS] = [2.0, 2.0, -2.0]
    prices = raw.loc[[1, 3, 6, 7], ["game_id", "event_num"]].copy()
    prices[p.VALUE] = [1.5, 1.0, 1.25, 0.8]
    return raw, parent, obs, prices


def test_transfer_only_claimed_attempts():
    raw, parent, obs, prices = sample()
    original = [v.copy() for v in (raw, parent, obs, prices)]
    expanded, revised, plays, summary = p.compare(raw, parent, obs, prices.iloc[::-1])
    assert revised.event_num.tolist() == [1, 4, 7, 8]
    assert revised.Net_Diff.to_list() == [0, 2.5, 1.25, 0.8]
    assert revised.Off_Diff.eq(-revised.Def_Diff).all()
    assert revised.O1.to_list() == [6, 6, 1, 1]
    assert revised.score_margin.to_list() == ["3", "3", "1", "1"]
    assert expanded.Net_Diff.to_list() == [0, 0, 2, 0]
    assert summary["cross_period_ev"] == 2.5
    assert summary["game_end_ev"] == 0.8
    assert summary["affected_games"] == 1
    assert plays.last_attempt.tolist() == [4, 4, 8]
    assert plays.credited_at.fillna(-1).tolist() == [7, 7, -1]
    for current, expected in zip((raw, parent, obs, prices), original):
        pd.testing.assert_frame_equal(current, expected)


def test_already_covered_is_identity():
    raw, parent, obs, prices = sample()
    a, b, *_ = p.compare(raw, parent, obs, prices)
    c, d, plays, summary = p.compare(raw, a, b, prices)
    pd.testing.assert_frame_equal(c, a)
    pd.testing.assert_frame_equal(d, b)
    assert plays.empty and summary["periods"] == 0


def test_opposite_team_block_does_not_change_shooter():
    raw, parent, obs, prices = sample()
    raw.loc[7, "home_description"] = "Other player BLOCK"
    assert p.compare(raw, parent, obs, prices)[0].O1.iat[-1] == 1


@pytest.mark.parametrize(
    "defect", ["repeated", "other", "missing", "wrong", "negative", "inf"]
)
def test_strict_prices(defect):
    raw, parent, obs, prices = sample()
    if defect == "repeated":
        prices = pd.concat([prices, prices.iloc[:1]])
    if defect == "other":
        prices.loc[1, "game_id"] = "0022600002"
    if defect == "missing":
        prices = prices.iloc[1:]
    if defect == "wrong":
        prices.loc[1, p.VALUE] = 0.01
    if defect == "negative":
        prices.loc[7, p.VALUE] = -0.5
    if defect == "inf":
        prices.loc[7, p.VALUE] = np.inf
    with pytest.raises(ValueError):
        p.compare(raw, parent, obs, prices)


@pytest.mark.parametrize(
    ("row", "col", "value", "error"),
    [
        (1, "event_type", 1, "make or free throw"),
        (3, "player1_id", 2, "Shooter"),
        (1, "home_player1", 8, "Invalid attempt"),
        (3, "visitor_description", "MISS", "Ambiguous"),
        (3, "home_player5", 23, "substitution"),
        (4, "home_description", None, "same-team"),
        (4, "event_type", 5, "Unexpected event"),
        (5, "event_type", 0, "Unexpected event"),
        (3, "event_num", 2, "field goal"),
    ],
)
def test_unknown_sequences_fail(row, col, value, error):
    raw, parent, obs, prices = sample()
    raw.loc[row, col] = value
    with pytest.raises(ValueError, match=error):
        p.compare(raw, parent, obs, prices)


def test_do_not_reassign_between_games():
    raw, parent, obs, prices = sample()
    raw.loc[6:, "game_id"] = "0022600002"
    obs.loc[1, "game_id"] = parent.loc[1, "game_id"] = "0022600002"
    obs.loc[1, p.DIFFS] = [1.25, 1.25, -1.25]
    prices.loc[6:, "game_id"] = "0022600002"
    _, revised, plays, summary = p.compare(raw, parent, obs, prices)
    assert revised.Net_Diff.to_list() == [0, 2.5, 1.25, 0.8]
    assert plays.credited_at.isna().all() and summary["game_end"] == 3


def test_changed_prices_or_source_pin_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "inputs", lambda: {"script": "frozen"})
    for name in runner.FILES:
        (tmp_path / name).write_text("original")
    record = {
        "scope": "private_period_comparison",
        "schema": 1,
        "production": False,
        "source_sha256": "baseline",
        "inputs": runner.inputs(),
        "files": {name: runner.file_hash(tmp_path / name) for name in runner.FILES},
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(record))
    digest = runner.file_hash(path)
    (tmp_path / "receipt.sha256").write_text(digest)
    assert runner.verify(tmp_path, digest, "baseline") == record
    with pytest.raises(ValueError, match="Wrong period"):
        runner.verify(tmp_path, digest, "another")
    (tmp_path / runner.FILES[1]).write_text("changed")
    with pytest.raises(ValueError, match="Changed output"):
        runner.verify(tmp_path, digest, "baseline")
    (tmp_path / "receipt.sha256").write_text("invalid")
    with pytest.raises(ValueError, match="Changed period"):
        runner.verify(tmp_path, digest, "baseline")


def test_correct_substitutions_are_used_at_last_attempt():
    raw, parent, obs, prices = sample()
    sub = raw.iloc[[2]].copy()
    sub["event_type"] = 8
    sub["event_num"] = 37
    sub["player1_id"] = 10
    raw.loc[3:5, "home_player5"] = 23
    raw = pd.concat([raw.iloc[:3], sub, raw.iloc[3:]], ignore_index=True)
    revised, _, _, summary = p.compare(raw, parent, obs, prices)
    assert revised.O5.iat[1] == 23 and summary["substitution_transitions"] == 1
    raw.at[3, "player1_id"] = 9
    with pytest.raises(ValueError, match="substitution"):
        p.compare(raw, parent, obs, prices)


def test_never_hide_the_reference_rounding_issue(tmp_path, monkeypatch):
    reference = pd.DataFrame({"nba_id": [1], "terminal_net": [0.02]})

    def fake(folder, metric, frame):
        first = folder.name == "before"
        return pd.DataFrame(
            {
                "possessions": [20],
                "net_rapm": [0.02 if first else 0.11998],
                "registered": [0.02 if first else 0.12001],
            },
            index=[1],
        )

    monkeypatch.setattr(runner, "fit", fake)
    with pytest.raises(ValueError, match="threshold"):
        runner.estimates(tmp_path, reference, [], [], [], [])


def test_period_view_rejects_mixed_comparisons(tmp_path, monkeypatch):
    from nba_pipeline.scripts import report_pbp_comparison

    check = {
        "players": 1,
        "games": 1,
        "through": "2026-12-21",
        "possessions": 1,
        "checks": {
            "unassigned": 1,
            "cross_period": 0,
            "game_end": 1,
            "periods": 1,
            "after": 2,
        },
        "finished_utc": "2026-12-22T00:00:00Z",
        "fits": {},
    }
    for key in ("parent", "quality"):
        check["fits"][key] = {
            "max_absolute": 0.025,
            "mean_absolute": 0.025,
            "moved_at_least_0_10": 0,
        }
    monkeypatch.setattr(runner, "verify", lambda *args: check)
    data = {
        "pin": "one",
        "games": 1,
        "through": "2026-12-21",
        "possessions": 1,
        "players": {"1": {"before": [0, 0, 0], "exposure": 10}},
    }
    frame = pd.DataFrame(
        {
            "nba_id": [1],
            "observations": [10],
            "added": [10],
            "parent_before": [0],
            "parent_after": [0.025],
            "quality_before": [0],
            "quality_after": [0.025],
        }
    )
    frame.to_csv(tmp_path / "period_comparison.csv", index=False)
    assert report_pbp_comparison.period_rows(tmp_path, "abc", data)["people"]["1"][
        "quality"
    ] == [0, 0.025]
    data["players"]["1"]["before"] = [1.0, 0, 1.0]
    with pytest.raises(ValueError, match="baseline"):
        report_pbp_comparison.period_rows(tmp_path, "abc", data)
    data["possessions"] = 2
    with pytest.raises(ValueError, match="period sample"):
        report_pbp_comparison.period_rows(tmp_path, "abc", data)
