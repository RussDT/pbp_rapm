"""Small offline fixtures for the private 2026–27 score and lineup audit."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from nba_pipeline.scripts.pbp_audit import (
    attribution,
    build,
    credits,
    events,
    rotation,
    score,
)
from nba_pipeline.scripts.pbp_audit import snapshot as sources
from scipy.sparse import csr_matrix

GAME = "0022600001"
DAY = "2026-10-20"


def manifest():
    return {
        "season": 2027,
        "version": 1,
        "playoffs": False,
        "games": [
            {
                "id": int(GAME),
                "date": 20261020,
                "teams": ["A", "B"],
                "key": "nba/pbp-analytics/v1/builds/test/22600001.json",
            }
        ],
    }


def source_files(folder):
    league = {
        "parameters": {"Season": "2026-27"},
        "resultSets": [
            {
                "headers": [
                    "PLAYER_ID",
                    "GAME_ID",
                    "SEASON_ID",
                    "GAME_DATE",
                    "TEAM_ID",
                ],
                "rowSet": [[p, GAME, "22026", DAY, p] for p in (1, 2)],
            }
        ],
    }
    sources.save(folder / "manifest.json", manifest())
    sources.save(folder / "league.json", league)
    for kind, pattern in sources.NAMES.items():
        data = (
            {"parameters": {"GameID": GAME}}
            if kind == "rotation"
            else {"game": {"gameId": GAME}}
        )
        sources.save(folder / pattern.format(id=GAME), data)
    sources.save(folder / f"{int(GAME)}.json", {"version": 1, "game_id": int(GAME)})
    return {
        "manifest": folder / "manifest.json",
        "league": folder / "league.json",
        "official": folder,
        "cloud": folder,
        "through": DAY,
        "destination": folder / "cut",
    }


def test_cut_is_pinned_and_preserves_an_earlier_capture(tmp_path):
    args = source_files(tmp_path)
    pin = sources.pack(**args)
    cut = args["destination"]
    with pytest.raises(ValueError, match="Wrong source inventory hash"):
        sources.Snapshot(cut, "0" * 64)
    opened = sources.Snapshot(cut, pin)
    assert set(opened.game(GAME)) == set(sources.KINDS)
    with pytest.raises(ValueError, match="Unknown source"):
        opened.read("../league.json.gz")
    with pytest.raises(ValueError, match="Existing output"):
        sources.pack(**args)
    folder = cut / GAME
    (folder / "box.json.gz").write_bytes((folder / "cloud.json.gz").read_bytes())
    with pytest.raises(ValueError, match="Source changed"):
        opened.game(GAME)


@pytest.mark.parametrize(("field", "wrong"), [("season", 2026), ("playoffs", True)])
def test_wrong_season_or_split_is_rejected(field, wrong):
    data = manifest()
    data[field] = wrong
    with pytest.raises(ValueError, match="regular season"):
        sources.game_index(data, DAY)


def test_incomplete_or_duplicate_inventory(tmp_path):
    snap = manifest()
    with pytest.raises(ValueError, match="outside snapshot"):
        sources.game_index(snap, "2026-10-19")
    with pytest.raises(ValueError, match="does not end"):
        sources.game_index(snap, "2026-10-21")
    snap["games"] *= 2
    with pytest.raises(ValueError, match="Duplicate"):
        sources.game_index(snap, DAY)
    args = source_files(tmp_path)
    sources.save(tmp_path / f"{int(GAME)}.json", {"version": 1, "game_id": 100})
    with pytest.raises(ValueError, match="Wrong cloud game"):
        sources.pack(**args)
    assert not args["destination"].exists()
    assert not list(tmp_path.glob(".pbp-check-*"))


def test_a_failed_run_and_a_concurrent_writer(tmp_path):
    destination = tmp_path / "output"
    with pytest.raises(RuntimeError), sources.new_folder(destination) as stage:
        (stage / "part").touch()
        raise RuntimeError("stop")
    assert not destination.exists()
    with pytest.raises(ValueError, match="appeared"), sources.new_folder(destination):
        destination.mkdir()
        (destination / "mine").touch()
    assert (destination / "mine").exists()


def test_receipt_checks_metadata_and_outputs_separately(tmp_path):
    files = {}
    for item in (build.RAW, build.PARENT, build.OBSERVED, "score_assignment.csv"):
        target = tmp_path / item
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"example")
        files[str(item)] = sources.file_hash(target)
    receipt = {
        "schema": 1,
        "production": False,
        "scope": "private_source_comparison",
        "source_sha256": build.source_files(),
        "assignment": {},
        "files": files,
    }
    file = tmp_path / "receipt.json"
    sources.save(file, receipt)
    pin = sources.file_hash(file)
    (tmp_path / "receipt.sha256").write_text(pin)
    assert build.verify(tmp_path, pin) == receipt
    with pytest.raises(ValueError, match="receipt"):
        build.verify(tmp_path, "1" * 64)
    (tmp_path / "stray.csv").touch()
    with pytest.raises(ValueError, match="extra output"):
        build.verify(tmp_path)
    (tmp_path / "stray.csv").unlink()
    (tmp_path / build.PARENT).write_bytes(b"different")
    with pytest.raises(ValueError, match="Changed output"):
        build.verify(tmp_path)
    file.write_text("{}")
    with pytest.raises(ValueError, match="Changed receipt"):
        build.verify(tmp_path)


@pytest.mark.parametrize(
    ("period", "clock", "wanted"),
    [
        (1, "PT12M00.00S", 0),
        (4, "PT00M00.10S", 28799),
        (5, "PT05M00S", 28800),
        (5, "PT00M00.10S", 31799),
        (6, "PT00M00.00S", 34800),
    ],
)
def test_clock_preserves_the_final_tenth_and_overtime(period, clock, wanted):
    assert events.elapsed({"period": period, "clock": clock}) == wanted


@pytest.mark.parametrize(
    ("period", "clock"),
    [
        (0, "PT01M00S"),
        (5, "PT05M00.1S"),
        (1, "00:14"),
        (1, "PT01M60S"),
        (1, "PT00M00.01S"),
    ],
)
def test_invalid_clock_is_never_clipped(period, clock):
    with pytest.raises(ValueError):
        events.elapsed({"period": period, "clock": clock})


def action(number, kind, side, description, **extra):
    return {
        "actionNumber": number,
        "period": 1,
        "clock": "PT00M00.10S",
        "actionType": kind,
        "location": side,
        "description": description,
        "scoreHome": "",
        "scoreAway": "",
        **extra,
    }


def test_steals_and_blocks_share_only_the_right_event():
    miss = action(8, "Missed Shot", "h", "MISS At rim")
    block = action(8, "", "v", "Guest BLOCK")
    assert events.split_actions([block, miss]) == ({8: miss}, {8: block})
    assert events.event_code({**miss, "actionType": "Heave"}) == 0
    for actions in (
        [block],
        [miss, miss],
        [block, miss, block],
        [miss, {**block, "location": "h"}],
        [miss, {**block, "clock": "PT00M00S"}],
        [block, {**miss, "actionType": "Turnover"}],
    ):
        with pytest.raises(ValueError):
            events.split_actions(actions)


def test_recomputed_score_follows_attempts_and_both_team_period_results():
    a = action(1, "Instant Replay", "", "Review", scoreHome="1", scoreAway="0")
    b = action(
        2,
        "Free Throw",
        "h",
        "Home Free Throw 1 of 1 (1 PTS)",
        scoreHome="1",
        scoreAway="0",
    )

    def team(points):
        return {
            "score": points,
            "periods": [{"period": 1, "score": points}, {"period": 2, "score": 0}],
        }

    notes = []
    g = SimpleNamespace(
        box={"period": 1},
        primary={1: a, 2: b},
        ticks={1: 7199, 2: 7199},
        diagnostics=Counter(),
        note=lambda reason, rows: notes.append((reason, rows)),
        sides={"h": team(1), "v": team(0)},
    )
    assert score.score_states(g) == {1: (0, 0), 2: (1, 0)}
    assert notes == [("source_running_score", [1]), ("recomputed_scoreboard", [1])]
    # Same clock, provider order reversed relative to event IDs.
    g.primary = {2: b, 1: a}
    g.diagnostics.clear()
    score.score_states(g)
    assert g.diagnostics["source_scoreboard_actions"] == 0
    assert g.diagnostics["ordering_score_differences"] == 1
    assert g.diagnostics["scoreboard_actions"] == 1
    g.sides["v"] = team(1)
    with pytest.raises(ValueError, match="Wrong score"):
        score.score_states(g)
    g.sides["v"]["periods"][1]["score"] = 1
    with pytest.raises(ValueError, match="unplayed"):
        score.score_states(g)
    b["scoreAway"] = ""
    with pytest.raises(ValueError, match="One-sided"):
        score.score_states(g)


def rotations():
    sets = []
    for side, team, first in (("HomeTeam", 11, 1), ("AwayTeam", 22, 6)):
        rows = [[GAME, team, pid, 0, 100] for pid in range(first, first + 5)]
        sets.append(
            {
                "name": side,
                "headers": [
                    "GAME_ID",
                    "TEAM_ID",
                    "PERSON_ID",
                    "IN_TIME_REAL",
                    "OUT_TIME_REAL",
                ],
                "rowSet": rows,
            }
        )
    sets[0]["rowSet"][0][-1] = 60
    sets[0]["rowSet"].extend([[GAME, 11, 11, 60, 100], [GAME, 11, 12, 60, 60]])
    return (
        sets,
        {"h": {1, 2, 3, 4, 5, 11, 12}, "v": set(range(6, 11))},
        100,
        GAME,
        {"h": 11, "v": 22},
    )


def test_rotation_intervals_and_zero_second_appearance():
    changes, totals = rotation.rotation(*rotations())
    assert changes["h"] == {0: (1, 2, 3, 4, 5), 60: (2, 3, 4, 5, 11)}
    assert totals[1] == 60 and totals[11] == 40 and 12 in totals and totals[12] == 0
    assert sum(totals.values()) == 1000
    assert rotation.minutes("PT4M01.50S") == 241.5


@pytest.mark.parametrize(("column", "wrong"), [(0, "0022600002"), (1, 22), (2, 7)])
def test_wrong_rotation_identity_does_not_qualify_for_fallback(column, wrong):
    args = rotations()
    args[0][0]["rowSet"][0][column] = wrong
    with pytest.raises(ValueError) as result:
        rotation.rotation(*args)
    assert not isinstance(result.value, rotation.RotationGap)


def test_rotation_gap_cannot_hide_a_different_game_on_the_other_side():
    args = rotations()
    args[0][0]["rowSet"] = []
    args[0][1]["rowSet"][0][0] = "0022600002"
    with pytest.raises(ValueError, match="Wrong game or team"):
        rotation.rotation(*args)


@pytest.mark.parametrize("end", [-1, 59, 61, 101])
def test_bad_interval_or_overlaps_need_separate_evidence(end):
    args = rotations()
    args[0][0]["rowSet"][0][-1] = end
    with pytest.raises(rotation.RotationGap):
        rotation.rotation(*args)


def test_ambiguous_assist_needs_a_matching_id_on_the_floor():
    g = SimpleNamespace(
        diagnostics=Counter(),
        names={1: {"x"}, 2: {"smith"}, 3: {"smith"}, 4: {"a"}, 5: {"b"}},
        lineup=lambda side, num: (1, 2, 3, 4, 5),
    )
    a = action(2, "Made Shot", "h", "Scorer (2 PTS) (Smith 1 AST)", personId=1)
    for hints in ({}, {2: (7, 3)}, {2: (1, 9)}, {2: (1, 1)}):
        with pytest.raises(ValueError, match="Unresolved"):
            credits.assister(g, SimpleNamespace(attempts=hints), 2, a)
    assert credits.assister(g, SimpleNamespace(attempts={2: (1, 3)}), 2, a) == 3
    assert g.diagnostics["disambiguated_assists"] == 1
    g.names[3] = {"jones"}
    assert credits.assister(g, SimpleNamespace(attempts={2: (1, 3)}), 2, a) == 2
    assert g.diagnostics["revised_assists"] == 1


def test_off_floor_turnover_exception_needs_same_clock_substitution_and_jump():
    sub = action(3, "Substitution", "v", "SUB", personId=6)
    jump = action(4, "Jump Ball", "", "JUMP BALL")
    turnover = action(5, "Turnover", "v", "Lost Ball", personId=6)
    notes = []
    g = SimpleNamespace(
        primary={3: sub, 4: jump, 5: turnover},
        order={5: 2},
        ticks={3: 760, 4: 760, 5: 790},
        diagnostics=Counter(),
        note=lambda reason, rows: notes.append((reason, rows)),
    )
    assert credits.turnover_after_sub(g, 5, turnover)
    assert notes == [("turnover_after_jump", [3, 4, 5])]
    g.ticks[5] += 1
    assert not credits.turnover_after_sub(g, 5, turnover)
    g.ticks[5] -= 1
    sub["personId"] = 7
    assert not credits.turnover_after_sub(g, 5, turnover)


def test_same_clock_credit_must_be_unique(monkeypatch):
    old = tuple(range(1, 11))
    new = (*old[:-1], 11)
    a = action(2, "Free Throw", "h", "Home FT (1 PTS)", personId=6)
    g = SimpleNamespace(
        primary={2: a},
        teams=range(1, 12),
        crew={2: old},
        diagnostics=Counter(),
        note=lambda *_: None,
    )
    expected = rotation.plus_minus(g, {2: new})
    g.logs = pd.DataFrame({"PLUS_MINUS": expected})
    for choices in [[], [("reasonA", {2: new}), ("reasonB", {2: new})]]:
        monkeypatch.setattr(rotation, "alternatives", lambda *_, result=choices: result)
        with pytest.raises(ValueError, match="No unique"):
            rotation.reconcile(g, None, None)
        assert g.crew[2] == old
    monkeypatch.setattr(rotation, "alternatives", lambda *_: [("reason", {2: new})])
    rotation.reconcile(g, None, None)
    assert g.crew[2] == new


def point_fixture():
    # Team 1 earns a technical FT. Team 2 still owns the possession and scores.
    raw = pd.DataFrame(
        {
            "game_id": [GAME, GAME],
            "event_num": [1, 2],
            "event_type": [3, 1],
            "player1_id": [1, 6],
            "home_description": ["Player Free Throw 1 of 1 (1 PTS)", None],
            "visitor_description": [None, "Opponent Layup (2 PTS)"],
        }
    )
    for i, key in enumerate(events.SLOTS):
        raw[key] = (i + 5) % 10 + 1
    obs = pd.DataFrame({"game_id": [GAME], "event_num": [2], "Net_Diff": [3]})
    logs = pd.DataFrame(
        {
            "GAME_ID": [GAME] * 10,
            "PLAYER_ID": range(1, 11),
            "TEAM_ID": [1] * 5 + [2] * 5,
            "PTS": [1, 0, 0, 0, 0, 2, 0, 0, 0, 0],
            "PLUS_MINUS": [-1] * 5 + [1] * 5,
        }
    )
    return raw, obs, logs


def test_one_possession_can_contain_both_teams_points():
    raw, obs, logs = point_fixture()
    plays, end, actual, priced = attribution.event_data(raw, obs)
    assert list(end) == [0, 0] and list(actual) == [1, 2] and list(priced) == [1, 2]
    groups = attribution.lineups(plays)
    gap, pm = attribution.summarize(plays.game_id, groups, actual, logs)
    assert gap.eq(0).all() and pm.eq(0).all()
    gap, pm = attribution.summarize(
        obs.game_id, groups[1:], obs.Net_Diff.to_numpy(), logs
    )
    assert list(gap) == [-1, 1] and list(abs(pm)) == [2] * 10
    groups[0, 1] = groups[0, 0]
    with pytest.raises(ValueError, match="Invalid event roster"):
        attribution.summarize(plays.game_id, groups, actual, logs)


def test_unassigned_scores_do_not_leak_between_games():
    raw, obs, _ = point_fixture()
    raw.loc[0, "game_id"] = "0022600000"
    with pytest.raises(ValueError, match="Unassigned"):
        attribution.event_data(raw, obs)


def test_player_columns_and_balanced_single_season_fit():
    raw, _obs, _ = point_fixture()
    groups = attribution.lineups(raw)
    players = list(range(1, 11))
    x = attribution.participants(groups, players)
    assert x.shape == (2, 20)
    assert list(x.sum(axis=0).A1) == [1] * 20
    with pytest.raises(ValueError, match="absent"):
        attribution.participants(groups, players[:-1])
    rng = np.random.default_rng(6)
    design = csr_matrix(rng.normal(size=(103, 84)))
    y = rng.normal(size=103)
    before, same, gap = attribution.adjusted_fit(design, y, 4, np.zeros(4))
    assert gap < 1e-7 and np.array_equal(before, same)
    _, moved, _ = attribution.adjusted_fit(
        design, y, 4, np.array([1.0, 0.0, -1.0, 0.0])
    )
    assert moved[0] > before[0] and moved[2] < before[2]
    with pytest.raises(ValueError, match="balance"):
        attribution.adjusted_fit(design, y, 4, np.array([1.0, 0.0, 0.0, 0.0]))
