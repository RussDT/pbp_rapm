"""Offline shooting audit. All fixtures are synthetic."""

import csv
import json
import sys

import pandas as pd
import pytest

from nba_pipeline.scripts import audit_current_shooting as audit
from nba_pipeline.scripts.pbp_audit import snapshot

GAME = "0022600001"
DAY = "2026-10-20"


def infer(games, gps):
    rows = [(game, p, game) for game, players in games.items() for p in players]
    logs = pd.DataFrame(rows, columns=["GAME_ID", "PLAYER_ID", "GAME_DATE"])
    return audit.infer_games(logs, {p: {"gp": gp} for p, gp in gps.items()})


def test_exact_scope_requires_joint_appearance_constraints():
    # Player 1 played both of the first two games. That forces player 2's
    # appearance into B and rules out C, including its debuting player.
    scope = infer({"A": [1], "B": [1, 2], "C": [2, 3]}, {1: 2, 2: 1})
    assert scope["selected_game_ids"] == ["A", "B"]
    assert scope["excluded_game_ids"] == ["C"]
    assert scope["iterations"] == [
        {"included": 2, "excluded": 0},
        {"included": 0, "excluded": 1},
    ]


@pytest.mark.parametrize(
    "games,gps,error",
    [
        ({"A": [1], "B": [1]}, {1: 1}, "Unresolved"),
        ({"A": [1]}, {1: 2}, "Inconsistent provider GP"),
        ({"A": [1, 2]}, {1: 1}, "Inconsistent player population"),
        ({"A": [1], "B": [1, 2]}, {1: 1, 2: 1}, "gap or partial"),
        ({"A": [1]}, {2: 1}, "Unknown provider"),
    ],
)
def test_scope_never_takes_an_arbitrary_date_or_partial_roster(games, gps, error):
    with pytest.raises(ValueError, match=error):
        infer(games, gps)


def test_coverage_splits_an_unreported_game_from_an_unreported_player():
    # The second game is absent. Its debutants are already in the game gap.
    logs = pd.DataFrame(
        [
            ("A", 1, 10, DAY),
            ("A", 2, 11, DAY),
            ("B", 1, 10, DAY),
            ("B", 3, 12, DAY),
            ("C", 4, 13, "2026-10-21"),
            ("C", 5, 14, "2026-10-21"),
            ("D", 4, 13, "2026-10-21"),
            ("D", 6, 15, "2026-10-21"),
        ],
        columns=["GAME_ID", "PLAYER_ID", "TEAM_ID", "GAME_DATE"],
    )
    # Player 2 forces A. Player 1 therefore excludes B. Player 5 forces C
    # and player 4 excludes D. There are two partial dates.
    provider = {pid: {"gp": 1} for pid in [1, 2, 4, 5]}
    logs.loc[len(logs)] = ["A", 7, 10, DAY]
    gaps = audit.appearance_gaps(logs, provider)
    assert gaps["coverage"] == "incomplete"
    assert gaps["inferred_games"] == 2 and gaps["official_games"] == 4
    assert gaps["official_appearances"] == 9 and gaps["reported_appearances"] == 4
    assert gaps["partial_dates"] == [DAY, "2026-10-21"]
    assert [g["id"] for g in gaps["missing_games"]] == ["B", "D"]
    assert gaps["missing_games"][0]["teams"] == [10, 12]
    assert gaps["missing_games"][0]["appearances"] == 2
    assert gaps["missing_player_rows"] == [{"nba_id": 7, "games": ["A"]}]
    with pytest.raises(ValueError, match="Inconsistent player population"):
        audit.infer_games(logs, provider)
    with pytest.raises(ValueError, match="Unresolved"):
        audit.appearance_gaps(logs, {1: {"gp": 1}, 4: {"gp": 1}})


@pytest.mark.parametrize(
    "x,y,zone",
    [(-220, 87, "corner3"), (220, 87, "corner3"), (219, 87, "arc3"), (221, 88, "arc3")],
)
def test_nba_corner_boundaries(x, y, zone):
    assert audit.zone({"xLegacy": x, "yLegacy": y}) == zone


def test_missing_coordinates_cannot_silently_become_arc_attempts():
    with pytest.raises(ValueError, match="coordinates"):
        audit.zone({"xLegacy": None, "yLegacy": None})


def provider_csv(folder):
    # One made corner three and one missed arc three plus a team heave.
    base = {
        "year": 2027,
        "GamesPlayed": 1,
        "OffPoss": 10,
        "TwoPtShootingFoulsDrawn": 0,
        "ThreePtShootingFoulsDrawn": 0,
        "NonShootingFoulsDrawn": 0,
    }
    for k in (
        "Technical Free Throw Trips",
        "2pt And 1 Free Throw Trips",
        "3pt And 1 Free Throw Trips",
        *audit.COUNTERS.values(),
    ):
        base[k] = ""
    a = dict(
        base,
        nba_id=1,
        Name="Home Player",
        TeamAbbreviation="HOM",
        Points=3,
        FG3A=3,
        FG3M=1,
        Corner3FGA=1,
        Corner3FGM=1,
        Arc3FGA=2,
    )
    b = dict(base, nba_id=2, Name="Road Player", TeamAbbreviation="VIS")
    path = folder / "totals.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=a.keys())
        writer.writeheader()
        writer.writerows([a, b, dict(a, year=2026)])
    return path


def test_provider_requires_independent_pin_and_unique_player_season(tmp_path):
    path = provider_csv(tmp_path)
    pin = snapshot.file_hash(path)
    assert audit.read_provider(path, pin)[2]["fg3a"] == 0
    path.write_text(path.read_text() + path.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="totals hash"):
        audit.read_provider(path, pin)
    with pytest.raises(ValueError, match="duplicate provider"):
        audit.read_provider(path, snapshot.file_hash(path))


def test_matched_rates_keep_provider_possessions_and_trip_convention(tmp_path):
    path = provider_csv(tmp_path)
    with path.open() as f:
        records = list(csv.DictReader(f))
    records[0].update(
        {
            "TwoPtShootingFoulsDrawn": 4,
            "2pt And 1 Free Throw Trips": 1,
            "ThreePtShootingFoulsDrawn": 2,
            "3pt And 1 Free Throw Trips": 1,
            "NonShootingFoulsDrawn": 1,
            "Technical Free Throw Trips": 1,
        }
    )
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    source = audit.read_provider(path, snapshot.file_hash(path))[1]
    official = dict(source, fga=2, fg3a=2, live_fg3a=2)
    row = audit.player_row(1, source, official, 1)
    assert row["provider_ft_trips"] == 5
    assert row["provider_tsa"] == 8 and row["matched_tsa"] == 7
    assert row["matched_ts"] == pytest.approx((3 - 0.8) / 14)
    assert row["provider_off_poss"] == 10


def fixture(folder, *, actor=1, official_attempts=2, live_attempts=2):
    entry = {
        "id": int(GAME),
        "date": 20261020,
        "teams": ["HOM", "VIS"],
        "key": "nba/pbp-analytics/v1/builds/test/22600001.json",
    }
    manifest = {"season": 2027, "version": 1, "playoffs": False, "games": [entry]}
    headers = [
        "PLAYER_ID",
        "GAME_ID",
        "SEASON_ID",
        "GAME_DATE",
        "TEAM_ID",
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "FGA",
        "FGM",
        "FG3A",
        "FG3M",
        "PTS",
        "FTA",
        "FTM",
    ]
    logs = [
        [
            1,
            GAME,
            "22026",
            DAY,
            101,
            "Home Player",
            "HOM",
            2,
            1,
            official_attempts,
            1,
            3,
            0,
            0,
        ],
        [2, GAME, "22026", DAY, 102, "Road Player", "VIS", 0, 0, 0, 0, 0, 0, 0],
    ]
    league = {
        "parameters": {"Season": "2026-27"},
        "resultSets": [{"headers": headers, "rowSet": logs}],
    }

    def team(pid, code, score, attempts):
        stats = {"threePointersAttempted": attempts}
        return {
            "teamId": 100 + pid,
            "teamTricode": code,
            "score": score,
            "players": [{"personId": pid, "played": "1", "statistics": stats}],
        }

    box = {
        "gameId": GAME,
        "gameStatus": 3,
        "period": 4,
        "gameEt": DAY,
        "awayTeam": team(2, "VIS", 0, 0),
        "homeTeam": team(1, "HOM", 3, live_attempts),
    }
    actions = []
    for quarter in range(1, 5):
        for i, (sub, clock) in enumerate(
            [("start", "PT12M00.00S"), ("end", "PT00M00.00S")]
        ):
            actions.append(
                {
                    "actionNumber": quarter * 10 + 9 * i,
                    "period": quarter,
                    "clock": clock,
                    "actionType": "period",
                    "subType": sub,
                    "teamId": 0,
                    "personId": 0,
                    "location": "",
                    "description": sub,
                }
            )
    shot = {
        "period": 1,
        "teamId": 101,
        "personId": 1,
        "location": "h",
        "shotValue": 3,
        "isFieldGoal": 1,
    }
    heave = {"period": 1, "actionNumber": 13, "clock": "PT00M00.10S"}
    actions[1:1] = [
        dict(
            shot,
            actionNumber=11,
            clock="PT10M00.00S",
            actionType="Made Shot",
            xLegacy=-220,
            yLegacy=87,
            shotResult="Made",
            description="Player 3PT",
        ),
        dict(
            shot,
            actionNumber=12,
            clock="PT05M00.00S",
            actionType="Missed Shot",
            xLegacy=0,
            yLegacy=250,
            shotResult="Missed",
            description="MISS Player 3PT",
        ),
        dict(
            heave,
            location="h",
            teamId=0,
            personId=0,
            actionType="Heave",
            subType="Team Field Goal Attempt",
            isFieldGoal=0,
            description="HOME Heave",
        ),
        # The block shares the action number and must not erase the heave.
        dict(
            heave,
            location="v",
            teamId=102,
            personId=2,
            actionType="",
            description="Road BLOCK",
        ),
    ]
    live = dict(
        heave,
        actionType="heave",
        person_id=actor,
        teamId=101,
        isFieldGoal=False,
        game_id=int(GAME),
    )
    docs = {
        "manifest.json": manifest,
        "league.json": league,
        f"official-box-{GAME}.json": {"game": box},
        f"stats-pbp-{GAME}.json": {"game": {"gameId": GAME, "actions": actions}},
        f"rotation-{GAME}.json": {"parameters": {"GameID": GAME}},
        f"{int(GAME)}.json": {
            "game_id": int(GAME),
            "version": 1,
            "plays": [{"raw": live}],
        },
    }
    for name, data in docs.items():
        snapshot.save(folder / name, data)
    evidence = folder / "evidence"
    pin = snapshot.pack(
        manifest=folder / "manifest.json",
        league=folder / "league.json",
        official=folder,
        cloud=folder,
        through=DAY,
        destination=evidence,
    )
    provider = provider_csv(folder)
    return {
        "evidence": evidence,
        "evidence_sha256": pin,
        "totals": provider,
        "totals_sha256": snapshot.file_hash(provider),
        "destination": folder / "out",
    }


def test_coverage_cli_only_reports_checked_inputs(tmp_path, monkeypatch, capsys):
    args = fixture(tmp_path)
    flags = ["audit_current_shooting.py", "--coverage-only"]
    for key in ("evidence", "evidence_sha256", "totals", "totals_sha256"):
        flags.extend(["--" + key.replace("_", "-"), str(args[key])])
    monkeypatch.setattr(sys, "argv", flags)
    audit.main()
    row = json.loads(capsys.readouterr().out)
    assert row["coverage"] == "match" and row["inferred_games"] == 1
    assert row["missing_player_rows"] == row["missing_games"] == []
    assert row["evidence_sha256"] == args["evidence_sha256"]
    totals = args["totals"]
    totals.write_text("".join(totals.read_text().splitlines(keepends=True)[:2]))
    with pytest.raises(ValueError, match="totals hash"):
        audit.main()
    flags[-1] = snapshot.file_hash(totals)
    with pytest.raises(SystemExit) as error:
        audit.main()
    assert error.value.code == 1
    row = json.loads(capsys.readouterr().out)
    assert row["coverage"] == "incomplete"
    assert row["missing_player_rows"] == [{"nba_id": 2, "games": [GAME]}]
    assert row["totals_sha256"] == flags[-1]
    assert not args["destination"].exists()


def test_end_to_end_preserves_disagreements_and_provider_support(tmp_path):
    args = fixture(tmp_path, live_attempts=1)
    pin = audit.audit(**args)
    out = args["destination"]
    assert snapshot.file_hash(args["totals"]) == args["totals_sha256"]
    assert (
        snapshot.file_hash(out / "summary.json")
        == pin
        == (out / "summary.sha256").read_text().strip()
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["mismatches"]["provider_minus_live_and_heaves"] == 1
    assert summary["mismatches"]["fg3a"] == 1
    assert summary["mismatches"]["fg3a_residual"] == 0
    for file, expected in summary["files"].items():
        assert snapshot.file_hash(out / file) == expected
        assert not (out / file).stat().st_mode & 0o077
    with (out / "players.csv").open() as f:
        home, visitor = csv.DictReader(f)
    assert home["official_corner3m"] == home["official_arc3a"] == "1"
    assert home["heaves"] == "1"
    assert home["provider_3pa_100"] == "30.0"
    assert home["matched_3pa_100"] == "20.0"
    assert home["provider_ts"] == "0.5" and home["matched_ts"] == "0.75"
    assert visitor["official_fg3_pct"] == visitor["matched_ts"] == ""
    with (out / "heaves.csv").open() as f:
        [entry] = csv.DictReader(f)
    assert entry["game_id"] == GAME and entry["action_number"] == "13"
    with pytest.raises(ValueError, match="Existing output"):
        audit.audit(**args)


@pytest.mark.parametrize(
    "settings,error",
    [
        ({"actor": 2}, "Invalid team heave"),
        ({"official_attempts": 3}, "NBA shot log mismatch"),
    ],
)
def test_reject_unverified_official_evidence(tmp_path, settings, error):
    args = fixture(tmp_path, **settings)
    with pytest.raises(ValueError, match=error):
        audit.audit(**args)
    assert not args["destination"].exists()


def test_pinned_snapshot_rejects_changed_bytes(tmp_path):
    args = fixture(tmp_path)
    args["evidence_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="inventory hash"):
        audit.audit(**args)
    assert not args["destination"].exists()
