"""Independently reconcile PBPStats player shooting with a pinned NBA RS snapshot.

Offline only. Never write back to either source. See docs/RAPM_SHOOTING_CHECKS.md.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .pbp_audit.events import Game
    from .pbp_audit.snapshot import (
        YEAR,
        Snapshot,
        check,
        digest,
        file_hash,
        new_folder,
        save,
    )
else:
    from pbp_audit.events import Game
    from pbp_audit.snapshot import (
        YEAR,
        Snapshot,
        check,
        digest,
        file_hash,
        new_folder,
        save,
    )

# Decoding blanks follows extra_fields() in the provider pipeline. Identity,
# GamesPlayed and OffPoss must actually be present. Never use HeaveAttempts as
# an offset: the current get-totals snapshot leaves it blank for every player.
COUNTERS = {
    "pts": "Points",
    "fg2a": "FG2A",
    "fg2m": "FG2M",
    "fg3a": "FG3A",
    "fg3m": "FG3M",
    "fta": "FTA",
    "ftm": "FtPoints",
    "corner3a": "Corner3FGA",
    "corner3m": "Corner3FGM",
    "arc3a": "Arc3FGA",
    "arc3m": "Arc3FGM",
}
FIELDS = (*COUNTERS, "fga", "fgm")
LEDGER = (
    "game_id",
    "date",
    "action_number",
    "period",
    "clock",
    "nba_id",
    "name",
    "team",
)


def count(value):
    n = float(value)
    check(math.isfinite(n) and n.is_integer() and n >= 0, "Invalid count")
    return int(n)


def read_provider(path, expected):
    data = path.read_bytes()
    check(digest(data) == expected, "Wrong PBPStats totals hash")
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    headers = reader.fieldnames
    check(headers and len(headers) == len(set(headers)), "Ambiguous totals columns")
    rows = {}
    for raw in reader:
        if count(raw["year"]) != YEAR:
            continue
        pid = count(raw["nba_id"])
        check(pid and pid not in rows, "Invalid or duplicate provider player")
        check(None not in raw and None not in raw.values(), "Truncated or extra fields")
        check(not count(raw.get("playoffs") or 0), "Expected regular-season totals")
        check(
            raw["Name"].strip() and raw["TeamAbbreviation"].strip(), "Missing identity"
        )
        stats = {k: count(raw[col] or 0) for k, col in COUNTERS.items()}
        stats["fga"] = stats["fg2a"] + stats["fg3a"]
        stats["fgm"] = stats["fg2m"] + stats["fg3m"]
        trips = (
            count(raw["TwoPtShootingFoulsDrawn"] or 0)
            + count(raw["ThreePtShootingFoulsDrawn"] or 0)
            + count(raw["NonShootingFoulsDrawn"] or 0)
            - count(raw["2pt And 1 Free Throw Trips"] or 0)
            - count(raw["3pt And 1 Free Throw Trips"] or 0)
        )
        check(trips >= 0, f"Negative provider FT trips for {pid}")
        rows[pid] = dict(
            name=raw["Name"],
            team=raw["TeamAbbreviation"],
            gp=count(raw["GamesPlayed"]),
            off_poss=count(raw["OffPoss"]),
            ft_trips=trips,
            technical_trips=count(raw["Technical Free Throw Trips"] or 0),
            **stats,
        )
    check(
        rows and all(x["gp"] > 0 for x in rows.values()), "Missing provider appearances"
    )
    return rows


def game_membership(logs, provider):
    """Resolve whole games from reported players. Missing rows do not imply zero GP."""
    by_player = defaultdict(set)
    for game, pid in zip(logs.GAME_ID, logs.PLAYER_ID):
        by_player[pid].add(game)
    check(provider.keys() <= by_player.keys(), "Unknown provider player")
    unknown = set(logs.GAME_ID)
    included, excluded, steps = set(), set(), []
    while unknown:
        yes, no = set(), set()
        for pid, row in provider.items():
            games = by_player[pid]
            free = games & unknown
            needed = row["gp"] - len(games & included)
            check(0 <= needed <= len(free), f"Inconsistent provider GP for {pid}")
            if needed == 0:
                no.update(free)
            elif needed == len(free):
                yes.update(free)
        check(yes.isdisjoint(no), "Conflicting game membership")
        check(yes or no, f"Unresolved scope for {len(unknown)} games")
        steps.append({"included": len(yes), "excluded": len(no)})
        included.update(yes)
        excluded.update(no)
        unknown.difference_update(yes, no)
    return included, excluded, steps


def infer_games(logs, provider):
    """Require both a complete roster and an uninterrupted set of full days."""
    included, excluded, steps = game_membership(logs, provider)
    observed = Counter(logs.loc[logs.GAME_ID.isin(included), "PLAYER_ID"])
    check(
        observed == {p: r["gp"] for p, r in provider.items()},
        "Inconsistent player population",
    )
    dates = dict(zip(logs.GAME_ID, logs.GAME_DATE))
    through = max(dates[g] for g in included)
    check(
        all(dates[g] > through for g in excluded),
        "Scope contains a gap or partial game day",
    )
    return {
        "method": "Exact GP constraints on whole games, without a prior cutoff",
        "confidence": "Unique under the shared final-game appearance assumption",
        "limitations": (
            "Provider totals have no game IDs. Missing games outside the snapshot "
            "or a different definition of an appearance cannot be ruled out."
        ),
        "through": through,
        "games": len(included),
        "available_games": len(dates),
        "players": len(provider),
        "appearances": sum(observed.values()),
        "selected_game_ids": sorted(included),
        "excluded_game_ids": sorted(excluded),
        "iterations": steps,
    }


def appearance_gaps(logs, provider):
    """Explain incomplete deliveries without admitting a partial cut to the audit."""
    included, excluded, _ = game_membership(logs, provider)
    by_game = {gid: group for gid, group in logs.groupby("GAME_ID")}
    dates = dict(zip(logs.GAME_ID, logs.GAME_DATE))
    represented = logs.loc[logs.GAME_ID.isin(included)]
    counts = Counter(represented.PLAYER_ID)
    check(
        all(counts[p] == row["gp"] for p, row in provider.items()),
        "Inconsistent reported appearances",
    )
    # A player who only played in an excluded game is already counted there.
    absent = represented.loc[~represented.PLAYER_ID.isin(provider)]
    missing_rows = [
        {"nba_id": int(pid), "games": sorted(group.GAME_ID)}
        for pid, group in absent.groupby("PLAYER_ID")
    ]
    missing_games = [
        {
            "id": gid,
            "date": dates[gid],
            "teams": sorted(int(t) for t in by_game[gid].TEAM_ID.unique()),
            "appearances": len(by_game[gid]),
        }
        for gid in sorted(excluded, key=lambda g: (dates[g], g))
    ]
    reported = sum(row["gp"] for row in provider.values())
    check(
        reported + len(absent) + sum(g["appearances"] for g in missing_games)
        == len(logs),
        "Unexplained appearance difference",
    )
    return {
        "coverage": "incomplete" if excluded or missing_rows else "match",
        "assumption": "Whole games and the same definition of a player appearance.",
        "official_games": len(by_game),
        "inferred_games": len(included),
        "official_appearances": len(logs),
        "reported_appearances": reported,
        "partial_dates": sorted(
            set(represented.GAME_DATE) & {dates[g] for g in excluded}
        ),
        "missing_games": missing_games,
        "missing_player_rows": missing_rows,
    }


def zone(action):
    # Match apps/api/src/nba-pbp/events.ts isCornerThree for NBA games.
    x, y = action["xLegacy"], action["yLegacy"]
    check(
        all(type(v) in (int, float) and math.isfinite(v) for v in (x, y)) and (x or y),
        "Invalid three-point coordinates",
    )
    return "corner3" if abs(x) >= 220 and y <= 87 else "arc3"


def heave_rows(game):
    """NBA marks these as team attempts. Only the live feed names the actor."""
    actors = {}
    for play in game.cloud:
        row = play["raw"]
        if row["actionType"] != "heave":
            continue
        n = row["actionNumber"]
        check(n not in actors, "Duplicate live heave")
        actors[n] = row
    result = []
    for n, event in game.primary.items():
        if event["actionType"] != "Heave":
            continue
        check(n in actors, f"Missing live heave {game.id}/{n}")
        actor = actors.pop(n)
        pid = actor["person_id"]
        check(
            event["subType"] == "Team Field Goal Attempt"
            and event["isFieldGoal"] == 0
            and actor["isFieldGoal"] is False
            and actor["game_id"] == int(game.id)
            and actor["period"] == event["period"]
            and actor["clock"] == event["clock"]
            and pid in game.rosters[event["location"]]
            and actor["teamId"] == game.teams[pid],
            f"Invalid team heave {game.id}/{n}",
        )
        player = game.logs.loc[pid]
        result.append(
            dict(
                zip(
                    LEDGER,
                    (
                        game.id,
                        player.GAME_DATE,
                        n,
                        event["period"],
                        event["clock"],
                        pid,
                        player.PLAYER_NAME,
                        player.TEAM_ABBREVIATION,
                    ),
                )
            )
        )
    check(not actors, f"Live heave missing from NBA events in {game.id}")
    return result


def player_shots(game):
    """Check the primary shot rows against each official log, including zeros."""
    shooting = {pid: Counter() for pid in game.teams}
    for a in game.primary.values():
        if a["actionType"] not in ("Made Shot", "Missed Shot"):
            continue
        pid, value = a["personId"], a["shotValue"]
        made = int(a["actionType"] == "Made Shot")
        check(
            pid in shooting
            and a["isFieldGoal"] == 1
            and value in (2, 3)
            and a["shotResult"] == ("Made" if made else "Missed"),
            f"Invalid shot in {game.id}",
        )
        stats = shooting[pid]
        for prefix in ("fg", f"fg{value}"):
            stats[prefix + "a"] += 1
            stats[prefix + "m"] += made
        if value == 3:
            key = zone(a)
            stats[key + "a"] += 1
            stats[key + "m"] += made
    for log in game.logs.itertuples():
        pid = log.Index
        stats = shooting[pid]
        for key in ("fga", "fgm", "fg3a", "fg3m"):
            check(
                stats[key] == count(getattr(log, key.upper())),
                f"NBA shot log mismatch {game.id}/{pid}/{key}",
            )
        stats.update(pts=count(log.PTS), fta=count(log.FTA), ftm=count(log.FTM), gp=1)
        check(
            stats["pts"] == 2 * stats["fg2m"] + 3 * stats["fg3m"] + stats["ftm"],
            f"NBA point mismatch {game.id}/{pid}",
        )
        live = game.players[pid]["statistics"]
        stats["live_fg3a"] = count(live["threePointersAttempted"])
    return shooting


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def player_row(pid, provider, official, heaves):
    """Change only NBA player counts in the comparison, holding provider support fixed."""
    row = {
        "nba_id": pid,
        "name": provider["name"],
        "team": provider["team"],
        "year": YEAR,
        "playoffs": 0,
        "provider_gp": provider["gp"],
        "official_gp": official["gp"],
        "provider_off_poss": provider["off_poss"],
        "provider_ft_trips": provider["ft_trips"],
        "provider_technical_trips": provider["technical_trips"],
        "heaves": heaves,
        "live_fg3a": official["live_fg3a"],
    }
    for k in FIELDS:
        row["provider_" + k] = provider[k]
        row["official_" + k] = official[k]
        row["delta_" + k] = provider[k] - official[k]
    row["fg3a_residual"] = row["delta_fg3a"] - heaves
    row["provider_minus_live_and_heaves"] = provider["fg3a"] - row["live_fg3a"] - heaves
    row["provider_fg3_pct"] = ratio(provider["fg3m"], provider["fg3a"])
    row["official_fg3_pct"] = ratio(official["fg3m"], official["fg3a"])
    for prefix, counts in (("provider", provider), ("matched", official)):
        tsa = counts["fga"] + provider["ft_trips"]
        points = counts["pts"] - 0.8 * provider["technical_trips"]
        row[prefix + "_tsa"] = tsa
        row[prefix + "_ts"] = ratio(points, 2 * tsa)
        row[prefix + "_3pa_100"] = ratio(100 * counts["fg3a"], provider["off_poss"])
    return row


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path.chmod(0o600)


def code_hashes():
    script = Path(__file__).resolve()
    paths = [script] + [
        script.parent / "pbp_audit" / n
        for n in (
            "__init__.py",
            "snapshot.py",
            "events.py",
            "score.py",
        )
    ]
    return {str(path.relative_to(script.parent)): file_hash(path) for path in paths}


def audit(*, evidence, evidence_sha256, totals, totals_sha256, destination):
    check(not destination.exists() and not destination.is_symlink(), "Existing output")
    check(
        evidence.resolve() not in destination.resolve().parents,
        "Output inside evidence",
    )
    code = code_hashes()
    provider = read_provider(totals, totals_sha256)
    snapshot = Snapshot(evidence, evidence_sha256)
    scope = infer_games(snapshot.logs, provider)
    included = set(scope["selected_game_ids"])
    official = defaultdict(Counter)
    ledger, differences = [], []
    for gid, logs in snapshot.logs.groupby("GAME_ID"):
        # Read and verify every pinned member, including games outside the overlap.
        game = Game(gid, snapshot.games[gid], logs, snapshot.game(gid))
        shots = player_shots(game)
        heaves = heave_rows(game)
        if gid not in included:
            continue
        ledger.extend(heaves)
        for pid, line in shots.items():
            official[pid].update(line)
            if line["live_fg3a"] != line["fg3a"]:
                differences.append(
                    {
                        "game_id": gid,
                        "nba_id": pid,
                        "official_fg3a": line["fg3a"],
                        "live_fg3a": line["live_fg3a"],
                    }
                )
    ledger.sort(key=lambda r: (r["date"], r["game_id"], r["action_number"]))
    counts = Counter(row["nba_id"] for row in ledger)
    players = [
        player_row(pid, provider[pid], official[pid], counts[pid])
        for pid in sorted(provider)
    ]
    check(all(p["official_gp"] == p["provider_gp"] for p in players), "Scope changed")

    sum_fields = [
        "provider_gp",
        "official_gp",
        "heaves",
        "live_fg3a",
        "fg3a_residual",
        "provider_minus_live_and_heaves",
        "provider_tsa",
        "matched_tsa",
    ] + [prefix + k for k in FIELDS for prefix in ("provider_", "official_", "delta_")]
    mismatches = {k: sum(p["delta_" + k] != 0 for p in players) for k in FIELDS}
    for key in ("fg3a_residual", "provider_minus_live_and_heaves"):
        mismatches[key] = sum(p[key] != 0 for p in players)
    mismatches["players_with_heaves"] = len(counts)
    mismatches["fg3_pct"] = sum(
        p["provider_fg3_pct"] != p["official_fg3_pct"] for p in players
    )
    mismatches["ts"] = sum(p["provider_ts"] != p["matched_ts"] for p in players)
    mismatches["provider_zone_totals"] = sum(
        any(
            p["provider_corner3" + suffix] + p["provider_arc3" + suffix]
            != p["provider_fg3" + suffix]
            for suffix in ("a", "m")
        )
        for p in players
    )
    with new_folder(destination) as out:
        write_csv(out / "players.csv", players, players[0].keys())
        write_csv(out / "heaves.csv", ledger, LEDGER)
        check(
            code == code_hashes()
            and file_hash(totals) == totals_sha256
            and file_hash(evidence / "index.json") == evidence_sha256,
            "Code or inputs changed during the audit",
        )
        summary = {
            "schema": 1,
            "season": YEAR,
            "playoffs": False,
            "scope": scope,
            "evidence_through": snapshot.through,
            "evidence_sha256": evidence_sha256,
            "totals_sha256": totals_sha256,
            "code": code,
            "files": {
                name: file_hash(out / name) for name in ("players.csv", "heaves.csv")
            },
            "totals": {k: sum(row[k] for row in players) for k in sum_fields},
            "mismatches": mismatches,
            "live_box_differences": differences,
            "rates": "Fractional TS and 3P. Matched TS and 3PA/100 hold provider FT trips and offensive possessions fixed.",
            "deltas": "Provider minus NBA Stats. Residual subtracts the credited team heaves.",
        }
        save(out / "summary.json", summary)
        pin = file_hash(out / "summary.json")
        (out / "summary.sha256").write_text(pin + "\n", encoding="ascii")
        for name in ("summary.json", "summary.sha256"):
            (out / name).chmod(0o600)
    return pin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--totals", type=Path, required=True)
    parser.add_argument("--totals-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--destination", type=Path)
    mode.add_argument(
        "--coverage-only",
        action="store_true",
        help="Print inferred game and player gaps to stdout without building a shooting report",
    )
    args = vars(parser.parse_args())
    if args.pop("coverage_only"):
        source = Snapshot(args["evidence"], args["evidence_sha256"])
        provider = read_provider(args["totals"], args["totals_sha256"])
        gaps = appearance_gaps(source.logs, provider)
        gaps.update(
            season=YEAR,
            evidence_through=source.through,
            evidence_sha256=source.digest,
            totals_sha256=args["totals_sha256"],
        )
        print(json.dumps(gaps, indent=2))
        if gaps["coverage"] != "match":
            raise SystemExit(1)
        return
    print(json.dumps({"summary_sha256": audit(**args)}))


if __name__ == "__main__":
    main()
