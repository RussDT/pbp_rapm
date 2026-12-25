"""Render a private, fully offline comparison from the verified score audit."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .pbp_audit.attribution import OBS_COLUMNS
    from .pbp_audit.build import OBSERVED, RAW, verify
    from .pbp_audit.events import SLOTS
    from .pbp_audit.snapshot import Snapshot, check, file_hash
else:
    from pbp_audit.attribution import OBS_COLUMNS
    from pbp_audit.build import OBSERVED, RAW, verify
    from pbp_audit.events import SLOTS
    from pbp_audit.snapshot import Snapshot, check, file_hash

TEMPLATE = Path(__file__).parent / "templates" / "pbp_comparison.html"
SENTINEL = "__SCORE_COMPARISON_JSON__"
SIDES = ("off", "def", "net")


def estimate_rows(path, logs, stats):
    frame = pd.read_csv(path)
    names = (
        logs.sort_values("GAME_DATE")
        .drop_duplicates("PLAYER_ID", keep="last")
        .set_index("PLAYER_ID")
    )
    check(
        frame.nba_id.is_unique
        and set(frame.nba_id) == set(names.index)
        and len(frame) == stats["players"],
        "Incomplete comparison roster",
    )
    check(
        math.isclose(
            frame.delta_net.abs().max(), stats["max_abs_net_change"], abs_tol=1e-7
        )
        and int(frame.delta_net.abs().ge(0.1).sum())
        == stats["net_moved_at_least_0_10"],
        "Sensitivity results differ",
    )
    people = {}
    for player, row in frame.set_index("nba_id").iterrows():
        before = [float(row["terminal_" + side]) for side in SIDES]
        after = [float(row["event_" + side]) for side in SIDES]
        delta = [float(row["delta_" + side]) for side in SIDES]
        check(
            np.allclose(np.subtract(after, before), delta, rtol=0, atol=1e-9)
            and all(np.isclose(x[0] + x[1], x[2]) for x in (before, after, delta)),
            "Invalid rating components",
        )
        people[str(player)] = {
            "name": names.at[player, "PLAYER_NAME"],
            "club": names.at[player, "TEAM_ABBREVIATION"],
            "exposure": int(row.off_possessions + row.def_possessions),
            "before": before,
            "after": after,
            "delta": delta,
        }
    return people


def play_examples(folder, logs, summary):
    changes = pd.read_csv(folder / "score_assignment.csv", dtype={"game_id": str})
    check(
        len(changes) == summary["affected_events"]
        and not changes.duplicated(["game_id", "score_event"]).any()
        and int(changes.different_team.sum()) == summary["different_team_events"]
        and int(changes.different_five.sum()) == summary["different_five_events"]
        and int(changes.loc[changes.different_team, "points"].sum())
        == summary["different_team_points"],
        "Changed event inventory",
    )
    fields = [
        "game_id",
        "event_num",
        "period",
        "minute_remaining_quarter",
        "seconds_remaining_quarter",
        "home_description",
        "visitor_description",
        "player1_id",
        *SLOTS,
    ]
    actions = pd.read_parquet(folder / RAW, columns=fields)
    ends = pd.read_parquet(
        folder / OBSERVED, columns=["game_id", "event_num", *OBS_COLUMNS]
    )
    with_events = changes.merge(
        actions.rename(columns={"event_num": "score_event"}),
        on=["game_id", "score_event"],
        validate="one_to_one",
    )
    data = with_events.merge(
        ends.rename(columns={"event_num": "end_event"}),
        on=["game_id", "end_event"],
        validate="many_to_one",
    )
    check(len(data) == len(changes), "Missing play context")
    teams = logs.set_index(
        ["GAME_ID", "PLAYER_ID"], verify_integrity=True
    ).TEAM_ABBREVIATION.to_dict()
    dates = logs.groupby("GAME_ID").GAME_DATE.first().to_dict()
    output = []
    for row in data.to_dict("records"):
        game = row["game_id"]
        home = bool(row["home_description"])
        shooter = int(row["nba_id"])
        off = teams[game, shooter]
        last = teams[game, row["O1"]]
        other = teams[game, row["D1"]]
        home_five = [int(row[k]) for k in SLOTS[5:]]
        away_five = [int(row[k]) for k in SLOTS[:5]]
        at_shot = set(home_five + away_five)
        at_end = {int(row[k]) for k in OBS_COLUMNS}
        check(
            row["player1_id"] == shooter
            and shooter in (home_five if home else away_five)
            and len(at_end) == len(at_shot) == 10
            and (at_shot != at_end) == row["different_five"]
            and (off != last) == row["different_team"]
            and {off} <= {last, other}
            and last != other,
            "Scoring player, team or lineup disagrees",
        )
        left = int(row["minute_remaining_quarter"]) * 600 + round(
            10 * row["seconds_remaining_quarter"]
        )
        seconds = left % 600
        clock = f"{left // 600}:{seconds // 10:02d}" + (
            f".{seconds % 10}" if seconds % 10 else ""
        )
        label = (row["home_description"] if home else row["visitor_description"]) or ""
        kind = (
            "Technical FT"
            if row["ft"] and "technical" in label.lower()
            else "Free throw"
            if row["ft"]
            else "Field goal"
        )
        output.append(
            {
                "game": game,
                "day": dates[game],
                "away": teams[game, away_five[0]],
                "home": teams[game, home_five[0]],
                "at": clock,
                "period": int(row["period"]),
                "score": int(row["score_event"]),
                "end": int(row["end_event"]),
                "player": shooter,
                "points": int(row["points"]),
                "shot": off,
                "terminal": last,
                "kind": kind,
                "left": sorted(at_shot - at_end),
                "entered": sorted(at_end - at_shot),
            }
        )
    return sorted(
        output,
        key=lambda p: (p["day"], p["game"], p["period"], p["score"]),
        reverse=True,
    )


def period_rows(directory, digest, data):
    """Only show the period test alongside its own scoring comparison."""
    if __package__:
        from .audit_rapm_periods import verify as verify_periods
    else:
        from audit_rapm_periods import verify as verify_periods
    report = verify_periods(directory, digest, data["pin"])
    checks = report["checks"]
    fits = report["fits"]
    players = data["players"]
    frame = pd.read_csv(
        directory / "period_comparison.csv", dtype={"nba_id": str}
    ).set_index("nba_id", verify_integrity=True)
    check(
        set(players) == set(frame.index)
        and len(frame) == report["players"]
        and all(report[k] == data[k] for k in ("games", "through", "possessions"))
        and checks["cross_period"] + checks["game_end"] == checks["unassigned"]
        and checks["after"] == data["possessions"] + checks["periods"]
        and frame.added.ge(0).all()
        and frame.added.sum() == checks["periods"] * 10
        and frame.observations.sum() == data["possessions"] * 10,
        "Mismatched period sample",
    )
    for name in ("parent", "quality"):
        delta = (frame[name + "_before"] - frame[name + "_after"]).abs()
        check(
            int(delta.ge(0.1).sum()) == fits[name]["moved_at_least_0_10"]
            and math.isclose(
                float(delta.max()), fits[name]["max_absolute"], abs_tol=1e-8
            )
            and math.isclose(
                float(delta.mean()), fits[name]["mean_absolute"], abs_tol=1e-8
            ),
            "Mismatched period results",
        )
    lookup = {}
    for person, row in frame.iterrows():
        check(
            int(row.observations) == players[person]["exposure"]
            and math.isclose(
                row.parent_before, players[person]["before"][2], abs_tol=1e-8
            ),
            "Different player baseline",
        )
        lookup[person] = {
            "added": int(row.added),
            "parent": [row.parent_before, row.parent_after],
            "quality": [row.quality_before, row.quality_after],
        }
    return {
        "people": lookup,
        "fits": fits,
        "checks": checks,
        "pin": digest,
        "finished": report["finished_utc"],
    }


def render(data):
    template = TEMPLATE.read_text(encoding="utf-8")
    check(template.count(SENTINEL) == 1, "Invalid comparison template")
    # Keep all input inert, even names containing markup or a closing script tag.
    escaped = json.dumps(
        data, allow_nan=False, ensure_ascii=True, separators=(",", ":")
    ).replace("<", r"\u003c")
    return template.replace(SENTINEL, escaped)


def make(folder, evidence, destination, expected, periods=None, period_sha=None):
    receipt = verify(folder, expected)
    meta = receipt["assignment"]
    check("sensitivity" in meta, "Rebuild with --compare-fit")
    snapshot = Snapshot(evidence, receipt["snapshot_sha256"])
    check(
        snapshot.through == receipt["through"]
        and len(snapshot.games) == receipt["games"]
        and len(snapshot.logs) == receipt["checks"]["appearances"],
        "Mismatched source scope",
    )
    data = {
        key: receipt[key]
        for key in (
            "through",
            "games",
            "finished_utc",
            "events",
            "possessions",
            "checks",
            "assignment",
        )
    }
    data["pin"] = file_hash(folder / "receipt.json")
    data["players"] = estimate_rows(
        folder / "credit_sensitivity.csv", snapshot.logs, meta["sensitivity"]
    )
    data["plays"] = play_examples(folder, snapshot.logs, meta)
    check(bool(periods) == bool(period_sha), "Pass both period folder and receipt hash")
    if periods:
        data["endings"] = period_rows(periods, period_sha, data)
    html = render(data)
    verify(folder, data["pin"])
    check(
        destination.suffix == ".html" and not destination.is_symlink(),
        "Expected a new HTML file",
    )
    fd = os.open(destination, os.O_EXCL | os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(html)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return {
        "players": len(data["players"]),
        "examples": len(data["plays"]),
        "sha256": file_hash(destination),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--snapshot", type=Path, required=True)
    cli.add_argument("--receipt-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--periods", type=Path)
    cli.add_argument("--period-sha256")
    args = cli.parse_args()
    print(
        json.dumps(
            make(
                args.folder,
                args.snapshot,
                args.output,
                args.receipt_sha256,
                args.periods,
                args.period_sha256,
            )
        )
    )
