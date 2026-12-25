"""Check a hash-pinned RAPM event file against an offline NBA player log.

Read only. This compares the ten players at the instant of each made shot.
The possession model can assign the points to a later lineup by design.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .pbp_audit.attribution import summarize
    from .pbp_audit.events import SLOTS
    from .pbp_audit.snapshot import YEAR, Snapshot, check, file_hash
else:
    from pbp_audit.attribution import summarize
    from pbp_audit.events import SLOTS
    from pbp_audit.snapshot import YEAR, Snapshot, check, file_hash


COLUMNS = [
    "game_id",
    "game_date",
    "event_num",
    "event_type",
    "seconds_remaining_quarter",
    "period",
    "minute_game",
    "minute_remaining_quarter",
    "player1_id",
    "player1_team_id",
    "home_description",
    "visitor_description",
    *SLOTS,
]


def prefix(raw, logs):
    """A later official snapshot can check an earlier, complete game day."""
    day = pd.to_datetime(raw.game_date).dt.strftime("%Y-%m-%d")
    check(not raw.empty and day.notna().all(), "Missing event dates")
    through = day.max()
    observed = pd.DataFrame({"game": raw.game_id, "date": day}).drop_duplicates()
    expected = logs.loc[logs.GAME_DATE <= through].copy()
    dates = expected[["GAME_ID", "GAME_DATE"]].drop_duplicates()
    check(
        not observed.game.duplicated().any()
        and not dates.GAME_ID.duplicated().any()
        and dict(zip(observed.game, observed.date))
        == dict(zip(dates.GAME_ID, dates.GAME_DATE)),
        "Raw games and dates must match every official game through the same day",
    )
    for key in ("PLAYER_ID", "TEAM_ID", "PTS", "PLUS_MINUS"):
        values = expected[key].to_numpy(dtype=float)
        check(
            np.isfinite(values).all() and (values == np.floor(values)).all(),
            "Invalid player log",
        )
    check(expected.PTS.ge(0).all(), "Negative player points")
    teams = expected.groupby(["GAME_ID", "TEAM_ID"])[["PTS", "PLUS_MINUS"]].sum()
    margin = teams.PTS * 2 - teams.PTS.groupby(level=0).transform("sum")
    check(teams.PLUS_MINUS.eq(5 * margin).all(), "Player log margins do not balance")
    return expected, through


def makes(raw):
    """Use actual points. Never count a missed free throw as a make."""
    plays = raw.loc[raw.event_type.isin([1, 3])].copy()
    check(
        not plays.duplicated(["game_id", "event_num"]).any(), "Duplicate scoring event"
    )
    home = plays.home_description.fillna("").str.strip()
    away = plays.visitor_description.fillna("").str.strip()
    check((home.ne("") ^ away.ne("")).all(), "Ambiguous scoring side")
    text = (home + away).str.upper()
    made = text.str.contains(r"\bPTS\b")
    missed = text.str.contains(r"\bMISS\b")
    check(
        ((made ^ missed) & (made | plays.event_type.eq(3))).all(),
        "Unpriced scoring event",
    )
    play = plays.loc[made]
    check(set(play.game_id) == set(raw.game_id), "Game has no scoring events")
    fields = play[["event_num", "player1_id", "player1_team_id", *SLOTS]].to_numpy(
        dtype=float
    )
    check(
        np.isfinite(fields).all()
        and (fields > 0).all()
        and (fields == np.floor(fields)).all(),
        "Invalid event or player identifier",
    )
    points = np.where(
        play.event_type.eq(3), 1, 2 + text[made].str.contains("3PT").astype(int)
    )
    first = home[made].ne("").to_numpy()[:, None]
    a, h = np.split(play[SLOTS].to_numpy(dtype=np.int64), 2, axis=1)
    groups = np.column_stack([np.where(first, h, a), np.where(first, a, h)])
    return play, points, groups


def elapsed_seconds(raw):
    """Return the seconds component of a V3 clock, checked against both fields.

    V3 stores minutes since tip as a float. Do the subtraction in tenths
    to avoid rounding across minute and overtime boundaries. Refuse to
    guess which field is right when their shared precision disagrees.
    """
    elapsed, period, minutes, seconds = (
        raw[field].to_numpy(dtype=float)
        for field in (
            "minute_game",
            "period",
            "minute_remaining_quarter",
            "seconds_remaining_quarter",
        )
    )
    check(
        np.isfinite(period).all()
        and (period >= 1).all()
        and (period == np.floor(period)).all(),
        "Invalid clock period",
    )
    end = np.minimum(period, 4) * 7200 + np.maximum(period - 4, 0) * 3000
    duration = np.where(period <= 4, 7200, 3000)
    ticks = np.rint(elapsed * 600)
    remaining = end - ticks
    check(
        np.isfinite(remaining).all()
        and np.allclose(elapsed * 600, ticks, rtol=0, atol=1e-5)
        and (remaining >= 0).all()
        and (remaining <= duration).all(),
        "Elapsed clock outside its period or off the tenth",
    )
    value = (remaining % 600) / 10
    check(
        np.array_equal(remaining // 600, minutes)
        and ((value == seconds) | (np.floor(value) == seconds)).all(),
        "Elapsed and event clocks disagree",
    )
    return value


def reconcile(raw, logs):
    raw = raw.reset_index(drop=True)
    logs, through = prefix(raw, logs)
    seconds = raw.seconds_remaining_quarter.to_numpy(dtype=float)
    check(
        np.isfinite(seconds).all() and ((seconds >= 0) & (seconds < 60)).all(),
        "Invalid clock",
    )
    lost = elapsed_seconds(raw) != seconds
    play, points, groups = makes(raw)
    games = play.game_id.to_numpy()
    team_gap, margin_gap = summarize(games, groups, points, logs)
    roster = logs.set_index(["GAME_ID", "PLAYER_ID"], verify_integrity=True)
    actors = play.player1_id.to_numpy(dtype=np.int64)
    teams = play.player1_team_id.to_numpy(dtype=np.int64)
    who = pd.MultiIndex.from_arrays([games, actors], names=roster.index.names)
    first = pd.MultiIndex.from_arrays([games, groups[:, 0]], names=roster.index.names)
    check(
        np.array_equal(roster.TEAM_ID.reindex(who).to_numpy(), teams)
        and np.array_equal(roster.TEAM_ID.reindex(first).to_numpy(), teams),
        "Scoring player or team differs from the official roster",
    )
    totals = pd.Series(points, index=who).groupby(level=[0, 1]).sum()
    player_gap = totals.subtract(roster.PTS, fill_value=0)
    missing = ~(groups[:, :5] == actors[:, None]).any(axis=1)
    absent = play.loc[missing].groupby("game_id").event_num.agg(list).to_dict()
    gaps = {
        "team_points": team_gap,
        "player_points": player_gap,
        "plus_minus": margin_gap,
    }
    counts = {key: diff.ne(0).groupby(level=0).sum() for key, diff in gaps.items()}
    worst = margin_gap.abs().groupby(level=0).max()
    rows = []
    for game in sorted(set(games)):
        stats = {key: int(series.loc[game]) for key, series in counts.items()}
        if game in absent or any(stats.values()):
            rows.append(
                {
                    "game": str(game),
                    **stats,
                    "largest_margin_gap": int(worst.loc[game]),
                    "missing_scorer_events": sorted(map(int, absent.get(game, []))),
                }
            )
    return {
        "status": "review" if rows or lost.any() else "match",
        "lost_tenths_events": int(lost.sum()),
        "lost_tenths_games": int(raw.loc[lost, "game_id"].nunique()),
        "through": through,
        "games": int(raw.game_id.nunique()),
        "player_games": len(logs),
        "points": int(points.sum()),
        "makes": len(play),
        "fractional_clocks": int(np.count_nonzero(seconds % 1)),
        "scorer_absent": int(missing.sum()),
        "largest_margin_gap": int(margin_gap.abs().max()),
        **{key: int(series.sum()) for key, series in counts.items()},
        "disagreements": rows,
    }


def run(raw, snapshot, sha256, *, release=None, raw_sha256=None):
    check(
        (release is None) != (raw_sha256 is None),
        "Select exactly one raw source receipt",
    )
    if release is not None:
        saved = release.read_bytes()
        meta = json.loads(saved)
        check(meta["season"] == YEAR, "Release season mismatch")
        raw_sha256 = meta["scoring_source"]
    check(raw_sha256 == file_hash(raw), "Raw input changed")
    locked = Snapshot(snapshot, sha256)
    report = reconcile(pd.read_parquet(raw, columns=COLUMNS), locked.logs)
    if release is not None:
        check(
            report["games"] == meta["games"]
            and report["through"] == meta["game_through"],
            "Release scope mismatch",
        )
    check(raw_sha256 == file_hash(raw), "Raw input changed during audit")
    # Recheck the compressed manifest and player log as well as the inventory.
    Snapshot(snapshot, sha256)
    if release is not None:
        check(saved == release.read_bytes(), "Release changed during audit")
    return {
        "source": "release_input" if release is not None else "comparison",
        "raw_sha256": raw_sha256,
        "snapshot_sha256": sha256,
        **report,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "raw", type=Path, help="One corrected regular-season NBA27 event parquet"
    )
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument(
        "--sha256", required=True, help="Independently saved evidence index hash"
    )
    pin = ap.add_mutually_exclusive_group(required=True)
    pin.add_argument(
        "--release",
        type=Path,
        help="Require matching release.json raw hash, date and game count",
    )
    pin.add_argument(
        "--raw-sha256", help="Check an explicitly pinned comparison instead"
    )
    ap.add_argument(
        "--strict", action="store_true", help="Exit 1 if the result calls for review"
    )
    args = ap.parse_args()
    try:
        summary = run(
            args.raw,
            args.snapshot,
            args.sha256,
            release=args.release,
            raw_sha256=args.raw_sha256,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        ap.error(str(error))
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return int(args.strict and summary["status"] != "match")


if __name__ == "__main__":
    raise SystemExit(main())
