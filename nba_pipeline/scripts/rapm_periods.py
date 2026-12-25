"""Check period boundaries in a verified one-season comparison.

This is deliberately limited to sequences of missed shots and same-team
rebounds. Other cases need review. No released model imports this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

if __package__:
    from .pbp_audit.attribution import OBS_COLUMNS
    from .pbp_audit.build import prices
    from .pbp_audit.events import SLOTS
    from .pbp_audit.snapshot import check
else:
    from pbp_audit.attribution import OBS_COLUMNS
    from pbp_audit.build import prices
    from pbp_audit.events import SLOTS
    from pbp_audit.snapshot import check

VALUE = "shot_quality_season_ev"
PERIOD = ["game_id", "period"]
DIFFS = ["Net_Diff", "Off_Diff", "Def_Diff"]


def keys(frame, column="event_num"):
    ids = frame[column].to_numpy(dtype=np.int64)
    check(
        frame.game_id.notna().all() and frame[column].eq(ids).all(), "Invalid event key"
    )
    return pd.MultiIndex.from_arrays([frame.game_id, ids], names=["game_id", column])


def destinations(raw, ends, within_period):
    events, terminal = keys(raw), keys(ends)
    selected = events.isin(terminal)
    check(
        raw.index.equals(pd.RangeIndex(len(raw)))
        and ends.index.equals(pd.RangeIndex(len(ends)))
        and events.is_unique
        and terminal.is_unique
        and events[selected].equals(terminal)
        and np.array_equal(raw.loc[selected, "period"], ends.period),
        "Missing, repeated or out-of-order possession",
    )
    indices = pd.Series(terminal.get_indexer(events))
    groups = [raw.game_id, raw.period] if within_period else raw.game_id
    return (
        indices.where(indices.ge(0)).groupby(groups).bfill().fillna(-1).astype("int64")
    )


def price_attempts(raw, quality):
    shot = raw.event_type.isin([1, 2])
    attempts = raw[shot | raw.event_type.eq(3)].copy()
    actual, supplied = keys(raw[shot]), keys(quality)
    check(
        actual.is_unique
        and supplied.is_unique
        and len(actual) == len(supplied)
        and actual.isin(supplied).all(),
        "Shot prices must match every field goal exactly once",
    )
    attempts["value"] = (
        pd.Series(quality[VALUE].to_numpy(dtype=float), index=supplied)
        .reindex(keys(attempts))
        .to_numpy()
    )
    free = attempts.event_type.eq(3)
    if free.any():
        rates = prices(raw).set_index("PlayerID").FTPerc
        attempts.loc[free, "value"] = (
            attempts.loc[free, "player1_id"].map(rates).to_numpy(dtype=float)
        )
    check(
        np.isfinite(attempts.value).all()
        and attempts.value.between(0, np.where(free, 1, 3)).all()
        and attempts.loc[~free, "value"].gt(0).all(),
        "Invalid expected points",
    )
    home, away = [
        attempts[side + "_description"]
        .fillna("")
        .str.contains(r"\b(?:PTS|MISS)\b|Free Throw", case=False)
        for side in ("home", "visitor")
    ]
    check((home ^ away).all(), "Ambiguous shooter side")
    slots = attempts[SLOTS].to_numpy(dtype="int64")
    order = np.where(home.to_numpy()[:, None], np.roll(slots, 5, axis=1), slots)
    check(
        (order > 0).all() and (np.diff(np.sort(order, axis=1), axis=1) > 0).all(),
        "Invalid attempt lineup",
    )
    check(
        (order[:, :5] == attempts.player1_id.to_numpy()[:, None]).any(axis=1).all(),
        "Shooter absent from offense",
    )
    attempts[OBS_COLUMNS] = order
    attempts["home"] = home
    return attempts


def reconcile(ends, attempts, target):
    expected = attempts.value.groupby(target).sum().reindex(ends.index, fill_value=0)
    for col in DIFFS:
        sign = -1 if col == "Def_Diff" else 1
        check(
            np.allclose(expected, sign * ends[col], atol=1e-8, rtol=0),
            f"Unreconciled expected points in {col}",
        )


def check_sequences(raw, tail):
    """Only one offensive possession is supported per period after the last terminal."""
    check(tail.event_type.eq(2).all(), "Unassigned make or free throw requires review")
    groups = tail.groupby(PERIOD)
    check(
        groups.home.nunique().eq(1).all(), "Both teams shot after the last possession"
    )
    changed = 0
    final = raw.groupby(PERIOD, sort=False).tail(1)
    last = pd.Series(final.index, index=keys(final, "period"))
    for group, shots in groups:
        rows = raw.loc[shots.index[0] : last.at[group]]
        types = rows.event_type
        check(
            types.isin([0, 2, 4, 8, 9, 13]).all()
            and types.eq(13).sum() == 1
            and types[types.ne(0)].iat[-1] == 13
            and np.array_equal(types[types.isin([2, 4])], np.tile([2, 4], len(shots))),
            "Unexpected event sequence at period end",
        )
        rebounds = rows[types.eq(4)]
        home, away = [
            rebounds[side + "_description"]
            .fillna("")
            .str.contains("Rebound", case=False)
            for side in ("home", "visitor")
        ]
        check(
            (home ^ away).all() and home.eq(shots.home.iat[0]).all(),
            "Missing same-team rebound",
        )
        for first, second in zip(shots.index, shots.index[1:]):
            segment = rows.loc[first:second]
            departures = segment.loc[segment.event_type.eq(8), "player1_id"]
            gone = set()
            for cols in (OBS_COLUMNS[:5], OBS_COLUMNS[5:]):
                gone.update(set(shots.loc[first, cols]) - set(shots.loc[second, cols]))
            check(
                departures.notna().all()
                and len(gone) == len(departures)
                and gone == set(departures),
                "Unexplained substitution",
            )
            if gone:
                changed += 1
    return changed


def compare(raw, parent, standard, quality):
    """One last-attempt row per affected period, retaining the existing rating rules."""
    fields = [
        *OBS_COLUMNS,
        "period",
        "game_id",
        "event_num",
        "score",
        "game_date",
        "time_quarter",
        "Season",
        "home_score",
        "away_score",
        "score_margin",
    ]
    check(
        parent.Season.nunique() == 1
        and parent.Season.iat[0] == 2027
        and np.array_equal(parent[fields].to_numpy(), standard[fields].to_numpy()),
        "Parent and ShotQuality use different exposures",
    )
    rows = price_attempts(raw, quality)
    current = destinations(raw, standard, False).loc[rows.index]
    same = destinations(raw, standard, True).loc[rows.index]
    reconcile(standard, rows, current)
    tail = rows[same.lt(0)].copy()
    tail["next"] = current.loc[tail.index]
    check(
        current[same.ge(0)].equals(same[same.ge(0)]), "Unexpected change within period"
    )
    changed = check_sequences(raw, tail)
    # The standard rule accumulates all expected scoring at the next terminal.
    # Remove only the orphaned portion, including when the next period has a different offense.
    charged = (
        tail.value.groupby(tail["next"]).sum().reindex(standard.index, fill_value=0)
    )
    revised = standard.copy()
    net = standard.Net_Diff - charged
    check(net.ge(-1e-8).all(), "Negative credit after transfer")
    revised["Net_Diff"] = net.mask(charged.gt(0) & net.abs().lt(1e-10), 0)
    terminal = tail.groupby(PERIOD).tail(1).copy()
    terminal["Net_Diff"] = (
        tail.groupby(PERIOD).value.transform("sum").reindex(terminal.index)
    )
    for key in ("score", "away_score", "home_score"):
        terminal[key] = raw[key].groupby(raw.game_id).ffill().reindex(terminal.index)
    terminal["score_margin"] = (
        (terminal.home_score - terminal.away_score)
        .astype("int64")
        .astype(str)
        .replace("0", "TIE")
    )
    terminal["Season"] = parent.Season.iat[0]
    for frame in (terminal, revised):
        frame["Off_Diff"] = frame.Net_Diff
        frame["Def_Diff"] = -frame.Net_Diff
    check(
        terminal[standard.columns].notna().all().all(), "Missing game state at attempt"
    )
    extra = terminal[standard.columns].astype(standard.dtypes.to_dict())
    total = pd.concat([revised, extra], ignore_index=True)
    total = total.iloc[np.argsort(keys(raw).get_indexer(keys(total)))].reset_index(
        drop=True
    )
    assigned = destinations(raw, total, True).loc[rows.index]
    check(assigned.ge(0).all(), "Unassigned attempt remains")
    reconcile(total, rows, assigned)
    gap = (
        rows.groupby(PERIOD)
        .value.sum()
        .subtract(total.groupby(PERIOD).Net_Diff.sum(), fill_value=0)
    )
    check(gap.abs().le(1e-8).all(), "Expected points crossed periods")
    # All new possessions were scoreless. Existing Parent values must stay bit-identical.
    old = keys(total).isin(keys(parent))
    expanded = total[parent.columns].astype(parent.dtypes.to_dict())
    expanded.loc[~old, DIFFS] = 0.0
    expanded.loc[old, DIFFS] = parent[DIFFS].to_numpy()
    check(
        expanded[old].reset_index(drop=True).equals(parent),
        "Existing Parent observations changed",
    )
    moved = tail["next"].ge(0)
    tail["credited_at"] = standard.event_num.reindex(tail["next"].to_numpy()).to_numpy()
    tail["last_attempt"] = tail.groupby(PERIOD).event_num.transform("last")
    summary = {
        "attempts": len(rows),
        "field_goals": len(quality),
        "affected_games": int(tail.game_id.nunique()),
        "periods": len(extra),
        "unassigned": len(tail),
        "cross_period": int(moved.sum()),
        "game_end": int((~moved).sum()),
        "cross_period_ev": float(tail.value[moved].sum()),
        "game_end_ev": float(tail.value[~moved].sum()),
        "substitution_transitions": changed,
        "after": len(total),
    }
    audit = tail[
        [
            "game_id",
            "period",
            "event_num",
            "time_quarter",
            "player1_id",
            "value",
            "credited_at",
            "last_attempt",
        ]
    ].copy()
    audit["credited_at"] = audit.credited_at.astype("Int64")
    return expanded, total, audit, summary
