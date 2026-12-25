"""Compare point credit at the event and at the possession boundary.

The estimate is an isolated sensitivity test. It keeps the Parent exposure
matrix, clock surface, centering and penalties fixed. It changes the player
side of the score vector only. It is not a published RAPM definition.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import lsqr

from .build import OBSERVED, PARENT, prices
from .events import SLOTS
from .snapshot import check

OBS_COLUMNS = [f"{s}{i}" for s in ("O", "D") for i in range(1, 6)]


def lineups(plays):
    """Return five scoring players followed by five defending players."""
    home = plays.home_description.fillna("").ne("").to_numpy()[:, None]
    away5 = plays[SLOTS[:5]].to_numpy(dtype=np.int64)
    home5 = plays[SLOTS[5:]].to_numpy(dtype=np.int64)
    off = np.where(home, home5, away5)
    defense = np.where(home, away5, home5)
    check(
        (off == plays.player1_id.to_numpy()[:, None]).any(axis=1).all(),
        "Scorer outside scoring team",
    )
    return np.column_stack([off, defense])


def event_data(raw, obs):
    """Assign scoring events to the *next* terminal row, within a game only."""
    keys = ["game_id", "event_num"]
    index = pd.MultiIndex.from_frame(raw[keys])
    ends = pd.MultiIndex.from_frame(obs[keys])
    check(
        index.is_unique and ends.is_unique and index[index.isin(ends)].equals(ends),
        "Unexpected order of possession endings",
    )
    row = pd.Series(np.arange(len(raw)), index=raw.index)
    group = row.where(index.isin(ends)).groupby(raw.game_id).bfill()
    plays = raw.loc[raw.event_type.isin((1, 3))]
    end = group.loc[plays.index]
    check(end.notna().all(), "Unassigned score after final possession")
    target = pd.Index(row[index.isin(ends)]).get_indexer(end)
    check((target >= 0).all(), "Missing score assignment")
    labels = plays.home_description.fillna("") + plays.visitor_description.fillna("")
    free = plays.event_type.eq(3)
    actual = np.where(
        free,
        labels.str.contains(r"\bPTS\b").astype(int),
        np.where(labels.str.contains("3PT"), 3, 2),
    )
    rates = prices(raw).set_index("PlayerID").FTPerc
    expected = np.where(free, plays.player1_id.map(rates).to_numpy(dtype=float), actual)
    check(np.isfinite(expected).all(), "Missing shooter price")
    check(
        np.array_equal(
            np.bincount(target, weights=actual, minlength=len(obs)), obs.Net_Diff
        ),
        "Observed points lost in assignment",
    )
    return plays, target, actual, expected


def summarize(ids, groups, points, logs):
    """Reconcile by game and player before summing over the season."""
    check(
        groups.shape == (len(ids), 10)
        and (np.diff(np.sort(groups, axis=1), axis=1) > 0).all(),
        "Invalid event roster",
    )
    pairs = pd.MultiIndex.from_arrays(
        [np.repeat(ids, 10), groups.ravel()], names=["GAME_ID", "PLAYER_ID"]
    )
    lookup = logs.set_index(["GAME_ID", "PLAYER_ID"], verify_integrity=True)
    teams = lookup.TEAM_ID.reindex(pairs).to_numpy().reshape(-1, 10)
    check(
        np.isfinite(teams).all()
        and (teams[:, 0] != teams[:, 5]).all()
        and (np.ptp(teams[:, :5], axis=1) == 0).all()
        and (np.ptp(teams[:, 5:], axis=1) == 0).all(),
        "Mixed or unknown teams in lineup",
    )
    team_games = pd.MultiIndex.from_arrays(
        [ids, teams[:, 0]], names=["GAME_ID", "TEAM_ID"]
    )
    team_points = pd.Series(points, index=team_games).groupby(level=[0, 1]).sum()
    wanted = logs.groupby(["GAME_ID", "TEAM_ID"]).PTS.sum()
    gap = team_points.subtract(wanted, fill_value=0)
    signed = np.repeat(points, 10) * np.tile(np.repeat([1, -1], 5), len(ids))
    pm = pd.Series(signed, index=pairs).groupby(level=[0, 1]).sum()
    pm_gap = pm.subtract(lookup.PLUS_MINUS, fill_value=0)
    check(gap.notna().all() and pm_gap.notna().all(), "Invalid score comparison")
    return gap, pm_gap


def participants(groups, players):
    lookup = pd.Index([int(p) for p in players])
    player = lookup.get_indexer(groups.ravel()).reshape(-1, 10)
    check((player >= 0).all(), "A credited player is absent from the design")
    columns = 2 * player + np.repeat([0, 1], 5)
    return coo_matrix(
        (
            np.ones(columns.size),
            (np.repeat(np.arange(len(groups)), 10), columns.ravel()),
        ),
        shape=(len(groups), len(players) * 2),
    ).tocsr()


def adjusted_fit(x, y, split, shift):
    """Solve both systems with the same positive diagonal regularization.

    For the single-season comparison there are no unpenalized year dummies.
    Confirm the unchanged case against an independent augmented least squares
    fit before moving any points.
    """
    check(
        x.shape[1] == split + 80 and split % 2 == 0,
        "Expected single-season smooth Parent design",
    )
    check(
        shift.shape == (split,)
        and np.isfinite(shift).all()
        and np.max(np.abs(shift.reshape(-1, 2).sum(axis=0))) < 1e-7,
        "Credit must balance by side",
    )
    penalty = np.r_[np.tile([2000.0, 4000.0], split // 2), np.full(80, 100.0)]
    normal = (x.T @ x).toarray() + np.diag(penalty)
    factor = cho_factor(normal)
    rhs = x.T @ (y - y.mean())
    before = cho_solve(factor, rhs)
    reference = lsqr(
        vstack([x, diags(np.sqrt(penalty))], format="csr"),
        np.r_[y - y.mean(), np.zeros(len(penalty))],
        atol=1e-12,
        btol=1e-12,
        iter_lim=1000,
    )
    gap = float(np.max(np.abs(reference[0] - before)))
    check(reference[1] == 2 and gap < 1e-7, "Baseline disagrees with LSQR")
    rhs[:split] += shift
    after = cho_solve(factor, rhs)
    check(np.max(np.abs(normal @ after - rhs)) < 1e-6, "Inaccurate event-credit solve")
    return before, after, gap


def fit(path, obs, groups, priced):
    with patch("dotenv.load_dotenv", return_value=False):
        import rapm
    loaded = rapm._load_single_file(path / PARENT, True, prefix="RAPM")
    check(loaded is not None, "Missing Parent fit input")
    frame = loaded[1]
    players = sorted(map(str, np.unique(obs[OBS_COLUMNS].to_numpy(dtype=np.int64))))
    mapping = {
        f"{p}_{side}": 2 * i + j
        for i, p in enumerate(players)
        for j, side in enumerate(("off", "def"))
    }
    n = len(players) * 2
    transformed = rapm.transform_to_home_away_format(frame)
    x, y, _ = rapm.build_design_matrix_with_smooth_rubberband(
        transformed, mapping, season_effects=True
    )
    base = x[:, :n].tocsr()
    check(
        (base != participants(obs[OBS_COLUMNS].to_numpy(dtype=np.int64), players)).nnz
        == 0,
        "Design order or roster differs",
    )
    check(np.array_equal(y, frame.Net_Diff), "Parent response differs")
    event = participants(groups, players)
    shift = event.T @ priced - base.T @ y
    before, after, gap = adjusted_fit(x, y, n, shift)
    counts = base.sum(axis=0).A1.reshape(-1, 2)

    def ratings(beta):
        b = beta[:n].reshape(-1, 2)
        b = b - (b * counts).sum(axis=0) / counts.sum(axis=0)
        return 100 * np.column_stack([b[:, 0], -b[:, 1], b[:, 0] - b[:, 1]])

    initial = ratings(before)
    updated = ratings(after)
    diff = updated - initial
    data = pd.DataFrame(
        {
            "nba_id": players,
            "off_possessions": counts[:, 0].astype(int),
            "def_possessions": counts[:, 1].astype(int),
        }
    )
    for name, value in (("terminal", initial), ("event", updated), ("delta", diff)):
        for index, side in enumerate(("off", "def", "net")):
            data[name + "_" + side] = value[:, index]
    data.to_csv(path / "credit_sensitivity.csv", index=False)
    return {
        "players": len(players),
        "lsqr_max_gap": gap,
        "mean_abs_net_change": float(abs(diff[:, 2]).mean()),
        "max_abs_net_change": float(abs(diff[:, 2]).max()),
        "net_moved_at_least_0_10": int((abs(diff[:, 2]) >= 0.1).sum()),
    }


def compare(stage, raw, logs, with_fit):
    obs = pd.read_parquet(stage / OBSERVED)
    estimated = pd.read_parquet(stage / PARENT)
    plays, end, points, priced = event_data(raw, obs)
    check(
        np.allclose(
            np.bincount(end, weights=priced, minlength=len(obs)),
            estimated.Net_Diff,
            rtol=0,
            atol=1e-9,
        ),
        "Expected free-throw prices differ",
    )
    scoring = lineups(plays)
    terminal = obs[OBS_COLUMNS].to_numpy(dtype=np.int64)
    team_gap, player_gap = summarize(
        obs.game_id, terminal, obs.Net_Diff.to_numpy(), logs
    )
    corrected, pm = summarize(plays.game_id, scoring, points, logs)
    check(
        corrected.eq(0).all() and pm.eq(0).all(),
        "Event credit fails per-team or per-player score check",
    )
    who = plays.player1_id.to_numpy(dtype=np.int64)[:, None]
    # A player can also leave before the end, so determine team by roster,
    # not by whether the scorer is present in either terminal five.
    ids = pd.MultiIndex.from_arrays([plays.game_id, terminal[end, 0]])
    teams = logs.set_index(["GAME_ID", "PLAYER_ID"]).TEAM_ID.reindex(ids).to_numpy()
    changed_team = plays.player1_team_id.to_numpy(dtype=np.int64) != teams
    changed_five = (np.sort(terminal[end], axis=1) != np.sort(scoring, axis=1)).any(
        axis=1
    )
    changed = changed_team | changed_five
    free = plays.event_type.eq(3).to_numpy()
    details = pd.DataFrame(
        {
            "game_id": plays.game_id.to_numpy(),
            "score_event": plays.event_num.to_numpy(),
            "end_event": obs.event_num.to_numpy()[end],
            "nba_id": who.ravel(),
            "points": points,
            "ft": free,
            "different_team": changed_team,
            "different_five": changed_five,
        }
    )
    details.loc[changed].to_csv(stage / "score_assignment.csv", index=False)
    metrics = {
        "scoring_events": len(plays),
        "different_team_events": int(changed_team.sum()),
        "different_team_ft": int((changed_team & free).sum()),
        "different_team_points": int(points[changed_team].sum()),
        "different_five_events": int(changed_five.sum()),
        "affected_events": int(changed.sum()),
        "terminal_team_game_errors": int(team_gap.ne(0).sum()),
        "terminal_player_game_errors": int(player_gap.ne(0).sum()),
        "event_team_game_errors": 0,
        "event_player_game_errors": 0,
    }
    if with_fit:
        metrics["sensitivity"] = fit(stage, obs, scoring, priced)
    return metrics
