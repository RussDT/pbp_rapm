#!/usr/bin/env python3
"""Put the databallr play-by-play lineups on our raw play-by-play rows.

Our raw lineups come from NBA rotation times. They list the next period's
players at 0:00 and can miss substitutions made in the same second as a play.
The databallr plays (``/v1/nba/games/{game_id}/pbp``) carry the ten players on
the floor for every play, checked against official box scores.

Each game is all or nothing. A game keeps our own lineups when the feed is
down, does not have the game yet, or does not line up with our rows. Those
games are retried on the next run, so a late game never blocks the daily job.
Replaced rows are marked ``lineup_source = "cloud"`` and the lineups they had
before are kept in ``raw_data/lineup_backup`` for ``--restore``.
See docs/CLOUD_LINEUPS.md.

    python scripts/apply_cloud_lineups.py 27          # one season, RS
    python scripts/apply_cloud_lineups.py 27 PS
    python scripts/apply_cloud_lineups.py 97 26 ALL   # backfill
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PIPELINE_ROOT / "raw_data"
API_URL = "https://api.databallr.com/v1/nba/games/{game_id}/pbp"

HOME_COLS = [f"home_player{i}" for i in range(1, 6)]
AWAY_COLS = [f"away_player{i}" for i in range(1, 6)]
LINEUP_COLS = HOME_COLS + AWAY_COLS
SOURCE_COL = "lineup_source"
CLOUD = "cloud"

# NBA edits play-by-play for days after a game, so recent games are re-read.
RECHECK_DAYS = 14
WORKERS = 4
MAX_CONSECUTIVE_FAILURES = 8
MIN_MATCH = 0.98
# NBA sometimes moves a play by a couple of seconds when it corrects a game.
MAX_CLOCK_EDIT = 3
MIN_ACTOR_ON_FLOOR = 0.98
MIN_ROWS_FILLED = 0.95

EVENT_KIND = {1: "make", 2: "miss", 3: "ft", 4: "rebound", 5: "turnover", 6: "foul"}
PLAY_KIND = {"freethrow": "ft", "rebound": "rebound", "turnover": "turnover", "foul": "foul"}


class GameNotAvailable(Exception):
    """The feed answered, but it does not have this game yet."""


def fetch_plays(game_id, attempts=3, opener=urllib.request.urlopen):
    """Return one game's plays, or raise."""
    request = urllib.request.Request(
        API_URL.format(game_id=game_id), headers={"User-Agent": "nba-rapm-pipeline"}
    )
    for attempt in range(attempts):
        try:
            with opener(request, timeout=30) as response:
                plays = json.loads(response.read()).get("plays") or []
            if not plays:
                raise GameNotAvailable(game_id)
            return plays
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise GameNotAvailable(game_id) from None
            if attempt == attempts - 1:
                raise
            time.sleep(15 if error.code == 429 else 2 ** attempt)
        except (OSError, ValueError):
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def _clock_seconds(clock):
    match = re.fullmatch(r"PT(\d+)M([\d.]+)S", clock or "")
    return int(match[1]) * 60 + float(match[2]) if match else np.nan


def plays_frame(plays):
    rows = []
    for order, play in enumerate(plays):
        kind = (play.get("action_type") or "").lower()
        if kind in ("2pt", "3pt"):
            kind = "make" if play.get("shot_result") == "Made" else "miss"
        else:
            kind = PLAY_KIND.get(kind, "")
        players = play.get("players_on") or []
        rows.append((
            order, play["period"], play["action_number"], _clock_seconds(play.get("clock")), kind,
            int(play.get("person_id") or 0),
            tuple(int(p) for p in players) if len(set(players)) == 10 else None,
        ))
    return pd.DataFrame(rows, columns=["order", "period", "number", "clock", "kind", "person", "ten"])


def _raw_keys(game):
    parts = game["time_quarter"].astype(str).str.split(":", expand=True).astype(float)
    person = pd.to_numeric(game["player1_id"], errors="coerce").fillna(0)
    return pd.DataFrame({
        "row": np.arange(len(game)),
        "period": game["period"].astype(int).to_numpy(),
        "number": game["event_num"].astype(int).to_numpy(),
        "clock": (parts[0] * 60 + parts[1]).to_numpy(),
        "kind": pd.to_numeric(game["event_type"], errors="coerce").map(EVENT_KIND).fillna("").to_numpy(),
        # Team rows carry a ten-digit team id.
        "person": person.where(person < 1e8, 0).astype("int64").to_numpy(),
    })


def match_lineups(game, plays):
    """Match rows to plays. Returns (list of ten-player tuples or None, share matched).

    A play number only counts when the player, period and clock agree, because
    NBA renumbers plays after a game and older seasons use other numbers.
    Everything else is matched on what happened: period, clock, player, play.
    """
    raw = _raw_keys(game)
    tens = [None] * len(raw)
    matched = np.zeros(len(raw), dtype=bool)

    numbered = raw.merge(plays, on=["period", "number"], suffixes=("", "_play"))
    agrees = (numbered["clock"] - numbered["clock_play"]).abs().le(MAX_CLOCK_EDIT) & (
        numbered["person"].eq(numbered["person_play"]) | numbered["person"].eq(0)
    )
    for row, ten in numbered.loc[agrees, ["row", "ten"]].itertuples(index=False):
        matched[row] = True
        tens[row] = tens[row] or ten

    key = ["period", "kind", "person", "clock"]
    left = raw[raw["kind"].ne("") & raw["person"].gt(0)].sort_values(["period", "number"])
    right = plays[plays["kind"].ne("") & plays["person"].gt(0)].sort_values("order")
    right = right.assign(clock=np.floor(right["clock"]))
    left = left.assign(nth=left.groupby(key).cumcount())
    right = right.assign(nth=right.groupby(key).cumcount())
    for row, ten in left.merge(right, on=key + ["nth"])[["row", "ten"]].itertuples(index=False):
        if not matched[row]:
            matched[row] = True
            tens[row] = ten

    known = (raw["kind"].ne("") & raw["person"].gt(0)).to_numpy()
    return tens, float(matched[known].mean()) if known.any() else 0.0


def _player_sides(lineups):
    """player -> True when home, from the side our rows list the player on most."""
    side = pd.DataFrame({
        "player": lineups.ravel(),
        "home": np.tile([1.0] * 5 + [0.0] * 5, len(lineups)),
    })
    share = side[side["player"] > 0].groupby("player")["home"].mean()
    return share[share != 0.5].gt(0.5).to_dict()


def _split_sides(ten, sides):
    home = [p for p in ten if sides.get(p) is True]
    away = [p for p in ten if sides.get(p) is False]
    unknown = [p for p in ten if p not in sides]
    if unknown and len(home) == 5:
        away += unknown
    elif unknown and len(away) == 5:
        home += unknown
    return home + away if len(home) == 5 and len(away) == 5 else None


def game_lineups(game, plays):
    """Return (rows x 10 array with NaN where unresolved, reason it was refused or None)."""
    empty = np.full((len(game), 10), np.nan)
    tens, match = match_lineups(game, plays_frame(plays))
    if match < MIN_MATCH:
        return empty, f"only {match:.1%} of plays match"

    ours = game[LINEUP_COLS].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy("int64")
    sides = _player_sides(ours)
    cache = {ten: _split_sides(ten, sides) for ten in set(tens) if ten}
    result = empty.copy()
    for row, ten in enumerate(tens):
        if ten and cache[ten]:
            result[row] = cache[ten]

    # Substitution and team rows often carry no lineup: use the play before,
    # then the play after, inside the same period.
    raw = _raw_keys(game)
    order = raw.sort_values(["period", "clock", "number"], ascending=[True, False, True])["row"].to_numpy()
    filled = pd.DataFrame(result[order]).groupby(raw["period"].to_numpy()[order])
    ahead = filled.ffill()
    ahead = ahead.groupby(raw["period"].to_numpy()[order]).bfill()
    result[order] = ahead.to_numpy()

    complete = ~np.isnan(result).any(axis=1)
    if complete.mean() < MIN_ROWS_FILLED:
        return empty, f"only {complete.mean():.1%} of rows get ten players"
    acts = raw["kind"].isin(["make", "miss", "ft", "turnover"]).to_numpy() & (raw["person"] > 0).to_numpy()
    acts &= complete
    on_floor = (result[acts] == raw["person"].to_numpy()[acts, None]).any(axis=1).mean() if acts.any() else 0.0
    if on_floor < MIN_ACTOR_ON_FLOOR:
        return empty, f"player with the ball is in the lineup on only {on_floor:.1%} of plays"
    return result, None


def games_to_fetch(frame, recheck_days=RECHECK_DAYS, today=None):
    """Games still on our lineups, plus recent games NBA may have edited."""
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.now().normalize()
    todo = pd.Series(True, index=frame.index)
    if SOURCE_COL in frame:
        cloud = frame.groupby("game_id")[SOURCE_COL].transform(lambda s: s.eq(CLOUD).any()).astype(bool)
        todo = ~cloud
        if "game_date" in frame:
            dates = pd.to_datetime(frame["game_date"], errors="coerce")
            todo |= dates.ge(today - pd.Timedelta(f"{recheck_days}D"))
    return sorted(frame.loc[todo, "game_id"].unique())


def fetch_games(game_ids, fetch=fetch_plays, workers=WORKERS):
    """Fetch games in batches and stop early when the feed is down."""
    plays, problems, failures = {}, {}, 0

    def one(game_id):
        try:
            return game_id, fetch(game_id), None
        except GameNotAvailable:
            return game_id, None, "not in the feed yet"
        except Exception as error:  # noqa: BLE001 - any failure means "keep our lineups"
            return game_id, None, f"fetch failed ({type(error).__name__})"

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(game_ids), workers):
            for game_id, result, problem in pool.map(one, game_ids[start:start + workers]):
                if problem:
                    problems[game_id] = problem
                else:
                    plays[game_id] = result
                failures = failures + 1 if problem and problem.startswith("fetch failed") else 0
            if failures >= MAX_CONSECUTIVE_FAILURES:
                for game_id in game_ids[start + workers:]:
                    problems[game_id] = "feed is down"
                break
    return plays, problems


def _write_atomic(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.stem}.{os.getpid()}.parquet")
    try:
        frame.to_parquet(staged, index=False)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _backup(raw_path, original):
    """Keep the first lineups each game had, so --restore returns to them."""
    path = raw_path.parent / "lineup_backup" / raw_path.name
    if path.exists():
        saved = pd.read_parquet(path)
        original = pd.concat([saved, original[~original["game_id"].isin(saved["game_id"])]], ignore_index=True)
    _write_atomic(original, path)


def apply_to_file(raw_path, fetch=fetch_plays, today=None, recheck_days=RECHECK_DAYS):
    raw_path = Path(raw_path)
    frame = pd.read_parquet(raw_path)
    stored_ids = frame["game_id"]
    frame["game_id"] = stored_ids.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)
    before = frame[["game_id", "event_num"] + LINEUP_COLS].copy()
    had_cloud = frame[SOURCE_COL].eq(CLOUD) if SOURCE_COL in frame else pd.Series(False, index=frame.index)
    if SOURCE_COL not in frame:
        frame[SOURCE_COL] = pd.Series([None] * len(frame), index=frame.index, dtype=object)

    todo = games_to_fetch(frame if had_cloud.any() else frame.drop(columns=SOURCE_COL), recheck_days, today)
    print(f"{raw_path.name}: {frame['game_id'].nunique()} games, checking {len(todo)}")
    rows_by_game = frame.groupby("game_id", sort=False).indices
    problems, replaced, new_lineups = {}, [], {c: frame[c].copy() for c in LINEUP_COLS}
    source = frame[SOURCE_COL].copy()
    batch = 200
    for start in range(0, len(todo), batch):
        plays, missing = fetch_games(todo[start:start + batch], fetch)
        problems.update(missing)
        for game_id, game_plays in plays.items():
            index = rows_by_game[game_id]
            try:
                lineups, reason = game_lineups(frame.iloc[index], game_plays)
            except Exception as error:  # noqa: BLE001 - a malformed game keeps our lineups
                lineups, reason = None, f"unreadable ({type(error).__name__})"
            if reason:
                problems[game_id] = reason
                continue
            complete = ~np.isnan(lineups).any(axis=1)
            for i, column in enumerate(LINEUP_COLS):
                values = pd.Series(lineups[complete, i].astype("int64")).astype(frame[column].dtype)
                new_lineups[column].iloc[index[complete]] = values.to_numpy()
            source.iloc[index[complete]] = CLOUD
            replaced.append(game_id)
        if "feed is down" in missing.values():
            problems.update({g: "feed is down" for g in todo[start + batch:]})
            break

    if replaced:
        _backup(raw_path, before[before["game_id"].isin(replaced) & ~before["game_id"].isin(
            before.loc[had_cloud, "game_id"])])
        for column in LINEUP_COLS:
            frame[column] = new_lineups[column]
        frame[SOURCE_COL] = source
        frame["game_id"] = stored_ids
        _write_atomic(frame, raw_path)

    cloud_games = set(before.loc[source.eq(CLOUD), "game_id"])
    fallback = {g: r for g, r in problems.items() if g not in cloud_games}
    print(f"  {len(cloud_games)} games on databallr lineups ({len(replaced)} updated now), "
          f"{before['game_id'].nunique() - len(cloud_games)} on our own")
    for game_id, reason in sorted(fallback.items())[:20]:
        print(f"  WARNING: {game_id} keeps our lineups: {reason}")
    if len(fallback) > 20:
        print(f"  WARNING: ... and {len(fallback) - 20} more")
    return dict(replaced=replaced, fallback=fallback, games=len(cloud_games))


def restore_file(raw_path):
    """Put back the lineups each game had before the first replacement."""
    raw_path = Path(raw_path)
    backup_path = raw_path.parent / "lineup_backup" / raw_path.name
    if not backup_path.exists():
        print(f"{raw_path.name}: nothing to restore")
        return
    frame = pd.read_parquet(raw_path)
    saved = pd.read_parquet(backup_path)
    keys = [frame["game_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10), frame["event_num"]]
    where = pd.MultiIndex.from_frame(saved[["game_id", "event_num"]]).get_indexer(pd.MultiIndex.from_arrays(keys))
    hit = where >= 0
    for column in LINEUP_COLS:
        values = frame[column].copy()
        values[hit] = saved[column].iloc[where[hit]].astype(frame[column].dtype).to_numpy()
        frame[column] = values
    frame = frame.drop(columns=SOURCE_COL, errors="ignore")
    _write_atomic(frame, raw_path)
    backup_path.unlink()
    print(f"{raw_path.name}: restored {int(hit.sum())} rows")


def season_paths(raw_dir, start, end, season_type):
    years = [y if y > 100 else y + (1900 if y >= 90 else 2000) for y in (start, end)]
    suffixes = {"RS": [""], "PS": ["_PS"], "ALL": ["", "_PS"]}[season_type]
    return [raw_dir / f"NBA{year % 100:02d}{suffix}.parquet"
            for year in range(years[0], years[1] + 1) for suffix in suffixes]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("start", type=int)
    parser.add_argument("rest", nargs="*", help="[END] [RS|PS|ALL]")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--recheck-days", type=int, default=RECHECK_DAYS)
    parser.add_argument("--restore", action="store_true", help="put our own lineups back")
    args = parser.parse_args()
    season_type, end = "RS", args.start
    for value in args.rest:
        if value.upper() in ("RS", "PS", "ALL"):
            season_type = value.upper()
        else:
            end = int(value)
    for path in season_paths(args.raw_dir, args.start, end, season_type):
        if not path.exists():
            print(f"{path.name}: no raw file, skipped")
        elif args.restore:
            restore_file(path)
        else:
            apply_to_file(path, recheck_days=args.recheck_days)


if __name__ == "__main__":
    main()
