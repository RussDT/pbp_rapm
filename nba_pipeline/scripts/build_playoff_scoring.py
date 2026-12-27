#!/usr/bin/env python3
"""Playoff scoring impact and turnovers, adjusted for the defenses each player faced.

Regular-season rows come from the published impact release (one JSON per
season) and are never recalculated here.  Playoff rows use the same formula,
with everything the regular season sets held fixed: league TS%, turnover
break-evens, lane centres and lane point prices.  Nothing is centred on the
playoff field, so a playoff row reads on the regular-season scale.

Opponent adjustment, all measured from play-by-play:

* each team's defense is its regular-season TS% allowed, scoring turnovers
  forced and bad passes forced, solved together with every offense it faced;
* each player's opponents are averaged over his own attempts (TS%) or
  possessions (turnovers), game by game;
* the average is multiplied by ``CARRYOVER``, the share of a regular-season
  defensive edge that shows up in playoff games (``--fit-carryover``).

The league-wide playoff drop in shooting is not removed: it is not about which
opponent a player drew.  See docs/PLAYOFF_SCORING.md.
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import build_historical_scoring_security as scoring_board
import build_nba_rztov_box_backcast as box
import scoring_season as seasons
from build_rztov_explorer import norm_name

FIRST_SEASON = 1997
# Points of TS% or share of turnovers kept in the playoffs, 1997-2026 pooled.
CARRYOVER = {"ts": 0.66, "sc": 0.73, "bp": 0.56}
# Playoff role before 2014, when no playoff play types are tracked: the regular-season
# role, a level change, and this share of how far his shot mix moved. Fit on 2014-2026,
# where it misses the tracked role by 0.80 points against 0.88 for the role left alone.
ROLE_LEVEL, ROLE_SHIFT = -0.21, 0.46
REGULAR, PLAYOFFS = "002", "004"
SV_INTERCEPT, SV_SLOPE = scoring_board.VALUE_FIT_INTERCEPT, scoring_board.VALUE_FIT_SLOPE
SV_BASELINE = scoring_board.VALUE_BASELINE
LINEUP = [f"{side}{i}" for side in "OD" for i in range(1, 6)]
LANES = ("sc", "bp")
# The 2002 playoff archive lists every Charlotte event twice, the second time
# under the later New Orleans team id, which also breaks up its possessions.
CHARLOTTE_2002, NEW_ORLEANS_ID = 1610612766, 1610612740
# NBA team ids run in this order from 1610612737.
TEAM_CODES = (
    "ATL BOS CLE NOP CHI DAL DEN GSW HOU LAC LAL MIA MIL MIN BKN NYK ORL IND PHI PHX "
    "POR SAC SAS OKC TOR UTA MEM WAS DET CHA"
).split()
TRACKING_NAMES = {"enes kanter": "enes freedom", "juan hernangomez": "juancho hernangomez"}


def game_id(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)


def valid_ids(values: pd.Series) -> pd.Series:
    ids = pd.to_numeric(values, errors="coerce")
    return ids.where(ids.gt(0) & ids.lt(1_000_000_000)).astype("Int64")


def read_games(root: Path, season: int, playoffs: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw events and resolved possessions for one season's games of one type."""
    suffix = f"{season % 100:02d}" + ("_PS" if playoffs else "")
    columns = [
        "game_id", "event_num", "event_type", "period", "time_quarter",
        "minute_remaining_quarter", "seconds_remaining_quarter",
        "player1_id", "player1_name", "player2_id", "player1_team_id",
        "home_description", "neutral_description", "visitor_description",
        *[f"{side}_player{i}" for side in ("home", "away") for i in range(1, 6)],
    ]
    raw = pd.read_parquet(root / "raw_data" / f"NBA{suffix}.parquet", columns=columns)
    raw = raw.drop_duplicates()
    possessions = pd.read_parquet(
        root / "processed" / f"RAPM{suffix}.parquet", columns=["game_id", *LINEUP]
    )
    prefix = PLAYOFFS if playoffs else REGULAR
    for frame in (raw, possessions):
        frame["game_id"] = game_id(frame["game_id"])
    raw = raw[raw["game_id"].str.startswith(prefix)]
    possessions = possessions[possessions["game_id"].str.startswith(prefix)]
    if playoffs and season == 2002:
        raw = raw[pd.to_numeric(raw["player1_team_id"], errors="coerce").ne(NEW_ORLEANS_ID)]
    return raw.reset_index(drop=True), possessions.reset_index(drop=True)


def player_games(raw: pd.DataFrame, possessions: pd.DataFrame) -> pd.DataFrame:
    """One row per player-game: box counts, possessions, own team, opponent, home."""
    text = box._descriptions(raw)
    event = pd.to_numeric(raw["event_type"], errors="coerce")
    player = valid_ids(raw["player1_id"])
    ok = player.notna()
    three = text.str.contains(box.THREE_RE, na=False)
    free = event.eq(3)
    turnover = event.eq(5) & ~text.str.contains(box.NO_TURNOVER_RE, na=False)
    bad_pass = turnover & text.str.contains(box.BADPASS_RE, na=False)
    points = event.eq(1) * (2 + three.astype(int)) + (
        free & ~text.str.contains("MISS", case=False, na=False)
    )
    events = pd.DataFrame(
        {
            "game_id": raw["game_id"],
            "player_id": player,
            "tsa": event.isin([1, 2]) + 0.44 * free,
            "pts": points.astype(float),
            "bp": bad_pass.astype(float),
            "sc": (turnover & ~bad_pass).astype(float),
            "team": pd.to_numeric(raw["player1_team_id"], errors="coerce").astype("float64"),
        }
    )[ok]
    keys = ["game_id", "player_id"]
    counts = events.groupby(keys)[["tsa", "pts", "sc", "bp"]].sum()
    offense = possessions.melt(
        id_vars="game_id", value_vars=LINEUP[:5], value_name="player_id"
    )
    offense["player_id"] = valid_ids(offense["player_id"])
    games = counts.join(
        offense.dropna(subset=["player_id"]).groupby(keys).size().rename("poss"), how="outer"
    ).fillna(0.0)
    named = events[events["team"].gt(1_610_000_000)]
    own = (
        named.groupby([*keys, "team"]).size().rename("n").reset_index()
        .sort_values("n").drop_duplicates(keys, keep="last").set_index(keys)["team"]
    )
    games["team"] = own
    games = games.reset_index()
    # A player with no recorded event keeps the team he had in his other games.
    usual = games.dropna(subset=["team"]).groupby("player_id")["team"].agg(
        lambda teams: teams.value_counts().index[0]
    )
    pairs = {
        game: tuple(teams.value_counts().index[:2])
        for game, teams in games.dropna(subset=["team"]).groupby("game_id")["team"]
    }
    games["team"] = games["team"].fillna(games["player_id"].map(usual))
    games["opponent"] = [
        next((t for t in pairs.get(game, ()) if t != team), np.nan)
        if team in pairs.get(game, ()) else np.nan
        for game, team in zip(games["game_id"], games["team"])
    ]
    home = raw.melt(
        id_vars="game_id", value_vars=[f"home_player{i}" for i in range(1, 6)],
        value_name="player_id",
    )
    home["player_id"] = valid_ids(home["player_id"])
    at_home = set(home.dropna()[keys].drop_duplicates().itertuples(index=False, name=None))
    games["home"] = [key in at_home for key in zip(games["game_id"], games["player_id"])]
    return games


def putbacks(raw: pd.DataFrame) -> pd.Series:
    """Shots straight off the shooter's own rebound, which tracking lists as self-created."""
    rows = raw.assign(
        clock=60 * pd.to_numeric(raw["minute_remaining_quarter"], errors="coerce").fillna(0)
        + pd.to_numeric(raw["seconds_remaining_quarter"], errors="coerce").fillna(0),
        event=pd.to_numeric(raw["event_type"], errors="coerce"),
        order=pd.to_numeric(raw["event_num"], errors="coerce").fillna(0),
        player_id=valid_ids(raw["player1_id"]),
    ).sort_values(["game_id", "period", "clock", "order"], ascending=[True, True, False, True])
    before = rows[["game_id", "period", "player_id", "event"]].shift()
    hit = rows["event"].isin([1, 2]) & before["event"].eq(4)
    for column in ("game_id", "period", "player_id"):
        hit &= rows[column].eq(before[column]).fillna(False).astype(bool)
    return rows[hit].groupby("player_id").size()


def team_defenses(games: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Schedule-adjusted defense per team: TS% allowed and turnovers forced vs league.

    One weighted least-squares fit per number on team-games, with a term for
    each offense, each defense and home court.  Defense terms average zero.
    """
    rows = games.dropna(subset=["opponent"]).copy()
    rows["home_poss"] = rows["home"] * rows["poss"]
    rows = rows.groupby(["game_id", "team", "opponent"], as_index=False)[
        ["tsa", "pts", "sc", "bp", "poss", "home_poss"]
    ].sum()
    rows["poss"] /= 5.0
    rows = rows[rows["poss"].gt(0) & rows["tsa"].gt(0)]
    teams = sorted(set(rows["team"]) | set(rows["opponent"]))
    at = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    design = np.zeros((len(rows), 2 * n + 2))
    line = np.arange(len(rows))
    design[line, rows["team"].map(at)] = 1
    design[line, n + rows["opponent"].map(at)] = 1
    design[:, -2] = np.where(rows["home_poss"].gt(rows["poss"] * 2.5), 0.5, -0.5)
    design[:, -1] = 1
    league = {
        "ts": 50 * rows["pts"].sum() / rows["tsa"].sum(),
        **{lane: 100 * rows[lane].sum() / rows["poss"].sum() for lane in LANES},
    }
    out = pd.DataFrame({"opponent": teams})
    for name, count, weight in (
        ("ts", 50 * rows["pts"], rows["tsa"]),
        *((lane, 100 * rows[lane], rows["poss"]) for lane in LANES),
    ):
        w = weight.to_numpy(float)
        gram = design.T @ (design * w[:, None])
        # Offense and defense are only defined up to a constant, so pin the scale.
        gram[np.arange(2 * n), np.arange(2 * n)] += 1e-3 * w.mean()
        solved = np.linalg.solve(gram, design.T @ count.to_numpy(float))[n : 2 * n]
        out[f"d_{name}"] = solved - solved.mean()
    return out, league


def opponents_faced(games: pd.DataFrame, defenses: pd.DataFrame, league: dict) -> pd.DataFrame:
    """Average opponent per player, before carryover.

    ``opp_ts`` is in points of TS% (positive = softer than average).  ``opp_sc``
    and ``opp_bp`` are shares of the league turnover rate (positive = forces more).
    """
    rows = games.merge(defenses, on="opponent", how="left")
    rows["opp_ts"] = rows["d_ts"]
    for lane in LANES:
        rows[f"opp_{lane}"] = rows[f"d_{lane}"] / league[lane]
    parts = []
    for name, weight in (("ts", "tsa"), ("sc", "poss"), ("bp", "poss")):
        known = rows[f"opp_{name}"].notna()
        w = rows[weight].where(known, 0.0)
        total = (rows[f"opp_{name}"].fillna(0.0) * w).groupby(rows["player_id"]).sum()
        parts.append((total / w.groupby(rows["player_id"]).sum().replace(0, np.nan)).rename(f"opp_{name}"))
    return pd.concat(parts, axis=1)


def season_rows(job: tuple[Path, int]) -> dict[str, Any]:
    """Everything one season's playoffs need from play-by-play."""
    root, season = job
    regular = player_games(*read_games(root, season, False))
    defenses, league = team_defenses(regular)
    raw, possessions = read_games(root, season, True)
    games = player_games(raw, possessions)
    features, _ = box.build_season_features_from_frames(raw, possessions, season)
    totals = games.groupby("player_id").agg(
        pts=("pts", "sum"), games=("game_id", lambda g: g[games.loc[g.index, "poss"].gt(0)].nunique()),
        team=("team", "last"),
    )
    features = features.merge(totals, on="player_id", how="left").merge(
        opponents_faced(games, defenses, league), on="player_id", how="left"
    )
    features["putbacks"] = features["player_id"].map(putbacks(raw)).fillna(0.0)
    is_three = raw["home_description"].fillna("").astype(str).str.cat(
        raw["visitor_description"].fillna("").astype(str), sep=" "
    ).str.contains(box.THREE_RE)
    shots = pd.DataFrame(
        {
            "player_id": valid_ids(raw["player1_id"]),
            "category": scoring_board.classify_pbp_shots(raw, is_three),
        }
    )[pd.to_numeric(raw["event_type"], errors="coerce").isin([1, 2])]
    mix = pd.crosstab(shots["player_id"], shots["category"], normalize="index")
    for category in scoring_board.PBP_CATEGORIES:
        features[f"share_{category.lower()}"] = features["player_id"].map(
            mix.get(category, pd.Series(dtype=float))
        ).fillna(0.0).where(features["fga"].gt(0))
    base = regular.groupby("player_id")[["tsa", "pts", "sc", "bp", "poss"]].sum()
    panel = games.merge(defenses, on="opponent").merge(
        base.add_prefix("season_"), on="player_id"
    ).assign(season=season, **{f"league_{k}": v for k, v in league.items()})
    return {"rows": features, "panel": panel, "defenses": defenses.assign(season=season, **league)}


def fit_carryover(panel: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Regress playoff games on the opponent's regular-season defense.

    Each player is compared with his own regular season.  Errors are clustered
    by series.  The intercept is the general playoff change, reported only.
    """
    out = {}
    for name in CARRYOVER:
        if name == "ts":
            rows = panel[panel["season_tsa"].gt(200) & panel["tsa"].gt(0)]
            y = 50 * (rows["pts"] / rows["tsa"] - rows["season_pts"] / rows["season_tsa"])
            weight, x = rows["tsa"], rows["d_ts"]
        else:
            rows = panel[panel["season_poss"].gt(1000) & panel["poss"].gt(0)]
            rows = rows[rows[f"season_{name}"].gt(0)]
            weight = rows["poss"] * rows[f"season_{name}"] / rows["season_poss"]
            y, x = rows[name] / weight - 1, rows[f"d_{name}"] / rows[f"league_{name}"]
        design = np.column_stack([np.ones(len(rows)), x, np.where(rows["home"], 0.5, -0.5)])
        w = weight.to_numpy(float)[:, None]
        inverse = np.linalg.inv(design.T @ (design * w))
        beta = inverse @ (design.T @ (w[:, 0] * y.to_numpy(float)))
        scores = pd.DataFrame(design * w * (y.to_numpy(float) - design @ beta)[:, None])
        series = scores.groupby(
            [rows["season"].to_numpy(), rows["team"].to_numpy(), rows["opponent"].to_numpy()]
        ).sum().to_numpy()
        error = np.sqrt(np.diag(inverse @ series.T @ series @ inverse))
        out[name] = {
            "slope": float(beta[1]), "slope_se": float(error[1]),
            "playoff_change": float(beta[0]), "rows": int(len(rows)),
        }
    return out


def load_release(folder: Path, last_season: int) -> pd.DataFrame:
    """Published regular-season scoring rows, one JSON per season."""
    parts = []
    for season in range(FIRST_SEASON, last_season + 1):
        league = json.loads((folder / f"{season}.json").read_text())
        if league["season"] != season:
            raise ValueError(f"{season}.json holds season {league['season']}")
        parts.append(
            pd.DataFrame(
                [
                    {"player_id": r["player_id"], "name": r["player_name"], "season": season, **r["scoring"]}
                    for r in league["rows"] if r["scoring"]["off_poss"] is not None
                ]
            )
        )
    return pd.concat(parts, ignore_index=True)


def recover_break_evens(release: pd.DataFrame) -> pd.DataFrame:
    """Read each season's turnover break-evens and centres back out of its rows.

    Allowances are exactly linear in workload inside a season, so least squares
    returns the published parameters; a poor fit means the release changed shape.
    """
    out = []
    for season, rows in release.groupby("season"):
        source = rows["turnover_source"].mode()[0]
        rows = rows[rows["turnover_source"].eq(source)]
        # Bad passes and scoring turnovers are published only as gaps from the
        # allowance, so the lanes are split with the play-by-play counts.
        for lane, columns in (("sc", ["self_created", "assisted"]), ("bp", ["potential_ast"])):
            design = np.column_stack([np.ones(len(rows)), rows[columns]])
            target = rows[f"count_{lane}"] - rows[f"{lane}_excess"]
            beta, *_ = np.linalg.lstsq(design, target, rcond=None)
            # Possession counts differ by a few in modern rows, so judge the typical row.
            gap = float(np.median(np.abs(target - design @ beta)))
            if gap > 0.02:
                raise ValueError(f"{season} {lane} allowance is not linear in workload ({gap:.3f})")
            out.append(
                {"season": season, "lane": lane, "centre": beta[0],
                 **dict(zip(["be_first", "be_second"], [*beta[1:], np.nan]))}
            )
    return pd.DataFrame(out).set_index(["season", "lane"])


def workload_models(features: pd.DataFrame, ledger: Path) -> dict[str, Any]:
    """The box-score workload estimators, refit on the frozen 2014-2026 labels."""
    panel = box.build_training_panel(features, ledger, seasons.FROZEN_FIT_SEASON)
    models = {}
    for target, lower, upper in (("assist_opp_share", 0.0, 1.0), ("potential_assists100", 0.0, None)):
        model, family, *_ = box.select_model_family(
            panel, target, box.FEATURE_FAMILIES[target], lower, upper
        )
        models[target] = (model, box.FEATURE_FAMILIES[target][family])
    return models


def predict_workload(models: dict[str, Any], rows: pd.DataFrame) -> pd.DataFrame:
    share, passes = (models[t][0].predict(rows[models[t][1]]) for t in models)
    return pd.DataFrame({"share": np.clip(share, 0, 1), "passes": np.maximum(passes, 0)}, index=rows.index)


def tracked_playoff_workloads(folder: Path) -> pd.DataFrame:
    """Observed playoff shot creation and potential assists, keyed by name and season."""
    def read(file: str, actor: str, columns: dict[str, str]) -> pd.DataFrame:
        frame = pd.read_csv(folder / file)
        frame = frame[frame["Season"].str.match(r"\d{4}-\d{2}")]
        out = frame.rename(columns=columns)[list(columns.values())].copy()
        out["season"] = frame["Season"].str[:4].astype(int) + 1
        out["key"] = frame[actor].map(norm_name)
        return out.drop_duplicates(["season", "key"], keep=False)

    self_made = read("shot_selfcreated_ps.csv", "Shooter", {"Shots Attempted": "self_n"})
    assisted = read("shot_assisted_ps.csv", "Shooter", {"Shots Attempted": "assisted_n"})
    passes = read("pass_ps.csv", "Passer", {"Potential Assists Per 100 Possessions": "tracked_passes"})
    return self_made.merge(assisted, on=["season", "key"], how="outer").merge(
        passes, on=["season", "key"], how="outer"
    )


def role_estimator(proxy: pd.DataFrame, observed: pd.DataFrame):
    """The frozen shot-mix role estimate, as a function of the six shot shares."""
    proxy = proxy.copy()
    fitted, _, receipt = scoring_board.calibrate_role_proxy(
        proxy, observed[observed["year"].between(scoring_board.ANCHOR_FIRST, scoring_board.ANCHOR_LAST)]
    )
    signs = scoring_board.MONOTONIC_ROLE_SIGNS
    design = np.column_stack(
        [fitted[list(signs)].to_numpy(float), pd.get_dummies(fitted["feature_season"]).to_numpy(float)]
    )
    beta, *_ = np.linalg.lstsq(design, fitted["estimated_role"].to_numpy(float), rcond=None)
    if np.abs(design @ beta - fitted["estimated_role"]).max() > 1e-6:
        raise ValueError("Role estimate is not linear in the shot mix")
    offsets = dict(zip(sorted(fitted["feature_season"].unique()), beta[len(signs):]))
    lookup = fitted.set_index(["feature_season", "player_id"])["estimated_role"]

    def estimate(rows: pd.DataFrame) -> pd.Series:
        return rows[list(signs)].astype(float) @ beta[: len(signs)] + rows["season"].map(offsets)

    return estimate, lookup, receipt


def price_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Apply the published formula. Expects workloads, counts, allowances and prices."""
    out = rows.copy()
    out["zts"] = out["rts"] + out["role"]
    out["sv"] = SV_INTERCEPT + SV_SLOPE * 2 * out["tsa100"] * (out["zts"] - SV_BASELINE) / 100
    for lane in LANES:
        out[f"{lane}_excess"] = out[f"count_{lane}"] - out[f"{lane}_allow"]
        out[f"{lane}_value"] = -out[f"{lane}_excess"] * out[f"{lane}_price"]
    out["actual"] = out["count_sc"] + out["count_bp"]
    out["allowance"] = out["sc_allow"] + out["bp_allow"]
    out["plays"] = out["self_created"] + out["assisted"] + out["potential_ast"] + out["actual"]
    out["rztov"] = 100 * (out["sc_excess"] + out["bp_excess"]) / out["plays"].clip(lower=1)
    out["impact"] = out["sv"] + out["sc_value"]
    out["security"] = out["impact"] + out["bp_value"]
    return out


FIELDS = [
    "off_poss", "actual", "self_created", "assisted", "potential_ast", "allowance", "plays",
    "rztov", "sc_price", "bp_price", "sc_excess", "bp_excess", "sc_value", "bp_value", "rts",
    "role", "zts", "tsa100", "sv", "impact", "security",
]
# What the adjustment changes. The unadjusted value sits beside each.
ADJUSTED = ["allowance", "rztov", "sc_excess", "bp_excess", "sc_value", "bp_value", "rts", "zts", "sv", "impact", "security"]


def build(args: argparse.Namespace) -> dict[str, Any]:
    root, span = args.pipeline_dir, range(FIRST_SEASON, args.last_season + 1)
    with Pool(args.workers) as pool:
        parts = pool.map(season_rows, [(root, season) for season in span], chunksize=1)
    return assemble(args, parts)


def assemble(args: argparse.Namespace, parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Turn the per-season play-by-play parts into priced playoff rows."""
    last = args.last_season
    carryover = fit_carryover(pd.concat([p["panel"] for p in parts], ignore_index=True))
    rows = pd.concat([p["rows"] for p in parts], ignore_index=True)
    rows["player_id"] = rows["player_id"].astype("int64")

    features = pd.read_parquet(args.box_features)
    features = features[features["season"].le(last)]
    release = load_release(args.release_dir, last)
    counts = features[["player_id", "season", "turnovers100", "badpass_tov100"]]
    release = release.merge(counts, on=["player_id", "season"], how="left", validate="one_to_one")
    release["count_bp"] = release["badpass_tov100"]
    release["count_sc"] = release["turnovers100"] - release["badpass_tov100"]
    if release["count_sc"].isna().any():
        raise ValueError("A published season has no play-by-play counts")
    even = recover_break_evens(release)

    merged = pd.read_csv(
        args.merged_playoffs, low_memory=False,
        usecols=["nba_id", "year", "PLAYER", "OffPoss", "playtype_diff", "TSA100", "TS_pct"],
    ).rename(columns={"nba_id": "player_id", "year": "season", "OffPoss": "listed_poss"})
    merged = merged.dropna(subset=["player_id", "season"]).astype({"player_id": "int64", "season": "int64"})
    rows = rows.merge(merged, on=["player_id", "season"], how="left", validate="one_to_one")

    # 2002 Charlotte: counts are repaired above, possessions come from the box panel.
    broken = rows["season"].eq(2002) & rows["team"].eq(CHARLOTTE_2002)
    scale = (rows["off_poss"] / rows["listed_poss"]).where(broken & rows["listed_poss"].gt(0), 1.0)
    per100 = [c for c in rows if c.endswith("100")] + ["usage_proxy"]
    rows[per100] = rows[per100].mul(scale, axis=0)
    rows["off_poss"] = rows["off_poss"] / scale

    # Workloads: box estimate, moved by the player's own regular-season miss.
    models = workload_models(features, args.rztov_ledger)
    regular = release.merge(
        features, on=["player_id", "season"], suffixes=("_published", ""), validate="one_to_one"
    )
    guess = predict_workload(models, regular)
    regular["share_miss"] = regular["assisted"] / (regular["assisted"] + regular["self_created"]) - guess["share"]
    regular["passes_miss"] = regular["potential_ast"] - guess["passes"]
    regular["regular_role"] = regular["role"]
    rows = rows.merge(
        regular[["player_id", "season", "share_miss", "passes_miss", "regular_role"]],
        on=["player_id", "season"], how="left", validate="one_to_one",
    )
    guess = predict_workload(models, rows)
    rows["share"] = (guess["share"] + rows["share_miss"].fillna(0)).clip(0, 1)
    rows["passes"] = (guess["passes"] + rows["passes_miss"].fillna(0)).clip(lower=0)

    # A career name beats the archive's surname.
    names = release.sort_values("season").groupby("player_id")["name"].last()
    listed = merged.dropna(subset=["PLAYER"]).sort_values("season").groupby("player_id")["PLAYER"].last()
    historical = pd.read_csv(args.historical_names)
    id_column = "nba_id" if "nba_id" in historical else historical.columns[0]
    name_column = next(c for c in historical if "name" in c.lower())
    old = historical.dropna(subset=[id_column]).groupby(id_column)[name_column].last()
    ids = rows["player_id"]
    rows["name"] = ids.map(names).fillna(ids.map(listed)).fillna(ids.map(old)).fillna(rows["player_name"])

    tracked = tracked_playoff_workloads(args.tracking_dir)
    key = rows["name"].map(norm_name).replace(TRACKING_NAMES)
    key = key.where(~(key.eq("kenyon martin") & rows["season"].ge(2020)), "kj martin")
    rows = rows.assign(key=key).merge(tracked, on=["season", "key"], how="left")
    rows["estimated_share"], rows["estimated_passes"] = rows["share"], rows["passes"]
    shots = rows["self_n"].fillna(0) + rows["assisted_n"].fillna(0)
    # A tracked line has to account for the player's shots before it replaces the estimate.
    seen = rows["tracked_passes"].notna() & shots.ge(0.8 * rows["fga"]) & rows["fga"].gt(0)
    # As on the regular-season board, a putback is charged to the assisted bucket.
    moved = np.minimum(rows["putbacks"], rows["self_n"].fillna(0))
    rows["tracked_share"] = ((rows["assisted_n"].fillna(0) + moved) / shots.where(shots.gt(0))).where(seen)
    rows.loc[seen, "share"] = rows.loc[seen, "tracked_share"]
    rows.loc[seen, "passes"] = rows.loc[seen, "tracked_passes"]
    rows["turnover_source"] = np.where(seen, "observed", "box_estimated")
    volume = 100 * rows["pbp_tsa"] / rows["off_poss"]
    rows["assisted"] = volume * rows["share"]
    rows["self_created"] = volume - rows["assisted"]
    rows["potential_ast"] = rows["passes"]

    # Role: tracked play types from 2014; before that the regular-season role plus
    # how far his playoff shot mix moved.
    estimate, regular_estimate, role_receipt = role_estimator(
        pd.read_parquet(args.role_proxy).query("feature_season <= @last"), pd.read_csv(args.observed_role)
    )
    mix_role = estimate(rows)
    at_regular = pd.Series(
        regular_estimate.reindex(pd.MultiIndex.from_frame(rows[["season", "player_id"]])).to_numpy(),
        index=rows.index,
    )
    def around_season_mean(values: pd.Series) -> pd.Series:
        weight = rows["fga"].where(values.notna(), 0.0)
        by = rows["season"]
        return values - by.map((values.fillna(0) * weight).groupby(by).sum() / weight.groupby(by).sum())

    rows["estimated_role"] = (
        rows["regular_role"] + ROLE_LEVEL + ROLE_SHIFT * around_season_mean(mix_role - at_regular)
    ).fillna(around_season_mean(mix_role))
    rows["role"] = rows["playtype_diff"].fillna(rows["estimated_role"])
    rows["role_source"] = np.where(rows["playtype_diff"].notna(), "observed", "estimated")

    # Shot volume and league TS% exactly as the regular-season board used them: the
    # box panel's true shooting chances from 2001, play-by-play with 0.44 before.
    first_listed = int(merged["season"].min())
    listed_regular = pd.read_csv(
        args.merged_regular, low_memory=False, usecols=["nba_id", "year", "TS_pct"]
    ).rename(columns={"nba_id": "player_id", "year": "season"})
    both = release.merge(listed_regular, on=["player_id", "season"])
    league_ts = (100 * both["TS_pct"] - both["rts"]).groupby(both["season"]).median()
    spread = (100 * both["TS_pct"] - both["rts"]).groupby(both["season"]).std().max()
    if spread > 1e-3:
        raise ValueError("Published rTS is not measured from one league TS% per season")
    pbp_ts = pd.concat([p["defenses"].iloc[:1] for p in parts]).set_index("season")["ts"]
    league_ts = league_ts.combine_first(pbp_ts[pbp_ts.index < first_listed])
    shooting = 50 * rows["pts"] / (rows["tsa100"] * rows["off_poss"] / 100)
    use_listed = rows["TS_pct"].notna() & rows["TSA100"].notna()
    rows["tsa100"] = rows["TSA100"].where(use_listed, rows["tsa100"])
    rows["rts"] = (100 * rows["TS_pct"]).where(use_listed, shooting) - rows["season"].map(league_ts)
    rows["count_bp"] = rows["badpass_tov100"]
    rows["count_sc"] = rows["turnovers100"] - rows["badpass_tov100"]
    prices = release.groupby("season")[["sc_price", "bp_price"]].median()
    for lane in LANES:
        rows[f"{lane}_price"] = rows["season"].map(prices[f"{lane}_price"])
    line = lambda lane: even.xs(lane, level="lane").reindex(rows["season"]).reset_index(drop=True)
    sc, bp = line("sc"), line("bp")
    rows = rows.reset_index(drop=True)
    rows["sc_allow"] = sc["centre"] + sc["be_first"] * rows["self_created"] + sc["be_second"] * rows["assisted"]
    rows["bp_allow"] = bp["centre"] + bp["be_first"] * rows["potential_ast"]

    raw = price_rows(rows)
    faced = rows.copy()
    for name in CARRYOVER:
        faced[f"adjust_{name}"] = CARRYOVER[name] * faced[f"opp_{name}"].fillna(0.0)
    faced["rts"] -= faced["adjust_ts"]
    for lane in LANES:
        faced[f"{lane}_allow"] *= 1 + faced[f"adjust_{lane}"]
    adjusted = price_rows(faced)
    for field in ADJUSTED:
        adjusted[f"raw_{field}"] = raw[field]
    return {
        "rows": adjusted.sort_values(["season", "player_id"]).reset_index(drop=True),
        "release": release,
        "carryover": carryover,
        "defenses": pd.concat([p["defenses"] for p in parts], ignore_index=True),
        "role_receipt": role_receipt,
        "break_evens": even,
    }


def team_code(team: float, season: int) -> str | None:
    """Today's code for the franchise, except the first Charlotte Hornets (now NOP) as CHH."""
    if not np.isfinite(team):
        return None
    code = TEAM_CODES[int(team) - 1610612737]
    return "CHH" if code == "CHA" and season <= 2002 else code


def payload(result: dict[str, Any], last_season: int) -> dict[str, Any]:
    """The compact file the API reads: column names once, then one array per player-season."""
    columns = [
        "season", "player_id", "name", "team", "games", *FIELDS,
        *[f"raw_{field}" for field in ADJUSTED],
        "adjust_ts", "adjust_sc", "adjust_bp", "turnover_source", "role_source",
    ]
    rows = result["rows"]
    rows = rows[rows["off_poss"].gt(0) & rows["fga"].gt(0)]
    rows = rows.assign(
        team=[team_code(team, season) for team, season in zip(rows["team"], rows["season"])]
    )
    table = []
    for record in rows[columns].itertuples(index=False, name=None):
        table.append(
            [
                None if isinstance(value, float) and not np.isfinite(value)
                else round(value, 4) if isinstance(value, float)
                else value.item() if hasattr(value, "item") else value
                for value in record
            ]
        )
    return {
        "schema": 1, "first_season": FIRST_SEASON, "last_season": last_season,
        "carryover": CARRYOVER, "columns": columns, "rows": table,
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    daily = root / "results" / "scoring_rztov_daily" / "2027" / "current"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--release-dir", type=Path, required=True,
                        help="Folder of <season>.json from /v1/nba/impact?season=<season>")
    parser.add_argument("--tracking-dir", type=Path, required=True,
                        help="Folder with the playoff shot-creation and passing files")
    parser.add_argument("--merged-playoffs", type=Path, required=True, help="merged_ps_full.csv.gz")
    parser.add_argument("--merged-regular", type=Path, required=True, help="merged_rs_full.csv.gz")
    parser.add_argument("--last-season", type=int, default=seasons.FROZEN_FIT_SEASON)
    parser.add_argument("--pipeline-dir", type=Path, default=root)
    parser.add_argument("--box-features", type=Path, default=daily / "box_backcast" / "all_era_box_features_1997_2027.parquet")
    parser.add_argument("--rztov-ledger", type=Path, default=daily / "explorer" / "rztov_seasons_2014_2027.csv")
    parser.add_argument("--role-proxy", type=Path, default=daily / "scoring" / "pbp_role_proxy_1997_2027.parquet")
    parser.add_argument("--observed-role", type=Path, default=daily / "scoring" / "databallr_synergy_zts_2006_2027.csv")
    parser.add_argument("--historical-names", type=Path, default=root / "external" / "bref_ft_pct_1997_2000.csv")
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "playoff_scoring")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = build(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result["rows"].to_parquet(args.output_dir / "playoff_scoring_full.parquet", index=False)
    result["defenses"].to_csv(args.output_dir / "team_defenses.csv", index=False)
    (args.output_dir / "playoff-scoring.json").write_text(
        json.dumps(payload(result, args.last_season), separators=(",", ":"), ensure_ascii=False)
    )
    (args.output_dir / "manifest.json").write_text(
        json.dumps({"carryover_used": CARRYOVER, "carryover_fit": result["carryover"],
                    "role": {k: v for k, v in result["role_receipt"].items() if "loso" in k}}, indent=2)
    )
    print(json.dumps(result["carryover"], indent=2))
    print(f"{len(result['rows'])} playoff player-seasons, 1997-{args.last_season}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
