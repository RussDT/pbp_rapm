"""Build a private, offline scoring input pair for a V3 subtype-as-description game.

This never updates the source season, fetches a game, or publishes a board.
The normal scoring builder must still validate the entire corrected season.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PIPELINE = Path(__file__).resolve().parents[2]
SIDES = {"h": "home_description", "v": "visitor_description", "": "neutral_description"}
EVENTS = {
    "Made Shot": 1,
    "Missed Shot": 2,
    "Free Throw": 3,
    "Rebound": 4,
    "Turnover": 5,
    "Foul": 6,
    "Violation": 7,
    "Substitution": 8,
    "Timeout": 9,
    "Jump Ball": 10,
    "Instant Replay": 0,
    "Heave": 0,
}
TARGETS = ["Net_Diff", "Off_Diff", "Def_Diff"]


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def game_slice(frame, game_id):
    indices = np.flatnonzero(frame["game_id"].astype("int64").eq(int(game_id)))
    check(
        len(indices) > 0 and indices[-1] - indices[0] + 1 == len(indices),
        "Expected one contiguous block for the game",
    )
    return slice(int(indices[0]), int(indices[-1]) + 1)


def check_lineups(frame, sides):
    cols = [f"{s}{n}" for s in sides for n in range(1, 6)]
    values = frame[cols]
    check(
        not values.isna().any().any()
        and values.gt(0).all().all()
        and values.lt(1_000_000_000).all().all()
        and values.nunique(axis=1).eq(10).all(),
        "Incomplete or overlapping lineups",
    )


def recover_descriptions(original, game):
    """Join by actionNumber and named JSON fields, independent of key order."""
    check_lineups(original, ("home_player", "away_player"))
    primary, extra = {}, {}
    for a in game["actions"]:
        number = a["actionNumber"]
        group = primary if a["actionType"] else extra
        check(
            number not in group
            and a["location"] in SIDES
            and isinstance(a["description"], str)
            and a["description"].strip(),
            f"Invalid or duplicate official action {number}",
        )
        group[number] = a
    check(
        original.event_num.is_unique
        and set(original.event_num) == set(primary)
        and extra.keys() <= primary.keys(),
        "Official and local action keys differ",
    )
    corrected = original.copy()
    rosters = {
        side: set(
            original[[f"{side}_player{i}" for i in range(1, 6)]].to_numpy().ravel()
        )
        for side in ("home", "away")
    }
    check(
        rosters["home"].isdisjoint(rosters["away"]),
        "Player changed teams within a game",
    )
    stats = {"makes": 0, "assists": 0, "three_fga": 0, "changed_rows": 0}
    assist_numbers = defaultdict(list)
    totals = {"h": 0, "v": 0}
    for row in original.itertuples():
        n = row.event_num
        a = primary[n]
        kind = a["actionType"]
        code = (
            {"start": 12, "end": 13}.get(a["subType"])
            if kind == "period"
            else EVENTS.get(kind)
        )
        clock = re.fullmatch(r"PT(\d+)M(\d+(?:\.\d+)?)S", a["clock"])
        check(clock is not None, f"Missing official clock at {n}")
        elapsed = min(a["period"], 4) * 720 + max(a["period"] - 4, 0) * 300
        elapsed -= int(clock[1]) * 60 + float(clock[2])
        check(
            code == row.event_type
            and row.period == a["period"]
            and abs(60 * row.minute_game - elapsed) < 1e-6
            and row.player1_id == a["personId"]
            and row.player1_team_id == a["teamId"]
            and (row.player1_name or "") == (a["playerName"] or ""),
            f"Official action identity differs at {n}",
        )
        for score, field in [
            (row.home_score, "scoreHome"),
            (row.away_score, "scoreAway"),
        ]:
            value = a[field]
            check(
                pd.isna(score) if value in ("", None) else score == int(value),
                f"Official scoreboard differs at {n}",
            )
        text = a["description"]
        side = a["location"]
        if code in (1, 2, 3):
            team = {"h": "home", "v": "away"}.get(side)
            check(
                team
                and a["personId"]
                in [getattr(row, f"{team}_player{i}") for i in range(1, 6)],
                f"Shot has no matching lineup at {n}",
            )
            made = bool(re.search(r"\bPTS\b", text, re.IGNORECASE))
            missed = bool(re.search(r"\bMISS\b", text, re.IGNORECASE))
            check(
                made != missed and (code == 3 or made == (code == 1)),
                f"Incomplete shot at {n}",
            )
            if code == 3:
                check("free throw" in text.lower(), f"Invalid free throw at {n}")
                totals[side] += int(made)
            else:
                three = bool(re.search(r"\b3PT\b", text, re.IGNORECASE))
                check(a["shotValue"] == 2 + int(three), f"Wrong shot value at {n}")
                tag = re.search(r"\(([^()]+)\s+(\d+)\s+AST\)", text, re.IGNORECASE)
                check(
                    len(re.findall(r"\bAST\b", text, re.IGNORECASE)) == int(bool(tag))
                    and (not tag or made),
                    f"Malformed assist at {n}",
                )
                stats["makes"] += int(made)
                stats["assists"] += int(bool(tag))
                if tag:
                    assist_numbers[side, tag[1]].append(int(tag[2]))
                stats["three_fga"] += int(three)
                totals[side] += a["shotValue"] if made else 0

        expected = {c: "" for c in SIDES.values()}
        expected[SIDES[side]] = text
        if n in extra:
            child = extra[n]
            token = {2: "BLOCK", 5: "STEAL"}.get(code)
            check(
                token
                and token in child["description"].upper()
                and child["period"] == a["period"]
                and child["clock"] == a["clock"]
                and child["location"] in ("h", "v")
                and child["location"] != side,
                f"Unmatched secondary action at {n}",
            )
            expected[SIDES[child["location"]]] = child["description"]
        old = {c: getattr(row, c) or "" for c in expected}
        if old != expected:
            check(
                old[SIDES[side]] == (a["subType"] or "")
                and all(not old[c] for c in old if c != SIDES[side]),
                f"Unexpected description change at {n}",
            )
            stats["changed_rows"] += 1
            for column, value in expected.items():
                corrected.at[row.Index, column] = value or None
    check(
        stats["makes"] and stats["assists"] and stats["three_fga"],
        "Missing official makes, assists or three-point attempts",
    )
    for numbers in assist_numbers.values():
        check(
            sorted(numbers) == list(range(1, len(numbers) + 1)),
            "Incomplete official assist sequence",
        )

    check(
        totals["h"] == original.home_score.dropna().iloc[-1]
        and totals["v"] == original.away_score.dropna().iloc[-1],
        "Game points do not reconcile",
    )
    stats.update(home_points=totals["h"], away_points=totals["v"])
    return corrected, stats


def free_throw_evidence(raw, processed, game_id, shooters):
    """Read the exact single-shooter FT prices from this processed season.

    Exclude the affected game, non-unique action keys, mixed scorers and
    anything other than an FT ending on an FT. No default or fitted rate.
    """
    if not shooters:
        return {}
    keys = ["game_id", "event_num"]
    events = raw[keys + ["event_type", "player1_id"]].copy()
    events["game_id"] = events.game_id.astype("int64")
    exclude = set(events.loc[events.duplicated(keys), "game_id"]) | {int(game_id)}
    events = events[~events.game_id.isin(exclude)]
    ends = processed[keys + TARGETS].copy()
    ends["game_id"] = ends.game_id.astype("int64")
    events = events.merge(ends, on=keys, how="left", validate="one_to_one", sort=False)
    terminal = events.Net_Diff.notna()
    events["possession"] = terminal.groupby(events.game_id).cumsum() - terminal.astype(
        int
    )
    group = ["game_id", "possession"]
    shot = events[events.event_type.isin([1, 3])].groupby(group)
    spans = shot.agg(
        player=("player1_id", "first"),
        players=("player1_id", "nunique"),
        first_type=("event_type", "min"),
        shots=("event_type", "size"),
    )
    spans = spans[
        (spans.players == 1) & (spans.first_type == 3) & spans.player.isin(shooters)
    ]
    ft = spans.join(
        events[terminal & events.event_type.eq(3)].set_index(group), how="inner"
    )
    rates = {}
    for pid in sorted(shooters):
        rows = ft[ft.player.eq(pid)]
        values = rows[TARGETS].to_numpy() / rows.shots.to_numpy()[:, None]
        check(len(rows) >= 2, f"Insufficient FT evidence for {pid}")
        rate = round(float(values[0, 0]), 3)
        check(
            0 <= rate <= 1 and np.allclose(values, rate, atol=1e-9, rtol=0),
            f"Inconsistent season FT evidence for {pid}",
        )
        rates[int(pid)] = {"rate": rate, "possessions": len(rows)}
    return rates


def replay(original, corrected, previous, rates, season, folder):
    """Run the existing RAPM processor offline, with its input lookups disabled."""
    sys.path.insert(0, str(PIPELINE / "scripts"))
    try:
        # common normally reads .env on import. This job has no remote dependencies.
        with patch("dotenv.load_dotenv", return_value=False):
            from build_nba_rztov_box_backcast import resolve_assister_ids
            from process_rapm_blocks import common, process_rapm
    finally:
        sys.path.pop(0)
    stats = pd.DataFrame(
        [
            {"PlayerID": pid, "FTPerc": proof["rate"], "ThreePerc": np.nan}
            for pid, proof in rates.items()
        ],
        columns=["PlayerID", "FTPerc", "ThreePerc"],
    )
    # Only the no-3P-luck-adjustment output is used. FTPerc must exist for all FT rows.
    label = f"{season - 1}-{season % 100:02d}"

    def run(frame, name, mode):
        path = folder / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        with (
            patch.object(
                process_rapm, "fetch_player_stats_supabase", return_value=stats
            ),
            patch.object(common, "load_game_dates", return_value=None),
        ):
            result = process_rapm.process_rapm_py(
                str(path), season, label, ft_value_mode=mode
            )[0]
        check(set(result) == set(previous), "RAPM processor schema changed")
        return result[previous.columns].astype(previous.dtypes).reset_index(drop=True)

    baseline = run(original, "baseline", "expected")
    pd.testing.assert_frame_equal(
        baseline, previous.reset_index(drop=True), check_exact=True
    )
    updated = run(corrected, "candidate", "expected")
    actual = run(corrected, "actual", "actual")
    check_lineups(updated, ("O", "D"))
    check(
        updated.drop(columns=TARGETS).equals(actual.drop(columns=TARGETS)),
        "FT mode changed possession identities",
    )
    final = (
        corrected.home_score.dropna().iloc[-1] + corrected.away_score.dropna().iloc[-1]
    )
    check(actual.Net_Diff.sum() == final, "RAPM replay missed official points")
    _, audit = resolve_assister_ids(corrected.reset_index(drop=True))
    check(audit["unmatched_tags"] == 0, "Unmatched official assist tag")
    return updated, audit


def repair(season, game_id, source, raw, processed, output_root, source_sha256=None):
    """Write to an empty private directory. The receipt is the completion marker."""
    check(
        2000 <= season < 2100
        and re.fullmatch(f"002{(season - 1) % 100:02d}" + r"\d{5}", game_id),
        "Expected an NBA regular-season ID for the requested ending year",
    )
    inputs = {"source": Path(source), "raw": Path(raw), "processed": Path(processed)}
    dest = Path(output_root).resolve()
    check(
        PIPELINE.parent not in dest.parents
        and dest != PIPELINE.parent
        and not Path(output_root).is_symlink(),
        "Use an external private output directory",
    )
    if not dest.exists():
        dest.mkdir(mode=0o700)
    check(
        dest.is_dir() and dest.stat().st_mode & 0o077 == 0 and not any(dest.iterdir()),
        "Expected an empty private output directory",
    )
    hashes = {key: sha(path) for key, path in inputs.items()}
    check(
        source_sha256 is None or hashes["source"] == source_sha256,
        "Source SHA-256 mismatch",
    )
    game = json.loads(inputs["source"].read_bytes())["game"]
    check(game["gameId"] == game_id, "Wrong official game")
    tables = {key: pq.read_table(inputs[key]) for key in ("raw", "processed")}
    events, possessions = (tables[key].to_pandas() for key in ("raw", "processed"))
    games = set(events.game_id.astype("int64"))
    check(
        games == set(possessions.game_id.astype("int64"))
        and all(str(n).zfill(10).startswith(game_id[:5]) for n in games)
        and possessions.Season.eq(season).all(),
        "Season census mismatch",
    )
    rows = game_slice(events, game_id)
    old = game_slice(possessions, game_id)
    original = events.iloc[rows].copy()
    previous = possessions.iloc[old].copy()
    corrected, counts = recover_descriptions(original, game)
    shooters = set(corrected.loc[corrected.event_type.eq(3), "player1_id"])
    rates = free_throw_evidence(events, possessions, game_id, shooters)
    names = {
        "raw": f"raw_data/NBA{season % 100:02d}.parquet",
        "processed": f"processed/RAPM{season % 100:02d}.parquet",
    }
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        updated, audit = replay(original, corrected, previous, rates, season, work)
        check(
            audit["assist_tags"] == counts["assists"], "Official assist count changed"
        )
        replacements = {"raw": (rows, corrected), "processed": (old, updated)}
        outputs = {}
        for key, (section, frame) in replacements.items():
            source_table = tables[key]
            out = work / names[key]
            out.parent.mkdir(mode=0o700)
            if counts["changed_rows"]:
                replacement = pa.Table.from_pandas(
                    frame, schema=source_table.schema, preserve_index=False
                )
                new_table = pa.concat_tables(
                    [
                        source_table.slice(0, section.start),
                        replacement,
                        source_table.slice(section.stop),
                    ]
                )
                pq.write_table(new_table, out)
            else:
                shutil.copyfile(inputs[key], out)
            saved = pq.read_table(out)
            check(
                saved.schema.equals(source_table.schema, check_metadata=True)
                and saved.slice(0, section.start).equals(
                    source_table.slice(0, section.start)
                )
                and saved.slice(section.start + len(frame)).equals(
                    source_table.slice(section.stop)
                ),
                f"Unexpected change outside target game in {key}",
            )
            pd.testing.assert_frame_equal(
                saved.slice(section.start, len(frame)).to_pandas(),
                frame.reset_index(drop=True),
                check_exact=True,
            )
            outputs[key] = sha(out)
        check(
            hashes == {key: sha(path) for key, path in inputs.items()},
            "Input changed during repair",
        )
        receipt = {
            "schema": 1,
            "status": "repaired" if counts["changed_rows"] else "unchanged",
            "season": season,
            "game_id": game_id,
            "games": len(games),
            "input_sha256": hashes,
            "output_sha256": outputs,
            "raw_rows": len(corrected),
            "old_possessions": len(previous),
            "new_possessions": len(updated),
            "counts": counts,
            "assists": audit,
            "expected_ft": rates,
            "helper_sha256": sha(Path(__file__)),
            "processor_sha256": {
                n: sha(PIPELINE / "scripts/process_rapm_blocks" / n)
                for n in ["common.py", "process_rapm.py"]
            },
        }
        for rel in names.values():
            (dest / rel).parent.mkdir(mode=0o700)
            (work / rel).rename(dest / rel)
        with (dest / "receipt.json").open("x") as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
            f.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--game-id", required=True)
    parser.add_argument("--source-sha256")
    for name in ("source", "raw", "processed", "output-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    receipt = repair(**vars(parser.parse_args()))
    print(
        receipt["status"],
        receipt["game_id"],
        receipt["old_possessions"],
        "to",
        receipt["new_possessions"],
        "possessions",
    )


if __name__ == "__main__":
    main()
