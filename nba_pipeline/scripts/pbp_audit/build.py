"""Create a private comparison copy. No release changes or cloud writes."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from .credits import check_roles
from .events import SLOTS, Game
from .rotation import assign_lineups
from .snapshot import Snapshot, check, digest, file_hash, new_folder, save

HERE = Path(__file__).resolve().parent
RAW = Path("raw_data/NBA27.parquet")
PARENT = Path("processed/RAPM27.parquet")
OBSERVED = Path("score_check.parquet")


def source_files():
    deps = [
        *HERE.glob("*.py"),
        HERE.parent / "audit_current_pbp.py",
        HERE.parent / "rapm.py",
        HERE.parent / "rubberband_model.py",
        HERE.parent / "build_nba_rztov_box_backcast.py",
        HERE.parent / "process_rapm_blocks/common.py",
        HERE.parent / "process_rapm_blocks/process_rapm.py",
    ]
    return {str(p.relative_to(HERE.parent)): file_hash(p) for p in sorted(deps)}


def rebuild(snapshot):
    diagnostics = Counter()
    observations = []
    records = []
    for game, logs in snapshot.logs.groupby("GAME_ID", sort=True):
        try:
            g = Game(game, snapshot.games[game], logs, snapshot.game(game))
            cloud = assign_lineups(g)
            assists = check_roles(g, cloud)
            records.extend(g.events(assists))
            observations.extend(g.observations)
            diagnostics.update(g.diagnostics)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            raise ValueError(f"{game} failed verification: {exc}") from exc
    raw = pd.DataFrame.from_records(records)
    del records
    for column in [
        *SLOTS,
        *[f"player{i}_{key}" for i in range(1, 4) for key in ("id", "team_id")],
    ]:
        raw[column] = raw[column].astype("Int64")
    check(
        not raw.duplicated(["game_id", "event_num"]).any()
        and raw.groupby("game_id").minute_game.diff().dropna().ge(0).all(),
        "Unordered or duplicate events",
    )
    return raw, diagnostics, observations


def prices(raw):
    """Use same-cut shooter percentages, with the registered three-decimal rounding."""
    free = raw.loc[raw.event_type.eq(3)]
    text = (
        free.home_description.fillna("") + free.visitor_description.fillna("")
    ).str.strip()
    made = text.str.contains(r"\bPTS\b")
    check(
        (made ^ text.str.contains(r"(?i)^MISS\b")).all()
        and text.str.contains("Free Throw", case=False).all(),
        "Unresolved free throw",
    )
    frame = (
        made.groupby(free.player1_id)
        .mean()
        .round(3)
        .rename("FTPerc")
        .rename_axis("PlayerID")
        .reset_index()
    )
    frame["ThreePerc"] = np.nan
    return frame


def process(stage, raw, logs):
    """Exercise the unchanged possession processor with all remote lookups disabled."""
    with patch("dotenv.load_dotenv", return_value=False):
        from build_nba_rztov_box_backcast import resolve_assister_ids
        from process_rapm_blocks import common, process_rapm

    rates = prices(raw)

    def read(mode):
        with (
            (stage / (mode + ".log")).open("w") as stream,
            redirect_stdout(stream),
            patch.object(common, "load_game_dates", return_value=None),
            patch.object(common, "fetch_player_stats_supabase", return_value=rates),
            patch.object(
                process_rapm, "fetch_player_stats_supabase", return_value=rates
            ),
        ):
            frame = process_rapm.process_rapm_py(
                str(stage / RAW),
                2027,
                "2026-27",
                ft_value_mode=mode,
                missing_ft_fallback="actual",
            )[0]
        return frame.reset_index(drop=True)

    _, audit = resolve_assister_ids(raw)
    check(
        audit["direct_player2_ids"] == logs.AST.sum() and not audit["unmatched_tags"],
        "Assists failed scorer readback",
    )
    reference = read("expected")
    observed = read("actual")
    targets = ["Net_Diff", "Off_Diff", "Def_Diff"]
    check(
        reference.drop(columns=targets).equals(observed.drop(columns=targets)),
        "Pricing changed exposure rows",
    )
    check(
        not observed.duplicated(["game_id", "event_num"]).any(),
        "Repeated possession event",
    )
    scores = logs.groupby("GAME_ID").PTS.sum()
    actual = observed.groupby("game_id").Net_Diff.sum()
    check(
        scores.index.equals(actual.index) and np.array_equal(actual, scores),
        "Game point totals differ",
    )
    reference.to_parquet(stage / PARENT, index=False)
    observed.to_parquet(stage / OBSERVED, index=False)
    return len(reference)


def build(folder, sha256, destination, with_fit=False):
    from .attribution import compare

    snapshot = Snapshot(folder, sha256)
    code = source_files()
    with new_folder(destination) as stage:
        raw, totals, notes = rebuild(snapshot)
        (stage / RAW.parent).mkdir()
        (stage / PARENT.parent).mkdir()
        raw.to_parquet(stage / RAW, index=False)
        possessions = process(stage, raw, snapshot.logs)
        results = compare(stage, raw, snapshot.logs, with_fit)
        check(
            source_files() == code and file_hash(folder / "index.json") == sha256,
            "Input or code changed during audit",
        )
        artifacts = {
            str(path.relative_to(stage)): file_hash(path)
            for path in stage.rglob("*")
            if path.suffix in (".csv", ".parquet")
        }
        record = {
            "schema": 1,
            "scope": "private_source_comparison",
            "production": False,
            "season": 2027,
            "through": snapshot.through,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "games": len(snapshot.games),
            "events": len(raw),
            "possessions": possessions,
            "snapshot_sha256": snapshot.digest,
            "source_sha256": code,
            "files": artifacts,
            "checks": dict(totals),
            "review": notes,
            "assignment": results,
        }
        save(stage / "receipt.json", record)
        (stage / "receipt.sha256").write_text(
            file_hash(stage / "receipt.json") + "\n", encoding="ascii"
        )
        return record


def verify(folder, expected=None, snapshot=None):
    raw = (folder / "receipt.json").read_bytes()
    pinned = (folder / "receipt.sha256").read_text(encoding="ascii").strip()
    check(
        digest(raw) == pinned and (expected is None or pinned == expected),
        "Changed receipt",
    )
    receipt = json.loads(raw)
    check(
        receipt["schema"] == 1
        and receipt["production"] is False
        and receipt["scope"] == "private_source_comparison",
        "Unknown receipt",
    )
    check(receipt["source_sha256"] == source_files(), "Verification code differs")
    if snapshot is not None:
        source = Snapshot(snapshot, receipt["snapshot_sha256"])
        check(
            len(source.games) == receipt["games"]
            and source.through == receipt["through"]
            and len(source.logs) == receipt["checks"]["appearances"],
            "Wrong source scope",
        )
        for key in source.games:
            source.game(key)
    paths = {
        str(x.relative_to(folder))
        for x in folder.rglob("*")
        if x.suffix in (".csv", ".parquet")
    }
    required = {str(RAW), str(PARENT), str(OBSERVED), "score_assignment.csv"}
    if "sensitivity" in receipt["assignment"]:
        required.add("credit_sensitivity.csv")
    check(required == paths == set(receipt["files"]), "Missing or extra output")
    for key in sorted(paths):
        check(file_hash(folder / key) == receipt["files"][key], f"Changed output {key}")
    return receipt
