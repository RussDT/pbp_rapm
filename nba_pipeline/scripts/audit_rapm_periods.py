"""Reproduce an isolated 2026–27 period-boundary sensitivity check.

Use only an immutable audit_current_pbp comparison. The historical shot
features are frozen. No historical price, release or Worker is changed.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from . import rapm_periods as periods
    from .pbp_audit import build
    from .pbp_audit.attribution import participants
    from .pbp_audit.snapshot import check, file_hash, new_folder, save
else:
    import rapm_periods as periods
    from pbp_audit import build
    from pbp_audit.attribution import participants
    from pbp_audit.snapshot import check, file_hash, new_folder, save

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT / "results/pbp_shot_quality/pbp_shot_quality_1997_2026.parquet"
FROZEN = "b476c14d53d6dd92e1b9d67bf62dd7ed3ff3aa6c3affa5762713dff330a8fd6e"
TARGET = "RUSSELL_SHOTQUALITY"
FILES = ("attempts.csv", "period_comparison.csv")


def inputs():
    paths = [
        Path(__file__),
        HERE / "rapm_periods.py",
        HERE / "build_pbp_shot_quality.py",
        HERE / "process_rapm_blocks/process_russell_shotquality.py",
        ROOT / "config/rapm_table_registry.json",
        HISTORY,
    ]
    hashes = {str(path.relative_to(ROOT)): file_hash(path) for path in paths}
    check(
        hashes[str(HISTORY.relative_to(ROOT))] == FROZEN,
        "Changed historical feature inputs",
    )
    registry = json.loads(paths[-2].read_bytes())
    targets = [
        row
        for row in registry["mechanism_rapms"]
        if row["mechanism_id"] == "russell_shotquality"
    ]
    check(
        len(targets) == 1
        and targets[0]["metric"] == targets[0]["processed_prefix"] == TARGET
        and targets[0]["season_type"] == "ALL"
        and targets[0]["alphas"] == [3000, 3000],
        "Changed diagnostic",
    )
    return hashes


def shot_values(source):
    """Call the original three pricing stages on just the columns they use."""
    import build_pbp_shot_quality as model

    features = [
        "shot_value",
        "shot_zone",
        "distance_bin",
        "shot_family",
        "event_action_type",
        "modifier_bundle",
        "season_end_year",
        "season_type",
        "actual_points",
        "shooter_id",
        "talent_bucket",
        "game_id",
        "period",
        "seconds_remaining_quarter",
        "event_num",
    ]
    codes = [
        "season_type",
        "shot_zone",
        "distance_bin",
        "shot_family",
        "modifier_bundle",
        "talent_bucket",
        "game_id",
    ]
    past = pq.read_table(HISTORY, columns=features, use_threads=False).to_pandas(
        categories=codes, use_threads=False
    )
    check(
        len(past) == 6327218 and past.season_end_year.max() == 2026,
        "Wrong feature scope",
    )
    season = model.add_shot_features(model.load_shots_from_file(source))
    check(
        not season.empty
        and season.season_end_year.eq(2027).all()
        and season.source_file.eq(source.name).all(),
        "Wrong added shot sample",
    )
    extra = season[features].copy()
    for key in codes:
        dtype = pd.CategoricalDtype(
            past[key].cat.categories.union(extra[key].dropna().unique())
        )
        past[key] = past[key].astype(dtype)
        extra[key] = extra[key].astype(dtype)
    all_shots = pd.concat([past, extra], ignore_index=True)
    del past, extra
    config = model.ModelConfig()
    all_shots = model.add_context_ev(all_shots, config)
    all_shots = model.add_shooter_talent(all_shots, config)
    all_shots = model.add_shooter_season_talent(all_shots, config)
    current = all_shots.iloc[-len(season) :]
    check(
        np.array_equal(
            current[["game_id", "event_num", "shooter_id"]].to_numpy(),
            season[["game_id", "event_num", "shooter_id"]].to_numpy(),
        ),
        "Changed shot order",
    )
    quality = season[["source_file", "game_id", "event_num"]].copy()
    quality[periods.VALUE] = current[periods.VALUE].to_numpy()
    return quality


def baseline(source, work):
    with patch("dotenv.load_dotenv", return_value=False):
        from process_rapm_blocks import common
        from process_rapm_blocks import process_russell_shotquality as processor
    raw = common.sort_raw_pbp_chronologically(pd.read_parquet(source)).reset_index(
        drop=True
    )
    quality = shot_values(source)
    file = work / "prices.parquet"
    quality.to_parquet(file, index=False)
    rates = build.prices(raw)
    with (
        (work / "processor.log").open("w") as stream,
        redirect_stdout(stream),
        patch.object(common, "load_game_dates", return_value=None),
        patch.object(common, "fetch_player_stats_supabase", return_value=rates),
        patch.object(processor, "fetch_player_stats_supabase", return_value=rates),
    ):
        reference = processor.process_russell_shotquality_py(
            str(source), 2027, "2026-27", shot_quality_path=file
        )
    check(
        reference is not None
        and f"Matched shot-quality values for all {len(quality):,} FGA rows"
        in (work / "processor.log").read_text(),
        "Shot processor did not match every field goal",
    )
    return raw, reference.reset_index(drop=True), quality


def fit(folder, metric, frame):
    """Rebuild each observed design and solve it two ways before comparing players."""
    from scipy.linalg import cho_factor, cho_solve

    with patch("dotenv.load_dotenv", return_value=False):
        import rapm

    parent = metric == "RAPM"
    alphas = (2000, 4000) if parent else (3000, 3000)
    folder.mkdir(parents=True)
    source = folder / (metric + "27.parquet")
    frame.to_parquet(source, index=False)
    loaded = rapm._load_single_file(source, parent, prefix=metric)
    check(loaded is not None and loaded[2] == len(frame), "Incomplete fit input")
    prepared = rapm.transform_to_home_away_format(loaded[1])
    slots = frame[periods.OBS_COLUMNS].to_numpy(dtype=np.int64)
    ids = sorted(map(str, np.unique(slots)))
    n = len(ids) * 2
    column = {
        f"{player}_{side}": 2 * i + j
        for i, player in enumerate(ids)
        for j, side in enumerate(("off", "def"))
    }
    X, y, _ = rapm.build_design_matrix_with_smooth_rubberband(
        prepared, column, season_effects=True
    )
    rows = X[:, :n].tocsr()
    check(
        X.shape == (len(frame), n + 80)
        and np.array_equal(y, frame.Net_Diff)
        and (rows != participants(slots, ids)).nnz == 0,
        "Changed regression design",
    )
    target = y - y.mean()
    native = rapm.joint_generalized_rapm(
        X,
        target,
        column,
        ids,
        alpha_offense=alphas[0],
        alpha_defense=alphas[1],
        rubberband=True,
    )
    # One season has no unpenalized year indicators. Solve the equivalent
    # positive definite system independently of the registered LSQR tolerance.
    penalty = np.r_[np.tile(alphas, len(ids)), np.full(80, 100.0)]
    normal = (X.T @ X).toarray() + np.diag(penalty)
    precise = cho_solve(cho_factor(normal), X.T @ target)
    check(
        np.max(np.abs(normal @ precise - X.T @ target)) < 1e-7,
        "Unstable comparison fit",
    )
    counts = rows.sum(axis=0).A1.reshape(-1, 2)

    def net(coeff):
        effects = coeff[:n].reshape(-1, 2)
        centered = effects - (effects * counts).sum(axis=0) / counts.sum(axis=0)
        return (centered[:, 0] - centered[:, 1]) * 100

    result = pd.DataFrame(
        {
            "net_rapm": net(precise),
            "registered": net(native),
            "possessions": counts.sum(axis=1).astype(int),
        },
        index=pd.Index([int(p) for p in ids], name="nba_id"),
    ).sort_index()
    check(
        (result.net_rapm - result.registered).abs().max() < 0.001,
        "Reference solve outside export precision",
    )
    return result


def estimates(work, reference, parent, quality, extra_parent, extra_quality):
    results = {}
    values = reference.set_index("nba_id", verify_integrity=True).sort_index()
    paired = pd.DataFrame(index=values.index)
    for name, metric, before, after in (
        ("parent", "RAPM", parent, extra_parent),
        ("quality", TARGET, quality, extra_quality),
    ):
        a = fit(work / name / "before", metric, before)
        b = fit(work / name / "after", metric, after)
        check(
            a.index.equals(values.index) and b.index.equals(values.index),
            "Mismatched players",
        )
        if name == "parent":
            check(
                np.allclose(a.net_rapm, values.terminal_net, rtol=0, atol=1e-8),
                "Wrong Parent baseline",
            )
            paired["observations"] = a.possessions
            paired["added"] = b.possessions - a.possessions
            check(
                paired.added.ge(0).all()
                and paired.added.sum() == 10 * (len(after) - len(before)),
                "Invalid added sample",
            )
        else:
            check(
                paired.observations.equals(a.possessions)
                and paired.added.equals(b.possessions - a.possessions),
                "Changed exposure between outcomes",
            )
        paired[name + "_before"] = a.net_rapm
        paired[name + "_after"] = b.net_rapm
        paired[name + "_registered_before"] = a.registered
        paired[name + "_registered_after"] = b.registered
        change = (b.net_rapm - a.net_rapm).abs()
        registered_change = (b.registered - a.registered).abs()
        check(
            change.ge(0.10).equals(registered_change.ge(0.10)),
            "Unstable 0.10 threshold",
        )
        results[name] = {
            "max_lsqr_gap": float(
                max((x.net_rapm - x.registered).abs().max() for x in [a, b])
            ),
            "mean_absolute": float(change.mean()),
            "max_absolute": float(change.max()),
            "moved_at_least_0_10": int(change.ge(0.1).sum()),
        }
    return paired, results


def create(source, sha, destination):
    info = build.verify(source, sha)
    check(
        "sensitivity" in info["assignment"], "Rebuild source audit with --compare-fit"
    )
    before = inputs()
    with new_folder(destination) as stage:
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            work = Path(tmp).resolve()
            raw, quality, values = baseline(source / build.RAW, work)
            parent = pd.read_parquet(source / build.PARENT)
            a, b, plays, summary = periods.compare(raw, parent, quality, values)
            peers = pd.read_csv(source / "credit_sensitivity.csv")
            players, changes = estimates(work, peers, parent, quality, a, b)
        players.to_csv(stage / FILES[1], index_label="nba_id")
        plays.to_csv(stage / FILES[0], index=False)
        check(
            inputs() == before and build.verify(source, sha) == info, "Changed sources"
        )
        report = {
            "schema": 1,
            "scope": "private_period_comparison",
            "production": False,
            "through": info["through"],
            "games": info["games"],
            "players": len(players),
            "possessions": len(parent),
            "source_sha256": sha,
            "inputs": before,
            "files": {n: file_hash(stage / n) for n in FILES},
            "checks": summary,
            "fits": changes,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        save(stage / "receipt.json", report)
        (stage / "receipt.sha256").write_text(
            file_hash(stage / "receipt.json") + "\n", encoding="ascii"
        )
    return report


def verify(folder, expected, source_sha):
    digest = file_hash(folder / "receipt.json")
    check(
        expected
        == digest
        == (folder / "receipt.sha256").read_text(encoding="ascii").strip(),
        "Changed period receipt",
    )
    report = json.loads((folder / "receipt.json").read_bytes())
    check(
        report["scope"] == "private_period_comparison"
        and report["production"] is False
        and report["schema"] == 1
        and report["source_sha256"] == source_sha
        and report["inputs"] == inputs()
        and set(report["files"]) == set(FILES),
        "Wrong period comparison",
    )
    for item in FILES:
        check(
            file_hash(folder / item) == report["files"][item], "Changed output " + item
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path)
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--period-sha256")
    args = parser.parse_args()
    if args.verify:
        if not args.period_sha256:
            parser.error("--verify needs --period-sha256")
        build.verify(args.source, args.receipt_sha256)
        data = verify(args.verify, args.period_sha256, args.receipt_sha256)
    else:
        data = create(args.source, args.receipt_sha256, args.output)
    print(
        json.dumps(
            {k: data[k] for k in ("through", "games", "players", "checks", "fits")},
            indent=2,
        )
    )
    print("receipt_sha256", file_hash((args.output or args.verify) / "receipt.json"))
