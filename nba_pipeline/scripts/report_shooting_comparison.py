"""Make an offline player-by-player comparison of two same-scope shooting feeds."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

TEMPLATE = Path(__file__).parent / "templates" / "shooting_comparison.html"
MARKER = "__SHOT_AUDIT_PAYLOAD__"
COUNTS = (
    "fg2a",
    "fg2m",
    "fg3a",
    "fg3m",
    "fga",
    "fgm",
    "ftm",
    "fta",
    "pts",
    "arc3a",
    "arc3m",
    "corner3a",
    "corner3m",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def pinned(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"Changed {path.name}")
    return data


def read_table(folder, hashes, name):
    text = pinned(folder / name, hashes[name]).decode("utf-8-sig")
    rows = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    fields = rows.fieldnames
    require(fields and len(fields) == len(set(fields)), f"Bad {name} headings")
    for row in rows:
        require(None not in row and None not in row.values(), f"Bad {name} row")
        yield row


def per_side(row, prefix):
    stats = {key: int(row[prefix + "_" + key]) for key in COUNTS}
    require(min(stats.values()) >= 0, "Negative shots")
    for shot in ("fg2", "fg3", "fg", "ft", "corner3", "arc3"):
        require(stats[shot + "m"] <= stats[shot + "a"], "Invalid shot counts")
    for s in ("a", "m"):
        require(
            stats["fg" + s] == stats["fg2" + s] + stats["fg3" + s],
            "Field goals disagree",
        )
        require(
            stats["fg3" + s] == stats["corner3" + s] + stats["arc3" + s],
            "Three-point zones disagree",
        )
    return stats


def payload(folder, digest):
    info = json.loads(pinned(folder / "summary.json", digest))
    require(
        info["schema"] == 1 and info["season"] == 2027 and info["playoffs"] is False,
        "Unexpected shooting study",
    )
    scope = info["scope"]
    through = date.fromisoformat(scope["through"])
    ids = set(scope["selected_game_ids"])
    excluded = set(scope["excluded_game_ids"])
    require(
        len(ids) == scope["games"]
        and not ids & excluded
        and len(ids | excluded) == scope["available_games"]
        and all(re.fullmatch("00226[0-9]{5}", gid) for gid in ids | excluded),
        "Invalid game set",
    )
    events = defaultdict(list)
    keys = set()
    for r in read_table(folder, info["files"], "heaves.csv"):
        gid, number = r["game_id"], int(r["action_number"])
        key = (gid, number)
        day = date.fromisoformat(r["date"])
        require(
            gid in ids and day <= through and key not in keys and number > 0,
            "Unmatched or duplicate team attempt",
        )
        keys.add(key)
        events[int(r["nba_id"])].append(
            [day.isoformat(), gid, number, int(r["period"]), r["clock"], r["team"]]
        )

    people = {}
    for r in read_table(folder, info["files"], "players.csv"):
        pid, gp = int(r["nba_id"]), int(r["official_gp"])
        require(
            pid > 0
            and pid not in people
            and 0 < gp <= len(ids)
            and gp == int(r["provider_gp"])
            and int(r["year"]) == 2027
            and r["playoffs"].lower() in ("0", "false")
            and r["name"].strip(),
            "Bad player or appearance count",
        )
        ledger = sorted(events.pop(pid, []))
        require(len(ledger) == int(r["heaves"]), "Team attempt count changed")
        official = per_side(r, "official")
        provider = per_side(r, "provider")
        for key in COUNTS:
            require(
                int(r["delta_" + key]) == provider[key] - official[key],
                "Invalid provider difference",
            )
        residual = int(r["fg3a_residual"])
        live = int(r["live_fg3a"])
        require(
            residual == provider["fg3a"] - official["fg3a"] - len(ledger) and live >= 0,
            "Three-point accounting changed",
        )
        trips = int(r["provider_ft_trips"])
        tech = int(r["provider_technical_trips"])
        possessions = int(r["provider_off_poss"])
        require(min(trips, tech, possessions) >= 0, "Invalid support counts")
        people[pid] = {
            "id": pid,
            "name": r["name"],
            "team": r["team"],
            "gp": gp,
            "nba": official,
            "provider": provider,
            "live": live,
            "extra": residual,
            "trips": trips,
            "tech": tech,
            "poss": possessions,
            "heaves": ledger,
        }

    require(
        not events
        and len(people) == scope["players"] > 0
        and sum(row["gp"] for row in people.values()) == scope["appearances"],
        "Unmatched players or appearances",
    )
    return {
        "games": len(ids),
        "through": through.isoformat(),
        "available": len(ids | excluded),
        "digest": digest,
        "rows": list(people.values()),
    }


def render(data):
    template = TEMPLATE.read_text(encoding="utf-8")
    require(template.count(MARKER) == 1, "Broken shooting template")
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    return template.replace(MARKER, text)


def make(folder, digest, output):
    data = payload(folder, digest)
    html = render(data).encode("utf-8")
    # Keep the review out of the sealed source directory and never replace an
    # existing file, even when called twice for different provider exports.
    require(
        output.suffix == ".html" and folder.resolve() not in output.resolve().parents,
        "Use a new HTML file outside the audit directory",
    )
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(html)
    return {
        "players": len(data["rows"]),
        "games": data["games"],
        "sha256": hashlib.sha256(html).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(make(args.folder, args.summary_sha256, args.output)))
