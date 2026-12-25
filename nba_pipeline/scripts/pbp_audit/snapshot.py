"""Pack and reopen one immutable NBA regular-season source snapshot.

Local input only. Keep both upstream feeds out of source control. Never select
a game by mtime and never silently fill a missing game from the last snapshot.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import tempfile
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import pandas as pd

KINDS = ("events", "box", "rotation", "cloud")
NAMES = {
    "box": "official-box-{id}.json",
    "events": "stats-pbp-{id}.json",
    "rotation": "rotation-{id}.json",
}
YEAR = 2027


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


@contextmanager
def new_folder(dest):
    """Only make the result visible when all checks succeed."""
    dest = Path(dest)
    check(not dest.exists() and not dest.is_symlink(), f"Existing output {dest}")
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pbp-check-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        yield stage
        check(
            not dest.exists() and not dest.is_symlink(),
            f"Output appeared during build {dest}",
        )
        stage.rename(dest)


def game_index(data, through):
    """Require an exact, dated snapshot. No future game can leak in."""
    limit = date.fromisoformat(through)
    check(date(2026, 9, 1) <= limit < date(2027, 7, 1), "Game day outside season")
    check(
        data["version"] == 1 and data["season"] == YEAR and data["playoffs"] is False,
        "Expected 2026-27 regular season",
    )
    games = {}
    for entry in data["games"]:
        n = entry["id"]
        check(type(n) is int and 22600000 < n < 22610000, "Unexpected game ID")
        game = f"{n:010d}"
        check(
            game not in games
            and re.fullmatch(
                r"nba/pbp-analytics/v1/builds/[\w.-]+/" + str(n) + r"\.json",
                entry["key"],
            ),
            "Duplicate game or wrong analytics key",
        )
        stamp = str(entry["date"])
        check(bool(re.fullmatch(r"\d{8}", stamp)), "Invalid game date")
        day = date.fromisoformat(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
        check(date(2026, 9, 1) <= day <= limit, "Game outside snapshot")
        games[game] = entry
    check(
        games
        and max(int(x["date"]) for x in games.values())
        == int(through.replace("-", "")),
        "Snapshot does not end on the requested game day",
    )
    return games


def appearances(data, games):
    check(data["parameters"]["Season"] == "2026-27", "Wrong log season")
    [rows] = data["resultSets"]
    check(
        len(set(rows["headers"])) == len(rows["headers"]),
        "Ambiguous player log headers",
    )
    frame = pd.DataFrame(rows["rowSet"], columns=rows["headers"])
    check(
        set(frame.GAME_ID) == set(games) and frame.SEASON_ID.eq("22026").all(),
        "Player logs and analytics cover different games",
    )
    check(
        not frame.duplicated(["GAME_ID", "PLAYER_ID"]).any()
        and frame.PLAYER_ID.gt(0).all()
        and frame.TEAM_ID.gt(0).all(),
        "Duplicate or missing player",
    )
    check(frame.groupby("GAME_ID").TEAM_ID.nunique().eq(2).all(), "Two teams required")
    dates = frame.GAME_ID.map({k: str(v["date"]) for k, v in games.items()})
    check(
        (dates == frame.GAME_DATE.str.replace("-", "", regex=False)).all(),
        "Game log date differs",
    )
    return frame


def key_for(kind, game):
    return f"{game}/{kind}.json.gz"


def pack(*, manifest, league, official, cloud, through, destination):
    """Archive the raw bytes once. A detached hash pins the complete inventory."""
    manifest_bytes = manifest.read_bytes()
    league_bytes = league.read_bytes()
    games = game_index(json.loads(manifest_bytes), through)
    appearances(json.loads(league_bytes), games)
    records = {}
    with new_folder(destination) as folder:

        def add(key, data):
            check(len(data) <= (16 << 20), "Unexpectedly large input")
            out = folder / key
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
            records[key] = digest(data)

        add("league.json.gz", league_bytes)
        add("manifest.json.gz", manifest_bytes)
        for game in sorted(games):
            for kind, pattern in NAMES.items():
                source = (official / pattern.format(id=game)).read_bytes()
                obj = json.loads(source)
                if kind == "rotation":
                    check(obj["parameters"]["GameID"] == game, "Wrong rotation")
                else:
                    check(obj["game"]["gameId"] == game, "Wrong event or box file")
                add(key_for(kind, game), source)
            plays = (cloud / f"{int(game)}.json").read_bytes()
            obj = json.loads(plays)
            check(
                obj["version"] == 1 and obj["game_id"] == int(game), "Wrong cloud game"
            )
            add(key_for("cloud", game), plays)
        check(
            manifest.read_bytes() == manifest_bytes
            and league.read_bytes() == league_bytes,
            "Source snapshot changed during capture",
        )
        save(
            folder / "index.json",
            {"schema": 1, "through": through, "season": YEAR, "hashes": records},
        )
        return file_hash(folder / "index.json")


class Snapshot:
    def __init__(self, folder, expected):
        self.folder = folder
        data = (folder / "index.json").read_bytes()
        check(digest(data) == expected, "Wrong source inventory hash")
        meta = json.loads(data)
        check(meta["schema"] == 1 and meta["season"] == YEAR, "Wrong snapshot format")
        self.digest = expected
        self.through = meta["through"]
        self.hashes = meta["hashes"]
        self.games = game_index(self.read("manifest.json.gz"), self.through)
        required = {key_for(kind, g) for g in self.games for kind in KINDS}
        check(
            set(self.hashes) == required | {"league.json.gz", "manifest.json.gz"},
            "Incomplete or extra source objects",
        )
        self.logs = appearances(self.read("league.json.gz"), self.games)

    def read(self, key):
        check(
            key in self.hashes
            and (
                key in ("manifest.json.gz", "league.json.gz")
                or re.fullmatch(
                    r"002260[0-9]{4}/(events|box|rotation|cloud)\.json\.gz", key
                )
            ),
            "Unknown source object",
        )
        with gzip.open(self.folder / key, "rb") as stream:
            data = stream.read(16 << 20)
            check(not stream.read(1), "Unexpectedly large input")
        check(digest(data) == self.hashes[key], f"Source changed {key}")
        return json.loads(data)

    def game(self, game):
        check(game in self.games, "Unknown game")
        return {kind: self.read(key_for(kind, game)) for kind in KINDS}
