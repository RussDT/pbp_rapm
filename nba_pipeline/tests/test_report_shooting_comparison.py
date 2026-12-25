"""Round trips using a synthetic two-game shooting comparison."""

import csv
import hashlib
import json

import pytest
from nba_pipeline.scripts import report_shooting_comparison as report


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(folder, *, duplicate=False, invalid=False, gap=False):
    folder.mkdir()
    gid = "0022600001"
    p = {
        "nba_id": 7,
        "name": "One </script> & Two",
        "team": "SEA",
        "year": 2027,
        "playoffs": 0,
        "provider_gp": 1,
        "official_gp": 1,
        "heaves": 1,
        "live_fg3a": 2,
        "fg3a_residual": int(gap),
        "provider_off_poss": 23,
        "provider_technical_trips": 0,
        "provider_ft_trips": 1,
    }
    for field in report.COUNTS:
        made = field in ("fg3m", "arc3m", "fgm")
        attempted = field in ("fg3a", "arc3a", "fga")
        p["official_" + field] = 3 if field == "pts" else 2 if attempted else int(made)
        p["provider_" + field] = p["official_" + field] + int(attempted)
        p["delta_" + field] = int(attempted)
    if invalid:
        p["provider_corner3m"] = 2
    h = {
        "game_id": gid,
        "action_number": 11,
        "date": "2026-11-13",
        "period": 2,
        "clock": "PT00M00.60S",
        "team": "SEA",
        "nba_id": 7,
    }
    files = {}
    for name, rows in (
        ("players.csv", [p]),
        ("heaves.csv", [h, h] if duplicate else [h]),
    ):
        path = folder / name
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        files[name] = sha(path)
    summary = {
        "schema": 1,
        "season": 2027,
        "playoffs": False,
        "files": files,
        "scope": {
            "games": 1,
            "players": 1,
            "appearances": 1,
            "through": h["date"],
            "available_games": 2,
            "selected_game_ids": [gid],
            "excluded_game_ids": ["0022600002"],
        },
    }
    path = folder / "summary.json"
    path.write_text(json.dumps(summary))
    return sha(path)


def test_offline_page_preserves_deltas_and_escapes_names(tmp_path):
    folder = tmp_path / "source"
    digest = sample(folder)
    path = tmp_path / "audit.html"
    result = report.make(folder, digest, path)
    assert result == {"games": 1, "players": 1, "sha256": sha(path)}
    assert path.stat().st_mode & 0o077 == 0
    text = path.read_text()
    assert "One </script>" not in text and report.MARKER not in text
    raw = text.split('<script id="data" type="application/json">', 1)[1].split(
        "</script>", 1
    )[0]
    data = json.loads(raw)
    assert data["digest"] == digest
    [p] = data["rows"]
    assert p["name"] == "One </script> & Two"
    assert p["nba"]["fg3a"] == 2 and p["provider"]["fg3a"] == 3
    assert p["heaves"][0][1:3] == ["0022600001", 11]
    with pytest.raises(FileExistsError):
        report.make(folder, digest, path)
    with pytest.raises(ValueError, match="outside"):
        report.make(folder, digest, folder / "page.html")


@pytest.mark.parametrize("name", ["summary.json", "heaves.csv", "players.csv"])
def test_reject_modified_source_file(tmp_path, name):
    folder = tmp_path / "source"
    digest = sample(folder)
    with (folder / name).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Changed"):
        report.payload(folder, digest)


@pytest.mark.parametrize("case", ["duplicate", "invalid", "gap"])
def test_reject_mismatched_events_and_counts(tmp_path, case):
    folder = tmp_path / "source"
    digest = sample(folder, **{case: True})
    with pytest.raises(ValueError):
        report.payload(folder, digest)
