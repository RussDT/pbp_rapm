"""Read official game actions, score state, teams and player identities."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

import pandas as pd

from .score import points, score_states
from .snapshot import check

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
    "Ejection": 0,
}
DESCRIPTION = {
    "h": "home_description",
    "v": "visitor_description",
    "": "neutral_description",
}
SLOTS = [f"{side}_player{i}" for side in ("away", "home") for i in range(1, 6)]
SCORES = {"Made Shot", "Free Throw"}
PARTICIPANT = {"Made Shot", "Missed Shot", "Free Throw", "Rebound", "Turnover"}


def period_end(period):
    return min(4, period) * 7200 + max(0, period - 4) * 3000


def elapsed(action):
    """Use integer tenths. The NBA V3 clock is an ISO duration."""
    m = re.fullmatch(r"PT(\d+)M(\d+(?:\.\d+)?)S", action["clock"])
    check(m is not None and float(m[2]) < 60, "Malformed game clock")
    left = int(m[1]) * 600 + float(m[2]) * 10
    period = action["period"]
    check(
        type(period) is int
        and period > 0
        and abs(left - round(left)) < 1e-7
        and 0 <= left <= (7200 if period <= 4 else 3000),
        "Clock outside quarter",
    )
    return period_end(period) - round(left)


def normalize(text):
    return re.sub(
        "[^a-z0-9]",
        "",
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower(),
    )


def aliases(name):
    first, *rest = name.split()
    surname = " ".join(rest)
    base = re.sub(r" (?:Jr\.?|III?|IV|V|Sr\.?)$", "", surname)
    candidates = {name, surname, base, surname.split(" ")[0]}
    # The NBA shortens first names to distinguish Jal. and Jay. Williams.
    for n in range(1, len(first)):
        candidates.add(first[:n] + " " + surname)
    return {normalize(s) for s in candidates if s}


def event_code(action):
    kind = action["actionType"]
    if kind == "period":
        check(action["subType"] in ("start", "end"), "Unknown period action")
        return {"start": 12, "end": 13}[action["subType"]]
    check(kind in EVENTS, f"Unsupported action {kind}")
    return EVENTS[kind]


def split_actions(actions):
    """A block/steal can be a second row with the same action number."""
    primary, extra = {}, {}
    for a in actions:
        n = a["actionNumber"]
        table = primary if a["actionType"] else extra
        check(
            type(n) is int
            and n >= 0
            and n not in table
            and a["location"] in DESCRIPTION
            and a["description"],
            "Invalid or repeated action",
        )
        table[n] = a
    for n, a in extra.items():
        check(n in primary, "Orphan secondary action")
        origin = primary[n]
        tag = {"Turnover": "STEAL", "Missed Shot": "BLOCK", "Heave": "BLOCK"}.get(
            origin["actionType"]
        )
        check(
            tag
            and tag in a["description"]
            and a["location"] in ("h", "v")
            and a["location"] != origin["location"]
            and origin["period"] == a["period"]
            and elapsed(origin) == elapsed(a),
            f"Inconsistent secondary action {n}",
        )
    return primary, extra


class Game:
    def __init__(self, game, entry, logs, sources):
        self.id = game
        self.box = box = sources["box"]["game"]
        self.logs = logs.set_index("PLAYER_ID", verify_integrity=True)
        self.teams = self.logs.TEAM_ID.to_dict()
        self.names = {p: aliases(n) for p, n in self.logs.PLAYER_NAME.items()}
        self.sides = {
            s: box[side + "Team"] for s, side in (("v", "away"), ("h", "home"))
        }
        self.side_for = {t["teamId"]: s for s, t in self.sides.items()}
        self.players = {
            p["personId"]: p
            for t in self.sides.values()
            for p in t["players"]
            if p["played"] == "1"
        }
        self.rosters = {
            s: {p["personId"] for p in t["players"] if p["played"] == "1"}
            for s, t in self.sides.items()
        }
        self.length = period_end(box["period"])
        self.date = pd.Timestamp(str(entry["date"]))
        self.cloud = sources["cloud"]["plays"]
        self.rotation = sources["rotation"]
        self.diagnostics = Counter()
        self.observations = []
        events = sources["events"]["game"]
        check(
            box["gameId"]
            == events["gameId"]
            == self.rotation["parameters"]["GameID"]
            == game
            and int(game) == sources["cloud"]["game_id"] == entry["id"]
            and sources["cloud"]["version"] == 1
            and logs.GAME_ID.eq(game).all()
            and box["gameStatus"] == 3
            and box["period"] >= 4
            and self.date.date().isoformat() == box["gameEt"][:10],
            "Inconsistent game, status or date",
        )
        check(
            set(self.teams.values()) == set(self.side_for)
            and len(self.side_for) == len(entry["teams"]) == 2
            and sum(
                p["played"] == "1" for t in self.sides.values() for p in t["players"]
            )
            == len(self.players)
            and set(entry["teams"]) == {t["teamTricode"] for t in self.sides.values()}
            and set(self.players) == set(self.teams),
            "Inconsistent teams or active population",
        )
        self.primary, self.extra = split_actions(events["actions"])
        self.order = {n: i for i, n in enumerate(self.primary)}
        self.ticks = {n: elapsed(a) for n, a in self.primary.items()}
        self.verify()
        self.crew = {}

    def verify(self):
        periods = defaultdict(list)
        totals = Counter()
        for n, a in self.primary.items():
            pid = a["personId"]
            if pid in self.names and a.get("playerName"):
                self.names[pid].add(normalize(a["playerName"]))
            code = event_code(a)
            check(
                a["period"] <= self.box["period"]
                and a["teamId"] in {0, *self.side_for},
                "Invalid period or team",
            )
            if code in (12, 13):
                periods[a["period"]].append(code)
                check(
                    self.ticks[n] == period_end(a["period"] - int(code == 12)),
                    "Unexpected period boundary",
                )
            if a["actionType"] in PARTICIPANT and 0 < pid < 10_000_000:
                check(
                    self.teams.get(pid) == a["teamId"]
                    and self.side_for[a["teamId"]] == a["location"],
                    "Acting player on wrong team",
                )
            if a["actionType"] in SCORES:
                check(pid in self.players, "Score without active player")
                totals[a["location"]] += points(a)
        check(
            set(periods) == set(range(1, self.box["period"] + 1))
            and all(codes == [12, 13] for codes in periods.values()),
            "Incomplete period feed",
        )
        for side, t in self.sides.items():
            roster = self.rosters[side]
            check(
                roster
                == {pid for pid, team in self.teams.items() if team == t["teamId"]}
                and t["score"]
                == totals[side]
                == self.logs.loc[list(roster), "PTS"].sum(),
                "Team scores or rosters differ",
            )
        check(totals["h"] != totals["v"], "Tied final")

    def lineup(self, side, n):
        i = 5 if side == "h" else 0
        return self.crew[n][i : i + 5]

    def note(self, reason, actions=()):
        self.observations.append(
            {"game": self.id, "reason": reason, "actions": list(actions)}
        )

    def events(self, assists):
        """Align to the existing RAPM field names while retaining fractional clocks."""
        rows = []
        for n, (h, v) in score_states(self).items():
            a = self.primary[n]
            t = event_code(a)
            tick = self.ticks[n]
            left = period_end(a["period"]) - tick
            mmss = round(left / 10)
            desc = {key: None for key in DESCRIPTION.values()}
            for item in [a, self.extra[n]] if n in self.extra else [a]:
                key = DESCRIPTION[item["location"]]
                check(desc[key] is None, "Two descriptions on one side")
                desc[key] = item["description"]
            team = self.sides.get(self.side_for.get(a["teamId"]), {})
            row = dict(
                game_id=self.id,
                event_num=n,
                event_type=t,
                event_action_type=0,
                period=a["period"],
                minute_game=tick / 600,
                time_remaining=self.length / 600 - tick / 600,
                wc_time_string=None,
                time_quarter=f"{mmss // 60:02}:{mmss % 60:02}",
                minute_remaining_quarter=left // 600,
                seconds_remaining_quarter=(left % 600) / 10,
                **desc,
                score=f"{h} - {v}" if h is not None else None,
                away_score=v,
                home_score=h,
                score_margin=h - v if h is not None else None,
                person1type=0,
                player1_id=a["personId"],
                player1_name=a["playerName"],
                player1_team_id=a["teamId"],
                player1_team_city=team.get("teamCity"),
                player1_team_nickname=team.get("teamName"),
                player1_team_abbreviation=team.get("teamTricode"),
            )
            for role in (2, 3):
                row[f"person{role}type"] = 0
                for col in (
                    "id",
                    "name",
                    "team_id",
                    "team_city",
                    "team_nickname",
                    "team_abbreviation",
                ):
                    row[f"player{role}_{col}"] = None
            row["player2_id"] = assists.get(n)
            row["video_available_flag"] = a["videoAvailable"] or 0
            row["team_leading"] = (
                None if h is None else "TIE" if h == v else "Home" if h > v else "Away"
            )
            row.update(zip(SLOTS, self.crew[n]))
            row["game_date"] = self.date
            rows.append(row)
        final = next(r for r in reversed(rows) if r["home_score"] is not None)
        check(
            final["home_score"] == self.sides["h"]["score"]
            and final["away_score"] == self.sides["v"]["score"],
            "Final score changed",
        )
        return rows
