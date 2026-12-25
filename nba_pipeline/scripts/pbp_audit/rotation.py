"""Reconcile rotation intervals, substitution order and free-throw credit."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

from .events import PARTICIPANT, elapsed, event_code, period_end
from .score import points
from .snapshot import check


class RotationGap(ValueError):
    """The rotation API has not supplied a complete five throughout."""


def minutes(text):
    m = re.fullmatch(r"PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?", text)
    check(m and (m[1] or m[2]), "Invalid minutes")
    return int(m[1] or 0) * 60 + float(m[2] or 0)


def checked_spans(sets, rosters, game_id, team_ids):
    """Finish identity checks on both teams before considering a timing fallback."""
    teams = {}
    check(len(sets) == 2, "Expected two game rotations")
    for table in sets:
        side = {"HomeTeam": "h", "AwayTeam": "v"}[table["name"]]
        check(side not in teams, "Repeated rotation team")
        teams[side] = []
        columns = table["headers"]
        check(
            len(columns) == len(set(columns))
            and {
                "GAME_ID",
                "TEAM_ID",
                "PERSON_ID",
                "IN_TIME_REAL",
                "OUT_TIME_REAL",
            }.issubset(columns),
            "Invalid rotation columns",
        )
        for values in table["rowSet"]:
            check(len(values) == len(columns), "Invalid rotation row")
            row = dict(zip(columns, values))
            check(
                row["GAME_ID"] == game_id and row["TEAM_ID"] == team_ids[side],
                "Wrong game or team in rotation",
            )
            begin, end = row["IN_TIME_REAL"], row["OUT_TIME_REAL"]
            who = row["PERSON_ID"]
            check(who in rosters[side], "Rotation player is not on the team")
            teams[side].append((begin, end, who))
    return teams


def rotation(sets, rosters, length, game_id, team_ids):
    """Use half-open intervals for playing time. Never cross a game boundary."""
    timeline = {}
    totals = Counter()
    for side, rows in checked_spans(sets, rosters, game_id, team_ids).items():
        spans = []
        for begin, end, who in rows:
            if (
                any(t is None or int(t) != t for t in (begin, end))
                or not 0 <= begin <= end <= length
            ):
                raise RotationGap("Bad interval")
            spans.append((int(begin), int(end), who))
            # A player can appear in two same-clock substitutions and log zero seconds.
            totals[who] += int(end - begin)
        changes = {}
        for t in sorted({0} | {i for span in spans for i in span[:2] if i < length}):
            five = tuple(sorted(p for begin, end, p in spans if begin <= t < end))
            if len(five) != 5 or len(set(five)) != 5:
                raise RotationGap("Incomplete or overlapping rotation")
            changes[t] = five
        timeline[side] = changes
    if any(sum(totals[p] for p in roster) != 5 * length for roster in rosters.values()):
        raise RotationGap("Incomplete rotation minutes")
    return timeline, totals


def checked_crew(g, players):
    ids = set(players)
    by_team = [tuple(sorted(ids & g.rosters[s])) for s in ("v", "h")]
    check(
        len(players) == len(ids) == 10 and all(len(v) == 5 for v in by_team),
        "Bad lineup identity",
    )
    return by_team[0] + by_team[1]


def clock_key(event):
    return event["period"], elapsed(event)


class Cloud:
    """Keep the original timeline separate from the engine's possession order."""

    def __init__(self, g):
        self.rows = {}
        self.fives = {}
        self.changes = {}
        self.trips = {}
        self.outgoing = set()
        self.attempts = {}
        self.possession_order = defaultdict(list)
        self.orders = {}
        first = set()
        for i, play in enumerate(g.cloud):
            a = play["raw"]
            n = a["actionNumber"]
            check(
                type(n) is int and n not in self.rows and a["event_order"] not in first,
                "Non-unique cloud play",
            )
            first.add(a["event_order"])
            check(
                int(a["game_id"]) == int(g.id)
                and int(a["date"]) == int(g.date.strftime("%Y%m%d"))
                and a["season"] == 2027
                and not a["playoffs"]
                and a["period"] <= g.box["period"],
                "Cloud scope differs",
            )
            self.rows[n] = a
            self.orders[n] = i
            self.possession_order[clock_key(a)].append(n)
            if play["lineupValid"]:
                self.fives[n] = checked_crew(g, play["players"])
        check(self.fives, "No explicit lineups")
        last_foul = {}
        last_personal = {}
        for n, a in sorted(self.rows.items(), key=lambda x: x[1]["event_order"]):
            key = clock_key(a)
            tick = key[1]
            desc = a.get("description") or ""
            kind = a["actionType"].lower()
            crew = self.fives.get(n)
            if crew is not None and not self.changes:
                self.changes[tick] = crew
            if kind == "substitution":
                if desc.startswith("SUB out:") and tick != period_end(key[0] - 1):
                    self.outgoing.add((n, *key, a["person_id"]))
                if crew is not None:
                    self.changes[tick] = crew
            if kind == "foul" and crew is not None:
                last_foul[key] = crew
                if not re.search(
                    r"technical|flopping|defensive.?3.?second|hanging",
                    desc,
                    re.IGNORECASE,
                ):
                    last_personal[key] = crew
            if kind == "freethrow" and key in last_foul:
                tech = (
                    "technical" in g.primary.get(n, {}).get("description", "").lower()
                )
                self.trips[n] = (
                    last_foul[key] if tech else last_personal.get(key, last_foul[key])
                )
            if a.get("assister_id") and n in g.primary:
                attempt = g.primary[n]
                if (
                    kind in ("2pt", "3pt")
                    and a.get("shotResult") == "Made"
                    and attempt["actionType"] == "Made Shot"
                    and clock_key(attempt) == key
                ):
                    self.attempts[n] = (a["person_id"], a["assister_id"])

    def coverage(self, g):
        """Reconstruct a continuous five from explicit starting and subbed lineups."""
        check(0 in self.changes, "Missing opening five")
        ticks = sorted(self.changes)
        totals = Counter()
        for t, stop in zip(ticks, ticks[1:] + [g.length]):
            check(0 <= t <= stop <= g.length, "Bad substitution clock")
            for p in self.changes[t]:
                totals[p] += stop - t
        return {
            s: {tick: crew[start : start + 5] for tick, crew in self.changes.items()}
            for s, start in (("v", 0), ("h", 5))
        }, totals

    def match(self, n, event):
        a = self.rows.get(n)
        if not a or n not in self.fives or clock_key(a) != clock_key(event):
            return None
        kind = a["actionType"].lower()
        code = {
            "freethrow": 3,
            "rebound": 4,
            "turnover": 5,
            "foul": 6,
            "violation": 7,
            "substitution": 8,
            "timeout": 9,
            "jumpball": 10,
            "ejection": 11,
            "period": 12,
        }.get(kind, 0)
        if kind in ("2pt", "3pt") and a.get("isFieldGoal"):
            code = 1 if a.get("shotResult") == "Made" else 2
        if code != event_code(event):
            return None
        crew = self.trips.get(n, self.fives[n])
        actor = event["personId"]
        if (
            event["actionType"] in PARTICIPANT
            and 0 < actor < 10_000_000
            and (actor != a["person_id"] or actor not in crew)
        ):
            return None
        return crew


def check_minutes(g, times, cloud_fallback):
    check(not (set(times) - set(g.players)), "Unknown player in rotation")
    for side, roster in g.rosters.items():
        check(
            sum(times[pid] for pid in roster) == g.length * 5,
            f"Bad five-player minutes for {side}",
        )
        for pid in roster:
            seconds = times[pid] / 10
            box = minutes(g.players[pid]["statistics"]["minutes"])
            season = g.logs.at[pid, "MIN"]
            check(pid in times or (season == 0 and box == 0), "Missing active player")
            if cloud_fallback:
                check(
                    abs(seconds - box) <= 0.501,
                    "Fallback minutes differ from official box",
                )
            else:
                check(
                    abs(seconds / 60 - season) <= 0.501,
                    "Rotation minutes differ from player log",
                )
            g.diagnostics["minutes_checked"] += 1
            if abs(seconds / 60 - season) > 0.501:
                g.diagnostics["minute_log_conflicts"] += 1
            if abs(seconds - box) > 1.01:
                g.diagnostics["live_box_time_conflicts"] += 1


def physical(g, changes):
    """The two sides may substitute between different attempts at one clock."""
    subs = defaultdict(list)
    fouls = defaultdict(list)
    for n, a in g.primary.items():
        if a["actionType"] == "Substitution":
            subs[(g.ticks[n], g.side_for[a["teamId"]])].append(g.order[n])
        if a["actionType"] == "Foul":
            fouls[(g.ticks[n], a["period"])].append(g.order[n])
    ticks = {s: sorted(changes[s]) for s in ("v", "h")}

    def crew(order, t, at_start, at_end):
        players = ()
        for s in ("v", "h"):
            switches = subs.get((t, s))
            take_next = at_start or (not at_end and switches and max(switches) < order)
            i = (bisect_right if take_next else bisect_left)(ticks[s], t)
            players += changes[s][ticks[s][max(i - 1, 0)]]
        return players

    before, at_foul = {}, {}
    for n, a in g.primary.items():
        t = g.ticks[n]
        at_start = t == period_end(a["period"] - 1)
        at_end = t == period_end(a["period"])
        prior_fouls = [v for v in fouls.get((t, a["period"]), []) if v < g.order[n]]
        target = (
            max(prior_fouls)
            if a["actionType"] == "Free Throw" and prior_fouls
            else g.order[n]
        )

        before[n] = crew(g.order[n], t, at_start, at_end)
        at_foul[n] = crew(target, t, at_start, at_end)
    return before, at_foul


def plus_minus(g, crews):
    pm = Counter()
    for n, a in g.primary.items():
        value = points(a)
        if value:
            sign = 1 if a["location"] == "v" else -1
            for i, pid in enumerate(crews[n]):
                pm[pid] += value * sign * (1 if i < 5 else -1)
    return {p: pm[p] for p in g.teams}


def alternatives(g, cloud, physical_crews):
    """Only documented same-clock ambiguities can produce a second assignment.

    A technical trip can be taken by a player who just entered. The data
    engine can also put an away-from-play foul ahead of a substitution in
    possession order, while the underlying timestamps put the sub first.
    """
    for key, sequence in cloud.possession_order.items():
        ordered = [
            (n, g.primary[n])
            for n in sequence
            if n in g.primary and clock_key(g.primary[n]) == key
        ]
        throws = [n for n, a in ordered if a["actionType"] == "Free Throw"]
        if not throws:
            continue
        if any(
            a["actionType"] == "Foul"
            and ("Technical" in a["subType"] or a["subType"] == "Defense 3 Second")
            for _, a in ordered
        ):
            yield "technical_trip", {n: physical_crews[n] for n in throws}
        if len(throws) != 1 or g.primary[throws[0]]["subType"] != "Free Throw 1 of 1":
            continue
        for n, a in ordered:
            if a["actionType"] != "Foul" or a["subType"] != "Away From Play":
                continue
            if not any(
                cloud.rows[k]["actionType"].lower() == "substitution"
                and cloud.orders[k] > cloud.orders[n]
                and cloud.rows[k]["event_order"] < cloud.rows[n]["event_order"]
                for k in sequence
            ):
                continue
            start = cloud.orders[sequence[0]]
            previous = next(
                (
                    cloud.fives[v["raw"]["actionNumber"]]
                    for v in reversed(g.cloud[: start + 1])
                    if v["raw"]["actionNumber"] in cloud.fives
                ),
                None,
            )
            prior = [k for k, tick in g.ticks.items() if tick < key[1]]
            if previous and prior and g.crew[prior[-1]] == previous:
                yield "away_from_play", {throws[0]: previous}


def reconcile(g, cloud, chronological):
    expected = g.logs.PLUS_MINUS.to_dict()
    if plus_minus(g, g.crew) == expected:
        return
    solutions = []
    for reason, patch in alternatives(g, cloud, chronological):
        if not any(g.crew[n] != five for n, five in patch.items()):
            continue
        if not all(g.primary[n]["personId"] in five for n, five in patch.items()):
            continue
        if plus_minus(g, {**g.crew, **patch}) == expected:
            solutions.append((reason, patch))
    check(len(solutions) == 1, "No unique supported free-throw sequence")
    reason, patch = solutions[0]
    g.crew.update(patch)
    g.note(reason, patch)
    g.diagnostics["credit_resolved_games"] += 1


def assign_lineups(g):
    cloud = Cloud(g)
    fallback = False
    try:
        changes, times = rotation(
            g.rotation["resultSets"],
            g.rosters,
            g.length,
            g.id,
            {s: t["teamId"] for s, t in g.sides.items()},
        )
    except RotationGap:
        changes, times = cloud.coverage(g)
        fallback = True
        g.note("verified_cloud_rotation")
        g.diagnostics["rotation_fallback_games"] += 1
    check_minutes(g, times, fallback)
    chronological, g.crew = physical(g, changes)
    substitutions = set()
    switches = set()
    for n, a in g.primary.items():
        if a["actionType"] == "Substitution":
            key = clock_key(a)
            switches.add(key)
            if key[1] != period_end(key[0] - 1):
                substitutions.add((n, *key, a["personId"]))
    if substitutions != cloud.outgoing:
        check(not fallback, "Both rotation and substitution feed disagree")
        g.diagnostics["revised_substitution_games"] += 1
        g.note("revised_substitutions")
    else:
        for n, a in g.primary.items():
            if fallback or clock_key(a) in switches:
                match = cloud.match(n, a)
                if match:
                    g.crew[n] = match
    reconcile(g, cloud, chronological)
    check(
        plus_minus(g, g.crew) == g.logs.PLUS_MINUS.to_dict(),
        "Player plus/minus differs",
    )
    return cloud
