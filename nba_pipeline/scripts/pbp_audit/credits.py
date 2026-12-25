"""Independent event-to-player score, exposure and counting-stat checks."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from .events import PARTICIPANT, normalize
from .score import points
from .snapshot import check

FIELDS = (
    "PTS",
    "FGM",
    "FGA",
    "FG3M",
    "FG3A",
    "FTM",
    "FTA",
    "REB",
    "OREB",
    "DREB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
)
PERSONAL = {
    "Shooting",
    "Personal",
    "Offensive",
    "Loose Ball",
    "Personal Take",
    "Offensive Charge",
    "Flagrant Type 1",
    "Flagrant Type 2",
    "Away From Play",
    "Transition Take",
    "Double Personal",
    "Clear Path",
}
TECHNICAL = {
    "Technical",
    "Defense 3 Second",
    "Double Technical",
    "Flopping",
    "Delay Technical",
    "Hanging Technical",
    "Too Many Players Technical",
    "Bench",
}


def one_name(g, n, side, label, exclude=None):
    alias = normalize(label)
    matches = {p for p in g.lineup(side, n) if p != exclude and alias in g.names[p]}
    check(len(matches) == 1, f"Ambiguous secondary role at {n}")
    return matches.pop()


def assister(g, cloud, n, a):
    """A numerical source ID must agree with the scorer, five and official label."""
    match = re.search(r"\(([^()]+)\s+\d+\s+AST\)", a["description"])
    check(match, "Unparsable assist tag")
    label = normalize(match[1])
    active = {p for p in g.lineup(a["location"], n) if p != a["personId"]}
    possible = {p for p in active if label in g.names[p]}
    pair = cloud.attempts.get(n)
    if pair and pair[0] == a["personId"] and pair[1] in possible:
        g.diagnostics[
            "two_source_assists" if len(possible) == 1 else "disambiguated_assists"
        ] += 1
        return pair[1]
    check(len(possible) == 1, f"Unresolved assist at {n}")
    g.diagnostics["revised_assists" if pair else "label_only_assists"] += 1
    return possible.pop()


def turnover_after_sub(g, n, a):
    """An outgoing player can be charged with the turnover on a lost jump ball.

    Keep the statistical attribution and the physical five separate. Require
    both the outgoing sub and jump ball before accepting this exception.
    """
    if a["actionType"] != "Turnover" or "Lost Ball" not in a["description"]:
        return False
    order = list(g.primary)
    pos = g.order[n]
    if pos < 2:
        return False
    jump = order[pos - 1]
    if (
        g.primary[jump]["actionType"] != "Jump Ball"
        or g.primary[jump]["period"] != a["period"]
        or not 0 <= g.ticks[n] - g.ticks[jump] <= 30
    ):
        return False
    for other in reversed(order[: pos - 1]):
        move = g.primary[other]
        if g.ticks[other] != g.ticks[jump] or move["period"] != a["period"]:
            return False
        if move["actionType"] == "Substitution" and move["personId"] == a["personId"]:
            g.diagnostics["post_sub_turnovers"] += 1
            g.note("turnover_after_jump", [other, jump, n])
            return True
    return False


def check_roles(g, cloud):
    totals = defaultdict(Counter)
    assists = {}
    rebounds = defaultdict(list)
    for n, a in g.primary.items():
        kind = a["actionType"]
        side = a["location"]
        subtype = a["subType"]
        pid = a["personId"]
        label = a["description"]
        if n in g.extra:
            aux = g.extra[n]
            key = "STL" if kind == "Turnover" else "BLK"
            action = "STEAL" if key == "STL" else "BLOCK"
            name = aux["description"].split(f" {action} (")[0]
            who = aux["personId"] or one_name(g, n, aux["location"], name)
            check(
                who in g.lineup(aux["location"], n) and normalize(name) in g.names[who],
                f"Secondary player differs at {n}",
            )
            totals[who][key] += 1
            if not aux["personId"]:
                g.diagnostics["named_blocks"] += 1
        if not 0 < pid < 10_000_000:
            continue
        if kind == "Foul":
            check(subtype in PERSONAL | TECHNICAL, "Unrecognized foul definition")
            if subtype in TECHNICAL:
                continue
        if kind not in PARTICIPANT | {"Foul"}:
            continue
        check(g.teams.get(pid) == a["teamId"], f"Wrong team at {n}")
        if kind in PARTICIPANT and pid not in g.lineup(side, n):
            check(turnover_after_sub(g, n, a), f"Primary actor off court at {n}")
        stats = totals[pid]
        stats["PTS"] += points(a)
        if kind in ("Made Shot", "Missed Shot"):
            made = kind == "Made Shot"
            three = a["shotValue"] == 3
            check(a["shotValue"] in (2, 3) and a["isFieldGoal"] == 1, "Invalid shot")
            stats["FGA"] += 1
            stats["FGM"] += made
            stats["FG3A"] += three
            stats["FG3M"] += made and three
            if "AST)" in label:
                check(made, "Assist on a miss")
                who = assister(g, cloud, n, a)
                assists[n] = who
                totals[who]["AST"] += 1
        elif kind == "Free Throw":
            stats["FTA"] += 1
            stats["FTM"] += points(a)
        elif kind == "Foul":
            stats["PF"] += 1
            if subtype == "Double Personal" and " PF)" in label:
                # One row may explicitly charge a second player. Some
                # games instead have two ordinary one-player rows.
                match = re.search(r", (.+?) \(\d+ PF\)", label)
                check(match, f"Incomplete double personal at {n}")
                opposite = "h" if g.side_for[a["teamId"]] == "v" else "v"
                other = one_name(g, n, opposite, match[1])
                totals[other]["PF"] += 1
        elif kind == "Turnover":
            stats["TOV"] += 1
        elif kind == "Rebound":
            match = re.search(r"\(Off:(\d+) Def:(\d+)\)", label)
            check(match, f"Missing rebound breakdown at {n}")
            rebounds[pid].append(tuple(map(int, match.groups())))
            stats["REB"] += 1
    # Edited V3 actions can carry out-of-order or repeated running counters.
    # Check the final off/def totals and the independent number of actions.
    # Do not infer the subtype of an individual rebound from a repeated count.
    for pid, items in rebounds.items():
        off, defense = max(items, key=sum)
        check(off + defense == len(items), "Rebound totals disagree")
        totals[pid]["OREB"] = off
        totals[pid]["DREB"] = defense
        previous = (0, 0)
        for pair in sorted(items, key=sum):
            if (pair[0] - previous[0], pair[1] - previous[1]) not in ((1, 0), (0, 1)):
                g.diagnostics["nonsequential_rebound_counts"] += 1
            previous = pair
    check(set(totals) <= set(g.teams), "Unknown player credited")
    for pid in g.teams:
        for key in FIELDS:
            check(totals[pid][key] == g.logs.at[pid, key], f"{key} differs for {pid}")
        box = g.players[pid]["statistics"]
        for key, field in (
            ("points", "PTS"),
            ("plusMinusPoints", "PLUS_MINUS"),
            ("foulsPersonal", "PF"),
        ):
            if box[key] != g.logs.at[pid, field]:
                g.diagnostics[f"live_box_{field.lower()}_conflicts"] += 1
        g.diagnostics["appearances"] += 1
        for key in FIELDS:
            g.diagnostics[key] += totals[pid][key]
    return assists
