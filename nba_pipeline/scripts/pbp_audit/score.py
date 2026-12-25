"""Recover the scoreboard in the order used by the possession processor."""

from __future__ import annotations

from collections import Counter

from .snapshot import check


def points(a):
    if a["actionType"] == "Made Shot":
        check(
            a["shotValue"] in (2, 3)
            and (a["shotValue"] == 3) == ("3PT" in a["description"]),
            "Made shot value differs",
        )
        return a["shotValue"]
    if a["actionType"] == "Free Throw":
        made = " PTS)" in a["description"]
        check(
            made != a["description"].upper().startswith("MISS "), "Ambiguous free throw"
        )
        return int(made)
    return 0


def official_quarters(team, last):
    """Some boxes have a trailing zero placeholder for an unplayed overtime."""
    scores = {}
    for entry in team["periods"]:
        number, value = entry["period"], entry["score"]
        check(
            type(number) is int
            and number > 0
            and number not in scores
            and type(value) is int
            and value >= 0,
            "Invalid period result",
        )
        check(number <= last or value == 0, "Points in an unplayed period")
        scores[number] = value
    check(all(i in scores for i in range(1, last + 1)), "Missing quarter score")
    check(sum(scores.values()) == team["score"], "Period scores do not match final")
    return scores


def score_states(g):
    """Retain the sparse feed shape but remove out-of-sequence running scores.

    The NBA can edit clocks without revising running scores. In particular,
    a replay or the start of a quarter can already include a later free
    throw. Sum only the made attempts and require both independent box
    period totals before using this game for any score-margin feature.
    """
    last = g.box["period"]
    order = sorted(g.primary, key=lambda n: (g.primary[n]["period"], g.ticks[n], n))
    scores = Counter()
    quarters = Counter()
    timeline = {}
    corrections = []
    # The official feed's sequence and the possession processor's event-number
    # tiebreaker can legitimately give different subtotals at the same clock.
    # Count them independently instead of calling every reorder a source error.
    provider = Counter()
    provider_states = {}
    provider_diffs = []
    for n, a in g.primary.items():
        provider[a["location"]] += points(a)
        provider_states[n] = (provider["h"], provider["v"])
    for n in order:
        a = g.primary[n]
        value = points(a)
        if value:
            scores[a["location"]] += value
            quarters[a["period"], a["location"]] += value
        supplied = a["scoreHome"], a["scoreAway"]
        present = [x is not None and x != "" for x in supplied]
        check(present[0] == present[1], "One-sided running score")
        if not present[0]:
            check(not value, "Missing running score on make")
            timeline[n] = (None, None)
            continue
        state = (scores["h"], scores["v"])
        observed = tuple(map(int, supplied))
        if observed != provider_states[n]:
            provider_diffs.append(n)
        if provider_states[n] != state:
            g.diagnostics["ordering_score_differences"] += 1
        if observed != state:
            check(
                a["period"] != last
                or a["actionType"] != "period"
                or a["subType"] != "end",
                "Incorrect final scoreboard",
            )
            corrections.append(n)
        timeline[n] = state
    for side, team in g.sides.items():
        official = official_quarters(team, last)
        for i in range(1, last + 1):
            check(
                quarters[i, side] == official[i],
                f"Wrong score for side {side} period {i}",
            )
            g.diagnostics["team_periods_checked"] += 1
    if provider_diffs:
        g.diagnostics["source_scoreboard_actions"] += len(provider_diffs)
        g.diagnostics["source_scoreboard_games"] += 1
        g.note("source_running_score", provider_diffs)
    if corrections:
        g.diagnostics["scoreboard_games"] += 1
        g.diagnostics["scoreboard_actions"] += len(corrections)
        g.note("recomputed_scoreboard", corrections)
    return timeline
