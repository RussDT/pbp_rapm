"""databallr lineups on raw rows: matching, and what happens when a game is late."""
from urllib.error import HTTPError, URLError

import pandas as pd
import pytest

from nba_pipeline.scripts import apply_cloud_lineups as cloud
from nba_pipeline.scripts.process_rapm_blocks.common import restore_lineups_at_buzzer

HOME, AWAY, BENCH = [1, 2, 3, 4, 5], [11, 12, 13, 14, 15], 6
GAME = "0022600001"
# number, period, clock, event type, player, ten on the floor
TRUE_ROWS = [
    (1, 1, "12:00", 12, 0, HOME),
    (2, 1, "11:40", 1, 1, HOME),
    (4, 1, "11:20", 2, 11, HOME),
    (5, 1, "11:19", 4, 2, HOME),
    (7, 1, "11:00", 8, 5, [1, 2, 3, 4, BENCH]),
    (8, 1, "11:00", 1, BENCH, [1, 2, 3, 4, BENCH]),
    (9, 1, "0:00", 2, 12, [1, 2, 3, 4, BENCH]),
    (10, 1, "0:00", 13, 0, [1, 2, 3, 4, BENCH]),
    (11, 2, "11:50", 5, 5, HOME),
]
KIND = {1: "2pt", 2: "2pt", 4: "rebound", 5: "turnover", 8: "substitution", 12: "period", 13: "period"}


def raw_rows(game_id=GAME, game_date="2026-12-27"):
    rows = []
    for number, period, clock, event, player, _ in TRUE_ROWS:
        # Our file misses the 11:00 substitution and shows period 2 at 0:00.
        rows.append(dict(game_id=game_id, game_date=pd.Timestamp(game_date), event_num=number, period=period,
                         time_quarter=clock, event_type=event, player1_id=player or None,
                         **dict(zip(cloud.HOME_COLS, HOME)), **dict(zip(cloud.AWAY_COLS, AWAY))))
    rows.append({**rows[0], "event_num": 12, "period": 2, "time_quarter": "11:30", "event_type": 4,
                 "player1_id": BENCH, "home_player5": BENCH})
    return pd.DataFrame(rows)


def feed_plays(renumber=0):
    plays = []
    rows = TRUE_ROWS + [(12, 2, "11:30", 4, BENCH, [1, 2, 3, 4, BENCH])]
    for number, period, clock, event, player, home in rows:
        minutes, seconds = clock.split(":")
        plays.append(dict(action_number=number + renumber, period=period, person_id=player,
                          clock=f"PT{int(minutes):02d}M{int(seconds):02d}.40S" if clock != "0:00" else "PT00M00.00S",
                          action_type=KIND[event], shot_result={1: "Made", 2: "Missed"}.get(event),
                          players_on=[] if event == 8 else home + AWAY))
    return plays


@pytest.fixture
def raw_file(tmp_path):
    path = tmp_path / "NBA27.parquet"
    raw_rows().to_parquet(path, index=False)
    return path


def home_five(path, number, game_id=GAME):
    frame = pd.read_parquet(path)
    row = frame[(frame["event_num"] == number) & (frame["game_id"] == game_id)].iloc[0]
    return sorted(int(row[c]) for c in cloud.HOME_COLS)


@pytest.mark.parametrize("renumber", [0, 100, 1])
def test_right_ten_land_on_every_row_even_after_nba_renumbers(raw_file, renumber):
    result = cloud.apply_to_file(raw_file, fetch=lambda _: feed_plays(renumber))
    assert result["fallback"] == {}
    assert home_five(raw_file, 5) == HOME
    for number in (8, 9, 10):  # after the substitution, through the buzzer
        assert home_five(raw_file, number) == [1, 2, 3, 4, BENCH]
    assert home_five(raw_file, 11) == HOME
    assert pd.read_parquet(raw_file)["lineup_source"].eq("cloud").all()


def test_small_clock_correction_still_matches(raw_file):
    plays = feed_plays()
    for play in plays:
        if play["action_number"] in (4, 5):
            play["clock"] = play["clock"].replace("M20", "M18").replace("M19", "M17")
    assert cloud.apply_to_file(raw_file, fetch=lambda _: plays)["fallback"] == {}
    assert home_five(raw_file, 4) == HOME


def test_only_lineups_change_and_restore_brings_them_back(raw_file):
    before = pd.read_parquet(raw_file)
    cloud.apply_to_file(raw_file, fetch=lambda _: feed_plays())
    after = pd.read_parquet(raw_file)
    other = [c for c in before if c not in cloud.LINEUP_COLS]
    pd.testing.assert_frame_equal(after[other], before[other])
    cloud.apply_to_file(raw_file, fetch=lambda _: feed_plays(), today="2026-12-28")
    cloud.restore_file(raw_file)
    pd.testing.assert_frame_equal(pd.read_parquet(raw_file), before)


def test_late_game_keeps_our_lineups_then_catches_up(tmp_path):
    path = tmp_path / "NBA27.parquet"
    late = "0022600002"
    pd.concat([raw_rows(), raw_rows(late)]).to_parquet(path, index=False)

    def first_night(game_id):
        if game_id == late:
            raise cloud.GameNotAvailable(game_id)
        return feed_plays()

    result = cloud.apply_to_file(path, fetch=first_night)
    assert result["fallback"] == {late: "not in the feed yet"}
    assert home_five(path, 8) == [1, 2, 3, 4, BENCH]
    assert home_five(path, 8, late) == HOME

    asked = []
    result = cloud.apply_to_file(path, fetch=lambda g: asked.append(g) or feed_plays(), today="2027-03-01")
    assert asked == [late]
    assert result["fallback"] == {} and result["games"] == 2


def test_mismatched_or_broken_game_is_refused(raw_file):
    before = pd.read_parquet(raw_file)
    wrong_game = [{**p, "person_id": p["person_id"] and p["person_id"] + 500} for p in feed_plays()]
    for plays in (wrong_game, [{"oops": 1}], [{**p, "players_on": []} for p in feed_plays()]):
        result = cloud.apply_to_file(raw_file, fetch=lambda _: plays)
        assert list(result["fallback"]) == [GAME]
        pd.testing.assert_frame_equal(pd.read_parquet(raw_file), before)


def test_a_failed_recheck_keeps_the_good_lineups(raw_file):
    cloud.apply_to_file(raw_file, fetch=lambda _: feed_plays())

    def down(_):
        raise URLError("down")

    result = cloud.apply_to_file(raw_file, fetch=down, today="2026-12-28")
    assert result["fallback"] == {} and result["games"] == 1
    assert home_five(raw_file, 9) == [1, 2, 3, 4, BENCH]


def test_feed_down_stops_asking():
    asked = []

    def down(game_id):
        asked.append(game_id)
        raise URLError("down")

    plays, problems = cloud.fetch_games([str(i) for i in range(400)], fetch=down)
    assert plays == {} and len(problems) == 400
    assert len(asked) <= 12


def test_missing_game_is_not_retried_as_an_outage(monkeypatch):
    monkeypatch.setattr(cloud.time, "sleep", lambda _: pytest.fail("a 404 should not wait"))

    def opener(request, timeout):
        raise HTTPError(request.full_url, 404, "no", None, None)

    with pytest.raises(cloud.GameNotAvailable):
        cloud.fetch_plays(GAME, opener=opener)


@pytest.mark.parametrize("marker", [{"lineup_source": "cloud"}, {"cloud_lineup_valid": True}])
def test_buzzer_repair_leaves_trusted_lineups_alone(marker):
    slots = [f"{side}{i}" for side in "ha" for i in range(1, 6)]
    rows = [dict(zip(slots, HOME + AWAY), game_id=GAME, period=1, time_quarter="0:03"),
            dict(zip(slots, [1, 2, 3, 4, BENCH] + AWAY), game_id=GAME, period=1, time_quarter="0:00")]
    trusted = restore_lineups_at_buzzer(pd.DataFrame([{**r, **marker} for r in rows]))
    assert trusted.loc[1, "h5"] == BENCH
    assert restore_lineups_at_buzzer(pd.DataFrame(rows)).loc[1, "h5"] == 5
