# databallr Lineups on Raw Play-by-Play

`scripts/apply_cloud_lineups.py` replaces the ten players on each raw row with
the ones in the databallr play-by-play (`/v1/nba/games/{game_id}/pbp`). The rest
of our raw file stays ours: events, points, possessions and names.

## Why

Our lineups come from NBA rotation times. They show the next period's players at
0:00 and can miss a substitution made in the same second as a play. Share of
player-games whose plus-minus matches the official box score exactly:

| Lineups | 2023-24 to 2025-26 (84,486 player-games) |
| --- | ---: |
| Raw file | 81.7% |
| Raw file with the 0:00 repair | 88.6% |
| databallr | 99.4% |

Older seasons, 40 games each, about 800 player-games a season:

| Season | Ours with the 0:00 repair | databallr |
| --- | ---: | ---: |
| 1997-98 | 90.2% | 96.1% |
| 2002-03 | 92.4% | 99.3% |
| 2007-08 | 93.6% | 98.3% |
| 2012-13 | 92.1% | 98.1% |
| 2015-16 | 87.3% | 99.3% |
| 2018-19 | 89.4% | 99.8% |
| 2021-22 | 92.1% | 100.0% |

## How a game is matched

A play number counts only when the period and player agree and the clocks are
within 3 seconds. NBA renumbers
plays after a game, and seasons before 2013-14 use different numbers. Other rows
match on period, clock, player and type of play. Rows with no lineup of their own,
such as substitutions, take the one from the play before or after in that period.

A game is taken only when 98% of its plays match, 95% of its rows get ten players,
and the player with the ball is on the floor in 98% of shots, free throws and
turnovers. In 1,120 sampled games from 1996-97 to 2022-23 and 2026-27, one was
refused (0020200327). All 6,572 games from 2021-22
through 2025-26 passed, and so did all 465 of 2026-27 through December 26.

## When a game is late or missing

- The game keeps our own repaired lineups that morning, and the log says which
  one and why. The next run tries it again.
- After repeated failed requests the script stops asking and leaves every
  remaining game as it was. The daily job carries on either way.
- Games from the last 14 days are read again each run, because NBA edits plays.
  If that read fails, the lineups from the earlier run stay.

Changed rows carry `lineup_source = "cloud"`, and `restore_lineups_at_buzzer`
leaves them alone. Lineups from before the change are kept in
`raw_data/lineup_backup/`, and `--restore` puts them back.

## Running it

`daily_rapm_update.sh` runs it for the current season after the lineup repair and
before enrichment. For completed seasons:

```bash
python nba_pipeline/scripts/apply_cloud_lineups.py 97 26 ALL
```

Then rebuild the processed files. A season takes three to five minutes to fetch.

## What a rebuild would move

The current season comes from this feed in the daily job, so completed seasons
need one rebuild or multi-season ratings will mix both sources. Everything built
on the raw or processed files moves: rolling and time-decay RAPM, DECOMP and Net
DECOMP, the no-prior TD550 VPM, the scoring and turnover boards, clean net rating
and the databallr RAPM library. The nightly VPM Preview already reads databallr
plays for the current season. Its completed seasons come from saved targets.

Movement against today's files, in points per 100:

| Rating | Offense median / max | Defense median / max | Net median / max |
| --- | ---: | ---: | ---: |
| RAPM 2023-24 to 2025-26 (3,000+ possessions) | 0.18 / 1.51 | 0.12 / 0.90 | 0.13 / 0.80 |
| Selected VPM (v61, `dmap_a100`, 431 recent players) | 0.10 / 0.85 | 0.06 / 0.46 | 0.07 / 0.53 |

The VPM row reruns the saved September 1, 2026 parent, which reproduces exactly
from its atoms, with 2021-22 through 2025-26 swapped. It includes the buzzer
possessions and holds the priors, shot-quality corrections and earlier seasons
fixed. The rank correlation is 0.998. A zero-prior solve at 1000/2000 moves about
twice as much (net 0.13 / 0.85). That is only a rough guide to the no-prior VPM,
which solves ten components separately and was not rerun.
