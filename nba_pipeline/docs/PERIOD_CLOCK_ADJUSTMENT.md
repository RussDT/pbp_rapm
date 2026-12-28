# Period-Clock Adjustment

`rapm.py --period-clock` adjusts ratings for how much time is left in the
quarter when a possession starts. It is off by default, and no published rating
uses it.

## Why

Possessions that start with a few seconds left score far less than normal ones.
Some players are on the floor for more of them than others, so the drop leaks
into their offense, and with the opposite sign into their defense. The
rubberband surface cannot absorb this because it is zero at a tied score.

## Method

- One indicator per band of time left at the start of the possession, with
  narrow bands near the buzzer (`PERIOD_CLOCK_EDGES` in `rubberband_model.py`).
- The bands are unpenalized and solved jointly with the players.
- Output files get a `clk` token. `*_period_clock_effects.csv` holds the curve,
  in points per 100 against the average possession.

```bash
python nba_pipeline/scripts/rapm.py RAPM 24 26 ALL \
  --pure --rubberband --season-effects --period-clock \
  --off-alpha 2000 --def-alpha 4000
```

`03_run_rapm_analysis.py` does not pass the flag through yet.

## Buzzer fixes this depends on

1. A period's last possession was dropped when its final shot missed at the
   buzzer, because the team rebound is logged at 0:00. Buzzer makes were kept.
   Rebuilding 2021-22 through 2025-26 restores 9,132 possessions (0.7%).
2. Raw rows at 0:00 usually list the next period's lineups. In 2023-24 through
   2025-26 the player who made a buzzer shot was in the credited lineup 76% to
   82% of the time. After the fix it is 98% to 100%. This changes the lineup on
   about 1,500 to 1,800 existing possessions per regular season.

Lineups now come from the databallr plays when a game lines up, and fix 2 covers
only the games that keep our own. See [databallr Lineups](./CLOUD_LINEUPS.md).
The numbers below were measured with our own repaired lineups.

Total points per season stay within 7 of the old files. Fifteen of the 1.3 million
old terminal rows are no longer terminal.

## Results

Ridge penalties 2000/4000, season effects, rubberband, regular season plus
playoffs, players with 3,000+ offensive possessions. Shift means the rating
without the clock term minus the rating with it, in points per 100.

| Seasons | Offense median / max | Defense median / max | Net median / max |
| --- | ---: | ---: | ---: |
| 2023-24 to 2025-26 | 0.12 / 0.67 | 0.09 / 0.52 | 0.07 / 0.28 |
| 2021-22 to 2023-24 | 0.15 / 0.96 | 0.12 / 0.71 | 0.07 / 0.34 |

Centers such as Zubac, Sabonis and Valanciunas lose offense and gain defense
once the clock is included. Offense and defense shifts nearly cancel.

Held-out gain in squared error per possession when only the player ratings
change (the clock curve is given to both sides), 95% intervals by game:

| Test | Gain |
| --- | ---: |
| 2021-22 to 2023-24, 8 folds by game | 85e-6 [30, 140] |
| 2023-24 to 2025-26, 8 folds by game | 78e-6 [22, 134] |
| Next season 2024-25, regular season | 173e-6 [64, 281] |
| Next season 2025-26, regular season | 66e-6 [-41, 173] |

The gain is small, and unclear in the last test. No 2026-27 results were used.
These tests ran in a separate solver, not through `rapm.py`.

## Before using it in production

- The daily job rebuilds only the current season. Rebuild every completed season
  once, or multi-season solves will mix old and new possession files.
- Boards frozen on the old files will not reproduce exactly after a rebuild.
- Only the RAPM target was tested with the clock term.
