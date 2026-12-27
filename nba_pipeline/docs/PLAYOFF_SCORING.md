# Playoff and career scoring impact and turnovers

Playoff scoring impact and turnovers for every player since 1996-97, adjusted for
the defenses he faced, on the same scale as the regular-season board
(`HISTORICAL_SCORING_SECURITY.md`). Built by `scripts/build_playoff_scoring.py`;
tests in `tests/test_playoff_scoring.py`. Careers are added up by the databallr API
from this file and the regular seasons it already serves.

## What stays fixed

The formula is the published one. League TS%, turnover break-evens, lane centres and
lane point prices all come from that year's **regular season**, read back out of the
published rows. Nothing is centred on the playoff field, and nothing is fit on 2026-27.

## Opponent adjustment

1. Each team's defense is its regular-season TS% allowed, scoring turnovers forced and
   bad passes forced, solved together with every offense it played and home court.
2. A player's opponents are averaged over his own shots (TS%) or possessions
   (turnovers), game by game.
3. Only part of a regular-season edge shows up in the playoffs, so the average is
   multiplied by the share that does. Playoff games since 1997, each player against his
   own regular season, errors clustered by series:

| Defense | Share kept | Standard error |
| --- | --- | --- |
| TS% allowed | 0.66 | 0.08 |
| Scoring turnovers forced | 0.73 | 0.06 |
| Bad passes forced | 0.56 | 0.06 |

rTS moves by the TS% number. The turnover allowance is scaled by the forced-turnover
share, so a player facing a ball-hawking defense is expected to commit more. Unadjusted
values stay beside every adjusted one (`raw_*`).

Shooters also lose about 1.2 points of TS% in the playoffs whoever they play. That is
left in, because it is not about who a player drew. The TS% share was 0.75, 0.80 and
0.45 across the three decades; the difference is within noise and one number is used.

## Workload and role

| Input | Where it comes from |
| --- | --- |
| Self-created and assisted shots, potential assists | Playoff tracking for 2014-2025 when the player's line covers at least 80% of his shots. Otherwise the box-score estimate, moved by the player's own regular-season miss. |
| Role | Playoff play types from 2014. Before that, his regular-season role plus 0.46 of how far his playoff shot mix moved, less 0.21. |

`turnover_source` is `box_estimated` for every run through 2013, for 2026 (playoff
tracking is not in) and for players tracking misses. Against the 1,431 tracked runs of
200 or more possessions, the estimate misses the scoring allowance by 0.10 turnovers per
100 possessions and the bad-pass allowance by 0.20. The estimated role misses the
tracked one by 0.80 points of TS%.

## Data notes

- Regular-season turnovers and possessions recounted from play-by-play match the
  published 1997-2013 rows exactly and later ones closely.
- The 2002 playoff archive lists every Charlotte event twice, once under the later New
  Orleans team id. The second copy is dropped and possessions come from the box panel.
- 1997-2000 shots use 0.44 per free throw; later seasons use the box panel's shot count.
- 155 short runs have no role or no shots and are not scored.

## Careers

Per-100 numbers are weighted by possessions and rTS, role and zTS by shots, so the
formula still closes for a career. The regular-season board has no rows under 500
possessions, so careers leave those seasons out. Careers start in 1996-97.

## Rebuild

After a postseason, or if finished regular seasons are republished:

```bash
python nba_pipeline/scripts/build_playoff_scoring.py \
  --release-dir <folder of /v1/nba/impact?season=YYYY as YYYY.json> \
  --tracking-dir <playoff tracking folder> \
  --merged-playoffs merged_ps_full.csv.gz --merged-regular merged_rs_full.csv.gz
```

It takes about a minute, writes `results/playoff_scoring/` (not in git) and publishes
nothing. `playoff-scoring.json` goes to `nba-impact/v1/playoff-scoring.json` in R2,
with the owner's go-ahead. `manifest.json` holds the refit shares; compare them with
`CARRYOVER` before changing it.
