# How to check the score behind RAPM

Use the [RAPM library](RAPM_LIBRARY.md) to look up released numbers. The
[December 21 local score audit](../results/v4_quality/2027/20261221/score-audit.html)
answers a different question. How much does the one-year result move if a
shot is credited to the players on the floor when it happened?

Pick a game, step through the shots, then select a name to see the effect
on that player. The page works offline. The comparison uses one 2026–27
regular-season sample throughout. Do not compare the two columns to an
earlier release or treat either column as a VPM update.

## Check the lineup in the daily input

The [lineup check](../scripts/audit_rapm_lineups.py) reads an event file and
the player log from the [pinned snapshot](#what-counts-as-evidence). Run it
from `nba_pipeline`. Use the corrected parquet that supplied the release.
A later snapshot can verify a shorter run if it contains every game on
every date through that run. Keep the original release pointer with the
event file when the daily source advances.

```sh
PY=../.venv/bin/python
"$PY" -B scripts/audit_rapm_lineups.py "$RAW" \
  --snapshot "$OUT/evidence" --sha256 "$PIN" --release "$RELEASE" --strict
```

Here `PIN` is the independently recorded evidence index hash. The release
mode checks the event file against `scoring_source`, the season, game count
and last game date in `release.json`. For a private comparison use
`--raw-sha256 "$RAW_PIN"` in place of `--release "$RELEASE"`, with the hash
from that run's receipt. This mode never labels an input as released.

The JSON counts differences in team points, player points, plus/minus and
scorer presence separately. `disagreements` lists games and events with
scoring or lineup differences. The clock check covers every event.
`fractional_clocks` counts event clocks with tenths. `lost_tenths_events`
and `lost_tenths_games` count where elapsed time retains finer detail.
With `--strict`, exit 1 means either check needs review. Ambiguous clocks,
invalid identities, bad coverage, hash failures or changes during the read
stop the audit.
A match only checks scoring events at shot time. Substitutions and retained
possession free throws can still change credit at the possession boundary.

On December 22 at 15:35 UTC, [the saved December 21 input](../results/v4_quality/2027/20261221/lineups/424.json)
matched all 95,573 points across 424 games through December 20. The lineups
at the time of each make disagreed with 2,479 of 9,332 player plus/minus
lines. The [434-game daily sample](../results/v4_quality/2027/20261221/lineups/434.json)
matched all 97,755 points with 2,611 differences in 9,552 lines. The
[reconstruction](../results/v4_quality/2027/20261221/lineups/compare.json)
matched all 9,552, subject to the substitution choices below.

Start with the [21 missing scorers](../results/v4_quality/2027/20261221/lineups/scorer-review.csv)
common to both daily files. Twelve baskets were at the period boundary.
Game 0022600142 accounts for four baskets and two free throws in the third
quarter. Three other free throws need same-clock review. A complete set of
ten IDs can still have the wrong players. Keep all review outputs private.

## Isolate a clock or lineup change

Open the [private RAPM comparison](../results/v4_quality/2027/20261221/clock-review/index.html).
Choose the game date, window and one of these tests. The December 20
baseline is the saved release. The December 21 baseline adds ten games
in a separate run. Both use the existing correction for game 0022600265.
The comparison holds the previous seasons and model settings fixed.

- **Clock · elapsed time** recovers tenths from the V3 `minute_game` field
  in the daily file. The importer keeps only whole seconds in
  `seconds_remaining_quarter`. Multiply elapsed minutes by 600 and
  round to the nearest tenth-of-a-second tick. Subtract from the end of
  the period, using 7,200 ticks per regulation quarter and 3,000 per
  overtime. The audit rejects times outside the period, clocks off the
  tenth and disagreement at the precision shared by the two fields.
  The check leaves the source untouched.
- **Clock · matched events** restores tenths only on unambiguous matches
  in the separate reconstruction. The December 21 run matches 20,036
  clocks. Elapsed time recovers 20,045. The two tests can give slightly
  different results.
- **Lineup · Flagg Q3 only** restores Cooper Flagg for the 137 events
  where the daily file seats him during the third quarter of 0022600142.
  His rotation covers that whole period. The test keeps the daily clock
  and all other events. His one-season net changes from +2.336 to +2.520
  through December 21. His four baskets and two free throws now have him
  on the floor at the end of the possession. Fifteen other missing
  scorers remain.

At 15:51 UTC on December 22, restoring elapsed tenths changed the count of
possession rows in 297 of 424 games through December 20 and 299 of 434
through December 21. On the larger sample, 127 of 501 one-season ratings
and 29 of 753 three-season ratings moved at least 0.10. Count changes
using ratings rounded to three decimals, as displayed. These comparisons
do not change released results. The [private receipt](../results/v4_quality/2027/20261221/clock-review/receipt.json)
has SHA-256 `7c5cebed15873f5a710644f74ed42f9e50e026e363c77b6a33ece3479d2a0877`.

## When three-point attempts differ

Open the [player shooting comparison](../results/v4_quality/2027/20261221/shooting-audit.html#player-203999)
or follow the [shooting checks](RAPM_SHOOTING_CHECKS.md) to reproduce it.
This uses the 424 games shared with the frozen advanced totals. The
score and possession checks below use all 434 games in the evidence.
Team heaves and changes in the official game log can both affect the
comparison. Keep provider possessions and free-throw trips fixed when
isolating a difference in shooting.

## What counts as evidence

1. Start with the dated regular-season analytics manifest and every listed
   game's analytics object. Require exactly the same games, dates and
   players in the official game logs, NBA Stats play-by-play, rotation
   feed and final box scores. Record a hash of every original file.
2. Keep integer tenths through the period boundary, including overtime.
   Rebuild scores from makes in the order used by the possession processor.
   Verify every team's points in every period. Count differences in the
   original feed order separately from differences after sorting same-clock
   actions by event number. These counts overlap.
3. Require ten distinct players in two groups of five. Verify rotation game,
   team and player IDs before considering any fallback. Sum half-open
   intervals and compare playing time to the official rounded player log.
   For incomplete rotation intervals, require explicit lineups, a matching
   substitution sequence and individual times within 0.501 seconds of the
   final box. A player can play zero seconds.
4. Reconcile points, shooting, rebounds, assists, steals, blocks, turnovers
   and personal fouls for each player in each game. Match every box-score
   assist to a teammate on the floor. A shared surname needs a matching
   scorer and assister ID at the same clock. Check offensive and defensive
   rebound **totals**. A repeated running counter cannot establish the
   subtype of one rebound.
5. Check individual plus/minus. For disputed technical or away-from-play
   trips only, require a single supported sequence that matches the log.
   Record every such decision. Plus/minus helped select those few lineups,
   so its agreement there is conditional. An outgoing player can receive
   a turnover immediately after losing a jump ball without returning to
   the floor.
6. Run the existing possession processor with two free-throw prices. Actual
   points must match the final score in each game. The estimate uses each
   shooter's same-sample percentage rounded to three decimals. Both reads
   must yield identical exposures and identical possession boundaries.

## How to interpret the two columns

A player can shoot a technical free throw while the other team retains
the ball. A substitution can change the ten players before a possession
ends. Attaching all points to the final lineup can preserve the combined
game total while changing the team scores or player plus/minus.

**End** uses the Parent possession rows with the repaired clock and score
state. **Shot** moves the player share of the scoring credit to the offensive
and defensive units at the attempt. Exposure, clock and score adjustment,
centering and penalties stay fixed. Both solves use the same normal matrix.
The only change to the player part of the right-hand side is
`Z.T @ attempt_prices - X_players.T @ possession_points`.
Each side must balance to zero. The unchanged system must agree within
`1e-7` with an independent augmented LSQR solve. Neither solve changes
the registered definition, historical fits or player profiles.

This is a sensitivity test. Individual play review, an equivalent historical
rebuild, and out-of-sample checks would be needed to decide whether a
different attribution rule predicts better. Keep the result outside the
[maintained set](RAPM_LIBRARY.md#which-result-to-use).

## Run offline

Use the pipeline Python from `nba_pipeline/`. This tool only supports the
2026–27 regular season. Keep the raw files, checksums, generated tables and
HTML in an owner-only folder outside tracked source. The reader makes no
network calls. Nothing here invokes the nightly job, edits original season
files or switches a release.

Set `DAY` to the last played game day in the manifest, `MANIFEST` to
the PBP analytics v1 season manifest and `LEAGUE` to the NBA Stats
LeagueGameLog JSON for all regular-season players. In `OFFICIAL` keep
`stats-pbp-<id>.json` (PlayByPlayV3), `official-box-<id>.json` (live final
box) and `rotation-<id>.json` (GameRotation), with ten-digit game IDs.
In `CLOUD` keep the matching analytics game files named by unpadded game ID
and `.json`. Use a fresh `OUT` on every run. A capture writes through a
private staging directory and refuses to replace an existing folder.

```sh
set -eu
umask 077
PY=../.venv/bin/python
mkdir -m 700 "$OUT"
"$PY" scripts/audit_current_pbp.py pack --through "$DAY" \
  --manifest "$MANIFEST" --league "$LEAGUE" --official "$OFFICIAL" \
  --cloud "$CLOUD" --destination "$OUT/evidence" > "$OUT/evidence.sha256"
"$PY" scripts/audit_current_pbp.py build "$OUT/evidence" \
  --sha256 "$(cat "$OUT/evidence.sha256")" --compare-fit \
  --destination "$OUT/comparison"
PIN=$(cat "$OUT/comparison/receipt.sha256")
"$PY" scripts/audit_current_pbp.py verify "$OUT/comparison" \
  --snapshot "$OUT/evidence" --receipt-sha256 "$PIN"
"$PY" scripts/report_pbp_comparison.py "$OUT/comparison" \
  --snapshot "$OUT/evidence" --receipt-sha256 "$PIN" --output "$OUT/score-audit.html"
```

Keep the printed receipt hash independently for later verification. Without
`--snapshot`, verification checks the code, receipt, output inventory and
artifact hashes only. Without `--compare-fit`, the audit omits the player
comparison and the HTML renderer refuses that input. A failed check calls
for source review. Never copy these tables into `raw_data`, `processed` or
a release folder to bypass the [nightly checks](VPM_DAILY_IMPACT.md).

## Reference check through December 21, 2026

At 06:52 UTC on December 22 the local frozen comparison covered 434 games,
211,513 events, 85,956 possessions, 3,508 team periods, 97,755 points,
75,935 field goal attempts, 22,844 assists and 9,552 appearances.

- Of 55,815 scoring events, 660 changed the credited team or the set of
  players. The team changed on 132 free throws in 103 games, including 114
  technical attempts. The 93 makes affected 78 games. The set of ten
  changed on 560 events. Both changed on 32.
- End credit differed from the game logs on 146 team scores and 1,598
  player-game plus/minus values. Shot credit matched all of them. Of 501
  players, 139 moved by at least 0.10 points per 100 possessions. The mean
  absolute net change was 0.071 and the largest was 0.359.
- The source order had 66 running-score discrepancies in 45 games.
  Recomputing in the processor's order changed 310 sparse scoreboard rows
  in 184 games. Both teams matched every official period total.
- Six games needed reconstructed rotation coverage. Five games needed
  a same-clock free-throw decision. The late player logs and final boxes
  disagreed on 31 plus/minus values, two scoring totals and three foul
  totals. Four player logs disagreed with the physical times beyond minute
  rounding. All exceptions stay in the private evidence or receipt.
- A repeat capture produced the same input hash. Two comparison builds
  produced matching hashes on all five output tables. An isolated Scoring
  Impact and rZTOV run passed all 42 reconciliation checks and left
  46,123 frozen rows across four tables unchanged at 06:53 UTC.

## Check period endings separately

The [combined review](../results/v4_quality/2027/20261221/possession-audit.html#period-203999)
uses the same baseline for two independent questions. One changes the
players who receive scoring credit. The other adds a possession when a
period ends with one or more misses after the last recorded possession.
Do not add their effects. Both fits are retrospective diagnostics.

For the second question, use the game clock, then event number at a shared
clock. Match each attempt to the next recorded possession in its own
period. Compare that mapping with the original game-wide accumulation.
Only accept a trailing sequence of misses followed by same-team rebounds,
with an explicit period end and matching substitutions. Keep the five
players on each side at the last attempt. Do not recover a make, a free
throw or a change of possession using this rule. Older seasons contain
all three and need a separate review.

Reuse the original possession records and prices. The Parent fit adds
zeroes. The Russell ShotQuality v2 comparison prices every field goal
and uses the same three-decimal free-throw rates as the Parent baseline.
It includes all 6,327,218 historical attempts in the shot model, adds
the current attempts once and keeps only the new season's prices. It
uses the original shot context, shooter and shooter-season stages.
Only the diagnostic uses these refitted prices. The daily VPM model has
its own inputs. Reconcile every expected point, including the misses,
by possession, period and game before running the revised comparison.

For each result, check the standard LSQR solve against an independent
factorization of the same regularized system. Use unrounded values and
require agreement on each player's classification at 0.10. The exported
CSVs show three decimal places, which can change the apparent count.
The [per-player comparison](../results/v4_quality/2027/20261221/periods/period_comparison.csv)
also retains both unrounded solves. In the [attempt list](../results/v4_quality/2027/20261221/periods/attempts.csv),
`credited_at` is the next standard terminal event number. A blank means
there was no later possession in that game. `last_attempt` identifies
the final shot in that period.

At 07:20 UTC on December 22, 229 of 75,935 field-goal attempts fell after
the period's last possession in the December 21 evidence. All were misses.
The standard calculation carried 208 into a later period (198.73 expected
points) and lost 21 at game end (19.93 expected points). Closing 199
possessions in 151 games increased the sample from 85,956 to 86,155. Two
sequences contained substitutions. All 96,782 attempts including free throws
then reconciled in the same period. Two runs produced byte-identical player
and attempt CSVs. The largest difference across the independent solves was
under 0.000085 points per 100.

| One-year result | Players moving at least 0.10 (501 total) | Mean absolute change | Largest absolute change |
| --- | ---: | ---: | ---: |
| Parent RAPM | 44 | 0.0425 | 0.2292 |
| Russell ShotQuality v2 RAPM | 31 | 0.0344 | 0.1800 |

To reproduce after the score comparison, keep the existing `OUT` and `PIN`
and use a new output directory for another run.

```sh
"$PY" -B scripts/audit_rapm_periods.py "$OUT/comparison" \
  --receipt-sha256 "$PIN" --output "$OUT/periods"
PERIOD_PIN=$(cat "$OUT/periods/receipt.sha256")
"$PY" -B scripts/audit_rapm_periods.py "$OUT/comparison" \
  --receipt-sha256 "$PIN" --verify "$OUT/periods" --period-sha256 "$PERIOD_PIN"
"$PY" -B scripts/report_pbp_comparison.py "$OUT/comparison" \
  --snapshot "$OUT/evidence" --receipt-sha256 "$PIN" \
  --periods "$OUT/periods" --period-sha256 "$PERIOD_PIN" \
  --output "$OUT/possession-audit.html"
```

The December 21 period receipt is
`aa8c8321a5e27adee1f4477b1c2017bcfbbe1b8f0850ac2c74fe56a255ad1ff7`.
The model comparison never writes registered inputs or changes the release pointer.
