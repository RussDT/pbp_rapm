# Check player shooting against NBA game logs

Run from the basketball workspace with the private [score evidence](RAPM_SOURCE_CHECKS.md)
and a frozen copy of the regular-season PBPStats `nba_rapm/data/outputs/pbp_totals.csv`
from `nba_pipeline`. This offline comparison covers 2026–27. It leaves both sources,
the RAPM inputs, estimates and production tables unchanged.

```sh
cd "$(bin/ws path rapm_research)"
umask 077
D=nba_pipeline/results/v4_quality/2027/20261221
OUT="$(mktemp -d "$D/recheck.XXXXXXXX")/shooting"
.venv/bin/python -B nba_pipeline/scripts/audit_current_shooting.py \
  --evidence "$D/evidence" \
  --evidence-sha256 6630db5c827f6d17f5175a27caa05d7c25fe213dfefbf93ac2563f11c8b2b6d6 \
  --totals "$D/shooting-inputs/pbp_totals.csv" \
  --totals-sha256 a2c8f95be3cb0c2e8030f2bd7379d6b442bbbe65abeea6e8bf903872b944a52d \
  --destination "$OUT"
```

The first saved run lives under `$D/shooting`. For another sample, retain both
input hashes independently at capture and choose a fresh destination. All outputs
belong in private, ignored storage.

- `summary.json` records the game IDs, player counts, discrepancies, code and file
  hashes. Pin its SHA-256 separately before consuming the CSVs. The neighboring
  `summary.sha256` is a convenience copy.
- `players.csv` compares each provider season total to NBA Stats player logs.
  Deltas equal provider minus NBA Stats. The live final box supplies `live_fg3a`.
  Removing the linked heaves from the 3PA delta gives `fg3a_residual`.
- `heaves.csv` ties team attempts to a player via the live event at the same game,
  action, period and clock. The NBA event remains a team attempt.

The provider omits game IDs. Each player's games played constrains which complete
games could be present. Include all remaining games when the player needs every
one, exclude them when the target is met, then repeat. This assumes the same
appearance rules and final-game universe. The audit stops on an ambiguous
assignment, a missing player, a gap or a partial game day. For this capture the
constraints select 424 of 434 games through December 20. All 500 players agree
on made threes, free throws and free throw attempts.

NBA shot events must match each official player-game log. A three is a corner
attempt when `abs(xLegacy) >= 220` and `yLegacy <= 87`. Other valid threes count
above the break. Missing coordinates stop the audit. Live boxes plus 388 team
heaves reproduce provider 3PA, with five players still differing between the
live boxes and NBA Stats.

`matched_3pa_100` holds provider offensive possessions fixed. `matched_ts` keeps
the provider's free throw trip counts and 0.8-point technical adjustment while
substituting NBA points and attempts. Rates are fractions except per-100 values.
Zero denominators produce blank cells. These are diagnostics for this sample.
Recomputing on-floor, teammate, positional or career statistics requires
separate validation of their own inputs and game scope.

## Separate missing games from missing players

For a newer export, freeze a copy of the provider CSV and retain its
SHA-256 at capture. Set `TOTALS` to that file and `PIN` to its saved hash.
Use the same working directory and `D` as above. The evidence has to
cover the same season and every game the export could include.

```sh
.venv/bin/python -B nba_pipeline/scripts/audit_current_shooting.py \
  --coverage-only \
  --evidence "$D/evidence" \
  --evidence-sha256 6630db5c827f6d17f5175a27caa05d7c25fe213dfefbf93ac2563f11c8b2b6d6 \
  --totals "$TOTALS" --totals-sha256 "$PIN"
```

The command reads the pinned manifest, player logs and totals offline,
then prints a JSON report. The reported players' games played must force
a unique set of whole games. The command stops on ambiguous or conflicting
counts. It counts all appearances in omitted games first, then lists players
missing from games that the reported totals include. A player who debuted
in an omitted game counts only in that game.

Exit 0 means the appearance counts match. An incomplete report prints the
gaps and exits 1. A partial date contains both included and omitted games.
The check assumes both sources use the same definition of an appearance.
It never supplies missing rows, writes results or certifies shooting
accuracy. Use the full audit above for shot credits and scoring.

At 16:21 UTC on December 22, the player CSV accounted for 9,531 of 9,552
appearances. The inferred gap was 20 appearances in Phoenix–Minnesota
(`0022600415`) plus player `1641736` in `0022600097`. The older 424-game
capture instead excluded all 10 games on December 21 and had no missing
player rows within its scope. Both comparisons use the same 434-game
NBA snapshot.

## Look up a player

[Open the private shooting review](../results/v4_quality/2027/20261221/shooting-audit.html#player-203999).
Search by team, player or NBA ID. The list orders players by the absolute
difference in three-point attempts. Select **Gap after heaves** to inspect
the five players whose NBA logs differ from the live player boxes.
Each row of the heave table gives the game ID and action number to check
against the saved game. Rates keep the same provider possessions, free-throw
trips and technical adjustment on both sides. The report carries no
network dependencies and never changes a leaderboard.

To recreate the page for the saved audit, run from the research root.
Pass a new output filename outside the source directory. Keep the
expected summary hash separate when verifying another export.

```sh
D=nba_pipeline/results/v4_quality/2027/20261221
.venv/bin/python -B nba_pipeline/scripts/report_shooting_comparison.py \
  "$D/shooting" --summary-sha256 ebabe6fdcad9e04d821a270153dcc064b36a78ed7fd9cd9eb63f75b2769371f3 \
  --output "$(mktemp -d "$D/review.XXXXXXXX")/shooting-audit.html"
```

The renderer checks the summary hash and both CSV hashes before checking
game scope, identities, zone totals and the heave ledger. Each player
has a stable local fragment such as `#player-203999`.
