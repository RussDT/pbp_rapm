# Optional Databallr impact refresh and Cloudflare publication

The [nightly VPM runner](VPM_DAILY_RUNNER.md) can hand a verified preview
to the Databallr impact runner after the existing build, publication and pruning
steps succeed. The hook is off by default. It uses the existing schedule.

## Local refresh

Build the first full local pack using the bootstrap steps in the
Databallr checkout's `docs/features/NbaImpact.md`. From that checkout,
use the pipeline Python environment to pin a verified copy.

```sh
"$PY" scripts/nba-impact/install_runner.py "$P" --activate
```

Here `P` points to this `nba_pipeline` directory. The command installs the
scripts and bundled verifier under `~/.local/share/databallr/nba-impact`.
A full local archive check must pass before the command switches
`results/v4_impact/runner-path`. Omit `--activate` to check a candidate
without switching. Reinstall after changing the runner or reader.
The one-line path can also name a trusted Databallr checkout containing
`scripts/nba-impact/refresh.py` and installed workspace dependencies.
Remove the path file to disable the hook, including Cloudflare publication.

The daily refresh reuses the verified [completed RAPM library](RAPM_LIBRARY.md).
It rebuilds the current one- through five-season tables, the corresponding
player histories, independent peak windows, the 2020s and career comparisons
and the local index when new games arrive. Verify the position, season and
source data in the same release as VPM. A current-only publication carries
all verified RAPM seasons and only current VPM Stats fields. A source or
definition change invalidates affected results. Run the historical repair
command before retrying if the completed input receipt changes.

On macOS, Python stages the forecast sources and roster inputs outside
Documents for Bun. Node verifies temporary copies of the named packs and
pointer. The original pointer must still match after verification. Keep
the pinned runner and the Next model sources accessible to the job.
Only a checkout-based runner needs the Databallr workspace dependencies.

The hook checks for that night's `preview_publication.json`. A quiet night
without a receipt logs a skip. The refresh receives the pipeline root,
`--as-of YYYY-MM-DD` from the original Pacific run date and `--next` from
`bin/ws path nbarapm_next`. It runs in the pipeline virtual environment with
`$HOME/.bun/bin` first on `PATH`.

## Keep the play-type baseline on the same date

The impact runner filters `courtsketch_<year>_rs.csv` in the core
pipeline to the IDs and dates in this snapshot’s game manifest. It
reconstructs the league baseline and each player's role using attempts
after turnovers. Two later games can otherwise change an idle player's
role. The runner checks the team game total and player shooting context
against the regular-season export. When that context matches and only the
role has advanced, it recalculates the role and dependent shooting values
without changing the turnover ledger. It does not edit either upstream CSV.

Missing play types for more than 5% of games, a mismatched shooting
context or a scoring row without a measured role stops the refresh.
Resolve the file or date mismatch and retry the existing cut. The
published role count reports partial coverage. A corrected in-scope sample
changes the local release even with an unchanged preview receipt.
Review an existing same-day remote version before trying to replace it.

## Optional current-season publication

With only `runner-path`, the impact refresh stays local. To opt in to R2
publication, add a regular text file at `results/v4_impact/publish-target`
with exactly one line, either `staging` or `production`. Start with staging.
Do not put credentials in either file. The runner passes the file path to
`refresh.py --publish-target-file`. Invalid files fail before the fit. If the
destination changes or disappears during the fit, the handoff stops. Remove
the target file before the next run to return to local refreshes.

The unattended environment needs `uv`, Node, Bun, the existing pipeline
Python and a scoped R2 credential. Supply `CLOUDFLARE_R2_ENDPOINT`,
`CLOUDFLARE_R2_ACCESS_ID` and `CLOUDFLARE_R2_SECRET_KEY` in the environment.
The publisher uses its own dependencies through
`uv run --no-project --no-env-file --script`. The bucket is
`databallr-datasets`. Staging uses `staging/nba-impact/v1/` and production
uses `nba-impact/v1/`.

The existing refresh lock stays held through the final R2 readback. After
checking the latest VPM receipt and scoring census again, the refresh pins
the SHA-256 of `current-season.json`. The publisher verifies all its blocks
and compares the pointer with the full local release. It sends the current
season, contracts and independent RAPM diagnostics. Reconstructed historical
VPM stays local. Only a separate reviewed release can enable that archive.
Once published, the archive also prevents a nightly release from removing it.

## Retry and recovery

Check `logs/vpm_daily/YYYYMMDD.log` for results. A failed handoff triggers
the nightly failure notification. The verified preview remains published.

After an interruption, retry the impact step alone from the Databallr
checkout. Use the same verified Pacific date in `CUT`, this pipeline root in
`PIPE`, its interpreter in `PY` and the nbarapm-next checkout in `NEXT`.
The following command **can write to the selected R2 destination**.

```sh
"$PY" scripts/nba-impact/refresh.py "$PIPE" --as-of "$CUT" --next "$NEXT" \
  --publish-target-file "$PIPE/results/v4_impact/publish-target"
```

An unchanged cut skips fitting and retries validation and publication.
Existing identical packs are reused. A newer active census, a different
same-date pointer or a lost conditional update stops promotion. Review the
active release before retrying a conflict. Use the manual publisher in
`docs/features/NbaImpact.md` for an approved same-day correction. The
nightly path cannot roll back a release. `--force` only repeats the fit.

## Offline repair of V3 descriptions for scoring

For a whole-season check of official scoring, player credit, physical
rotations and period clocks use the private [score audit](RAPM_SOURCE_CHECKS.md).
That comparison is separate from this single-game description repair and
does not supply inputs to the automatic handoff.

`scripts/vpm_daily/repair_scoring_source.py` builds a separate pair of
regular-season input files when the raw season contains NBA action subtypes
in the description columns. It reads an existing official NBA Stats
`PlayByPlayV3` response with `game.gameId` and `game.actions`. Keep that JSON
and its verified SHA-256 private. It never downloads data, rewrites the
season, changes the published VPM estimate or starts a scoring job.

Use the pipeline interpreter from `nba_pipeline/`. `SOURCE` is the official
response file and `DIGEST` is the SHA-256 of its bytes. Use an empty,
owner-only directory outside the checkout for each attempt.

```sh
OUT="$(mktemp -d)"
../.venv/bin/python scripts/vpm_daily/repair_scoring_source.py \
  --season 2027 --game-id 0022600265 --source "$SOURCE" --source-sha256 "$DIGEST" \
  --raw raw_data/NBA27.parquet --processed processed/RAPM27.parquet \
  --output-root "$OUT"
```

Pass `$OUT/raw_data/NBA27.parquet` and `$OUT/processed/RAPM27.parquet` to a
private scoring build only after `$OUT/receipt.json` appears. It records
source and output hashes, code hashes, per-shooter FT evidence, action and
possession counts and assist resolution. An already corrected input produces
byte-identical copies with status `unchanged`. An unrecognized edit or
unresolved action stops the repair. Rerun the normal
[scoring reconciliation](SCORING_RZTOV_DAILY.md) before using a new board.

The helper matches each primary action by number and verifies event type,
period, clock, player, team and scoreboard. It reads named fields, attaches
official steals and blocks to their parent plays, and preserves the existing
lineups. Only literal subtype substitutions are eligible. The existing RAPM
processor must reproduce every original possession exactly. Its FT rates
come from single-shooter, FT-only scoring sequences ending on an FT in other
games of the same processed cut. Each shooter needs at least two agreeing
observations on all three target columns. The game is replayed with these
expected FT rates and checked again with actual FT outcomes against the
official points. Both replays must have identical possession identities.
The helper compares the schemas and all rows outside the game after writing.

For game `0022600265`, the official response retrieved at 01:07:00 UTC on
2026-12-21 had 478 primary actions and 26 secondary rows. In the December 20
cut, 431 descriptions matched the subtype instead of the full text. The
private replay recovered 204 possessions from 27, 90 makes, 76 three-point
attempts, 62 assist tags and the 112–117 final. The standard scoring
resolver assigned 60 of the tags and left two ambiguous. Preserve those
unresolved credits when comparing against a feed with explicit assister IDs.
