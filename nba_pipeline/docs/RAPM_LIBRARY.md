# Maintained NBA RAPM library

Start at [the local index](../results/v4_impact/rapm-library/index.html)
on the model machine. The page opens without a server. Use **Open in** to choose
Next, Legacy or Databallr. Paste a maintained board ID such as
`reb-23_26-all` or a link from any site into search. The page selects the
outcome, four seasons and the 2025–26 ending year. Use the arrows beside
**Ends in** to move by one year. If a table starts later or ends earlier,
**End in** jumps to the nearest supported year at the selected length.
The address keeps the filters on reload. The [window list](../results/v4_impact/rapm-library/windows.csv)
includes each board ID, date, exposure, model status, coverage notes and
three local links. [Older files](../results/v4_impact/rapm-library/files.csv) are an
inventory and stay available for research. Use the
[career list](../results/v4_impact/rapm-library/career.csv) for direct links
to all eight peak, era and career comparisons on each of the three sites.

## Read the coverage note

The [period counts](../results/v4_impact/rapm-library/periods.csv) list
regular seasons and playoffs separately. For Parent RAPM, assisted points,
rim assists, dunks, dunk assists and Russell ShotQuality, the note counts
shots and free throws after a period’s final recorded possession. These
events can affect the sample even when no points were scored. A carried
attempt can increase expected points in the next period. At game end
there is no next possession. Russell ShotQuality v2 remains a completed
season diagnostic under review. The [private comparison](RAPM_SOURCE_CHECKS.md#check-period-endings-separately)
tests a different last-possession rule on one frozen sample. The published
numbers keep the original rule.

## Follow one player

Open [Player history](../results/v4_impact/rapm-library/players.html)
from the index. Search by name or NBA ID. Select one to five seasons,
then choose a row to see that outcome over time. The phone menu above
the chart also changes the outcome. Choose Net, Off or Def and click
a point to select the ending season. The hollow point uses games so far.
A gap means there is no estimate. An earlier appearance can carry into a
longer window without playing in its final season.

**Ranks** uses everyone in the selected league table. Expand the chart
history for a link to each fit. A new lookup opens on the highest net
estimate for the selected table. Returning from a player keeps that player.
Only maintained results enter this local file. The existing nightly handoff
rebuilds it with the inventory.

## Reconcile earlier files

Open **Files** or the [combined inventory](../results/v4_impact/rapm-library/inventory.csv).
Search by filename or paste a path. **Earlier CSVs** covers the separate
`rapms/master_results` folder. **Registry** uses paths relative to the
RAPM research checkout. Compare a combined window with an available
maintained table for the same years. For an older decomposition the link
opens Parent RAPM as a reference. It does not promote the old file.

Use **Exact copies** to find identical files and **Name conflicts** to see
when the same name points to different contents. The index checks the
overall ratings for matching player IDs where possible. Review both sources
when the breakdown differs. A player can have the same net in both copies
but different free-throw or residual values. **Needs review** catches
unknown families and missing or changed registry files. The index is
read-only with respect to every original file.

## Which result to use

- For overall impact in a given period, choose **Parent RAPM**. Use
  one through five seasons together. Net is offense plus defense per
  100 possessions, with positive defense meaning fewer points allowed.
  The fit includes teammates, opponents and season and phase effects.
- For a mechanism such as rim frequency, choose that outcome in the same
  length and ending season. The sample depends on the question. Rebound
  rate uses rebound chances. Three-point accuracy uses three-point attempts.
  The different mechanisms overlap. Do not add them together.
- For the ten-part explanation of Parent, use the completed **Big Board**.
  Both sides must reconstruct the same parent fit. For the forward estimate
  use the verified **VPM** preview. Earlier Alt3, DECOMP, Net DECOMP and
  TD550 tables with VPM in the filename stay in the research inventory.
- A player's league ranks and percentiles come directly from the selected
  fit. Windows can contain earlier playing time after a player retires.
  Profiles only list seasons with a measured one-year appearance.

## Peaks, eras and career

Select **Peak 2Y** through **Peak 5Y** to compare each player's best rolling
result. The player must have appeared in the window's final season. Net,
offense and defense have separate best years. Ties prefer the most recent
season. For a split that adds back to the net peak use the offense and
defense at that net peak.

A decade or career table uses one Parent RAPM fit with no age adjustment.
The 2000s run from 2000–01 through 2009–10, the 2010s from 2010–11 through
2019–20, and the 2020s from 2020–21 through the latest verified games.
Career coverage begins in 1996–97. Verify the player IDs and possession
totals against the one-year fits. Keep earlier name-based rankings and
age-adjusted lifetime models in the file inventory.

All four sortable values in the window tables have their own league rank.
Each completed Parent breakdown also has component ranks and percentiles.
Compare players at their primary position in the ending season for Stats.
An older player can be in a rolling league table after their last appearance
without receiving a new position percentile or a new current rating.

## Coverage and updates

The 2026–27 release contains 2,040 completed windows across 17 outcomes,
plus 80 current windows across 16 outcomes. The oldest start in 1996–97.
Dunk frequency, dunk assists, block recovery and Russell ShotQuality v2
start in 2013–14. Completed windows include the regular season and playoffs.
The season-to-date sample adds the verified current regular season. Russell
v2 and the ten-part explanation end in 2025–26. The 18 saved comparisons
stay outside the normal menu. See the note on each window for partial early
lineups and the affected 2000–01 shooting samples.

The [research registry](RAPM_TABLE_REGISTRY.md) defines the outcomes and
tracks experiments. Databallr's `scripts/nba-impact/rapm-library.json`
specifies the admitted families and first supported years. The release
and its receipts determine which results are available. A new file,
timestamp or registry entry alone cannot promote a result.

The [nightly handoff](VPM_DAILY_IMPACT.md) reads the confirmed VPM preview,
checks the game census, updates all five lengths for each eligible current
outcome, updates the peaks, current decade and career tables, verifies the
profiles and league results, then refreshes the index. Keep the
[standalone runner](VPM_DAILY_IMPACT.md#local-refresh) selected by
`results/v4_impact/runner-path` available. Install a fresh copy after
changes to the code or the model definitions. Without a publication target the handoff
writes only local impact files. The existing preview has its own publisher.

The index and player lookup show **games pending** when the additional
regular-season games in local play-by-play fall after the last game in
the release. Compare the counts and check time before using current
ratings. The notice names VPM when the game list and readback agree with
local play-by-play. It also flags a shortfall in league shooting totals.
If a refresh fails, the runner can rebuild this notice from the previous
release without changing the ratings or publishing anything. The notice
clears when a new library build confirms that the ratings have caught up.

## Repair or verify

For questions about scoring, the [score audit](RAPM_SOURCE_CHECKS.md)
compares the NBA logs with each team and player in a game. An exact rerun
confirms that the same inputs yield the same table. It cannot tell you
whether a free throw went to the right lineup. The two checks are separate.

Run these commands in the Databallr checkout. Set `P` to this
`nba_pipeline` directory and `PY` to the research environment's Python.
Wait for any scheduled refresh to finish. A shared lock protects both jobs.

```sh
"$PY" scripts/nba-impact/rapm_update.py "$P" --jobs 4
node --import tsx scripts/nba-impact/verify.mjs "$P/results/v4_impact/release.json" --all
```

The update checks the raw inputs, roster identities, game boundaries,
season coverage and solver settings. It fits affected windows against
corrected copies, preserves the original research files and reuses verified
results. The release pointer changes only after validation. Keep the prior
release if any check fails. On first setup follow `docs/features/NbaImpact.md`
in Databallr for the initial pack. Rebuild with `refresh.py --archive` when
upgrading the VPM Stats projections or correcting historical positions. For the model details, verification
rules and rollover procedure see `docs/features/NbaRapmLibrary.md` there.

To refresh only the index after a change in the inventory or runner path,
run `"$PY" scripts/nba-impact/rapm_catalog.py "$P"`. Check the last game,
count, current windows, saved links and exclusions. Confirm new game IDs
in the upstream feed before interpreting an unchanged day as a failed run.
