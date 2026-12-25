# Codex Scratchpad

Short-term session memory. Durable rules belong in AGENTS.md / CLAUDE.md.

## 2026-12-24 — Research pipeline verification

Run the impact, audit and scoring tests from the repository root so imports resolve through `nba_pipeline`. All 184 focused tests passed without running the live job or publishing any data.

## 2026-12-21 — Maintained rolling RAPM library

Dec 22 follow-up. The [shared R2 reader](VPM_DAILY_RUNNER.md#known-limits) rechecks Wrangler once after an HTTP 401 on an object or listing. All 28 offline reader tests passed. Simulated collection of 434 games and 501 reports repeated only the interrupted page after OAuth rotation.

Use [RAPM library](RAPM_LIBRARY.md) for current and completed windows, peaks, eras, career comparisons, player histories and the private file inventory. Use the complete ID-based release for all three sites, including component ranks and Stats. Historical corrections are applied to checked copies. The opt-in nightly handoff updates current results after VPM readback. Its local checkout must remain accessible. For the boundary between local output and publication see [impact refresh](VPM_DAILY_IMPACT.md).

The [score audit](RAPM_SOURCE_CHECKS.md) covers the 434-game sample through December 21. Check the player and team sums even when the combined game total passes. Use the [appearance check](RAPM_SHOOTING_CHECKS.md#separate-missing-games-from-missing-players) to separate omitted games from missing player rows. Use the combined review to compare shot credit and period endings separately. These checks stay out of the nightly run and VPM.

The [daily lineup check](RAPM_SOURCE_CHECKS.md#check-the-lineup-in-the-daily-input) also checks scorer presence and player plus/minus in the actual release input. Keep a matching release pointer when the daily file advances. Review the flagged events before changing any attribution rule.

The same check compares the V3 elapsed clock with the event clock. [Test the clock and the Flagg lineup separately](RAPM_SOURCE_CHECKS.md#isolate-a-clock-or-lineup-change). The comparison files stay private. The nightly job continues to use the registered inputs.

## 2026-12-20 — Optional Databallr impact refresh

- After VPM preview readback and pruning, the nightly runner can call the local Databallr refresh. See [VPM_DAILY_IMPACT.md](VPM_DAILY_IMPACT.md). The hook remains off. ShellCheck and 15 isolated mock cases passed. No live run or scheduler change.

## 2026-11-25 — Nightly VPM fixed: node refused under ~/Documents under launchd

- Nov 20-25 runs all died at `wrangler auth token`. The captured stderr showed node itself got `EPERM` opening `wrangler.js` below `~/Documents`, while bash and Python could read the checkout. `databallr_r2_read.py` now runs wrangler from a copied pnpm closure in `~/Library/Caches/rapm-databallr-wrangler/`, and any wrangler failure now puts its redacted stderr in the nightly log. A second problem was a stall: `api.cloudflare.com` resolves IPv6-first and this network has no IPv6 egress. R2 GETs now give each address 10 s to connect and alternate families. Canonical `VPM_DAILY_RUNNER.md`; tests `tests/test_databallr_r2_read.py`. Uncommitted.

## 2026-11-23 — Scoring Impact + rZTOV build daily for 2026-27

- `scripts/run_scoring_rztov_daily.py` builds both boards for the season in progress with the fit frozen at 2026 and promotes to `results/scoring_rztov_daily/2027/current` only when the 42-check audit and the frozen-rows check pass. First build `20261123T213052Z-g247`: 389 current-season rows, rows through 2026 identical to the frozen artifacts. Canonical `SCORING_RZTOV_DAILY.md`.
- Still open: unscheduled, nothing published, `--solves run` untested, and a live failing run not yet observed. The Cloudflare job replaces this runner (plan doc and databallr issues #2559-#2562).
