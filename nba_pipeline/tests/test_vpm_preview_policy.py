"""Test SQ preview labels without running the daily job or reading live data."""

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


with patch.object(sys, "path", sys.path.copy()):
    runner = Path(__file__).resolve().parents[1] / "scripts/vpm_daily/run_vpm_daily.py"
    spec = importlib.util.spec_from_file_location("vpm_preview_runner", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    describe_sq = module.describe_sq


class PreviewPolicyTests(unittest.TestCase):
    def test_date_follows_the_eligible_snapshot_for_that_run(self):
        for date in ("2026-09-20", "2026-11-01"):
            receipt = dict(cut="2026-11-03", last_game_date="2026-11-02", latest_epm_snapshot=date)
            label = describe_sq(receipt, "2026-11-03")
            self.assertIn("strictly before each game", label)
            self.assertIn(f"Latest eligible EPM request was {date}.", label)

    def test_no_date_claim_for_missing_malformed_mismatched_or_same_day_values(self):
        base = dict(cut="2026-11-03", last_game_date="2026-11-02", latest_epm_snapshot="2026-11-01")
        for receipt in (
            {},
            dict(base, latest_epm_snapshot=None),
            dict(base, latest_epm_snapshot="bad"),
            dict(base, cut="2026-11-02"),
            dict(base, latest_epm_snapshot="2026-11-02"),
            dict(base, latest_epm_snapshot="2026-11-03"),
            dict(base, last_game_date="2026-11-03"),
        ):
            with self.subTest(receipt=receipt):
                label = describe_sq(receipt, "2026-11-03")
                self.assertNotIn("Latest eligible", label)
                self.assertNotIn("2026-", label)
