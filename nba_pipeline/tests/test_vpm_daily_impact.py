"""Exercise a temporary copy of the nightly hook with no live jobs or data."""

import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path


class NightlyImpactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pipe = root / "mock pipeline"
        self.impact = self.pipe / "results/v4_impact"
        self.impact.mkdir(parents=True)
        self.checkout = root / "test checkout"
        runner = self.checkout / "scripts/nba-impact/refresh.py"
        runner.parent.mkdir(parents=True)
        runner.touch()
        self.runner = self.impact / "runner-path"
        self.target = self.impact / "publish-target"
        self.receipt = (
            self.pipe
            / "results/estimated_skills/current_refresh_20261219_sq_v1"
            / "preview_publication.json"
        )
        self.receipt.parent.mkdir(parents=True)
        self.receipt.touch()
        (root / "WORKSPACE.yaml").touch()
        ws = root / "bin/ws"
        ws.parent.mkdir()
        ws.write_text(
            '#!/bin/bash\n[[ "$*" == "path nbarapm_next" ]] && echo "/fake next"\n'
        )
        ws.chmod(0o700)
        python = root / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(
            "#!/bin/bash\n"
            'printf "%s\\n" "$@" >> "$HOME/calls"\n'
            'if [[ "${1##*/}" == "$FAIL_JOB" ]]; then exit 19; fi\n'
        )
        python.chmod(0o700)
        source = (
            Path(__file__).resolve().parents[1] / "scripts/vpm_daily/run_nightly.sh"
        )
        script = source.read_text().splitlines()
        for i, line in enumerate(script):
            if line.startswith("PIPE="):
                script[i] = "PIPE=" + shlex.quote(str(self.pipe))
            if line.startswith("TAG="):
                script[i] = "TAG=20261219"
        self.script = "\n".join(script).replace("/usr/bin/osascript", "true")
        self.assertEqual(self.script.count("PIPE=" + shlex.quote(str(self.pipe))), 1)
        self.assertNotIn("/Users/", self.script)

    def nightly(self, fail="", expected=0):
        home = self.pipe.parent
        calls = home / "calls"
        calls.write_text("")
        result = subprocess.run(
            ["/bin/bash", "-c", self.script],
            check=False,
            cwd=home,
            env={"HOME": str(home), "PATH": "/usr/bin:/bin", "FAIL_JOB": fail},
            timeout=10,
        )
        self.assertEqual(result.returncode, expected)
        return calls.read_text().splitlines()

    def test_local_only_and_explicit_target(self):
        self.runner.write_text(str(self.checkout) + "\n")
        args = [
            str(self.checkout / "scripts/nba-impact/refresh.py"),
            str(self.pipe),
            "--as-of",
            "2026-12-19",
            "--next",
            "/fake next",
        ]
        self.assertEqual(self.nightly()[-len(args) :], args)
        self.target.write_text("staging\n")
        args += ["--publish-target-file", str(self.target)]
        self.assertEqual(self.nightly()[-len(args) :], args)

    def test_target_alone_or_quiet_night_cannot_trigger_a_refresh(self):
        self.target.write_text("production\n")
        self.assertNotIn("--as-of", self.nightly())
        self.runner.write_text(str(self.checkout))
        self.receipt.unlink()
        self.assertNotIn("--as-of", self.nightly())

    def test_failures_stop_the_handoff_or_propagate_from_the_refresh(self):
        self.runner.write_text(str(self.checkout))
        self.target.write_text("staging\n")
        for failed in ("run_vpm_daily.py", "publish_vpm_preview.py", "prune_stages.py"):
            self.assertNotIn("--as-of", self.nightly(failed, 19))
        self.assertIn("--publish-target-file", self.nightly("refresh.py", 19))


if __name__ == "__main__":
    unittest.main()
