"""Ensure the private launcher cannot dispatch an unprotected run."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
LAUNCHER = Path(__file__).resolve().parents[1] / "start_system.ps1"


@unittest.skipUnless(POWERSHELL, "PowerShell unavailable")
class PrivateLauncherTests(unittest.TestCase):
    def test_zero_noise_rejected_before_creating_run(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(LAUNCHER),
                 "-Private", "-Sigma", "0", "-Output", str(output)],
                capture_output=True, text=True, errors="replace", timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Private training requires", result.stderr)
            self.assertFalse(output.exists())
