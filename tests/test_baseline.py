"""Smoke test for the baseline CLI without model dependencies or downloads."""

import subprocess
import sys
import unittest
from pathlib import Path


class BaselineTest(unittest.TestCase):
    def test_help_without_site_packages(self):
        script = Path(__file__).resolve().parents[1] / "baselines" / "baseline_qwen_omni.py"
        result = subprocess.run([sys.executable, "-S", str(script), "--help"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--media-root", result.stdout)
