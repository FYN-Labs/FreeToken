from __future__ import annotations

import runpy
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


class MacOSPackagingTest(unittest.TestCase):
    def test_intel_macos_and_rosetta_builds_are_rejected(self):
        with patch("platform.system", return_value="Darwin"), patch(
            "platform.machine", return_value="x86_64"
        ), self.assertRaisesRegex(
            RuntimeError,
            "native Apple Silicon arm64 Python.*Intel Macs.*Rosetta",
        ):
            runpy.run_path(str(ROOT / "setup.py"), run_name="__main__")


if __name__ == "__main__":
    unittest.main()
