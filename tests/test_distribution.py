"""Distribution contracts for source checkouts and pip-installed wheels."""
from importlib import metadata
from pathlib import Path
import sys
import unittest

import AnastrisTNG

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(AnastrisTNG.__file__).resolve().parent


class DistributionTest(unittest.TestCase):
    def test_bundled_licenses(self):
        for name in ("illustris_python/LICENSE.md", "pytreegrav/LICENSE.txt"):
            with self.subTest(name=name):
                self.assertTrue((PACKAGE / name).is_file())

    @unittest.skipUnless(sys.version_info >= (3, 11), "tomllib requires Python 3.11")
    def test_dependency_source(self):
        import tomllib

        with (ROOT / "pyproject.toml").open("rb") as file:
            config = tomllib.load(file)
        self.assertIn("dependencies", config["project"]["dynamic"])
        self.assertNotIn("dependencies", config["project"])
        fields = config["tool"]["setuptools"]["dynamic"]
        self.assertEqual(fields["dependencies"]["file"], ["requirements.txt"])

    def test_installed_metadata(self):
        if PACKAGE == ROOT / "src" / "AnastrisTNG":
            self.skipTest("Source checkout loaded instead of an installed wheel")
        dist = metadata.distribution("AnastrisTNG")
        self.assertEqual(Path(dist.locate_file("AnastrisTNG")).resolve(), PACKAGE)
        self.assertEqual(dist.version, AnastrisTNG.__version__)

        # Compare parsed requirements so formatting and specifier order are immaterial.
        try:
            from packaging.requirements import Requirement
        except ImportError:
            self.skipTest("PEP 508 parser unavailable")
        lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        expected = [Requirement(line) for line in lines if line.strip() and not line.startswith("#")]
        self.assertCountEqual([Requirement(item) for item in dist.requires or ()], expected)
