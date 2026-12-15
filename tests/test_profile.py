"""Profile selection and lookup contracts."""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from AnastrisTNG import Profile_1D


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.sim = SimpleNamespace(s=object(), g=object(), dm=object())

    def test_projections_and_family_aliases(self):
        def build(source, **options):
            return {"sample": (source, options)}

        with patch("AnastrisTNG.TNGtools.profile", side_effect=build) as factory, \
                redirect_stdout(io.StringIO()):
            profiles = Profile_1D(self.sim, rmin=2, rmax=8, nbins=4, type="log", zmax=3, weight_by="mass")
        self.assertEqual(factory.call_count, 16)
        for family, view in (("all", self.sim), ("s", self.sim.s), ("Gas", self.sim.g), ("DM", self.sim.dm)):
            for direction in "rRZz":
                target, options = profiles[f"sample-{family}-{direction}"]
                # Existing star-z consumers receive the full selection.
                expected = self.sim if (family, direction) == ("s", "z") else view
                self.assertIs(target, expected)
                args = dict(rmin=2, rmax=8, nbins=4, type="log", weight_by="mass",
                            ndim=3 if direction.islower() else 2)
                if direction in "Zz":
                    args["zmax"] = 3
                self.assertEqual(options, args)
        self.assertEqual(profiles["sample"], profiles["sample-all-R"])
        self.assertEqual(profiles["sample-gas-star-z-r"], profiles["sample-star-r"])

    def test_missing_gas_projections_do_not_hide_other_results(self):
        def build(source, **options):
            if source is self.sim.g and "zmax" in options:
                raise ValueError("no gas")
            return {"source": source}

        with patch("AnastrisTNG.TNGtools.profile", side_effect=build), redirect_stdout(io.StringIO()) as log:
            profiles = Profile_1D(self.sim)
        self.assertEqual(log.getvalue().splitlines()[-2:], ["No gas Z", "No gas z"])
        self.assertIs(profiles["source-g-r"], self.sim.g)
        self.assertIs(profiles["source-dm-z"], self.sim.dm)
        with self.assertRaises(KeyError):
            profiles["source-gas-Z"]

    def test_interrupts_are_not_treated_as_missing_gas(self):
        def build(source, **options):
            if source is self.sim.g:
                raise KeyboardInterrupt

        with patch("AnastrisTNG.TNGtools.profile", side_effect=build), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                Profile_1D(self.sim)
