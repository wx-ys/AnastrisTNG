"""Stellar photometry must work through pynbody and the public functions."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, call

import numpy as np
from pynbody import new
from pynbody.array import SimArray

import AnastrisTNG
from AnastrisTNG import TNGsnapshot


class PhotometryTest(unittest.TestCase):
    def test_derived_fields_use_the_original_column_and_solar_magnitude(self):
        snap = new(dm=1, star=2)
        solar = np.array([5.55, 5.45, 4.78, 3.29, 5.12, 4.64, 4.53, 4.51], dtype=np.float32)
        magnitudes = np.stack([solar, solar + 2.5])
        snap.s["GFM_StellarPhotometrics"] = magnitudes.copy()
        for column, band in enumerate("UBVKgriz"):
            with self.subTest(band=band):
                for field, expected in ((band + "_mag", magnitudes[:, column]),
                                        (band + "_lum", [1.0, 0.1])):
                    function = getattr(TNGsnapshot, field)
                    self.assertIs(getattr(AnastrisTNG, field), function)
                    self.assertEqual(function.__name__, field)
                    for result in (snap.s[field], function(snap.s)):
                        self.assertIsInstance(result, SimArray)
                        np.testing.assert_allclose(result, expected, rtol=1e-6)
        np.testing.assert_array_equal(snap.s["GFM_StellarPhotometrics"], magnitudes)

    def test_luminosity_uses_supplied_stellar_magnitudes(self):
        snap = new(dm=1, star=2)
        snap.s["r_mag"] = np.array([4.64, 2.14])
        np.testing.assert_allclose(TNGsnapshot.r_lum(snap), [1., 10.])

    def test_missing_photometry_reports_once_and_retries(self):
        field = "GFM_StellarPhotometrics"
        sim = MagicMock()
        sim.__getitem__.side_effect = [OSError("transient"), np.arange(8)[None, :]]
        with redirect_stdout(io.StringIO()) as output:
            np.testing.assert_array_equal(TNGsnapshot.g_mag(sim), [4])
        self.assertEqual(output.getvalue(), f"Need '{field}' of star \n")
        self.assertEqual(sim.__getitem__.call_args_list, [call(field), call(field)])

        sim.__getitem__.side_effect = KeyError(field)
        with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(KeyError, field):
            TNGsnapshot.z_mag(sim)
        self.assertEqual(output.getvalue(), f"Need '{field}' of star \n")
