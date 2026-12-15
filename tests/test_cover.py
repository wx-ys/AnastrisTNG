"""Replacing snapshot contents must replace family slices and row ownership."""

import unittest

import numpy as np
from pynbody.snapshot import new

from AnastrisTNG.TNGgroupcat import simsnap_cover


class CoverTest(unittest.TestCase):
    def test_replacement_drops_disappearing_family(self):
        target = new(dm=3, gas=2, star=0, bh=0, order="dm,star,gas,bh")
        source = new(dm=0, gas=2, star=0, bh=0, order="dm,star,gas,bh")
        target.dm["obsolete"] = np.arange(3)
        target._family_index()
        source.gas["mass"][:] = [10, 11]
        target._family_index()  # A previous selection can have cached the original mapping.
        simsnap_cover(target, source)
        self.assertEqual(len(target), 2)
        self.assertNotIn("obsolete", target.family_keys())
        np.testing.assert_array_equal(target._family_index(), [0, 0])
        self.assertEqual(len(target.dm), 0)
        self.assertEqual([family.name for family in target.families()], ["gas"])
        np.testing.assert_array_equal(target._family_index(), source._family_index())
        np.testing.assert_array_equal(target.gas["mass"], [10, 11])

    def test_replacement_copies_lazy_row_indices(self):
        target, source = new(gas=2), new(gas=2)
        source._loaded_index = {"gas": np.array([9, 4], dtype=np.int64)}
        simsnap_cover(target, source)
        source._loaded_index["gas"][0] = 99
        np.testing.assert_array_equal(target._loaded_index["gas"], [9, 4])
