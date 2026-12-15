"""SubLink unit conventions for individual progenitors and whole branches."""
import unittest
from unittest.mock import patch

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from AnastrisTNG import TNGmergertree as trees
from AnastrisTNG.TNGunits import groupcat_units


class TreeUnitsTest(unittest.TestCase):
    def setUp(self):
        self.scales = {99: 1.0, 97: 0.8317, 94: 0.57}
        self.h = np.float64(0.6774)
        self.tree = {
            "SnapNum": np.array([99, 97, 94], dtype="i4"),
            "SubfindID": np.array([5, 7, 12], dtype="u8"),
            "SubhaloID": np.array([10, 11, 12]),
            "FirstProgenitorID": np.array([11, -1, -1]),
            "NextProgenitorID": np.array([-1, 12, -1]),
            "MainLeafProgenitorID": np.array([11, 11, 12]),
            "SubhaloMassType": np.ones((3, 6), dtype="f4"),
            "SubhaloPos": np.arange(9, dtype="f4").reshape(3, 3),
            "GroupVel": np.ones((3, 3), dtype="f4"),
            "SubhaloVel": np.ones((3, 3), dtype="f4"),
            "SubhaloBfldDisk": np.ones(3, dtype="f4"),
            "SubhaloIDMostbound": np.array([2**63, 2**63 + 1, 2**63 + 2], dtype="u8"),
        }
        loader = patch.object(trees, "loadTree", side_effect=lambda *args, **kwargs: self.tree.copy())
        loader.start()
        self.addCleanup(loader.stop)
        header = patch.object(trees, "loadHeader", side_effect=self.header)
        self.headers = header.start()
        self.addCleanup(header.stop)

    def header(self, path, number):
        return {"Time": self.scales[number], "HubbleParam": self.h, "Omega0": 0.3089}

    def test_per_epoch_branch_broadcasting(self):
        result = trees.galaxy_evolution("local", 99, 5, fields=list(self.tree))
        scale = np.array(list(self.scales.values()))
        np.testing.assert_array_equal(result["a"], scale)
        np.testing.assert_allclose(result["SubhaloPos"], self.tree["SubhaloPos"] * scale[:, None] / self.h)
        np.testing.assert_allclose(result["GroupVel"], self.tree["GroupVel"] / scale[:, None])
        np.testing.assert_allclose(result["SubhaloBfldDisk"], self.h / scale**2)
        self.assertEqual(result["SubhaloPos"].units, units.kpc)
        self.assertEqual(result["SubhaloVel"].dtype, np.dtype("f4"))
        self.assertEqual(result["SubhaloIDMostbound"].dtype, np.dtype("u8"))
        np.testing.assert_array_equal(result["SubhaloIDMostbound"], self.tree["SubhaloIDMostbound"])
        self.assertNotIsInstance(result["SubfindID"], SimArray)

    def test_progenitors_use_their_own_epoch(self):
        fields = ["SubhaloPos", "GroupVel", "SubhaloBfldDisk", "SubfindID", "SubhaloIDMostbound"]
        result = trees.merger_history("local", fields=fields)
        self.assertEqual(result["numMergers"], 1)
        for prefix, row in (("First-", 1), ("Next-", 2)):
            a = self.scales[self.tree["SnapNum"][row]]
            pos = result[prefix + "SubhaloPos"][0]
            self.assertEqual(pos.units, units.kpc)
            np.testing.assert_allclose(pos, self.tree["SubhaloPos"][row] * a / self.h)
            np.testing.assert_allclose(result[prefix + "GroupVel"][0], np.ones(3) / a)
            np.testing.assert_allclose(result[prefix + "SubhaloBfldDisk"][0], self.h / a**2)
            self.assertEqual(result[prefix + "SubhaloIDMostbound"][0].item(), 2**63 + row)
            self.assertNotIsInstance(result[prefix + "SubfindID"][0], SimArray)

    def test_native_units_and_default_fields(self):
        branch = trees.galaxy_evolution("local", 99, 5, fields="SubhaloPos", physical_units=False)
        history = trees.merger_history("local", physical_units=False)
        for name, values in (("SubhaloPos", branch["SubhaloPos"]),
                             ("SubhaloMassType", history["First-SubhaloMassType"][0])):
            self.assertEqual(values.units, groupcat_units(name))
            self.assertEqual(values.dtype, np.dtype("f4"))
        self.assertEqual(history["First-SubfindID"], [7])
        self.assertEqual(history["Next-SnapNum"], [94])

    def test_no_mergers_need_no_headers(self):
        self.tree["NextProgenitorID"][1] = -1
        result = trees.merger_history("local")
        self.headers.assert_not_called()
        self.assertEqual(result["numMergers"], 0)
        self.assertNotIn("First-a", result)

    def test_snapshot_and_standalone_queries_share_immutable_defaults(self):
        from inspect import signature
        from AnastrisTNG import Snapshot

        for name in ("galaxy_evolution", "merger_history"):
            fields = signature(getattr(trees, name)).parameters["fields"].default
            self.assertIsInstance(fields, tuple)
            self.assertIs(signature(getattr(Snapshot, name)).parameters["fields"].default, fields)
