"""A failed local read must leave a missing field available for retry."""
from unittest.mock import patch

import numpy as np

from AnastrisTNG import Snapshot
from test_remote import SnapshotFixture


class LazyRetryTest(SnapshotFixture):
    def setUp(self):
        super().setUp()
        snapshot = Snapshot(str(self.local), 99)
        self.obj = snapshot.load_particle(0, decorate=False)

    def test_family_retry_keeps_other_families_before_promotion(self):
        obj = self.obj
        siblings = [obj.dm, obj.star, obj.gas]
        existing = [family["pot"].copy() for family in siblings]
        with patch.object(obj._lazy_ctx, "_gather", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                obj.bh["pot"]
        self.assertNotIn("pot", obj.bh.keys())
        for family, expected in zip(siblings, existing):
            np.testing.assert_array_equal(family["pot"], expected)
        np.testing.assert_array_equal(obj.bh["pot"], self.samples[5]["Potential"][:2])

    def test_io_failure_does_not_install_an_empty_family_array(self):
        gas = self.obj.gas
        with patch.object(self.obj._lazy_ctx, "_gather", side_effect=OSError("missing shard")):
            # pynbody can turn a loader's OSError into a missing-field KeyError.
            with self.assertRaises((KeyError, OSError)):
                gas["pot"]
        self.assertNotIn("pot", gas.keys())
        np.testing.assert_array_equal(gas["pot"], self.samples[0]["Potential"][:2])

    def test_partial_global_read_is_not_reused(self):
        obj = self.obj
        read = obj._lazy_ctx._gather

        def interrupted(family, field, indices):
            if family == "gas":
                raise RuntimeError("second family failed")
            return read(family, field, indices)

        with patch.object(obj._lazy_ctx, "_gather", side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, "second family failed"):
                obj["pot"]
        self.assertNotIn("pot", obj.keys())
        obj["pot"]
        for family, pt in ((obj.dm, 1), (obj.gas, 0), (obj.star, 4), (obj.bh, 5)):
            np.testing.assert_array_equal(family["pot"], self.samples[pt]["Potential"][:2])

    def test_interrupted_vector_read_removes_component_aliases(self):
        obj = self.obj
        for key in ("pos", "x", "y", "z"):
            del obj[key]
        before = set(obj.keys())
        with patch.object(obj._lazy_ctx, "_gather", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                obj["pos"]
        self.assertEqual(set(obj.keys()), before)
        obj["pos"]
        np.testing.assert_array_equal(obj.gas["x"], self.samples[0]["Coordinates"][:2, 0])
