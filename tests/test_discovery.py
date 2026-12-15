"""Local snapshot schemas may first appear after a particle-free shard."""
from unittest.mock import patch

import h5py
import numpy as np

from AnastrisTNG import Snapshot
from test_remote import SnapshotFixture


class DiscoveryTest(SnapshotFixture):
    def setUp(self):
        super().setUp()
        self.first = self.local / "snapdir_099/snap_099.0.hdf5"
        with h5py.File(self.first, "a") as file:
            del file["PartType4"]
            file["Header"].attrs.update(NumPart_ThisFile=[2, 2, 0, 0, 0, 2],
                                        NumPart_Total=[5, 5, 0, 0, 3, 5])
        with h5py.File(self.local / "groups_099/groups_099.0.hdf5", "a") as file:
            offsets = file["Header"].attrs["FileOffsets_Snap"]
            offsets[4] = [0, 0]
            file["Header"].attrs["FileOffsets_Snap"] = offsets

    def test_late_family_is_discovered_once_and_in_public_order(self):
        with h5py.File(self.first, "a") as file:
            file["Header"].attrs["NumFilesPerSnapshot"] = 3
        with patch("h5py.File", wraps=h5py.File) as opened:
            snap = Snapshot(str(self.local), 99)
        paths = [str(call.args[0]) for call in opened.call_args_list]
        self.assertEqual(sum(name.endswith(".1.hdf5") for name in paths), 1)
        self.assertFalse(any(name.endswith(".2.hdf5") for name in paths))
        self.assertEqual(list(snap.loadable_parameters["snapshots"]), ["gas", "star", "dm", "bh"])
        self.assertIn("pos", snap.loadable_keys("star"))
        np.testing.assert_array_equal(snap.read_particle_field(0, "star", "pos"),
                                      self.samples[4]["Coordinates"][2:4])

    def test_partial_mirror_keeps_available_fields(self):
        with h5py.File(self.first, "a") as file:
            file["Header"].attrs["NumFilesPerSnapshot"] = 2
        self.first.with_name("snap_099.1.hdf5").unlink()
        snap = Snapshot(str(self.local), 99)
        self.assertEqual(snap.loadable_keys("star"), [])
        np.testing.assert_array_equal(snap.read_particle_field(0, "gas", "rho"), self.samples[0]["Density"][:2])

    def test_missing_file_count_retains_first_shard_schema(self):
        snap = Snapshot(str(self.local), 99)
        self.assertEqual(list(snap.loadable_parameters["snapshots"]), ["gas", "dm", "bh"])

    def test_only_nonempty_families_require_more_shards(self):
        with h5py.File(self.first, "a") as file:
            file["Header"].attrs.update(NumFilesPerSnapshot=2, NumPart_Total=[5, 5, 0, 0, 0, 5])
        with patch("h5py.File", wraps=h5py.File) as opened:
            snap = Snapshot(str(self.local), 99)
        self.assertEqual(snap.loadable_keys("star"), [])
        self.assertFalse(any(str(call.args[0]).endswith(".1.hdf5") for call in opened.call_args_list))
