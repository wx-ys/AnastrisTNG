"""Contracts for snapshot field discovery, selection, zooms and late reads."""
import contextlib
import io
import warnings
from unittest.mock import patch

import h5py
import numpy as np
from pynbody.array import SimArray
from pynbody.family import get_family

from AnastrisTNG import Snapshot, TNGsimulation
from AnastrisTNG.TNGunits import snapshot_units
from test_remote import SnapshotFixture


class SnapshotTest(SnapshotFixture):
    def setUp(self):
        super().setUp()
        self.snap = Snapshot(str(self.local), 99)

    def test_local_discovery_and_lazy_binding(self):
        snap = self.snap
        fields = snap.loadable_parameters
        self.assertEqual(list(fields["snapshots"]), ["gas", "star", "dm", "bh"])
        self.assertEqual(set(fields["groupcatalogs"]["halo"]), set(self.catalog["Group"]))
        self.assertIn("Density", fields["snapshots"]["gas"])
        self.assertEqual(snap.loadable_keys("gas"), snap.loadable_keys(get_family("gas")))
        self.assertNotIn("rho", snap.loadable_keys("dm"))
        obj = snap.load_particle(0, decorate=False)
        self.assertEqual(obj.loadable_keys(), snap.loadable_keys())
        np.testing.assert_array_equal(obj.gas["rho"], self.samples[0]["Density"][:2])
        self.assertIsNot(obj.properties, snap.properties)
        self.assertIs(obj.properties["Mdm"].sim, obj)

    def _snapshot_with_custom_density(self):
        with h5py.File(self.local / "snapdir_099/snap_099.0.hdf5", "a") as shard:
            shard["PartType5/rho"] = [81., 82.]
        return Snapshot(str(self.local), 99)

    def test_global_alias_uses_only_selected_families(self):
        snap = self._snapshot_with_custom_density()
        for families in ("gas", "dm,gas"):
            with self.subTest(families=families):
                snap.load_particle_para["particle_field"] = families
                obj = snap.load_particle(0, decorate=False)
                self.assertEqual(obj["rho"].units, snapshot_units("Density"))
                np.testing.assert_array_equal(obj.gas["rho"], self.samples[0]["Density"][:2])

    def test_ambiguous_global_alias_warns_before_publication(self):
        obj = self._snapshot_with_custom_density().load_particle(0, decorate=False)
        with self.assertRaisesRegex(RuntimeWarning, "rho.*family"):
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                obj["rho"]
        self.assertNotIn("rho", obj.keys())
        np.testing.assert_array_equal(obj.gas["rho"], self.samples[0]["Density"][:2])

    def test_custom_field_does_not_hide_alias_in_another_family(self):
        snap = self._snapshot_with_custom_density()
        obj = snap.load_particle(0, decorate=False)
        for family in ("gas", "bh"):
            self.assertIn("rho", obj.loadable_keys(family))
        np.testing.assert_array_equal(obj.gas["rho"], self.samples[0]["Density"][:2])
        self.assertEqual(obj.gas["rho"].units, snapshot_units("Density"))
        np.testing.assert_array_equal(obj.bh["rho"], [81., 82.])

    def test_column_shape_units_and_unknown_names(self):
        for kind, method in (("Group", self.snap.halos_GC), ("Subhalo", self.snap.subhalos_GC)):
            mass, length = kind + "Mass", kind + "LenType"
            column = method(mass)
            self.assertIsInstance(column, SimArray)
            self.assertIs(column.sim, self.snap)
            np.testing.assert_array_equal(column, self.catalog[kind][mass])
            np.testing.assert_array_equal(method([mass]), column)
            result = method([mass, length])
            self.assertEqual(result[mass].units, column.units)
            np.testing.assert_array_equal(result[length], self.catalog[kind][length])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertIsNone(method((mass,)))
            self.assertIn("fields must be", out.getvalue())
        raw = np.array([5, 7])
        with patch.object(TNGsimulation, "halosproperty", return_value=raw):
            self.assertIs(self.snap.halos_GC("PrivateColumn"), raw)

    def test_local_zoom_membership_and_custom_fields(self):
        offsets = dict(HaloIDs=np.array([90, 91]),
                       GroupsTotalLengthByType=np.array([[0]*6, [1, 2, 0, 0, 1, 0]]),
                       OuterFuzzTotalLengthByType=np.array([[0]*6, [1, 1, 0, 0, 0, 1]]))
        families = {"gas": (0, 2), "dm": (1, 3), "star": (4, 1), "bh": (5, 1)}

        def read(base, snap, number, family, fields):
            pt, count = families[family]
            return {key: self.samples[pt][key][:count] for key in fields}

        self.snap.load_particle_para["gas_fields"] = ["Density", "Masses"]
        with patch.object(TNGsimulation, "getSnapOffsets", return_value=offsets), \
             patch.object(TNGsimulation, "loadSingle", return_value={"GroupOrigHaloID": 91}), \
             patch.object(TNGsimulation, "loadOriginalZoom", side_effect=read) as zoom:
            obj = self.snap.load_particle(3, groupType="Zoom", decorate=False, order="gas,dm,star,bh")
        self.assertEqual(zoom.call_count, 4)
        self.assertEqual([f.name for f in obj.families()], ["gas", "dm", "star", "bh"])
        for name, (pt, count) in families.items():
            family = obj[get_family(name)]
            self.assertEqual(len(family), count)
            np.testing.assert_array_equal(family["iord"], self.samples[pt]["ParticleIDs"][:count])
            np.testing.assert_array_equal(family["ZoomID"], 3)
            np.testing.assert_array_equal(family["HaloID"], -1)
            self.assertEqual(family["ZoomID"].dtype, np.int32)
        np.testing.assert_allclose(obj.dm["mass"], self.dm_mass)
        self.assertEqual(obj.gas["rho"].units, snapshot_units("Density"))
        self.assertEqual(set(self.snap.load_particle_para["dm_fields"]),
                         set(self.snap.load_particle_para["Basefields"]))
        self.assertIs(obj.properties["Mdm"].sim, obj)

    def test_local_field_list_cannot_mutate_the_snapshot_or_its_siblings(self):
        obj = self.snap.load_particle(0, decorate=False)
        obj.loadable_keys("gas").clear()
        self.assertIn("rho", self.snap.loadable_keys("gas"))
        self.assertIn("rho", obj.loadable_keys("gas"))

    def test_family_numbers_selectors_and_public_aliases(self):
        from AnastrisTNG import TNGapi, TNGload, get_parttype
        from AnastrisTNG.illustris_python.util import partTypeNum

        self.assertIs(TNGapi.PART_TYPE, TNGload._PART_TYPE)
        self.assertIs(TNGapi.ZOOM_PART_TYPE, TNGload._ZOOM_PART_TYPE)
        self.assertIs(TNGapi.CATALOG, TNGload._CATALOG)
        self.assertEqual(self.snap.load_particle_para["particle_field"], "dm,star,gas,bh")
        self.assertEqual(list(TNGapi.PART_TYPE), ["gas", "dm", "star", "bh"])
        self.assertEqual(set(TNGapi.ZOOM_PART_TYPE.values()), set(range(6)))
        for family, number in TNGapi.ZOOM_PART_TYPE.items():
            self.assertEqual(partTypeNum(family), number)
        self.assertEqual(get_parttype("bhs,cells,stellar,darkmatter"), "dm,star,gas,bh")
        self.assertEqual(get_parttype(["stars", "g", "blackholes"]), "star,gas,bh")
        self.assertEqual(get_parttype("tracer"), "")

    def test_local_masked_merge_retains_unrelated_lazy_rows(self):
        self.snap.load_subhalo(1)
        self.snap.load_subhalo(0)
        self.snap.load_halo(0)
        gas = self.snap.gas
        np.testing.assert_array_equal(gas["rho"], self.samples[0]["Density"][[3, 0, 1, 2]])
        np.testing.assert_array_equal(gas["iord"], self.samples[0]["ParticleIDs"][[3, 0, 1, 2]])

    def test_single_group_metadata_enables_lazy_reads(self):
        import h5py

        path = self.local / "groups_099" / "groups_099.0.hdf5"
        with h5py.File(path, "a") as group:
            group["Header"].attrs.update(Ngroups_Total=1, Ngroups_ThisFile=1)
            lengths = group["Group/GroupLenType"][:1]
            del group["Group/GroupLenType"]
            group["Group/GroupLenType"] = lengths
        snapshot = Snapshot(str(self.local), 99)
        halo = snapshot.load_particle(0, groupType="Halo", decorate=False)
        np.testing.assert_array_equal(halo.gas["rho"], self.samples[0]["Density"][:3])

    def test_attribute_fallback_handles_only_missing_names(self):
        self.assertEqual(self.snap.run, "TNG50-1")
        with self.assertRaisesRegex(AttributeError, "unknown_property"):
            self.snap.unknown_property
        for error in (RuntimeError("source error"), KeyboardInterrupt()):
            with patch.object(TNGsimulation.SimSnap, "__getattr__", side_effect=error):
                with self.assertRaises(type(error)):
                    self.snap.run

    def test_velocity_shift_does_not_change_acceleration_or_resample_gravity(self):
        self.snap.load_halo(0)
        self.snap["acc"] = SimArray(np.ones((len(self.snap), 3)), "km s^-1 Gyr^-1")
        before = self.snap["vel"].copy()
        delta = SimArray([1., 2., 3.], before.units)
        with patch.object(self.snap, "target_acceleration", side_effect=AssertionError("unexpected resampling")):
            self.snap.shift(vel=delta)
        np.testing.assert_allclose(self.snap["vel"], before - delta)
        np.testing.assert_array_equal(self.snap["acc"], 1.)
        np.testing.assert_allclose(self.snap.get_origin_inbox()[1], delta)
        self.assertEqual(self.snap.status_loadPT, "locked")
