"""Contracts for catalogue views and their local HDF5 adapters."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import h5py
import numpy as np
from pynbody import new, units
from pynbody.array import SimArray
from pynbody.simdict import SimDict

from AnastrisTNG import TNGgroupcat as catalog
from AnastrisTNG.TNGhalo import Halo, Halos
from AnastrisTNG.TNGsubhalo import Subhalo, Subhalos


class CatalogueViewsTest(unittest.TestCase):
    def setUp(self):
        self.snap = new(dm=3)
        self.snap.properties.update(Halos_total=3, Subhalos_total=3, h=0.5, a=1.0,
                                    baseunits=[units.kpc, units.km / units.s, units.Msol])
        self.snap._source = Mock()

    def test_collect_rows_in_requested_order_and_rebind_after_particle_changes(self):
        for kind, views, row_type, field in (
            ("Halo", Halos(self.snap), Halo, "Group"),
            ("Subhalo", Subhalos(self.snap), Subhalo, "Subhalo"),
        ):
            with self.subTest(kind=kind):
                ids = kind + "ID"
                self.snap[ids] = np.array([1, 0, 1])
                setattr(self.snap, "GC_loaded_" + kind, [0, 1])
                mass = field + "Mass"
                source = self.snap._source
                source.reset_mock()
                source.catalog_arrays.side_effect = lambda k, i: {
                    mass: SimArray(10. + i, "Msol h^-1"),
                    field + "LenType": SimArray(np.zeros(6)),
                }
                views[np.array([[1, 0]])]
                self.assertEqual(list(views.keys()), ["1", "0"])
                self.assertIsInstance(views[1], row_type)
                self.assertIs(views[1], views["1"])
                self.assertEqual(len(views[1]), 2)
                self.assertEqual(repr(views), f'<{kind}s "{self.snap.filename}" num=2>')
                self.assertEqual(repr(views[1]), f'<{kind} "{self.snap.filename}" {ids}=1>')
                self.assertEqual(source.catalog_arrays.call_count, 2)
                source.catalog_arrays.assert_called_with(kind, 0)
                np.testing.assert_array_equal(views.GC(mass), [10., 11.])
                values = views.GC(mass, IDs=[1, np.array(0), 1])
                self.assertIs(values.sim, self.snap)
                self.assertEqual(values.units, views[0].GC[mass].units)
                np.testing.assert_array_equal(values, [11., 10., 11.])

                views.physical_units()
                old = views[1]
                self.snap[ids][:] = [0, 0, 1]
                views.update()
                self.assertEqual(len(views[1]), 1)
                self.assertIsNot(views[1], old)
                self.assertIs(views[1].GC, old.GC)
                self.assertEqual(source.catalog_arrays.call_count, 2)
                views.load_GC()
                np.testing.assert_array_equal(views.GC(mass), [20., 22.])
                self.assertEqual(source.catalog_arrays.call_count, 4)
                views.clear()
                self.assertFalse(views.keys())

    def test_missing_and_invalid_ids_do_not_fetch_rows(self):
        for kind, views in (("Halo", Halos(self.snap)), ("Subhalo", Subhalos(self.snap))):
            with self.subTest(kind=kind):
                self.assertEqual(len(views[0]), 0)
                self.assertEqual(views[0].GC[kind + "ID"], 0)
                with redirect_stdout(io.StringIO()) as output:
                    self.assertIsNone(views[-1])
                    self.assertIsNone(views[3])
                self.assertIn(kind + "ID", output.getvalue())
                self.assertEqual(list(views.keys()), ["0"])
                self.assertFalse(self.snap._source.mock_calls)

    def test_host_loaded_subhalo_matches_members_on_ancestor_without_reading_catalog(self):
        self.snap["SubhaloID"] = np.array([-1, -1, -1])
        self.snap.PT_loaded_Subhalo = [2]
        self.snap.match_subhalo = Mock(side_effect=lambda i: self.snap["SubhaloID"].fill(i))
        views = Subhalos(self.snap[:1])
        self.assertEqual(len(views[2]), 3)
        self.snap.match_subhalo.assert_called_once_with(2)
        self.assertEqual(views[2].GC["SubhaloID"], 2)
        self.assertFalse(self.snap._source.mock_calls)


class LocalCatalogTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        base = Path(root.name) / "TNG50-1" / "output"
        self.base = str(base)
        self.path = base / "groups_099" / "groups_099.0.hdf5"
        self.path.parent.mkdir(parents=True)
        with h5py.File(self.path, "w") as file:
            file.create_group("Header").attrs.update(
                Time=1., HubbleParam=.6774, Omega0=.3089, OmegaLambda=.6911,
                Ngroups_Total=2, Nsubgroups_Total=2, FileOffsets_Group=[0],
                FileOffsets_Subhalo=[0],
            )
            file["Group/GroupMass"] = np.array([1., 2.], dtype=np.float32)
            file["Subhalo/SubhaloMass"] = np.array([3., 4.], dtype=np.float32)

    def test_single_row_names_units_and_snapshot_properties(self):
        for read, selector, name, mass in (
            (catalog.get_Halo_property, {"haloID": 1}, "GroupMass", 2.),
            (catalog.get_Subhalo_property, {"subhaloID": 1}, "SubhaloMass", 4.),
        ):
            with self.subTest(name=name):
                row = read(BasePath=self.base, Snap=99, **selector)
                self.assertIsInstance(row, SimDict)
                self.assertEqual(row["Snapshot"], 99)
                self.assertEqual(row["ID"], 1)
                self.assertEqual(row["run"], "TNG50-1")
                self.assertEqual(row[name], mass)
                self.assertEqual(row[name].dtype, np.float32)
                self.assertEqual(row[name].units, catalog.groupcat_units(name))

    def test_local_views_use_distinct_membership_scopes(self):
        snap = new(dm=2)
        snap.properties.update(Halos_total=2, Subhalos_total=2, filedir=self.base, Snapshot=99)
        snap["HaloID"] = np.array([1, 1])
        snap["SubhaloID"] = np.array([0, 0])
        selection = snap[:1]
        halo = Halos(selection)[1]
        subhalo = Subhalos(selection)[0]
        self.assertEqual(len(halo), 1)
        self.assertEqual(len(subhalo), 2)
        self.assertEqual(halo.GC["GroupMass"], 2.)
        self.assertEqual(subhalo.GC["SubhaloMass"], 3.)

    def test_unknown_units_are_strict_on_local_rows(self):
        with h5py.File(self.path, "a") as file:
            file["Group/CustomField"] = [1, 2]
        with self.assertRaisesRegex(KeyError, "CustomField"):
            catalog.haloproperties(BasePath=self.base, Snap=99, haloID=0)

    def test_catalog_field_discovery(self):
        self.assertEqual(catalog.get_groupcatalogs_pa(Base=self.base, Snap=99),
                         {"halo": ["GroupMass"], "subhalo": ["SubhaloMass"]})

    def test_metadata_discovery_needs_no_second_row_or_offsets(self):
        with h5py.File(self.path, "a") as file:
            del file["Group/GroupMass"]
            file["Group/GroupMass"] = [1.]
            del file["Subhalo"]
            header = file["Header"].attrs
            header.update(Ngroups_Total=1, Nsubgroups_Total=0)
            del header["FileOffsets_Group"]
        self.assertEqual(catalog.get_groupcatalogs_pa(self.base, 99),
                         {"halo": ["GroupMass"], "subhalo": []})

    def test_field_names_can_start_in_different_shards(self):
        with h5py.File(self.path, "a") as file:
            del file["Subhalo"]
            file["Header"].attrs["NumFiles"] = 2
        with h5py.File(self.path.with_name("groups_099.1.hdf5"), "w") as file:
            file["Subhalo/SubhaloMass"] = [3., 4.]
        self.assertEqual(catalog.get_groupcatalogs_pa(self.base, 99),
                         {"halo": ["GroupMass"], "subhalo": ["SubhaloMass"]})
