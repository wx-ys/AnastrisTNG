"""Contracts shared by the snapshot, catalogue and lazy field readers."""
import unittest

from pynbody import units

from AnastrisTNG import TNGunits
from AnastrisTNG.TNGunits import (
    groupcat_units,
    halo_pa_name,
    parameter_all_Description,
    snapshot_pa_name,
    snapshot_units,
    subhalo_pa_name,
)


class FieldMetadataTest(unittest.TestCase):
    def test_names_and_unknown_fields(self):
        self.assertEqual(snapshot_pa_name("ParticleIDs"), "iord")
        self.assertEqual(snapshot_pa_name("GFM_StellarFormationTime"), "aform")
        self.assertEqual(snapshot_pa_name("GFM_Metallicity"), "metals")
        for lookup in (halo_pa_name, subhalo_pa_name, snapshot_pa_name):
            self.assertEqual(lookup("Unknown"), "Unknown")
        for lookup in (groupcat_units, snapshot_units):
            with self.assertRaises(KeyError) as error:
                lookup("Unknown")
            self.assertEqual(error.exception.args, ("Parameter 'Unknown' not found in Matchfieldunits.",))

    def test_descriptions_distinguish_family_from_field_case(self):
        lookup = parameter_all_Description
        self.assertIn("Gas mass", lookup("Snapshots", "GaS", "Masses"))
        self.assertIn("star", lookup("snapshots", "STAR", "Masses"))
        self.assertIn("offsets", lookup("GroupCatalogs", "Subhalo", "SubhaloOffsetType"))
        self.assertIsNone(lookup("snapshots", "gas", "masses"))
        self.assertIsNone(lookup("snapshots", "dm", "Masses"))
        self.assertIsNone(lookup("other", "gas", "Masses"))

    def test_distinct_velocity_conventions(self):
        velocity = units.km / units.s
        self.assertEqual(snapshot_units("Velocities"), velocity * units.a ** (1, 2))
        self.assertEqual(groupcat_units("GroupVel"), velocity / units.a)
        self.assertEqual(groupcat_units("SubhaloVel"), velocity)
        self.assertEqual(snapshot_units("Masses"), groupcat_units("GroupMass"))
        self.assertEqual(snapshot_units("MagneticField"), groupcat_units("SubhaloBfldDisk"))

    def test_unitless_singleton_and_independent_composite_units(self):
        self.assertIs(snapshot_units("ParticleIDs"), units.no_unit)
        self.assertIs(groupcat_units("SubhaloOffsetType"), units.no_unit)
        for lookup, field in ((snapshot_units, "Density"), (groupcat_units, "GroupVel")):
            self.assertIsNot(lookup(field), lookup(field))

    def test_described_fields_have_units_and_reversible_names(self):
        for (table, family), fields in TNGunits._DESCRIPTIONS.items():
            lookup = snapshot_units if table == "snapshots" else groupcat_units
            with self.subTest(table=table, family=family):
                for field in fields:
                    lookup(field)
                if table == "snapshots":
                    self.assertEqual(len({snapshot_pa_name(k) for k in fields}), len(fields))
