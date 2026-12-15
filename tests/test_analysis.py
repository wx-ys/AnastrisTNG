"""Numerical contracts for centering, target gravity and derived particle fields."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np
from pynbody import new, units
from pynbody.array import SimArray

from AnastrisTNG import Snapshot, cal_acceleration, cal_potential
from AnastrisTNG.TNGsnapshot import Basehalo, acc, phi


def particles(**families):
    snap = new(**families)
    snap["pos"] = SimArray(np.zeros((len(snap), 3)), "kpc")
    snap["vel"] = SimArray(np.zeros((len(snap), 3)), "km s^-1")
    snap["mass"] = SimArray(np.arange(len(snap)) + 1., "Msol")
    return snap


class CenterTest(unittest.TestCase):
    def test_position_centers_and_copy_semantics(self):
        snap = particles(star=2)
        snap["pos"][:, 0] = [1., 4.]
        snap["phi"] = SimArray([-5., -10.], "km**2 s**-2")
        for sim in (snap, Basehalo(snap)):
            center = Snapshot.center if sim is snap else Basehalo.center
            np.testing.assert_allclose(center(sim, "com"), [3., 0., 0.])
            minimum = center(sim, "pot")
            np.testing.assert_array_equal(minimum, [4., 0., 0.])
            minimum[:] = 0
            self.assertEqual(snap["pos"][1, 0], 4.)
            with redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(center(sim, "other"))
            self.assertIn("No such mode", output.getvalue())

    def test_velocity_uses_default_aperture_and_family_priority(self):
        snap = particles(star=5, dm=5, gas=5)
        snap.s["pos"][:, 0] = 1.5
        snap.s["vel"][:] = 10.
        snap.dm["vel"][:] = 20.
        snap.g["vel"][:] = 30.
        position = [0., 0., 0.]
        np.testing.assert_allclose(Snapshot.vel_center(snap, pos=position), [20.] * 3)
        np.testing.assert_allclose(Basehalo(snap).vel_center(pos=position), [10.] * 3)
        snap.dm["pos"][:, 0] = 3.
        np.testing.assert_allclose(Snapshot.vel_center(snap, pos=position), [30.] * 3)

    def test_velocity_falls_back_to_mass_weighted_mixed_selection(self):
        snap = particles(star=2, dm=2, gas=1)
        snap["vel"][:, 0] = [1., 2., 3., 4., 5.]
        for method, sim in ((Snapshot.vel_center, snap), (Basehalo.vel_center, Basehalo(snap))):
            velocity = method(sim, pos=np.zeros(3))
            self.assertEqual(velocity.units, snap["vel"].units)
            np.testing.assert_allclose(velocity, [55. / 15., 0., 0.])

    def test_empty_halo_and_small_samples_preserve_diagnostics(self):
        snap = particles(dm=4)
        empty = Basehalo(snap[:0])
        with redirect_stdout(io.StringIO()) as output:
            self.assertIsNone(empty.center())
            self.assertIsNone(empty.vel_center())
        self.assertEqual(output.getvalue().count("No particles loaded in this Halo"), 2)
        for method, sim in ((Snapshot.vel_center, snap), (Basehalo.vel_center, Basehalo(snap))):
            with redirect_stdout(io.StringIO()) as output, self.assertRaisesRegex(ValueError, "Insufficient"):
                method(sim, pos=[0., 0., 0.])
            self.assertEqual("mis-centering" in output.getvalue(), sim is snap)


class GravityTest(unittest.TestCase):
    def setUp(self):
        self.snap = particles(dm=2)
        self.snap["pos"][:, 0] = [0., 2.]
        self.snap["mass"][:] = [2., 4.]
        self.targets = np.array([[1., 0., 0.], [4., 0., 0.], [6., 0., 0.]])

    def test_targets_keep_native_units_and_only_use_selected_sources(self):
        self.snap.properties["eps"] = SimArray(.1, "kpc")
        for potential, acceleration in ((cal_potential, cal_acceleration),
                                         (Snapshot.target_potential, Snapshot.target_acceleration)):
            values = potential(self.snap, self.targets)
            vectors = acceleration(self.snap, self.targets)
            np.testing.assert_allclose(values, [-6., -2.5, -4. / 3.])
            np.testing.assert_allclose(vectors[:, 0], [2., -1.125, -11. / 36.])
            np.testing.assert_array_equal(vectors[:, 1:], 0.)
            self.assertEqual(values.units, units.G * units.Msol / units.kpc)
            self.assertEqual(vectors.units, values.units / units.kpc)
            self.assertIs(values.sim, self.snap)
            self.assertIs(vectors.sim, self.snap)
            selection = self.snap[:1]
            result = potential(selection, self.targets[:1])
            self.assertIs(result.sim, selection)
            np.testing.assert_allclose(result, [-2.])
        self.assertNotIn("acc", self.snap)
        self.assertNotIn("phi", self.snap)

    def test_softened_fields_at_half_the_kernel_radius(self):
        # At r/eps = 1/2 the spline gives 14/15 of the point potential
        # and 19/30 of the unsoftened acceleration.
        self.snap.properties["eps"] = SimArray(2., "kpc")
        midpoint = self.targets[:1]
        np.testing.assert_allclose(cal_potential(self.snap, midpoint), [-28. / 5.])
        np.testing.assert_allclose(cal_acceleration(self.snap, midpoint), [[19. / 15., 0., 0.]])

        self.snap.properties["eps"] = SimArray(4., "kpc")
        native = units.G * units.Msol / units.kpc
        with redirect_stdout(io.StringIO()) as output:
            potential = phi(self.snap).in_units(native)
            vectors = acc(self.snap).in_units(native / units.kpc)
        np.testing.assert_allclose(potential, [-28. / 15., -14. / 15.])
        np.testing.assert_allclose(vectors[:, 0], [19. / 30., -19. / 60.])
        self.assertNotIn("without softening length", output.getvalue())

    def test_direct_acceleration_promotes_mixed_precision_without_changing_sources(self):
        for mass_dtype, eps_dtype in (("f4", "f8"), ("f8", "f4")):
            with self.subTest(mass=mass_dtype, softening=eps_dtype):
                masses = np.array([2.15, 4.35], dtype=mass_dtype)
                eps = np.array(3.1, dtype=eps_dtype)
                mixed = particles(dm=2)
                mixed["pos"][:] = self.snap["pos"]
                del mixed["mass"]
                mixed["mass"] = SimArray(masses.copy(), "Msol")
                mixed.properties["eps"] = SimArray(eps.copy(), "kpc")

                reference = particles(dm=2)
                reference["pos"][:] = self.snap["pos"]
                reference["mass"][:] = masses.astype(np.float64)
                reference.properties["eps"] = SimArray(eps.astype(np.float64), "kpc")
                with redirect_stdout(io.StringIO()):
                    expected = acc(reference)
                    result = acc(mixed)
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(result.units, expected.units)
                self.assertEqual(mixed["mass"].dtype, masses.dtype)
                self.assertEqual(mixed.properties["eps"].dtype, eps.dtype)
                np.testing.assert_array_equal(mixed["mass"], masses)
                np.testing.assert_array_equal(mixed.properties["eps"], eps)

    def test_derived_fields_cache_the_whole_ancestor_in_physical_units(self):
        selection = self.snap[:1]
        with redirect_stdout(io.StringIO()) as output:
            potential = phi(selection)
            acceleration = acc(selection)
        self.assertEqual(output.getvalue().count("without softening length"), 2)
        self.assertEqual(potential.units, units.Unit("km**2 s**-2"))
        self.assertEqual(acceleration.units, units.Unit("km s^-1 Gyr^-1"))
        self.assertEqual(len(acceleration), 1)
        self.assertEqual(len(potential), 1)
        native = units.G * units.Msol / units.kpc
        np.testing.assert_allclose(self.snap["phi"].in_units(native), [-2., -1.])
        vectors = self.snap["acc"].in_units(native / units.kpc)
        np.testing.assert_allclose(vectors[:, 0], [1., -.5])
        with redirect_stdout(io.StringIO()) as output:
            phi(selection)
            acc(selection)
        self.assertEqual(output.getvalue(), "")
