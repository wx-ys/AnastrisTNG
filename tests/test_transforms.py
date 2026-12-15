"""A view's coordinate changes must affect exactly one owner exactly once."""
import io
import unittest
import warnings
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np
from pynbody import new, units
from pynbody.array import SimArray

from AnastrisTNG import Basehalo, Snapshot
from test_remote import SnapshotFixture


ROTATE_Z = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


class ViewTransformTest(unittest.TestCase):
    def setUp(self):
        self.snap = new(dm=3)
        self.snap["pos"] = SimArray(np.eye(3), "kpc")

    def test_axes_and_matrix_rotate_once_and_return_reversible_contexts(self):
        for method, arg, matrix in (
            ("rotate_x", 90, [[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
            ("rotate_y", 90, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
            ("rotate_z", 90, ROTATE_Z),
            ("transform", ROTATE_Z, ROTATE_Z),
        ):
            for partial in (False, True):
                with self.subTest(method=method, partial=partial), warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    view = Basehalo(self.snap[:1] if partial else self.snap)
                    result = getattr(view, method)(arg)
                    np.testing.assert_allclose(self.snap["pos"], np.transpose(matrix), atol=1e-12)
                    if hasattr(self.snap, "rotate"):
                        self.assertIs(result.sim, self.snap if partial else view)
                    if result is None:  # Older pynbody mutates directly.
                        self.snap["pos"][:] = np.eye(3)
                    else:
                        result.revert()
                    np.testing.assert_allclose(self.snap["pos"], np.eye(3), atol=1e-12)

    def test_legacy_method_takes_priority_even_on_a_locked_full_snapshot(self):
        self.snap._canloadPT = False
        marker = object()
        self.snap._transform = Mock(return_value=marker)
        view = Basehalo(self.snap)
        self.assertIs(view.transform(ROTATE_Z), marker)
        self.assertIsNone(view._transform(ROTATE_Z))
        self.assertEqual(self.snap._transform.call_count, 2)

    def test_failed_rotation_never_replays_after_partial_mutation(self):
        def fail(matrix):
            self.snap["pos"][0] = [0., 1., 0.]
            raise RuntimeError("partial rotation")

        self.snap._transform = fail
        self.snap.transform = Mock()
        view = Basehalo(self.snap[:1])
        for method in (view.transform, view._transform):
            with self.assertRaisesRegex(RuntimeError, "partial rotation"):
                method(ROTATE_Z)
        self.snap.transform.assert_not_called()

    def test_full_view_boundary_uses_position_units_and_returns_a_boolean(self):
        self.snap.properties["boxsize"] = .01 * units.Mpc
        view = Basehalo(self.snap)
        self.snap["z"][-1] = 9.
        with redirect_stdout(io.StringIO()) as output:
            self.assertIs(view.check_boundary(), True)
            self.assertIs(view.check_boundary(), False)
        self.assertEqual(output.getvalue().count("On the edge"), 1)
        self.assertAlmostEqual(self.snap["z"][-1], -1.)
        self.assertIsNone(Basehalo(self.snap[:1]).wrap(10., "upper"))
        self.assertAlmostEqual(self.snap["z"][-1], 9.)

    def test_virial_radius_does_not_restart_on_interrupt(self):
        with patch("pynbody.analysis.halo.virial_radius", side_effect=KeyboardInterrupt) as compute:
            with self.assertRaises(KeyboardInterrupt):
                Basehalo(self.snap).R_vir(cen=np.zeros(3))
            compute.assert_called_once()


class SnapshotTransformTest(SnapshotFixture):
    def test_managed_view_wraps_the_ancestor_and_locks_loading(self):
        snap = Snapshot(str(self.local), 99)
        snap.load_halo(0)
        snap["pos"][:] = 0.
        snap["x"][-1] = 34998.
        with redirect_stdout(io.StringIO()) as output:
            self.assertIsNone(snap.halos[0].check_boundary())
            self.assertIsNone(snap.check_boundary())
        self.assertEqual(output.getvalue().count("On the edge"), 1)
        self.assertAlmostEqual(snap["x"][-1], -2.)
        self.assertEqual(snap.status_loadPT, "locked")

    def test_face_on_rotates_a_ring_once_with_or_without_recentering(self):
        for shift in (False, True):
            with self.subTest(shift=shift), warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                snap = Snapshot(str(self.local), 99)
                snap.load_halo(0)
                # A ring in the yz plane, offset from the box origin.
                theta = 2 * np.pi * np.arange(len(snap)) / len(snap)
                zero, sine, cosine = np.zeros_like(theta), np.sin(theta), np.cos(theta)
                snap["mass"][:] = 1.
                snap["pos"][:] = .2 * np.column_stack((zero, cosine, sine)) + [1., 4., 2.]
                snap["vel"][:] = np.column_stack((zero, -sine, cosine))
                self.assertIsNone(snap.face_on(mode="com", shift=shift))
                np.testing.assert_allclose(snap.ang_mom_vec(), [0., 0., .2 * len(snap)], atol=1e-6)
                distance = np.linalg.norm(np.asarray(snap.center(mode="com")))
                self.assertAlmostEqual(distance, 0. if shift else np.sqrt(21.), places=6)
