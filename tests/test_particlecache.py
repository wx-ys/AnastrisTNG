"""Transaction contracts for the snapshot particle row store."""

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from AnastrisTNG.TNGparticlecache import ParticleRowCache


class ParticleCacheTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "particle-rows.sqlite3"
        self.key = ("gas", "ParticleIDs")

    @unittest.skipUnless(hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"), "requires SQLite transaction modes")
    def test_explicit_writer_lock_with_a_transactional_connection_default(self):
        connect = sqlite3.connect
        statements = []

        def transactional(path, **kwargs):
            kwargs.setdefault("autocommit", False)
            db = connect(path, **kwargs)
            db.set_trace_callback(statements.append)
            return db

        cache = ParticleRowCache(self.path)
        ids = np.array([2**63 + 1, 2**63 + 2], dtype="u8")
        with patch("AnastrisTNG.TNGparticlecache.sqlite3.connect", side_effect=transactional):
            cache.store({self.key: [(0, ids)]})
            rows = cache.read({self.key: (0, 2)})[self.key]
        self.assertIn("BEGIN IMMEDIATE", statements)
        self.assertEqual(len(rows), 1)
        np.testing.assert_array_equal(rows[0][1], ids)

    def test_late_validation_failure_rolls_back_the_whole_write(self):
        cache = ParticleRowCache(self.path, validate=lambda key, shape, dtype: key == self.key)
        cache.store({self.key: [(0, np.array([7]))]})
        with self.assertRaisesRegex(ValueError, "Invalid particle data for gas.Bad"):
            cache.store({self.key: [(1, np.array([8]))], ("gas", "Bad"): [(0, np.array([9]))]})
        saved = ParticleRowCache(self.path).read({self.key: (0, 2)})[self.key]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0][0], 0)
        np.testing.assert_array_equal(saved[0][1], [7])
