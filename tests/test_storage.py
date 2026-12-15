"""Disk cache publication and replay contracts, without contacting the TNG service."""

import json
import sqlite3
import unittest
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py

from AnastrisTNG.TNGapi import ApiSource, RemoteDataError, write_json


class StorageTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = ApiSource("TNG50-1", 99, directory.name, None, None, False, False)
        self.root = self.source.root
        network = patch("AnastrisTNG.TNGapi.urlopen", side_effect=AssertionError("unexpected HTTP"))
        network.start()
        self.addCleanup(network.stop)

    def test_offline_misses_leave_no_files_and_local_layout_still_works(self):
        source = self.source
        source.offline = True
        with self.assertRaisesRegex(RemoteDataError, "Offline cache miss: TNG50-1 / 99 / metadata"):
            source._json(self.root, "test.json", "", "metadata", dict)
        with self.assertRaisesRegex(RemoteDataError, "Offline cache miss: TNG50-1 / 99 / Group/Mass"):
            source._column_file(self.root / "mass.hdf5", "", "Group/Mass", 2)
        source._store_object_value("Halo", 1, "catalog", "{}")
        self.assertFalse(self.root.exists())

        # Layouts derived from a local mirror may be materialized even offline.
        path = self.root / "layout.json"
        self.assertEqual(source._layout(path, lambda: (1, 2)), [1, 2])
        source._store_object_value("Halo", 1, "catalog", "{}", local=True)
        self.assertEqual(source._object_json("Halo", 1, "catalog"), {})

    def test_waiter_uses_json_published_while_acquiring_lock(self):
        @contextmanager
        def competing_writer(path):
            path.write_text(json.dumps({"winner": True}), encoding="utf8")
            yield

        source = self.source
        with patch("AnastrisTNG.TNGapi._cache_lock", competing_writer), \
                patch.object(source, "_fetch_json", side_effect=AssertionError("duplicate fetch")):
            value = source._json(self.root, "test.json", "", "metadata", dict)
            self.assertEqual(value, {"winner": True})
            self.assertEqual(source._layout(self.root / "schema.json", self.fail), value)

    def test_failed_json_replacement_preserves_previous_value(self):
        path = self.root / "layout.json"
        write_json(path, ["original"])
        with self.assertRaises(TypeError):
            write_json(path, [object()])
        self.assertEqual(json.loads(path.read_text(encoding="utf8")), ["original"])
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_column_is_published_only_after_validation(self):
        path = self.root / "mass.hdf5"

        def download(endpoint, dataset, tmp):
            self.assertFalse(path.exists())
            with h5py.File(tmp, "w") as file:
                file[dataset] = [1] if endpoint == "short" else [1, 2]

        with patch.object(self.source, "_stream", side_effect=download):
            with self.assertRaisesRegex(RemoteDataError, "Missing or incomplete Group/Mass"):
                self.source._column_file(path, "short", "Group/Mass", 2)
            self.assertFalse(path.exists())
            self.assertFalse(list(self.root.rglob("*.part")))
            result = self.source._column_file(path, "valid", "Group/Mass", 2)
            self.assertEqual(result.tolist(), [1, 2])

    def test_sqlite_publication_failure_leaves_no_empty_database(self):
        blocks = self.root / "blocks.sqlite3"
        with patch("AnastrisTNG.TNGapi.os.replace", side_effect=OSError("disk error")):
            with self.assertRaisesRegex(OSError, "disk error"):
                self.source._store_object_value("Halo", 1, "catalog", "{}")
            with self.assertRaisesRegex(OSError, "disk error"):
                with self.source._block_database(blocks, writable=True):
                    self.fail("unpublished database was opened")
        self.assertFalse(list(self.root.rglob("*.sqlite3")))
        self.assertFalse(list(self.root.rglob("*.part")))

    @unittest.skipUnless(hasattr(sqlite3, "LEGACY_TRANSACTION_CONTROL"), "requires SQLite transaction modes")
    def test_initialization_commits_before_publishing(self):
        connect = sqlite3.connect

        def transactional(path, **kwargs):
            return connect(path, autocommit=False, **kwargs)

        with patch("AnastrisTNG.TNGapi.sqlite3.connect", side_effect=transactional):
            self.source._store_object_value("Halo", 3, "info", "{}")
            self.assertEqual(self.source._object_json("Halo", 3, "info"), {})
            with self.source._block_database(self.root / "range.sqlite3", writable=True) as (db, _):
                self.assertEqual(db.execute("SELECT COUNT(*) FROM blocks").fetchone(), (0,))

    def test_supported_runs_and_snapshot_limits(self):
        from AnastrisTNG.TNGunits import RUN_DEFAULTS

        for run in RUN_DEFAULTS:
            with self.subTest(run=run):
                last = 135 if run.startswith("Illustris-") else 99
                source = ApiSource(run, last, self.root, None, None, False, True)
                self.assertEqual(source.root, self.root / run / f"snap_{last:03d}")
                with self.assertRaises(ValueError):
                    ApiSource(run, last + 1, self.root, None, None, False, True)
        for run in ("TNG50-5", "TNG50-1-Dark", "Illustris-4", "../TNG50-1"):
            with self.assertRaises(ValueError):
                ApiSource(run, 99, self.root, None, None, False, True)
        self.assertFalse(self.root.exists())

    def test_public_readers_share_default_cache_root(self):
        from AnastrisTNG import IDFinder, Snapshot

        for reader in (IDFinder, Snapshot):
            with patch("pathlib.Path.home", return_value=self.root), \
                    patch.object(reader, "__init__", return_value=None) as init:
                reader.from_api("TNG50-1", 99, offline=True)
            source = init.call_args.kwargs["_source"]
            self.assertEqual(source.root, self.root / ".cache/AnastrisTNG/TNG50-1/snap_099")
        self.assertFalse(self.root.exists())

    def test_catalog_and_particle_validation_precedes_io(self):
        source = self.source
        for kind, number in (("Group", 1), ("Halo", -1), ("Subhalo", "0")):
            for read in (source.catalog, lambda k, n: source.particles(k, n, {})):
                with self.assertRaisesRegex(ValueError, "Expected Halo or Subhalo"):
                    read(kind, number)
        for field in ("Bad/Name", "", "1invalid", 7):
            with self.assertRaisesRegex(ValueError, "Expected HDF5 field names"):
                source._field_names([field])
            with self.assertRaises(KeyError):
                source.catalog("Halo", 0, field=field)
        self.assertEqual(source._field_names(["Group_Mass", "Foo2", "Group_Mass"]), ["Group_Mass", "Foo2"])
        self.assertFalse(self.root.exists())

    def test_one_shot_field_iterables_are_validated_and_consumed_once(self):
        fields = iter(["Coordinates", "ParticleIDs", "Coordinates"])
        self.assertEqual(self.source._field_names(fields), ["Coordinates", "ParticleIDs"])
        with self.assertRaisesRegex(ValueError, "Expected HDF5 field names"):
            self.source._field_names(iter(["Coordinates", "Path/Name"]))
