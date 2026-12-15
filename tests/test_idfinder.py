"""ID matching across signed and unsigned snapshot columns, with no network I/O."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from AnastrisTNG.TNGtools import IDFinder


class IDFinderTest(unittest.TestCase):
    field = "PartType3/TracerID"
    weight = "PartType3/Weight"

    def snapshot(self, *columns):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        output = root / "TNG50-1" / "output"
        shards = output / "snapdir_099"
        shards.mkdir(parents=True)
        total = sum(map(len, columns))
        for i, values in enumerate(columns):
            with h5py.File(shards / f"snap_099.{i}.hdf5", "w") as file:
                file.create_group("Header").attrs.update(
                    NumFilesPerSnapshot=len(columns),
                    NumPart_Total=[0, 0, 0, total, 0, 0],
                    NumPart_ThisFile=[0, 0, 0, len(values), 0, 0],
                )
                file[self.field] = values
                file["PartType3/ParentID"] = np.full(len(values), 7, dtype="i8")
                file[self.weight] = np.arange(len(values), dtype="f4") + 0.5
        local = IDFinder(str(output), 99)
        mirror = IDFinder.from_api("TNG50-1", 99, local_dir=output, cache_dir=root / "cache",
                                   offline=True, progress=False)
        return local, mirror

    def test_adjacent_ids_keep_scan_order_across_signedness(self):
        base = 2**60
        for disk, query in (("u8", "i8"), ("i8", "u8")):
            values = np.array([base + 1, base + 2, base, base + 1], dtype=disk)
            wanted = np.array([base, base + 1, base], dtype=query)
            for finder in self.snapshot(values):
                with self.subTest(disk=disk, remote=finder._source is not None):
                    result = finder.find(wanted, self.field, [self.weight], progress=False)
                    self.assertEqual(result[self.field].tolist(), [base + 1, base, base + 1])
                    self.assertEqual(result[self.weight].tolist(), [0.5, 2.5, 3.5])
                    self.assertEqual(result[self.weight].dtype, np.float32)

    def test_mixed_shards_keep_unsigned_integer_precision(self):
        low, high = 2**60 + 1, 2**63 + 3
        for finder in self.snapshot(np.array([low], dtype="i8"), np.array([high], dtype="u8")):
            with self.subTest(remote=finder._source is not None):
                ids = finder.find([high, low], self.field, [], progress=False)[self.field]
                self.assertEqual(ids.tolist(), [low, high])
                self.assertEqual(ids.dtype, np.uint64)

    def test_range_straddling_signed_boundary_matches_only_two_neighbors(self):
        boundary = 2**63
        candidates = np.array(range(boundary - 4, boundary + 5), dtype="u8")
        for finder in self.snapshot(candidates):
            with self.subTest(remote=finder._source is not None):
                result = finder.find(range(boundary - 1, boundary + 1), self.field, [], progress=False)
                self.assertEqual(result[self.field].tolist(), [boundary - 1, boundary])

    def test_matches_across_internal_blocks_and_past_last_query(self):
        rows = np.arange(131_109, dtype="u8")
        wanted = [0, 65_535, 65_536, 65_537, 131_071, 131_072]
        for finder in self.snapshot(rows):
            result = finder.find(wanted, self.field, [], progress=False)
            self.assertEqual(result[self.field].tolist(), wanted)
            missing = finder.find([-2, -1], self.field, [], progress=False)
            self.assertEqual(missing[self.field].size, 0)

    def test_negative_ids_do_not_wrap_or_match_unsigned_values(self):
        high = 2**64 - 1
        for finder in self.snapshot(np.array([-1], dtype="i8"), np.array([high], dtype="u8")):
            with self.subTest(remote=finder._source is not None):
                ids = finder.find([-1, high + 1], self.field, [], progress=False)[self.field]
                self.assertEqual(ids.tolist(), [-1])
                both = finder.find([-1, high], self.field, [], progress=False)[self.field]
                self.assertEqual(both.tolist(), [-1, high])

    def test_narrow_columns_drop_unrepresentable_queries_before_casting(self):
        for finder in self.snapshot(np.array([-1, 0], dtype="i1"), np.array([1], dtype="u8")):
            with self.subTest(remote=finder._source is not None):
                wanted = np.array([-256, -1, 1, 255, 256], dtype="i8")
                ids = finder.find(wanted, self.field, [], progress=False)[self.field]
                self.assertEqual(ids.tolist(), [-1, 1])
                self.assertEqual(ids.dtype, np.int64)

    def test_tracer_results_keep_default_types_when_representable(self):
        local, mirror = self.snapshot(np.array([8], dtype="u8"))
        for finder, dtype in ((local, int), (mirror, np.uint64)):
            for query in (7, 9):
                result = finder.find_tracers(query, progress=False)
                self.assertEqual(result["TracerID"].tolist(), [8] if query == 7 else [])
                for values in result.values():
                    self.assertEqual(values.dtype, np.dtype(dtype))

    def test_tracer_results_never_wrap_out_of_range_ids(self):
        high = 2**64 - 1
        signed = np.array([-1], dtype="i8")
        unsigned = np.array([high], dtype="u8")
        for columns, expected in (((signed,), [-1]), ((unsigned,), [high]), ((signed, unsigned), [-1, high])):
            for finder in self.snapshot(*columns):
                with self.subTest(expected=expected, remote=finder._source is not None):
                    result = finder.find_tracers(7, progress=False)
                    self.assertEqual(result["TracerID"].tolist(), expected)
                    reverse = finder.find_tracers(result["TracerID"], istracerid=True, progress=False)
                    self.assertEqual(reverse["ParentID"].tolist(), [7] * len(expected))

    def test_early_stop_respects_blocks_and_multiprocessing_scans_all(self):
        base = 2**60
        local, mirror = self.snapshot(np.array([base + 1, base], dtype="u8"),
                                      np.array([base], dtype="u8"))
        options = dict(stop_early=True, progress=False, max_rows_per_chunk=1)
        for finder in (local, mirror):
            result = finder.find([base, base + 1], self.field, [], **options)
            self.assertEqual(result[self.field].tolist(), [base + 1, base])
        parallel = local.find([base, base + 1], self.field, [], NP=2, **options)
        self.assertCountEqual(parallel[self.field].tolist(), [base + 1, base, base])

    def test_local_noninteger_lookup_and_remote_restrictions(self):
        local, mirror = self.snapshot(np.array([2, 3], dtype="i8"))
        self.assertEqual(local.find(1.5, self.weight, [self.field], progress=False)[self.field].tolist(), [3])
        self.assertEqual(local.find([2, 2.5], self.field, [], progress=False)[self.field].tolist(), [2])
        with self.assertRaisesRegex(ValueError, "requires integer IDs"):
            mirror.find(1.5, self.field, [])
        with self.assertRaisesRegex(ValueError, "one-dimensional integer ID column"):
            mirror.find(1, self.weight, [])

        local, mirror = self.snapshot(np.array([True, False, True]))
        result = local.find([False, True], self.field, [], progress=False)
        self.assertEqual(result[self.field].tolist(), [True, False, True])
        with self.assertRaisesRegex(ValueError, "requires integer IDs"):
            mirror.find(True, self.field, [])
