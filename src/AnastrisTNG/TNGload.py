"""Lazy-load machinery for TNG snapshots (mirrors pynbody GadgetHDFSnap).

Both the merged Snapshot and the snapshot returned by load_particle are
SimSnap subclasses that override _load_array / loadable_keys. _LazyCtx is the
shared read logic keyed on per-family original file row indices (_loaded_index).
"""

import numpy as np
from pynbody import units
from pynbody.snapshot import SimSnap

from AnastrisTNG.illustris_python.snapshot import loadSubset, snapPath
from AnastrisTNG.illustris_python.util import partTypeNum
from AnastrisTNG.TNGunits import snapshot_pa_name, snapshot_units

# HDF5 numbering is defined by the bundled reader. Public API iteration,
# lazy dtype precedence and selection order are separate contracts.
_PART_TYPE = {name: partTypeNum(name) for name in ("gas", "dm", "star", "bh")}
_ZOOM_PART_TYPE = {**_PART_TYPE, **{name: partTypeNum(name) for name in ("dmlowres", "tracer")}}
_CATALOG = {"Halo": "Group", "Subhalo": "Subhalo"}
_FAMILY_ORDER = ("dm", "gas", "star", "bh")
_PARTICLE_ORDER = ("dm", "star", "gas", "bh")


def particle_id_dtype(arrays):
    """Keep the integer bits when combining signed cutout IDs and unsigned snapshot IDs."""
    dtypes = [array.dtype for array in arrays]
    common = np.result_type(*dtypes)
    if common.kind == "f" and all(dtype.kind in "iu" for dtype in dtypes):
        return np.dtype(np.uint64)
    return common


def concatenate_particle_arrays(name, arrays):
    if name in ("iord", "ParticleIDs", "TracerID", "ParentID"):
        return np.concatenate(arrays, dtype=particle_id_dtype(arrays), casting="unsafe")
    return np.concatenate(arrays)


def _split_runs(index_array):
    """Split an array of global row indices into contiguous runs (order-preserving)."""
    if len(index_array) == 0:
        return []
    spl = np.where(np.diff(index_array) != 1)[0] + 1
    return list(np.split(index_array, spl))


def parttype_for_family(family):
    """Return the illustris parttype string for a pynbody Family object (or a parttype string).

    pynbody Family objects have `.name` == 'dm'/'gas'/'star'/'bh'; a raw string
    argument is passed through (Family objects come from the framework, strings
    from user-facing calls like `loadable_keys('gas')`).
    """
    return getattr(family, 'name', family)


def pynbody_to_hdf(hdf_keys):
    """Build a pynbody-name -> HDF-name reverse mapping from HDF field names."""
    m = {}
    for k in hdf_keys:
        m[snapshot_pa_name(k)] = k
    return m


def _local_particle_fields(base, snap):
    """Read one schema per family, in the historical public display order."""
    import h5py
    from .illustris_python.snapshot import getNumPart

    types = {family: _PART_TYPE[family] for family in ("gas", "star", "dm", "bh")}
    fields = {}

    def collect(file, families):
        for family in families:
            group = f"PartType{types[family]}"
            if group in file:
                fields[family] = tuple(file[group])

    with h5py.File(snapPath(base, snap), "r") as file:
        collect(file, types)
        header = file["Header"].attrs
        count = int(header.get("NumFilesPerSnapshot", 1))
        if count <= 1 or len(fields) == len(types) or "NumPart_Total" not in header:
            return fields
        totals = getNumPart(header)

    pending = {family for family, pt in types.items() if totals[pt] and family not in fields}
    for chunk in range(1, count):
        if not pending:
            break
        try:
            with h5py.File(snapPath(base, snap, chunk), "r") as file:
                collect(file, pending)
        except FileNotFoundError:
            # A partial local output still supports reads from its available prefix.
            break
        pending.difference_update(fields)
    return {family: fields[family] for family in types if family in fields}


def _first_field_spec(basepath, snap, parttype, field):
    """Read metadata from the first chunk containing this particle type."""
    import h5py
    n = partTypeNum(parttype)
    gname = "PartType" + str(n)
    i = 0
    while True:
        with h5py.File(snapPath(basepath, snap, i), 'r') as file:
            if gname in file:
                dataset = file[gname][field]
                return dataset.dtype, 1 if dataset.ndim <= 1 else dataset.shape[1]
        i += 1


class _LazyCtx:
    """Read logic for a lazily-loaded snapshot. `owner` is the SimSnap being read."""

    def __init__(self, owner):
        self._owner = owner
        self._basepath = None
        self._snap = None
        self._snap_offsets = None          # shape (6, nfiles)
        self._loadable_family_keys = {}    # Family -> [pynbody names]
        self._family_hdf_keys = {}         # Family -> set(HDF names)
        self._pynbody_to_hdf = {}

    def set_snapshot_meta(self, basepath, snap, snap_offsets,
                          loadable_family_keys, family_hdf_keys):
        self._basepath = basepath
        self._snap = snap
        self._snap_offsets = snap_offsets
        self._loadable_family_keys = loadable_family_keys
        self._family_hdf_keys = family_hdf_keys
        all_hdf = set()
        for keys in family_hdf_keys.values():
            all_hdf |= keys
        self._pynbody_to_hdf = pynbody_to_hdf(all_hdf)

    def bind_to(self, new_owner):
        c = _LazyCtx(new_owner)
        c.set_snapshot_meta(self._basepath, self._snap, self._snap_offsets,
                            self._loadable_family_keys, self._family_hdf_keys)
        return c

    @staticmethod
    def _families():
        return _FAMILY_ORDER

    def _hdf_name(self, name):
        return self._pynbody_to_hdf.get(name, name)

    def _field_exists_for_family(self, fam, hdf_name):
        keys = self._family_hdf_keys.get(fam, set())
        return hdf_name in keys

    def _field_units(self, hdf_name):
        try:
            return snapshot_units(hdf_name)
        except KeyError:
            return units.no_unit

    def _field_spec(self, fam, hdf_name):
        return _first_field_spec(self._basepath, self._snap, parttype_for_family(fam), hdf_name)

    def _gather(self, fam, hdf_name, index_array):
        if len(index_array) == 0:
            return None
        pt = partTypeNum(parttype_for_family(fam))
        out = []
        for run in _split_runs(index_array):
            ot = np.zeros(6, dtype=np.int64)
            ot[pt] = int(run[0])
            lt = np.zeros(6, dtype=np.int64)
            lt[pt] = int(len(run))
            subset = {'offsetType': ot, 'snapOffsets': self._snap_offsets, 'lenType': lt}
            data = loadSubset(self._basepath, self._snap, parttype_for_family(fam),
                              [hdf_name], subset=subset)
            if hdf_name in data:
                out.append(data[hdf_name])
        if not out:
            raise OSError("No data for %r in family %r" % (hdf_name, fam))
        return np.concatenate(out)

    def loadable_keys(self, fam=None):
        if fam is None:
            res = []
            for _, v in self._loadable_family_keys.items():
                res += v
            return sorted(set(res))
        # Bound views share discovery metadata. Callers own their returned list.
        return list(self._loadable_family_keys.get(parttype_for_family(fam), ()))

    def load_array(self, name, fam=None):
        hdf_name = self._hdf_name(name)
        fam_str = parttype_for_family(fam)          # None, or 'dm'/'gas'/'star'/'bh' (string key)
        if fam_str is None:
            target = self._owner
            fams = self._families()            # ['dm','gas','star','bh']
        else:
            target = self._owner[fam]          # fam is a Family (framework) — indexing works
            fams = [fam_str]

        dtype = ndim = None
        for fami in fams:
            if fami in self._family_hdf_keys and self._field_exists_for_family(fami, hdf_name):
                dtype, ndim = self._field_spec(fami, hdf_name)
                break
        if dtype is None:
            raise OSError("No such array on disk: %s" % name)

        def allocate():
            unit = self._field_units(hdf_name)
            target._create_array(name, ndim, dtype=dtype)
            array = target[name]
            if unit is not units.no_unit:
                array.units = unit
            return array

        indices = self._owner._loaded_index
        if fam_str is not None:
            # Creating the last family can promote all siblings to one array.
            # Finish the read first so a failure cannot trigger that promotion.
            values = self._gather(fam_str, hdf_name, indices[fam_str]) if fam_str in indices else None
            array = allocate()
            if values is not None:
                array[:] = values
            return

        # Stream into the final array one family at a time. Track all names
        # created by pynbody, including the component aliases of vector fields.
        existing = set(target.keys())
        array = allocate()
        created = set(target.keys()) - existing
        try:
            for family in fams:
                if family not in indices or not self._field_exists_for_family(family, hdf_name):
                    continue
                values = self._gather(family, hdf_name, indices[family])
                if values is not None:
                    array[target._family_slice[_family_obj(family)]] = values
                    del values  # Release this family before gathering the next.
        except BaseException:
            for key in created:
                del target[key]
            raise


def _family_obj(name):
    from pynbody.family import get_family
    return get_family(name)


class _TNGSimSnap(SimSnap):
    """Retain the TNG analysis units of fields such as SFR during pynbody conversion."""

    def _autoconvert_array_unit(self, ar, dims=None, ucut=3):
        if ar.name not in self.properties.get('staunit', ()):
            super()._autoconvert_array_unit(ar, dims, ucut)


class _LazySnap(_TNGSimSnap):
    """A lightweight SimSnap that lazily reads particle fields from the TNG file."""

    def __init__(self):
        super().__init__()
        self._loaded_index = {f: np.array([], dtype=np.int64) for f in _FAMILY_ORDER}
        self._lazy_ctx = None

    def _load_array(self, name, fam=None):
        self._lazy_ctx.load_array(name, fam)

    def loadable_keys(self, fam=None):
        return self._lazy_ctx.loadable_keys(fam)
