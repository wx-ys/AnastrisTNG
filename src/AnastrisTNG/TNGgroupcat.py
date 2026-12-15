'''
Load groupcatalog for Halo or Subhalo
'''
import warnings
from math import isclose
from pathlib import Path

import h5py
import numpy as np
from pynbody import simdict, family, units
from pynbody.array import SimArray
from pynbody.snapshot import new

from AnastrisTNG.illustris_python.groupcat import gcPath, loadSingle, loadHalos, loadSubhalos, loadHeader
from AnastrisTNG.illustris_python.snapshot import snapPath
from AnastrisTNG.TNGload import concatenate_particle_arrays
from AnastrisTNG.TNGunits import RUN_DEFAULTS, groupcat_units, halo_pa_name, subhalo_pa_name


##merge two simsnap and cover
def simsnap_cover(f1, f2):
    """
    Overwrites the data in simsnap f1 with data from simsnap f2.

    Parameters:
    -----------
    f1 : simsnap
        The target simsnap to be overwritten.
    f2 : simsnap
        The source simsnap providing the data.
    """
    for i in f1:
        del f1[i]
    f1._num_particles = len(f2)
    if len(f2.dm) > 0:
        f1._family_slice[family.get_family('dm')] = f2._family_slice[
            family.get_family('dm')
        ]
        for i in f1.dm:
            del f1.dm[i]
    if len(f2.s) > 0:
        f1._family_slice[family.get_family('star')] = f2._family_slice[
            family.get_family('star')
        ]
        for i in f1.s:
            del f1.s[i]
    if len(f2.g) > 0:
        f1._family_slice[family.get_family('gas')] = f2._family_slice[
            family.get_family('gas')
        ]
        for i in f1.g:
            del f1.g[i]
    if len(f2.bh) > 0:
        f1._family_slice[family.get_family('bh')] = f2._family_slice[
            family.get_family('bh')
        ]
        for i in f1.bh:
            del f1.bh[i]

    f1._create_arrays(["pos", "vel"], 3)
    f1._create_arrays(["mass"], 1)
    f1._decorate()
    if len(f1.dm) > 0:
        for i in f2.dm:
            f1.dm[i] = f2.dm[i]
    if len(f1.s) > 0:
        for i in f2.s:
            f1.s[i] = f2.s[i]
    if len(f1.g) > 0:
        for i in f2.g:
            f1.g[i] = f2.g[i]
    if len(f1.bh) > 0:
        for i in f2.bh:
            f1.bh[i] = f2.bh[i]

    # ---- 覆盖后同步 lazy 索引 ----
    f1._loaded_index = {fam: np.array(v, dtype=np.int64).copy()
                        for fam, v in (getattr(f2, '_loaded_index', {}) or {}).items()}


def simsnap_merge(f1, f2):
    """
    Merge loaded arrays and their row indices for transfer by simsnap_cover.

    The result is an eager intermediate, not a standalone lazy snapshot.
    The destination Snapshot retains its own source and lazy context.

    Parameters:
    -----------
    f1 : simsnap
        The first simsnap.
    f2 : simsnap
        The second simsnap.
    Returns:
    --------
    f3 : simsnap
        The new simsnap containing merged data from f1 and f2.
    """
    f3 = new(
        star=len(f1.s) + len(f2.s),
        gas=len(f1.g) + len(f2.g),
        dm=len(f1.dm) + len(f2.dm),
        bh=len(f1.bh) + len(f2.bh),
        order='dm,star,gas,bh',
    )
    for fam in (family.star, family.dm, family.gas, family.bh):
        first, second, target = f1[fam], f2[fam], f3[fam]
        if not len(target):
            continue
        if not len(first) or not len(second):
            source = first if len(first) else second
            for name in source:
                target[name] = source[name]
            continue
        for name in second:
            later = second[name]
            arrays = (np.asarray(first[name]), np.asarray(later))
            target[name] = SimArray(concatenate_particle_arrays(name, arrays), later.units)

    # ---- 传播 lazy 索引:拼接 f1、f2 每 family 的原始行号 ----
    f3._loaded_index = {}
    for fam in ('dm', 'gas', 'star', 'bh'):
        a = getattr(f1, '_loaded_index', {}).get(fam, np.array([], dtype=np.int64))
        b = getattr(f2, '_loaded_index', {}).get(fam, np.array([], dtype=np.int64))
        f3._loaded_index[fam] = np.append(a, b)
    return f3


def get_parttype(particle_field):
    particle_typeload = ''

    if ('dm' in particle_field) or ('darkmatter' in particle_field):
        if len(particle_typeload) > 0:
            particle_typeload += ',dm'
        else:
            particle_typeload += 'dm'

    if (
        ('star' in particle_field)
        or ('stars' in particle_field)
        or ('stellar' in particle_field)
    ):
        if len(particle_typeload) > 0:
            particle_typeload += ',star'
        else:
            particle_typeload += 'star'

    if (
        ('gas' in particle_field)
        or ('g' in particle_field)
        or ('cells' in particle_field)
    ):
        if len(particle_typeload) > 0:
            particle_typeload += ',gas'
        else:
            particle_typeload += 'gas'

    if (
        ('bh' in particle_field)
        or ('bhs' in particle_field)
        or ('blackhole' in particle_field)
        or ('blackholes' in particle_field)
    ):
        if len(particle_typeload) > 0:
            particle_typeload += ',bh'
        else:
            particle_typeload += 'bh'
    return particle_typeload


_MIRROR_RUN_NAMES = {label.casefold(): label for run in RUN_DEFAULTS for label in (run, run + "-Dark")}


def _check_run_label(value, run):
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    label = _MIRROR_RUN_NAMES.get(str(value).casefold())
    if label and label != run:
        raise ValueError(f"local_dir identifies {label}, but the requested run is {run}")
    return label


def _check_mirror_header(attrs, run, snap):
    for key in ("SimulationName", "RunName", "Simulation", "Run"):
        if key in attrs:
            _check_run_label(attrs[key], run)
    for key in ("SnapNum", "SnapshotNumber"):
        if key in attrs and int(attrs[key]) != snap:
            raise ValueError(f"local_dir contains snapshot {attrs[key]}, expected {run} snapshot {snap}")
    # Local headers may deliberately override the published defaults. Reject
    # a physical value only when it identifies another published box or run.
    for key, attribute in (("BoxSize", "box_size"), ("MassTable", "dm_mass"), ("MassDM", "dm_mass")):
        if key not in attrs:
            continue
        value = attrs[key]
        if key == "MassTable":
            if np.size(value) < 2:
                continue
            value = value[1]
        matches = [name for name, defaults in RUN_DEFAULTS.items()
                   if isclose(value, getattr(defaults, attribute), rel_tol=1e-6)]
        if matches and run not in matches:
            raise ValueError(f"local_dir {key}={value} matches {', '.join(matches)}, "
                             f"but the requested run is {run}")


def _available_header_chunk(path, stems, snap):
    path = Path(path)
    if path.is_file():
        return path
    # The global header is repeated in each shard of a partial mirror.
    return next((part for stem in stems for part in path.parent.glob(f"{stem}_{snap:03d}.*.hdf5")), None)


def local_snapshot_header(base_path, snap, *, expected_run=None):
    """Combine FoF counts with snapshot parameters, checking an API mirror before mixing sources."""
    if expected_run:
        for path in (Path(base_path).absolute(), Path(base_path).resolve()):
            for part in reversed(path.parts):
                if _check_run_label(part, expected_run):
                    break
    header = {}
    path = _available_header_chunk(gcPath(base_path, snap), ("groups", "fof_subhalo_tab"), snap)
    if path:
        with h5py.File(path, "r") as file:
            header.update(file["Header"].attrs)
            if expected_run:
                _check_mirror_header(header, expected_run, snap)
                if "Parameters" in file:
                    _check_mirror_header(file["Parameters"].attrs, expected_run, snap)
    path = _available_header_chunk(snapPath(base_path, snap), ("snap", "snapshot"), snap)
    if path is None:
        return header
    with h5py.File(path, "r") as file:
        attrs = file["Header"].attrs
        params = file["Parameters"].attrs if "Parameters" in file else {}
        if expected_run:
            _check_mirror_header(attrs, expected_run, snap)
            _check_mirror_header(params, expected_run, snap)
        header.update(attrs)
        for key in ("Omega0", "OmegaLambda", "OmegaBaryon", "HubbleParam", "Sigma8", "PrimordialIndex"):
            if key in params and key not in attrs:
                header[key] = params[key]
        soft_type = int(params.get("SofteningTypeOfPartType1", header.get("SofteningTypeOfPartType1", 1)))
        for prefix, target, legacy in (("SofteningComovingType", "SofteningDMComoving", "SofteningHalo"),
                                       ("SofteningMaxPhysType", "SofteningDMMaxPhys", "SofteningHaloMaxPhys")):
            for key in (prefix + str(soft_type), legacy):
                if key in params or key in header:
                    header[target] = header.get(key, params.get(key))
                    break
    return header


def get_Snapshot_property(BasePath: str, Snap: int) -> simdict.SimDict:
    """
    Retrieves properties of a specific snapshot.

    Parameters:
    -----------
    BasePath : str
        The base path to the directory containing snapshot files.
    Snap : int
        The identifier of the snapshot to be loaded.

    Returns:
    --------
    Snapshot : simdict.SimDict
        A SimDict object containing the properties of the specified snapshot.
    """
    SnapshotHeader = local_snapshot_header(BasePath, Snap)
    Snapshot = simdict.SimDict()
    Snapshot['filepath'] = BasePath
    Snapshot['read_Snap_properties'] = SnapshotHeader
    Snapshot['Snapshot'] = Snap
    return Snapshot


def get_eps_Mdm(Snapshot, header=None):
    """Return PartType1 softening and particle mass in simulation units."""
    if header is None:
        if "Mdm" in Snapshot.properties and "eps" in Snapshot.properties:
            return Snapshot.properties["eps"], Snapshot.properties["Mdm"]
        header = {}
    defaults = RUN_DEFAULTS[Snapshot.properties['run']]
    if "MassTable" in header:
        mass = header["MassTable"][1]
    elif "MassDM" in header:
        mass = header["MassDM"]
    else:
        warnings.warn("DM mass metadata unavailable; using the published run-table mass.",
                      RuntimeWarning, stacklevel=2)
        mass = defaults.dm_mass
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Expected a positive fixed PartType1 particle mass in simulation units")
    comoving = header.get("SofteningDMComoving", defaults.dm_softening_comoving)
    max_phys = header.get("SofteningDMMaxPhys", defaults.dm_softening_max_phys)
    if comoving * Snapshot.properties['a'] < max_phys:
        eps = SimArray(comoving, units.a * units.kpc / units.h)
    else:
        eps = SimArray(max_phys, units.kpc / units.h)
    return eps, SimArray(mass, 1e10 * units.Msol / units.h)


def get_groupcatalogs_pa(Base, Snap):
    """Discover local field names without requiring a row or a particle offset."""
    fields = {"halo": [], "subhalo": []}
    pending = {"halo": "Group", "subhalo": "Subhalo"}
    chunk, count = 0, 1
    while pending and chunk < count:
        with h5py.File(gcPath(Base, Snap, chunk), "r") as file:
            if chunk == 0:
                header = file["Header"].attrs
                count = int(header.get("NumFiles", 1))
                if header.get("Ngroups_Total") == 0:
                    pending.pop("halo")
                if header.get("Nsubgroups_Total", header.get("Nsubhalos_Total")) == 0:
                    pending.pop("subhalo")
            for kind, group in list(pending.items()):
                if group in file and len(file[group]):
                    fields[kind] = list(file[group])
                    del pending[kind]
        chunk += 1
    if pending:
        raise KeyError(f"Missing catalogue groups: {', '.join(pending.values())}")
    return fields


def _object_properties(base, snap, number, fields, rename):
    properties = simdict.SimDict()
    for name, value in fields.items():
        properties[rename(name)] = value
    properties["ID"] = number
    for name, value in get_Snapshot_property(base, snap).items():
        properties[name] = value
    return properties


def get_Subhalo_property(BasePath, Snap, subhaloID):
    fields = subhaloproperties(BasePath, Snap, subhaloID)
    return _object_properties(BasePath, Snap, subhaloID, fields, subhalo_pa_name)


def get_Halo_property(BasePath, Snap, haloID):
    fields = haloproperties(BasePath, Snap, haloID)
    return _object_properties(BasePath, Snap, haloID, fields, halo_pa_name)


def subhalosproperty(BasePath, Snap, fields):
    return loadSubhalos(BasePath, Snap, fields=fields)


def halosproperty(BasePath, Snap, fields):
    return loadHalos(BasePath, Snap, fields=fields)


def _catalog_with_units(fields):
    """Local full rows require a known unit for every field."""
    return {name: SimArray(value, groupcat_units(name)) for name, value in fields.items()}


def subhaloproperties(BasePath, Snap, subhaloID):
    return _catalog_with_units(loadSingle(BasePath, Snap, subhaloID=subhaloID))


def haloproperties(BasePath, Snap, haloID):
    return _catalog_with_units(loadSingle(BasePath, Snap, haloID=haloID))
