"""
AnastrisTNG
=======

a tool for processing and analyzing the cosmological simulation IllustrisTNG.

https://github.com/wx-ys/AnastrisTNG

"""

__version__ = "3.1.1"

# Keep historical package imports stable without exporting new module internals.
from .TNGsimulation import (
    Accel, B_lum, B_mag, Fraction, Halo, Halos, Halpha, K_lum, K_mag, MutableMapping, NamedTuple,
    NotneedtransGCPa, Potential, RUN_DEFAULTS, RunDefaults, SimDict, SimSnap, Snapshot, SubSnap,
    Subhalo, Subhalos, U_lum, U_mag, UnitComvingLength, UnitLength, UnitMass, UnitMassdTime,
    UnitNo, UnitPressure, UnitVel, V_lum, V_mag, XH, acc, age, be, c_n_sq, c_s, circularity,
    config, cosmology, cs, deepcopy, derived_array, em, filepath, g_lum, g_mag, galaxy_evolution,
    get_eps_Mdm, get_family, get_parttype, get_t, gravity_parallel, groupcat_units,
    halo_evolution, halo_pa_name, haloproperties, halosproperty, i_lum, i_mag, illustrisTNGruns,
    jc, jx, jy, loadHeader, loadTree, local_snapshot_header, lru_cache, mH2, mH2_BR06, mH2_GK11,
    mH2_KMT13, mH2_SH03, mHI, mHI_BR06, mHI_GK11, mHI_KMT13, mHI_SH03, maxPastMass,
    merger_history, metals, mu, nH, ne, new, p, parameter_all_Description, particle_id_dtype, phi,
    r_lum, r_mag, read_Snap_properties, rho_crit, simsnap_cover, simsnap_merge, snapshot_pa_name,
    snapshot_units, subhalo_pa_name, subhaloproperties, subhalosproperty, t, tLB, temp, tform,
    z_lum, z_mag,
)
from .TNGtools import (
    AccelTarget, Any, Basehalo, Dict, IDFinder, List, Optional, Path, PotentialTarget, Profile,
    Profile_1D, Q2thick, Q2thin, Q2ws, Qgas, Qs, Qstar, SimArray, Star_birth, Task, Tuple,
    cal_acceleration, cal_potential, filt, find_by_id, findtracer, gcPath, getNumPart,
    getSnapOffsets, h5py, isfile, kappa, loadHalo, loadOriginalZoom, loadSingle, loadSubhalo,
    loadSubset, math, mp, offsetPath, omega, open_progress, partTypeNum, pot, print_function,
    profile, re, six, snapPath, units, v_circ, validate_progress,
)
from .Anatools import (
    MoI_shape, Orbit, ang_mom, angle_between_vectors, calc_faceon_matrix, d_pattern_speed_z,
    fit_krotmax, get_krot, minimize, np, pattern_speed_z, solve,
)
