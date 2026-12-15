"""Gravity kernels shared by target queries and cached particle fields."""

import numpy as np
from pynbody import config, units
from pynbody.array import SimArray

from .pytreegrav import Accel, AccelTarget, Potential, PotentialTarget


def gravity_parallel() -> bool:
    """Use pynbody's threading setting for particle self-gravity."""
    return config["threading"] in ("True", True, "true", "1", 1)


def _gravity_inputs(sim, count, field):
    """Prepare the backend arrays and the unit for a specific gravitational field."""
    pos, mass = sim["pos"], sim["mass"]
    properties = getattr(sim, "properties", None)
    eps = properties.get("eps", 0.0) if properties is not None else 0.0
    if eps == 0:
        print("Calculate the gravity without softening length")
        # Numba's acceleration kernel expects the same dtype as its mass array.
        softening = np.zeros(count, dtype=mass.dtype)
    else:
        softening = np.repeat(eps, count).view(np.ndarray)
    unit = units.G * mass.units / pos.units
    if field == "acc":
        unit = unit / pos.units
    return (pos.view(np.ndarray), mass.view(np.ndarray), softening), unit


def _target_gravity(sim, targetpos, field):
    # Target queries use exactly the supplied sources, including sub-selections.
    args, unit = _gravity_inputs(sim, len(targetpos), field)
    kernel = AccelTarget if field == "acc" else PotentialTarget
    result = SimArray(kernel(targetpos, *args), unit)
    result.sim = sim
    return result


def cal_potential(sim, targetpos):
    """Return the gravitational potential at each target in the source's native units."""
    return _target_gravity(sim, targetpos, "phi")


def cal_acceleration(sim, targetpos):
    """Return the acceleration vector at each target in the source's native units."""
    return _target_gravity(sim, targetpos, "acc")


def particle_gravity(sim, field):
    """Evaluate self-gravity on the entire ancestor, then return the requested view."""
    if field in sim:
        return sim[field]
    print(f"There is no {field} in the keyword")
    if "mass" not in sim or "pos" not in sim:
        print(f"'{field}' fails to be calculated. The keys 'mass' and 'pos' are required ")
        return

    ancestor = sim.ancestor
    if field == "phi":
        print("Calculating gravity and it will take tens of seconds")
        kernel, target_unit = Potential, "km**2 s**-2"
    else:
        kernel, target_unit = Accel, "km s^-1 Gyr^-1"
    count = len(ancestor["mass"])
    direct = count <= 1000  # Matches pytreegrav's adaptive particle kernels.
    print("Calculate by using brute force" if direct else "Calculate by using Octree")
    (pos, mass, softening), unit = _gravity_inputs(ancestor, count, field)
    if direct and field == "acc" and mass.dtype != softening.dtype:
        # The compiled direct kernel also handles an absent softening via
        # zeros_like(mass). Both branches must have the same dtype in Numba.
        dtype = np.result_type(mass.dtype, softening.dtype)
        mass = mass.astype(dtype, copy=False)
        softening = softening.astype(dtype, copy=False)
    values = kernel(pos, mass, softening, parallel=gravity_parallel())
    ancestor[field] = SimArray(values, unit)
    ancestor[field].convert_units(target_unit)
    return sim[field]
