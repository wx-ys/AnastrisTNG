"""Subhalo objects and their snapshot-wide collection."""

# Retain the original module exports for direct imports.
import numpy as np
from pynbody.array import SimArray

from AnastrisTNG.TNGgroupcat import subhaloproperties
from AnastrisTNG.TNGsnapshot import Basehalo, _CataloguedHalo, _CatalogueViews


class Subhalo(_CataloguedHalo):
    """Particles in one subhalo, with group catalogue data available through GC."""

    _catalog_kind = "Subhalo"
    _local_catalog = staticmethod(subhaloproperties)

    @staticmethod
    def _select_particles(simarray, number):
        # Loading a host can mark subhalos as loaded before tagging their particles.
        snap = simarray.ancestor
        if not len(simarray) and number in getattr(snap, "PT_loaded_Subhalo", ()):
            snap.match_subhalo(number)
            return snap[snap["SubhaloID"] == number]
        return simarray


class Subhalos(_CatalogueViews):
    """Subhalo views always resolve membership against the full ancestor."""

    _view_type = Subhalo
    _length_field = "SubhaloLenType"

    def __init__(self, snaps):
        super().__init__(snaps.ancestor)
