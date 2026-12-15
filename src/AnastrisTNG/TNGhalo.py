"""FoF halo objects and their snapshot-local collection."""

# Retain the original module exports for direct imports.
import numpy as np
from pynbody.array import SimArray

from AnastrisTNG.TNGgroupcat import haloproperties
from AnastrisTNG.TNGsnapshot import Basehalo, _CataloguedHalo, _CatalogueViews


class Halo(_CataloguedHalo):
    """Particles in one FoF halo, with group catalogue data available through GC."""

    _catalog_kind = "Halo"
    _local_catalog = staticmethod(haloproperties)


class Halos(_CatalogueViews):
    """Halo views restricted to the supplied snapshot or selection."""

    _view_type = Halo
    _length_field = "GroupLenType"
