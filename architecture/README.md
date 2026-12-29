# AnastrisTNG architecture and change boundaries

AnastrisTNG reads Illustris, IllustrisTNG and TNG-Cluster data into pynbody objects. The same analysis must work with local HDF5, a partial mirror, an authenticated API session and an offline cache. The nine notebooks use the package, named modules, Snapshot and IDFinder as public interfaces. See [decisions](decisions.md) and [progress and backlog](progress.md).

## Ownership and imports

The diagram shows the main paths from a notebook to the data or analysis. Arrows indicate calls. The table below lists direct imports, including method-local imports and historical re-exports. The [architecture tests](../tests/test_architecture.py) derive the graph from source on every run.

```mermaid
flowchart TD
    Client[Notebook or Python client] --> Snapshot
    Client --> Tools[TNGtools]
    Snapshot --> Views[Halo and Subhalo collections]
    Views --> Fields[TNGsnapshot]
    Snapshot --> Trees[TNGmergertree]
    Snapshot --> Local[TNGgroupcat]
    Local --> Load[TNGload]
    Snapshot --> API[ApiSource]
    Tools --> API
    Tools --> Gravity[_gravity]
    Fields --> Gravity
    Gravity --> pytreegrav
    Trees --> illustris_python
    Load --> illustris_python
    API --> Local
    API --> Cache[TNGparticlecache]
    API --> Progress[_progress]
    Tools --> Progress
```

| Owner | Responsibilities and state | Direct project dependencies |
| --- | --- | --- |
| `__init__` | Version and package exports | TNGsimulation, TNGtools, Anatools |
| TNGsimulation.Snapshot | Source choice, particle selection and load configuration, loaded IDs, origin and coordinate lock, commit of a merge | TNGapi, TNGload, TNGgroupcat, TNGhalo, TNGsubhalo, TNGsnapshot, TNGunits, TNGmergertree, Anatools, _gravity, both bundled libraries |
| TNGhalo, TNGsubhalo | Halo and Subhalo objects and their collections | TNGsnapshot, TNGgroupcat |
| TNGsnapshot | Basehalo, cached views, deferred catalogue cells, pynbody registration, gas and stellar derived quantities, cosmological clock | TNGunits, Anatools, _gravity, pytreegrav |
| TNGmergertree | Branch traversal, merger selection and per-snapshot scales. Header memoization lasts one query | TNGsnapshot, TNGunits, illustris_python |
| TNGtools | Profiles, Star_birth and IDFinder. Each scan owns its query. Multiprocessing workers keep a process-local ID vector | TNGsnapshot, TNGapi, TNGload, Anatools, _gravity, _progress, both bundled libraries |
| TNGapi.ApiSource | Run, mirror identity, request policy, per-source field schema and catalogue caches, archive ranges, object and particle acquisition | TNGgroupcat, TNGload, TNGunits, TNGparticlecache, _cache_readme, _progress, illustris_python |
| _cache_readme | Bilingual cache guide and offline example for the active reader | None |
| TNGgroupcat | Local header validation, catalogue rows and columns, particle merge and cover | TNGload, TNGunits, illustris_python |
| TNGload | Local lazy reads, original rows, SimSnap adaptation and integer-safe ID concatenation | TNGunits, illustris_python |
| TNGparticlecache | Compressed SQLite row blocks, damage detection and uncovered intervals | None |
| TNGunits | Run defaults, unit definitions, HDF names and field descriptions | None |
| Anatools | Orbit and shape calculations, pattern speed and angular momentum | None |
| _gravity | Target gravity for a selection and cached self-gravity for the ancestor, units and kernel input dtypes | pytreegrav |
| _progress | Mode checks, safe labels, terminal and notebook text rendering, live meter lifetime | None |
| illustris_python | Bundled HDF5 adapters. snapshot, sublink and lhalotree use groupcat or util. cartesian supplies coordinate helpers | No imports from application modules |
| pytreegrav | Bundled numerical kernels, tree construction, walks and frontend | No imports from application modules |

## Data flow and invariants

* Local snapshots read each family’s schema from the first available shard containing it. Resolve family aliases there. TNGload owns type numbers and selection order. Each snapshot owns its original row indices. A masked view must apply the same mask to its original row indices. Standalone objects own their properties and bind an independent lazy context.
* Remote standalone objects know counts before arrays. A read may batch fields. A merged remote snapshot stores the originating halo number or negative subhalo token per particle and aligns rows by integer ID. Do not coerce mixed signed and unsigned IDs through floating point.
* Only commit a particle merge after the catalogue, membership and new arrays are available. A successful commit marks cached views stale. On access they rebind without fetching unrelated catalogues. A deferred field retains its identity and any unit conversion when the full row arrives.
* The local mirror and cached header must agree on run and counts. Snapshot metadata wins over published defaults. Physical conversion affects late fields when persistent. Coordinate changes prevent loading more particles into the original frame.
* ApiSource owns HTTP retries, fallback, redirects and API credentials. The explicit key takes precedence over TNG_API_KEY and the working directory .env. Keys stay off redirected requests. Offline misses must be explicit. Do not log keys, signed locations or response bodies.
* A resource lock lives under .locks. Range blocks, object JSON, HDF5 columns, SubLink shards and compressed particle rows have distinct read and recovery semantics. Preserve existing paths, dtypes and offline replay. Keep disk state out of derived-array code.
* Terminal and notebook progress share _progress. The library also has legacy print diagnostics and warnings. There is no application UI, server-side authorization layer, database service or centralized logging service in this repository.

## Working in parallel

Use the narrowest applicable test first. Each row lists files under `tests/`. The cross-cutting suite in `test_remote.py` uses a synthetic archive and a mock HTTP transport. Its SnapshotFixture also supplies real temporary HDF5 files for local reader tests.

| Change | Focused tests |
| --- | --- |
| HDF5 schema, new particle field, units and aliases | test_units.py, test_discovery.py, test_snapshot.py |
| Lazy reads, merges, catalogue cells and view lifetime | test_lazy_retry.py, test_cover.py, test_catalog.py, test_snapshot.py |
| API access, retries, cache transactions, progress and offline replay | test_storage.py, test_particlecache.py, test_remote.py |
| Particle ID searches and tracer lookup | test_idfinder.py, test_remote.py |
| Numerical prescriptions, projections, transformations, merger history | test_analysis.py, test_photometry.py, test_profile.py, test_transforms.py, test_mergertree.py |
| Imports, new module boundaries, distribution or CI | test_architecture.py, test_distribution.py |

A new particle field starts in TNGunits. HDF5 name translation, units and descriptions are separate facts. Add a source-specific rule only if the field changes how data is read. Test a late read in physical units. A new cache reader must preserve lock scope, validate before publication and replay existing files offline. A new package export must have a single owner. Access it from that module internally.

Pick one owner and its contract tests. Coordinate before changing shared field definitions, the package surface, snapshot commit order or persistent formats. Keep browser, network and filesystem operations out of numerical routines. The bundled libraries have independent licenses and tests here exercise them through the adapters. Include a focused baseline and regression case, run the offline suite, and record the reason for a cross-module change in the decision log.

For local development run `python -m pip install -e .` then `python -m unittest discover -s tests` from a checkout without .env or TNG test credentials. Tests named Public* opt into real data when configured. Use a short writable TMPDIR on Windows and PYTHONUTF8=1 for legacy system locales. The pull-request job uses a regular installation on Python 3.12 and checks installed metadata. The manual installation matrix covers Python 3.8–3.12.
