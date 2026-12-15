# AnastrisTNG architecture and change boundaries

AnastrisTNG reads Illustris, IllustrisTNG and TNG-Cluster data into pynbody objects. The same analysis must work with local HDF5, a partial mirror, an authenticated API session and an offline cache. The nine notebooks use the package, named modules, Snapshot and IDFinder as public interfaces. See [decisions](decisions.md) and [progress and backlog](progress.md).

## Ownership and imports

Arrows follow imports, including imports inside methods. The table groups the leaf adapters to keep the diagram readable. The architecture test resolves the actual imports on every run.

| Owner | Responsibilities and state | Direct project dependencies at baseline |
| --- | --- | --- |
| __init__ | Version and package exports | TNGsimulation, TNGtools, Anatools |
| TNGsimulation.Snapshot | Source choice, particle selection and load configuration, loaded IDs, origin and coordinate lock, commit of a merge | TNGapi, TNGload, TNGgroupcat, TNGhalo, TNGsubhalo, TNGsnapshot, TNGunits, TNGmergertree, Anatools, both bundled libraries |
| TNGhalo, TNGsubhalo | Halo and Subhalo objects and their collections | TNGsnapshot, TNGgroupcat |
| TNGsnapshot | Basehalo, cached views, deferred catalogue cells, pynbody registration, gas and stellar derived quantities, cosmological clock | TNGunits, Anatools, pytreegrav |
| TNGmergertree | Branch traversal, merger selection and per-snapshot scales. Header memoization lasts one query | TNGsnapshot, TNGunits, illustris_python |
| TNGtools | Profiles, Star_birth and IDFinder. Each scan owns its query. Multiprocessing workers keep a process-local ID vector | TNGsnapshot, TNGapi, Anatools, _progress, both bundled libraries |
| TNGapi.ApiSource | Run, mirror identity, request policy, per-source field schema and catalogue caches, archive ranges, object and particle acquisition | TNGgroupcat, TNGload, TNGunits, TNGparticlecache, _progress, illustris_python |
| TNGgroupcat | Local header validation, catalogue rows and columns, particle merge and cover | TNGload, TNGunits, illustris_python |
| TNGload | Local lazy reads, original rows, SimSnap adaptation and integer-safe ID concatenation | TNGunits, illustris_python |
| TNGparticlecache | Compressed SQLite row blocks, damage detection and uncovered intervals | None |
| TNGunits | Run defaults, unit definitions, HDF names and field descriptions | None |
| Anatools | Orbit and shape calculations, pattern speed and angular momentum | None |
| _progress | Mode checks, safe labels, terminal and notebook text rendering, live meter lifetime | None |
| illustris_python | Bundled HDF5 adapters. snapshot, sublink and lhalotree use groupcat or util. cartesian supplies coordinate helpers | No imports from application modules |
| pytreegrav | Bundled numerical kernels, tree construction, walks and frontend | No imports from application modules |

## Data flow and invariants

* Local snapshots discover fields in a snapshot shard. HDF file rows are counted per family. A masked view must apply the same mask to its original row indices. Standalone objects own their properties and bind an independent lazy context.
* Remote standalone objects know counts before arrays. A read may batch fields. A merged remote snapshot stores the originating halo number or negative subhalo token per particle and aligns rows by integer ID. Do not coerce mixed signed and unsigned IDs through floating point.
* Only commit a particle merge after the catalogue, membership and new arrays are available. A successful commit marks cached views stale. On access they rebind without fetching unrelated catalogues. A deferred field retains its identity and any unit conversion when the full row arrives.
* The local mirror and cached header must agree on run and counts. Snapshot metadata wins over published defaults. Physical conversion affects late fields when persistent. Coordinate changes prevent loading more particles into the original frame.
* ApiSource owns HTTP retries, fallback, redirects and API credentials. The explicit key takes precedence over TNG_API_KEY and the working directory .env. Keys stay off redirected requests. Offline misses must be explicit. Do not log keys, signed locations or response bodies.
* A resource lock lives under .locks. Range blocks, object JSON, HDF5 columns, SubLink shards and compressed particle rows have distinct read and recovery semantics. Preserve existing paths, dtypes and offline replay. Keep disk state out of derived-array code.
* Terminal and notebook progress share _progress. The library also has legacy print diagnostics and warnings. There is no application UI, server-side authorization layer, database service or centralized logging service in this repository.

## Working in parallel

Pick one owner and its contract tests. Coordinate before changing shared field definitions, the package surface, snapshot commit order or persistent formats. Keep browser, network and filesystem operations out of numerical routines. The bundled libraries have independent licenses and tests here exercise them through the adapters. Include a focused baseline and regression case, run the offline suite, and record the reason for a cross-module change in the decision log.

Run `python -m pip install -e .` then `python -m unittest discover -s tests` from a checkout without .env or TNG test credentials. Tests named Public* opt into real data when configured. Use a short writable TMPDIR on Windows and PYTHONUTF8=1 for legacy system locales. The manual installation matrix covers Python 3.8–3.12.
