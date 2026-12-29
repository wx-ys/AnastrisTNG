# Architecture decisions

## 001 — Preserve the local, remote and offline contracts

Repeated merges, lazy fields and notebook presentation are product behavior. Changes 394a2ab, ee8b0b3, 7e04f6c, 395cdeb, 1e3a215 and 7dc4052 document why row masks, partial cache reuse, deferred reads, progress frames and integer boundaries matter. Share field conventions and array construction. Keep different row provenance, persistence and recovery rules at their source. A replacement repository interface would duplicate pynbody and require simultaneous changes to every reader.

## 002 — Check boundaries in the existing unittest suite

Run offline tests on pull requests. Keep the manual installation matrix, authenticated comparisons and isolated pynbody installation diagnostic. Resolve imports with the standard library AST including function-local imports. Reject cycles and back edges from foundation modules. This gives new modules a check without a second build system, service credentials or a hand-maintained per-edge allowlist. Include test source and these records in Git while keeping unrelated local notes ignored.

## 003 — Keep field schema lookups stateless

Build read-only tables once in TNGunits. Copy compound units on lookup and retain the unitless singleton. Avoid caching returned mutable values. Keep different velocity conventions for particle, halo and subhalo fields.

## 004 — Publish complete cache resources

Use one lock-and-recheck protocol for JSON, HDF5 columns and SQLite initialization. Leave readers lock-free on hits. Check online access before creating anything for an uncached remote request. Close and validate staged files before replacing the destination. Keep row updates transactional in ParticleRowCache because these update a live database.

## 005 — Bind catalogue behavior to views and read schemas as metadata

_CatalogueViews owns membership, staleness and aggregation. _CataloguedHalo owns one catalogue row. Subhalo matching and ancestor scope remain specific to subhalos. Star_birth keeps Basehalo without a catalogue loader. Local discovery reads group names in shard order instead of assuming a second row and valid particle offsets. Full local rows require known units. Snapshot column queries also allow unknown fields and counts.

## 006 — Use one epoch conversion for SubLink results

Parse a and h as unit tokens and apply one scalar or a scale per branch row. Preserve the multiplication order of scalar conversions and native dtypes when no conversion applies. Both Snapshot and standalone functions share immutable field defaults.

## 007 — Keep named derived arrays

Keep public functions and pynbody decorators visible to introspection. Use a single magnitude lookup with the historical retry, and a single luminosity formula with per-band solar magnitudes. Dynamic generation would hide the names and docstrings.

## 008 — Isolate public lists from shared lazy metadata

Bound contexts intentionally reuse the same discovered field metadata. Return a fresh list to each caller of loadable_keys. Reuse parttype_for_family for Family and string inputs. Leave the binding and row selection protocols in place.

## 009 — Use one local zoom reader

Select each family through pynbody, then read its FoF and outer-fuzz data with the bundled adapter. Preserve the local zoom's expanded field list, DM mass synthesis, allocation order and eager decoration. Remote zooms keep their independent lazy selection.

## 010 — Keep one runtime dependency list

Setuptools reads requirements.txt through dynamic metadata. This keeps pip -r and wheel dependencies aligned. The build backend minimum is 62.6.0. Keep the requirements file explicit in the source manifest for older backends. Include the two bundled libraries' actual license paths. Retain existing project license metadata pending a Python 3.8 support decision.

## 011 — Match IDs within the column's integer domain

Both sequential and process workers restrict sorted integer queries before comparing values. Remote scans retain range caching and local scans keep their file tasks. Mixed integer shards must not promote IDs to float. Preserve the historical tracer output dtype when all values fit. Otherwise keep the exact column representation, using Python integers only when no native type covers both signs and magnitudes.

## 012 — Replace family layout together with arrays

A cover replaces all rows. Clear the old global and family-only keys while their slices are still valid. Copy the complete incoming slice map, invalidate the cached family index and own independent row indices. Checking only nonempty incoming families left stale slices when one disappeared.

## 013 — Separate particle self-gravity from target queries

Use common kernel inputs and native unit construction. Target queries use only their selection. Derived arrays compute and cache the whole ancestor in physical units. For the Numba direct acceleration kernel, use a common temporary dtype for mixed widths. Do not cast stored arrays. Share center calculations while retaining the different apertures, empty-halo behavior and Snapshot diagnostics.

## 014 — Discover local particle fields once

Read each family group once and derive the existing description, lookup and membership structures from that ordered sequence. Use the bundled type resolver and row zero for global snapshot offsets. Keep the existing lazy binding protocol and the distinct API discovery path.

## 015 — Bound matching scratch space

Limit binary-search temporary arrays to 65,536 rows, independently of I/O chunk size. Recover Python range integers before NumPy can merge adjacent large IDs. This preserves source ordering, early stops and the single-element fast path.

## 016 — Make the existing import surface explicit

Keep named exports including historical imported symbols. Resolve foundational imports directly, with the legacy names grouped separately. A wildcard in an implementation module silently enlarged the package interface whenever a contributor added an import. Reject first-party wildcard imports, reverse dependencies on the package facade and mutable argument defaults. Leave bundled library code unchanged.

## 017 — Commit SQLite schema creation explicitly

With autocommit disabled, closing a connection rolls back uncommitted schema changes. Commit before the temporary database is closed and atomically published.

## 018 — Construct profiles from the selection matrix

The four projections differ by dimensions and a vertical cut. Gas is optional and each missing projection has a separate diagnostic. Keep the existing full-sample input for star-z until the scientific convention is confirmed. Do not intercept process cancellation.

## 019 — Give ApiSource sole ownership of cache defaults

Resolve the default directory at construction time, once for both public readers. Derive supported simulation names from the published run table and freeze the set for path validation. Limits for original Illustris and TNG remain distinct. Preserve credential priority and avoid creating directories at construction.

## 020 — Keep failed local reads retryable

For a single family gather before allocating, because pynbody may promote siblings on the last allocation. For full snapshots stream into the destination and remove only newly created names on failure. Re-raise the original error or interrupt. This avoids a second full-sized snapshot buffer.

## 021 — Select the coordinate owner before applying a transformation

Resolve the available pynbody rotation method before invoking it. Never repeat a partially applied transformation on error. Selections of a managed Snapshot delegate to the ancestor, while full standalone views retain their own conversion context and public return values. Snapshot.face_on uses the same rotation selector.

## 022 — Acquire the particle writer lock in the intended transaction

The row cache uses BEGIN IMMEDIATE to recheck coverage under a write lock. On interpreters with a configurable SQLite transaction mode, explicitly retain the previous connection behavior. Older versions continue using the original connect signature.

## 023 — Propagate failures outside the actual fallback

Resolve missing Snapshot attributes through properties only after AttributeError. A data-source failure or interrupt must remain visible. A pure velocity shift has no new position at which to sample gravity. Keep the existing reference position for actual position shifts.

## 024 — Discover families in later snapshot shards

TNGload owns local particle schema discovery. Trust global particle totals to avoid scanning for absent families. Stop once all nonempty families are known or the available prefix ends. Without chunk counts preserve the first-file behavior. Retain the original public display order independently of where a family is first encountered.

## 025 — Share the particle type numbers without conflating order

TNGload derives the public name-to-number maps from illustris_python.util.partTypeNum. TNGapi re-exports its established names. The independent local column reader no longer imports the HTTP implementation for constants. The API, field display, lazy dtype precedence and particle selection intentionally use four different orders.

## 026 — Keep family selection and family indexing in one place each

The historical public selector accepts strings with substring matches and sequences with exact membership. Preserve both. The two merge entry points normalize their selections in the same place. Rely on pynbody's family index implementation after simsnap_cover invalidates the old cache. Keep the different membership rules explicit in the two callers.

## 027 — Validate requests at the API boundary

Catalogue and particle requests share object checks. Field readers share the HDF5 name predicate but retain KeyError for a cell and ValueError for a list. Remote object and merged lazy contexts now share family resolution and use the local adapter's canonical HDF5 alias mapping. Their read strategies remain distinct.

## 028 — Bind local lazy metadata in a single operation

A local reader now receives an ordered HDF5 key sequence at construction. It derives names from this single input for both the initial owner and later views. Remove the separate configuration setter and the second stored per-family list. Preserve row gathering, retry logic and API contexts.

## 029 — Consume field iterables once

Validate each name before adding it to an ordered set of keys. A separate validation pass exhausted generators and dropped their columns.

## 030 — Reuse the pynbody hooks for every lazy snapshot

Snapshot and standalone selections both delegate to an owned lazy context. Inherit the two identical pynbody hooks from _LazySnap, keeping _TNGSimSnap for eager zooms. Per-source contexts decide how to read actual rows.

## 031 — Check schema keys and installed contracts in CI

Reject shadowed literal dictionary keys and application imports from the gravity adapter. Install the PEP 508 parser for the contract job only. Keep the Python 3.8 pynbody preparation step separate and use one common installation check across the manual matrix.

## 032 — Resolve local field aliases in the requested family

A custom black hole field called rho can shadow the gas Density alias and trigger a derived estimate. For a family request resolve names only from that family’s ordered HDF5 keys. Preserve the whole-snapshot order and raw HDF5 access. Remove the forwarding helpers around name, family and dataset selection.

## 033 — Resolve whole-snapshot aliases against selected rows

Keep the ordered HDF5 column per family for each alias. Only families with rows can determine a global column if a match exists. Re-evaluate this after merges. If two selected families map an alias to different columns, warn before allocating and preserve the previous global precedence. A choice to reject such reads or assign physical equivalence needs a separate data contract.

## 034 — Retain source-specific adapters and the existing public surface

Snapshot owns the merge lifecycle and delegates acquisition to the selected source. ApiSource coordinates retries, partial mirrors and offline fallbacks, with _RangeFile handling byte reads and ParticleRowCache handling row transactions. Keeping those operations behind their existing interfaces avoids passing credentials, recovery rules and active selection state through another public layer. Local file rows and remote object tokens still have different meanings. Revisit the split if another source requires a new acquisition contract.

The notebook-facing exports remain explicit, including legacy aliases used for compatibility. Remove a name only after a deprecation decision. Neither bundled library was changed.

## 035 — Document the shared cache at its root

ApiSource knows when a cache becomes usable. A Snapshot may initially read everything from a mirror, while IDFinder can cache chunks without a snapshot header. Generate one README after the first successful online cache use, including a delayed write from a mirror. Leave offline replay and existing README files untouched. The renderer receives only the paths, run, snapshot number and reader choice, so credentials stay out of the example.

## 036 — Separate cutout response waits from body transfers

ApiSource measures each cutout request through the final response headers, including redirects, and times the body copy separately. Sum attempts for that cutout only. Offset requests can overlap the cutout, so their waits must not enter either duration. Keep the existing selection-wide byte count and elapsed time. The shared notebook renderer shows activity while the size is unknown and labels the overall average. No extra request is needed to obtain a size.
