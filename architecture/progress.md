# Architecture work log

## Baseline at 6b61224

The 14 first-party Python files form an acyclic graph. The other two package trees are bundled dependencies. Local verification used Python 3.13.18, pynbody 2.8.0, NumPy 2.5.5 and h5py 3.16.0. Of 104 tests, 96 passed and eight public comparisons skipped without credentials or external data. An initial Windows file-lock failure disappeared with a shorter temporary directory. Historical local test and planning files were deliberately excluded in 70a50eb. Only maintained checks and records are included here.

## Work pool

The first-party package now has 15 modules with 36 internal import edges and 10 edges to the two bundled libraries. There are no first-party cycles. First-party Python source went from 9,187 to 8,545 lines. Baseline counts for wildcard imports, bare exception handlers, mutable literal defaults and duplicate literal keys were 7, 21, 3 and 3 respectively. All four are now zero and checked on pull requests. See the [change guide](README.md) for owners and tests.

| Area | Baseline finding and acceptance check | Status |
| --- | --- | --- |
| Imports and developer workflow | Seven wildcard imports in first-party code. Manual CI checked installation only. Preserve named exports, check boundaries and run offline tests | Closed in 1, 15, 22, 30 |
| Catalogue and snapshot state | Duplicated Halo/Subhalo views, column conversion and local field discovery. Check deferred cells, view invalidation and unknown columns | Closed in 4, 7, 11, 13, 23 |
| Particle loading | Repeated family IDs, four zoom branches, two lazy forwarding paths and repeated set-up. Preserve family order, units, masks and membership | Closed in 8, 19, 24–29, 31–32 |
| Storage and configuration | Repeated cache path defaults, run selection and resource locking. Verify failures, contention and offline replay | Closed in 3, 16, 18, 21 |
| Scientific schema | Rebuilt dictionaries, duplicate keys and separate scalar/vector conversions. Compare units, dtype and values across supported fields | Closed in 2, 5, 30 |
| Analysis | Repeated gravity, centering and photometry. Preserve public functions, view-specific defaults and derived-array registration | Closed in 6, 10, 12, 14, 17, 20 |
| Packaging | requirements and pyproject duplicate runtime dependencies. Verify wheel metadata and source archive contents | Closed in 9, 30 |
| Progress, errors and credentials | Shared display and HTTP policy already in place. Preserve retry limits, offline errors and unredirected key. Review broad exception handlers at touched boundaries | Closed in 3, 17, 20, 22, 26 |

## Decisions requiring a maintainer

* If selected families have different columns for the same alias, read family columns first. Global access warns and retains the previous last-column precedence, which can leave other families zero-filled. Decide whether to reject such a global request. No physical equivalence between a custom rho and the gas Density field is assumed.
* Decide whether star-z in Profile_1D should use only stars. The existing projection uses the full sample. Changing that choice needs a scientific reference and an explicit migration note.
* Decide whether the documented pynbody floor should require support for the `new(class_=...)` snapshot factory. The current lazy paths rely on it. No change to the advertised minimum or the legacy license metadata was made. New setuptools versions warn about the license table and classifier. Review the Python 3.8 build constraint before adopting a newer metadata format.
* Changing the persistent cache format or invalidating existing caches requires an explicit compatibility and migration policy.
* Removing legacy public imports, freezing publicly exposed configuration dictionaries, changing printed diagnostics to raised errors, altering scientific prescriptions or tuning model parameters requires a user-facing decision and reference results. Keep distinct HI/H2 models, local and remote ID scan order and optional real-data checks.
* Changes to bundled library algorithms or the supported Python and pynbody floors require separate compatibility review.

## Completed batches

1. Recorded the ownership map, dependency checks and baseline. Enabled pull-request tests without credentials.

2. Consolidated field metadata. Compared 10 aliases, 59 snapshot units, 86 catalogue units and 166 descriptions with the baseline. Five focused tests and the 96 offline integration cases passed.

3. Replaced five copies of the cache publication protocol. Five focused failure, contention and offline checks passed alongside the existing cache replay tests.

4. Reused the synthetic HDF5 fixture, consolidated view and column behavior and fixed the HaloID keyword failure in discovery. Nine catalogue and three snapshot tests cover single-row, empty and split catalogues, unit fallback, membership, lazy binding and zoom selections.

5. Replaced the second merger-unit parser. Compared 4,128 baseline cases across fields, shapes, dtypes, unit modes and query types. Added five tests including shared defaults and no-header behavior.

6. Consolidated photometry. Three tests cover all eight filters through direct calls and pynbody, supplied magnitudes, the retry and diagnostics.

7. Reproduced a clear() on a child view removing the parent's loadable keys. The regression now passes, alongside alias and local masked-merge checks.

8. Removed four per-family local zoom implementations and unreachable Halo branches. Verified all families, non-default order, original membership labels, custom gas fields, DM mass and the remote shared-chunk case.

9. Built baseline and updated wheels from source archives. All 11 requirements and Python support metadata matched. Both third-party licenses are present. Verified builds with setuptools 62.6.0 and 84.2.1 and checked the installed wheel. The newer backend warns about legacy license metadata.

10. Reproduced false negatives for adjacent IDs above 2^53 and wraparound in tracer outputs. Eight focused tests cover offline mirrors, both signedness directions, mixed shards, multiprocessing, representable legacy dtypes and reverse lookup.

11. Reproduced a broadcast error when a mixed DM and gas snapshot became gas-only. Added disappearing-family and row-ownership tests and exercised masked host replacement.

12. Migrated Snapshot, Basehalo and TNGtools to shared analysis code. Tests cover mass weighting, NumPy positions, default radii, analytical two-particle results, caching and mixed-width softening against double precision.

13. One-group HDF5 catalogues reproduced a None offset failure on a late gas read. Verified the fix with the new one-group fixture, existing metadata, masked-merge, late-unit and partial-output checks.

14. A range crossing 2^63 selected nine candidates instead of two in the local reader. Added coverage for this boundary, mixed boolean queries and block transitions. Rechecked local workers and remote mirrors.

15. Compared all non-private symbols in eight namespaces to a separate import of 6b61224. The package retains all 183 baseline names. Added owner checks for common notebook entry points and verified detection of package-level back edges.

16. Reproduced a missing metadata table under explicit transactions. Verified metadata and block tables in both the default and non-autocommit modes.

17. Consolidated 16 profile constructors. Verified family aliases, projection parameters, optional gas failures and cancellation. Pending a scientific decision, star-z continues to use all particles.

18. Verified all supported runs, invalid path-like labels, snapshot bounds, the default cache location for both readers and offline behavior.

19. Reproduced partially initialized local arrays after read failures. Four regression tests cover family promotion, interrupted vectors, partial global reads and retries.

20. Reproduced missing _transform on pynbody 2.8 and a double application after an exception. Seven tests cover ring orientation, boundary wrapping, reversible rotations, selection scope, historical return values and cancellation.

21. Simulated a non-autocommit connection default and verified the explicit writer lock, rollback after later validation failure, concurrent overlap and damage repair.

22. Reproduced suppressed runtime errors and an invalid gravity sample during a velocity-only shift. Added assertions for both, including the coordinate lock. The architecture test now rejects bare except handlers.

23. Reproduced a missing stellar family when the first shard held no stars. Verified subsequent field access, bounded shard opening and the partial-mirror fallback.

24. Migrated numeric family and group mappings to one definition. Verified exact aliases, discovery order, late reads, local and remote cluster zooms and subhalo selection.

25. Removed duplicate selection preparation and manual index reconstruction. Verified alias handling, empty-family replacement, masked rows, signed and unsigned IDs, membership read failures and retry.

26. Exercised invalid kinds, IDs, field names, duplicate fields, late field access and offline failures. Verified validation precedes I/O.

27. Removed the two-phase local context setup and migrated both callers. Checked independent key lists, late families, masked reads, interrupted fetches and physical units.

28. Reproduced an empty result for an iterator of valid field names. Checked first-occurrence order, duplicate names and invalid entries.

29. Removed duplicate lazy forwarding and local index initialization. Verified standalone and merged snapshots, retry, unit conversion, API and local zoom behavior.

30. Extended the AST boundaries and verified the workflow structure and installed dependency parser configuration. The two installation paths share the same package smoke test.

31. Independent review identified a collision between a custom black hole rho and gas Density. Reproduced the unintended smoothing calculation in a real HDF5 fixture. Verified the two original columns independently and checked gas units.

32. Reproduced unit loss in gas and mixed DM/gas selections when an unselected black hole family defined rho. Verified column values and units and checked that treating ambiguity warnings as errors leaves no partial array.

33. Checked the ownership table against the AST graph for all 15 modules and 46 dependencies, matched all maintained test files to their responsibilities, and verified the contributor links in both languages.

34. Verified source and installed package behavior, the original import surface, artifact contents and the final dependency graph. See the results below.

## Verification on 2026-12-15

The last source change was 032a4f8. The package build included the contributor guide links in 0ac410d. The verification record itself only changes these architecture documents.

| Check | Evidence |
| --- | --- |
| Source checkout | 199 tests, 190 passed, 9 skipped, no failures. Installed metadata is intentionally skipped on a source import. |
| Clean archive and wheel | Exported Git HEAD at 0ac410d, built sdist then wheel offline, installed into a temporary target with no dependency changes and verified the imported path. 199 tests, 191 passed, 8 skipped, no failures. |
| Distribution | Both archives contain all package Python files and both bundled licenses. Installed version and all 11 dependency entries matched. The eight compared namespaces preserve every baseline name, including 183 at package level. |
| Static checks | Source and tests parsed with the Python 3.8 grammar. Checked workflow YAML and the manual matrix definition. Git diff whitespace check passed. |
| Review | Independent reviews covered the catalogue, storage, lazy reads and scientific paths. The last alias issue was reproduced with both standalone and merged selections before checking the final source and wheel. |

The eight external comparisons need credentials or reference data. They were skipped in both final runs. Hosted CI and the full runtime matrix were not run locally. A grammar check cannot establish runtime support for older versions. The local suite used the baseline scientific environment. The build used setuptools 84.2.1 and a temporary copy of the locally installed wheel 0.45.1. No live service, persistent user cache or production data was required.
