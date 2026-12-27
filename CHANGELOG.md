# Changelog

## 0.1.2 (2026-12-27)

- Include the 0.1.1 changes listed below and the subsequent observed-minute checks and provenance updates. The data protocol remains 0.1.1.
- Format the examples, library and tests with the locked Ruff version to restore the release checks.

## 0.1.1 (2026-12-25, tagged only)

- **Protocol v0.1.1:** Added sparse clinical event fields (`event_time_utc`, `tz_offset_min`, `numeric_value`, `unit`, `annotation_source`), local time-zone offsets on sessions, prohibited `/` inside `codes.field`, and validated optional `observed_minutes` bounds on event intervals.
- **Provenance-aware commercial screening:** Added `rights_provenance` (`verified_primary`, `declared_only`, `unknown`) so commercial `PASS` requires a permissive SPDX licence backed by verified primary creator provenance, with explicit override support (`allow_declared_only_rights`) and `keep_eval_drop_train` deduplication.
- **Event-level conflict checking & cross-dataset merging:** Extended duplicate validation to inspect overlapping event intervals alongside asset labels and extended `openpal merge` to report differing commercial-use classifications across shared recordings.
- **Interoperability & single-pass loading:** Added `openpal export-croissant` for MLCommons Croissant 1.0 JSON-LD export and `openpal.load_splits()` for single-pass validated split loading.
- **Reproducible Gruen linkage & comparison scripts:** Rebuilt the Gruen subject roster deterministically from the original Dryad ZIP in memory, and added the standalone vs. OpenPAL three-corpus comparison scripts under `examples/three_corpus_comparison/`.

## 0.1.0 (2026-12-15)

- Introduce Parquet packages with source checksums, record locators, subject rosters and logical unions.
- Register 18 input adapters. Document source preparation and optional dependencies for each layout.
- Include DogMove and CatMeows research splits and tasks. Accept built-in names and custom paths in the CLI and Python.
- Check for duplicate content and conflicting clip labels before loading examples.
- Provide the `openpal` distribution and the independently installable core, ETL and loader packages.

Protocol version 0.1.1 (backward-compatible reader for 0.1.0 packages). Original dataset licenses apply to the source files.
