# openpal-etl

Run `openpal adapters` to list registered names. Choose the adapter by the source layout, then run `openpal build ADAPTER --raw DIRECTORY --out NEW_DIRECTORY`. Keep source files in place. Each build stages and validates its output before installing it. Use `openpal info NEW_DIRECTORY` to inspect coverage.

## Start with a bundled task

DogMove and CatMeows include a research roster and task definition. Both examples have been checked against the source files. Use a JSON path in place of the roster name for your own assignments.

| Adapter | Files in the raw directory | Build option | Validation task |
| --- | --- | --- | --- |
| dogmove | DogInfo.csv and DogMoveData_csv_format.zip | `--splits dogmove` | `dog_behavior` |
| catmeows | dataset.zip | `--splits catmeows` | `cat_context` |

## Other source layouts

These adapters produce packages for inspection. A training task requires separate decisions about labels, subjects and splits.

| Adapter | Input |
| --- | --- |
| catmeows_extras | extras.zip, imported separately from the main corpus |
| dog_play_pant | Edited recording and annotation ZIPs starting with 03 and 04, plus 05 Metadata.csv |
| emotional_canines | husky.zip, shiba.zip and train/test CSV labels for each breed |
| barkopedia | ZIPs in train/, validation/ and test/ with train/train_label.csv and validation/valid_labels.csv |
| dogspeak | metadata.csv and completed breed ZIPs containing WAVs under dog ID directories. Missing recordings remain in reports |
| adtb | ADTB_v1.zip with original device timestamps |
| dunford / purrbuddy | Calibrated CSV / archi_*.parquet |
| holstein / japanese_black | db-cow-walking.zip / JapaneseBlackBeefData.zip |

## Additional preparation or dependencies

| Adapter | Input and setup |
| --- | --- |
| fsd50k | Ground truth and metadata ZIPs, plus complete split archive sets. Requires the Info-ZIP command `zip` and temporary space for joining volumes |
| caprine | MATLAB timetable files. Install the caprine extra |
| hapt | hapt_raw_with_splits.zip containing paired acc/gyro files, labels.txt, activity_labels.txt and subject_id_train.txt and subject_id_test.txt |
| realworld | IMU ZIPs under proband*/data/ plus manifest.json with a `files` array of relative `path` and `sha256` pairs |
| ataxia | Data_Sheet_2.xlsx. Install the clinical extra |
| gruen | Original CatActivity.zip only. Install the clinical extra and follow the [Gruen example](#gruen) |

## Gruen

The ZIP-only workflow is available in this checkout. For a source install, run the following from the repository root in a fresh virtual environment. Place the original [Dryad v1](https://doi.org/10.5061/dryad.v1c16) file `CatActivity.zip` in `raw/gruen/`. Leave the archive compressed.

```bash
python -m pip install ./packages/openpal-core "./packages/openpal-etl[clinical]"
openpal build gruen --raw raw/gruen --out work/gruen
openpal validate work/gruen
```

The adapter checks the archive checksum and reconstructs the v2 mapping in memory. An existing `splits_v2.json` is optional and must match the reference digest. The manifest keeps this digest under its historical key for compatibility with existing snapshots. The adapter writes no mapping file and does not modify the source directory. The published 0.1.0 wheel still expects the external file.

The [paper](https://doi.org/10.1371/journal.pone.0169576) reports 25 FMPI, 58 Low-Dose and 15 control cats. The archived tables contain 24, 57 and 15 enrolments respectively. The release does not explain this difference. The adapter checks the demographic tables against the transformed file and matches activity by cohort and study number. It links repeated medical identifiers only after checking normalised cat and owner names. One cross-cohort match yields 95 inferred individuals. Both sessions remain. The lower recorded age determines the primary session and the individual score.

The 77/9/9 research split keeps matching normalised owner fields together. A seeded integer programme preserves cohort quotas. The expected output has 95 entities, 96 sessions and 672 daily summaries. Owner names, cat names and medical identifiers stay in memory. The remaining study locators can still link back to the source. Treat the package as pseudonymised and review redistribution separately.

## Add a public dataset

1. Document the source, exact download layout, dependencies and a runnable `openpal build` command. Supply any required setup files or reproducible instructions for generating them from the public source. A fresh checkout must work without private code or data exports.
2. Register the adapter in `openpal_etl.ADAPTERS`. It receives a source directory and an empty destination. Use `openpal_core.Builder` to record input checksums, source locators and units. Return `builder.finish()`. Keep model-specific transforms in the loader.
3. Add a synthetic CLI test that builds and validates a package, checks record counts and identifiers, and compares the manifest with the Python API result. Run the documented command on the real download before release.

For a local export with a custom schema, use `Builder` in the importing project. Keep its record keys and provenance separate from a future adapter for the upstream format.
