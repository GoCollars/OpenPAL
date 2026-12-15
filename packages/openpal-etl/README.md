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
| gruen | CatActivity.zip with a verified splits_v2.json mapping study enrolments to cats and splits. Install the clinical extra |

## Add a public dataset

1. Document the source, exact download layout, dependencies and a runnable `openpal build` command. Supply any required setup files or reproducible instructions for generating them from the public source. A fresh checkout must work without private code or data exports.
2. Register the adapter in `openpal_etl.ADAPTERS`. It receives a source directory and an empty destination. Use `openpal_core.Builder` to record input checksums, source locators and units. Return `builder.finish()`. Keep model-specific transforms in the loader.
3. Add a synthetic CLI test that builds and validates a package, checks record counts and identifiers, and compares the manifest with the Python API result. Run the documented command on the real download before release.

For a local export with a custom schema, use `Builder` in the importing project. Keep its record keys and provenance separate from a future adapter for the upstream format.
