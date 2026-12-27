# OpenPAL

**Open Pet & Animal Longitudinal Data Standard** · [简体中文](README.zh-CN.md) · [Project overview](https://gocollars.github.io/openpal.html) · [Paper (PDF)](docs/OpenPAL_v0.1.1_paper.pdf)

OpenPAL helps researchers trace a training example back to the animal, recording and source file it came from. Convert recordings and labels once, check for overlap between training and test animals, then use a task definition to select examples for a study.

## Install

Use Python 3.11 or newer. Install [OpenPAL](https://pypi.org/project/openpal/) in a virtual environment. The IMU extra includes the resampling tools used in the DogMove example.

```bash
python -m pip install "openpal[imu]==0.1.2"
openpal tasks
```

For audio and basic package inspection, use `python -m pip install openpal`.

## Quickstart (no dataset download required)

To run the [example](examples/quickstart.py) with an existing installation, download the script and run `python quickstart.py`. From the repository root, you can also use [uv](https://docs.astral.sh/uv/) to install the workspace and run the example.

```bash
uv sync --locked --all-packages --all-extras
uv run --no-sync python examples/quickstart.py
uv run --no-sync openpal tasks
```

The [example](examples/quickstart.py) creates three synthetic audio clips in a temporary folder, checks the split and loads the first training example. Expect `Task check: PASS` and an array of shape `(1, 800)`.

To install **from source** with pip, start in a fresh virtual environment and install the four local packages together.

```bash
python -m pip install ./packages/openpal-core ./packages/openpal-etl ./packages/openpal-loader "./packages/openpal[imu]"
```

The commands below assume an active environment. With uv, prefix each command with `uv run --no-sync`.

## Two reproducible tasks

Acquire the source files separately under their original terms. Each output directory must be new. The bundled research splits assign each animal to one partition.

| Dataset | Task | Train / validation / test | Training examples in the reference run |
| --- | --- | --- | --- |
| [DogMove](https://doi.org/10.1016/j.dib.2022.107822) | `dog_behavior` · seven behaviors | 27 / 9 / 9 dogs | 16,461 IMU windows |
| [CatMeows](https://zenodo.org/records/4008297) | `cat_context` · vocalization context | 13 / 4 / 4 cats | 218 clips |

### DogMove

Place `DogInfo.csv` and `DogMoveData_csv_format.zip` in `raw/dogmove/`. The loader needs the `imu` extra for resampling.

```bash
openpal build dogmove --raw raw/dogmove --out work/dogs --splits dogmove
openpal info work/dogs
openpal validate work/dogs --task dog_behavior --strict
```

```python
from openpal import load_dataset

train = load_dataset("work/dogs", "dog_behavior", "train")
window, label = train[0]
print(len(train), window.shape)  # 16461 (6, 96)
```

A window contains six neck sensor channels. The loader takes two seconds of a single behavior, resamples to 50 Hz and keeps the central 96 samples. It estimates normalization statistics from training windows only.

### CatMeows

Place the original `dataset.zip` in `raw/catmeows/`. The separate extras archive is outside this task.

```bash
openpal build catmeows --raw raw/catmeows --out work/cats --splits catmeows
openpal validate work/cats --task cat_context --strict
```

```python
from openpal import load_dataset

train = load_dataset("work/cats", "cat_context", "train")
waveform, label = train[0]
print(len(train), waveform.shape)
```

Audio clips keep their original duration. Pad batches or load one clip at a time.

## Gruen clinical activity from source

The source checkout can reconstruct the cat-level mapping from [Dryad](https://doi.org/10.5061/dryad.v1c16) using only `CatActivity.zip`. See the [clinical install and conversion steps](packages/openpal-etl/README.md#gruen). This workflow requires the updated source adapter.

## Adapt the workflow

- Run `openpal adapters` for 18 supported input layouts. The [adapter guide](packages/openpal-etl/README.md) lists required files and preparation. Only the two tasks above include a ready-to-use training recipe.
- Use a JSON path for `--splits` or a YAML path for `--task` to replace a preset. See [the bundled definitions](tasks/). Freeze the animal assignments before evaluating a model.
- Inspect `train.excluded_assets` for duplicate or conflicting records removed by the task. Save the release ID and task definition with experiment results.
- Run `openpal merge work/dogs work/cats --out work/union.json` to check shared recordings and licence differences across packages without copying media files.
- Run `openpal export-croissant work/dogs --out work/dogs.croissant.json` to export MLCommons Croissant 1.0 JSON-LD metadata.
- Use `openpal.load_splits("work/dogs", "dog_behavior")` to validate once and load train, validation, and test splits in a single pass.
- See [examples/three_corpus_comparison/](examples/three_corpus_comparison/) for the standalone vs. `openpal.merge()` comparison scripts reported in Section 5.1 of the paper.

## Packages and documentation

| Distribution | Use |
| --- | --- |
| [openpal](packages/openpal/) | Unified Python imports for `Package`, `build` and `load_dataset` |
| [openpal-core](packages/openpal-core/) | Inspect and validate packages, list tasks and create unions |
| [openpal-etl](packages/openpal-etl/) | Convert source files and record their provenance |
| [openpal-loader](packages/openpal-loader/) | Produce labeled NumPy arrays for training |

Choose the `imu`, `clinical` or `caprine` extra for sensor resampling, clinical imports or MATLAB timetables. The `all` extra installs all optional Python dependencies.

Read the [format guide](docs/format.md), [roadmap](ROADMAP.md), [contributing guide](CONTRIBUTING.md) and [changelog](CHANGELOG.md). The code is licensed under [Apache-2.0](LICENSE). No source recordings ship with the software. Cite [OpenPAL](CITATION.cff) and each dataset separately.
