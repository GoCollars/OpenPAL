# Contributing to OpenPAL

Start with a small, reproducible input. A bug report should include the OpenPAL version, Python version, operating system, command and expected result. Use synthetic records when sharing a failure. Keep private data, animal owner details, credentials and model weights out of issues and commits.

## Develop locally

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from the checkout.

```bash
uv sync --locked --all-packages --all-extras
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q
uv run --no-sync python examples/quickstart.py
```

## Add a source

1. Describe the source, license, upstream file layout, any preparation and a working CLI command in the [adapter guide](packages/openpal-etl/README.md).
2. Register a converter in `openpal_etl.ADAPTERS`. Keep the original sampling rate and source identifiers. Record source checksums and locators. Mark missing evidence explicitly.
3. Add a small synthetic test. Check counts, record IDs, failure on invalid input and agreement between CLI and Python. Keep model-specific preprocessing in the loader.
4. Run the documented command on a permitted local copy. Report aggregate results and any limitations. Keep raw assets outside the repository.

## Change a task or package

The [format guide](docs/format.md) describes the current contract. Document changes to label order, time semantics or split rules. Update the files in `tasks/` and their packaged copies under `packages/openpal-core/src/openpal_core/tasks/` together. Tests compare the files byte for byte.

Before proposing a packaging change, build in a clean checkout with an empty `dist/` directory.

```bash
uv build --all-packages --no-sources
uv run --no-sync python tests/check_dist.py
```

The second command checks both archive formats, installs the local wheels in a new environment and runs the synthetic example outside the checkout. It needs access to PyPI for third-party dependencies. The test workflow runs on pushes to main and pull requests. It has read-only repository permissions and cannot publish packages.
