# OpenPAL

**Open Pet & Animal Longitudinal Data Standard** · [Specification](https://gocollars.github.io/openpal.html)

OpenPAL converts animal research datasets into traceable Parquet packages. Inspect identities, splits and duplicates before building examples. Requires Python 3.11 or newer.

For a development checkout, follow the [source installation guide](https://github.com/GoCollars/OpenPAL#try-it-without-downloading-a-dataset). For a version released on PyPI, use the following commands.

```bash
python -m pip install openpal
openpal adapters
openpal tasks
```

Place the original [CatMeows](https://zenodo.org/records/4008297) `dataset.zip` in `raw/catmeows/`. The research roster and task are included.

```bash
openpal build catmeows --raw raw/catmeows --out work/cats --splits catmeows
openpal validate work/cats --task cat_context --strict
```

```python
from openpal import load_dataset

train = load_dataset("work/cats", "cat_context", "train")
waveform, label = train[0]
print(waveform.shape, label)
```

Install `openpal[imu]` for DogMove resampling, `openpal[clinical]` for clinical imports, `openpal[caprine]` for MATLAB timetables or `openpal[all]` for all Python extras. No source datasets ship with the software. Check source terms before reuse.
