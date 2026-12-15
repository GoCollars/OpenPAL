# openpal-core

Read and validate OpenPAL data packages with Python 3.11+, PyArrow and PyYAML.

```python
from openpal_core import Package

p = Package.open("work/cats")
print(p.info())
print(p.validate())
print(p.table("assets").schema)
```

The `openpal` command provides `info`, `tasks`, `validate` and `merge`. Install openpal-etl to list sources with `openpal adapters` and convert one with `openpal build`. Run `openpal validate work/cats --task cat_context --strict` for the bundled CatMeows task. A custom YAML path also works. Integrity checks depend on having a trusted manifest or release ID.
