# openpal-loader

`load_dataset(package, task, split)` returns a map-style dataset for a built-in task (`dog_behavior` or `cat_context`) or a task YAML path. Each example contains a NumPy float32 array ordered by channel then time, and an integer class index. Use train, val or test. Audio stays at native length. Install the imu extra for SciPy resampling.

```python
from openpal_loader import load_dataset

ds = load_dataset("work/dogs", "dog_behavior", "test")
print(len(ds), ds[0][0].shape, ds.stats)
```

For augmentation at the source rate, `openpal_loader.imu.dog_windows` returns the subject, session, start, label and split alongside raw windows. Apply augmentation to training examples only.
