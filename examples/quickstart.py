"""Build a disposable synthetic CatMeows-style archive and read one example."""

import io
import tempfile
import wave
from pathlib import Path
from zipfile import ZipFile

from openpal import build, load_dataset

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    # Separate cats and distinct waveforms for each split. These are synthetic IDs.
    (root / "split.json").write_text(
        '{"splits":{"train":["01"],"val":["02"],"test":["03"]}}', encoding="utf-8"
    )
    with ZipFile(root / "dataset.zip", "w") as archive:
        for i, context in enumerate(("B", "F", "I"), start=1):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", ""))
                wav.writeframes(bytes([i, 0]) * 800)
            archive.writestr(f"{context}_{i:02}_EU_FN_A_101.wav", buf.getvalue())

    package = build("catmeows", root, root / "cats", split_file=root / "split.json")
    print("Task check:", package.validate("cat_context")["task"])
    train = load_dataset(package.root, "cat_context", "train")
    waveform, label = train[0]
    print("First training example:", waveform.shape, label)
