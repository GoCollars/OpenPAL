"""Verify all published files against the build, then install the downloaded wheels."""

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def download(index, wheel, target):
    project, version = wheel.name.split("-")[:2]
    url = f"https://{index}/pypi/{project.replace('_', '-')}/{version}/json"
    expected = [wheel, wheel.with_name(f"{project}-{version}.tar.gz")]
    for attempt in range(12):
        try:
            with urlopen(url, timeout=15) as response:
                files = {f["filename"]: f for f in json.load(response)["urls"]}
            for path in expected:
                entry = files[path.name]
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if entry["digests"]["sha256"] != digest or entry["yanked"]:
                    raise ValueError(f"Unexpected or yanked file: {path.name}")
                with urlopen(entry["url"], timeout=30) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Download mismatch: {path.name}")
                (target / path.name).write_bytes(data)
            return
        except (URLError, TimeoutError, KeyError):
            if attempt == 11:
                raise
            time.sleep(10)


def main(index):
    if index not in ("test.pypi.org", "pypi.org"):
        raise ValueError(index)
    wheels = sorted((ROOT / "dist").glob("*/*.whl"))
    assert len(wheels) == 4
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for wheel in wheels:
            download(index, wheel, target)
        subprocess.run([sys.executable, "-m", "venv", target / "env"], check=True)
        python = target / "env/bin/python"
        packages = [target / w.name for w in wheels]
        subprocess.run([python, "-m", "pip", "install", *packages], cwd=tmp, check=True)
        subprocess.run([python, "-m", "pip", "check"], cwd=tmp, check=True)
        subprocess.run([python, "-I", ROOT / "examples/quickstart.py"], cwd=tmp, check=True)


if __name__ == "__main__":
    main(sys.argv[1])
