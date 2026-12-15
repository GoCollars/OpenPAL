"""Exercise the built artifacts in a fresh environment with no editable installs."""

import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def main():
    wheels = sorted(DIST.glob("*.whl"))
    sources = sorted(DIST.glob("*.tar.gz"))
    assert len(wheels) == len(sources) == 4, "Build all four packages in a clean dist directory"
    for archive in wheels + sources:
        if archive.suffix == ".whl":
            with ZipFile(archive) as z:
                files = z.namelist()
        else:
            with tarfile.open(archive) as t:
                files = t.getnames()
        for file in files:
            path = Path(file)
            assert not path.name.startswith(("wiki_", ".env")), file
            assert path.suffix not in {".parquet", ".zip", ".wav", ".pt", ".pem", ".key"}, file
        if archive.name.startswith("openpal_core-"):
            for resource in (ROOT / "tasks").iterdir():
                if resource.suffix in {".json", ".yaml"}:
                    assert any(f.endswith("openpal_core/tasks/" + resource.name) for f in files)

    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / "env"
        windows = sys.platform == "win32"
        scripts = env / ("Scripts" if windows else "bin")
        python = scripts / ("python.exe" if windows else "python")
        cli = scripts / ("openpal.exe" if windows else "openpal")

        def run(*args):
            return subprocess.check_output(args, cwd=tmp, text=True)

        run(sys.executable, "-m", "venv", env)
        run(python, "-m", "pip", "install", *wheels)
        run(python, "-m", "pip", "check")
        assert set(json.loads(run(cli, "tasks"))) == {"cat_context", "dog_behavior"}
        assert "catmeows" in json.loads(run(cli, "adapters"))
        print(run(python, "-I", ROOT / "examples/quickstart.py"))


if __name__ == "__main__":
    main()
