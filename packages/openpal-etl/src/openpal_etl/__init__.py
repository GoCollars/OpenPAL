"""Adapters write a new directory and never modify a source archive."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from openpal_core import Package
from openpal_core.presets import split_path

from . import audio, clinical, movement
from .adtb import adtb
from .dogmove import dogmove

ADAPTERS = {
    "holstein": partial(movement.cattle, japanese=False),
    "japanese_black": partial(movement.cattle, japanese=True),
    "fsd50k": audio.fsd50k,
    "catmeows_extras": audio.cat_extras,
    "ataxia": clinical.ataxia,
    "gruen": clinical.gruen,
    "adtb": adtb,
    "dogmove": dogmove,
    "catmeows": audio.catmeows,
    "dog_play_pant": audio.play_pant,
    "emotional_canines": audio.emotional_canines,
    "dogspeak": audio.dogspeak,
    "barkopedia": audio.barkopedia,
}

ADAPTERS.update(
    {k: getattr(movement, k) for k in ("dunford", "purrbuddy", "hapt", "realworld", "caprine")}
)


def build(adapter, raw, output, *, split_file=None):
    if split_file and adapter not in ("catmeows", "dogmove"):
        raise ValueError("Adapter does not accept splits")
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        options = {"split_file": split_path(split_file, adapter)} if split_file else {}
        if adapter == "dogmove" and not options:
            raise ValueError("Provide --splits with the frozen roster")
        p = ADAPTERS[adapter](Path(raw), stage, **options)
        p.validate()
        stage.rename(dest)
    return Package(dest)
