"""Make the Needles & Haystacks packages importable. Import this before any module of theirs.

It does three things their code needs in our environment, and edits no file of theirs:

* puts the two clones under ``third_party/`` on ``sys.path``;
* keeps cupy's cache, which cupy creates at import, inside the repo;
* restores two kornia names that 0.8.3 dropped. Both bodies equal those of the
  0.7.3 their code was written against, so the aliases change no result.
"""

import os
import sys
import types
from pathlib import Path

import kornia.core
import kornia.geometry
import torch

THIRD_PARTY = Path(__file__).resolve().parent / "third_party"

os.environ.setdefault("CUPY_CACHE_DIR", str(THIRD_PARTY / "cupy_cache"))

for _name in ("NH-RS2V-dataset", "NH-RS2V-baselines"):
    _path = str(THIRD_PARTY / _name)
    if _path not in sys.path:
        sys.path.insert(0, _path)

# kornia 0.7.3: `concatenate = torch.cat`.
if not hasattr(kornia.core, "concatenate"):
    kornia.core.concatenate = torch.cat

# kornia 0.8.3 moved `kornia.utils.grid` to `kornia.geometry.grid`, body unchanged.
try:
    import kornia.utils.grid  # noqa: F401
except ModuleNotFoundError:
    _grid = types.ModuleType("kornia.utils.grid")
    _grid.create_meshgrid3d = kornia.geometry.create_meshgrid3d
    sys.modules["kornia.utils.grid"] = _grid


def init_worker() -> None:
    """Initialiser for a worker process: unpickling it imports this module, which is the work."""
