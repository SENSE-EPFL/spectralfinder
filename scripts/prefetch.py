"""Download the HITRAN lines of every molecule that the web app offers, over the range it serves.

    uv run scripts/prefetch.py

The public app runs with HITRAN_OFFLINE=1, which means that it never downloads anything (see
hitran_tool/lines.py). Therefore, data/ must already cover every molecule of its menu, so the
container runs this script when it starts, before the app (see Dockerfile). Indeed, as the
HITRAN team asked, the image holds no HITRAN data. We skip the molecules already cached over
the range, so with data/ on a volume, only the first deployment downloads anything, with one
HITRANonline request per molecule (59), which takes a while.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository, for hitran_tool

from hitran_tool.lines import ensure_lines
from hitran_tool.species import NAME_TO_ID

SIGMA_MIN, SIGMA_MAX = 2000.0, 9000.0  # cm^-1, the range that the app serves

if __name__ == "__main__":
    names = sorted(NAME_TO_ID)
    for k, name in enumerate(names, 1):
        t0 = time.time()
        print(f"[{k}/{len(names)}] {name}", flush=True)
        ensure_lines(name, SIGMA_MIN, SIGMA_MAX)
        print(f"    {time.time() - t0:.0f} s", flush=True)
