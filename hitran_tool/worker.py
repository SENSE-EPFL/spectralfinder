"""Entry point to run a search in a separate process (the process pool of the web app).

Why a process and not a thread? HAPI keeps all its state in module globals
(hapi.LOCAL_TABLE_CACHE, and the `_{table}_slice` tables that lines.sliced_table
writes there). In addition, contextlib.redirect_stdout swaps sys.stdout for the
whole process. As a result, two searches in two threads of one process would
overwrite each other's tables. On the contrary, each worker process has its own
copy of all of that, and the line lists it loads stay cached in it for the next
search.
"""
from __future__ import annotations

import contextlib
import io

from .windows import CombinedSearchResult, SearchConfig, TargetSpecies, find_combined_windows


def search(targets: tuple, config: tuple, background: tuple | None) -> CombinedSearchResult:
    """`targets` = ((name, mole_fraction, iso_id), ...), `config` = the SearchConfig fields as
    (name, value) pairs, and `background` = ((molecule, mole_fraction), ...) or None. These are
    plain picklable values, the same as the cache key of app.run_search."""
    with contextlib.redirect_stdout(io.StringIO()):  # since HAPI and the downloads print a lot
        return find_combined_windows([TargetSpecies(n, x, iso) for n, x, iso in targets],
                                     SearchConfig(**dict(config)), dict(background) if background else None)
