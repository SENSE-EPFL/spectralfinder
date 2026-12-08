"""Absorption coefficient (Beer-Lambert alpha, cm^-1) and optical-depth helper.

alpha(sigma) = N * S(sigma), that is alpha = N * S * lineshape summed over the Voigt
line shapes of every line in range, where N is the number density of the absorber
itself (molec/cm^3), and NOT the total density of the gas.

However, HAPI's absorptionCoefficient_Voigt(..., HITRAN_units=False) multiplies the
cross section by volumeConcentration(p, T) = n_total(p, T) from the ideal gas law. In
other words, it assumes that the absorber is the ONLY gas present (mole fraction = 1).
For a trace species at mole fraction x, N = x * n_total(p, T), so we must still
multiply the array that HAPI returns by x. This is exactly the unit trap flagged in the
original notes ("mic-mac d'unite"): if we forget this factor, the absorption of a trace
gas comes out 1/x times too strong (for example 1e5 times for a gas at 10 ppm).
"""
from __future__ import annotations

import contextlib
import functools
import io

import numpy as np
from hapi import PYTIPS, absorptionCoefficient_Voigt
from hapi import volumeConcentration as _volume_concentration

from .lines import SLICE_MARGIN, sliced_table


def number_density(P: float, T: float) -> float:
    """Total number density n_total(P,T) (molec/cm^3) from the ideal gas law, through HAPI's
    own volumeConcentration. We reuse it directly rather than write it again, since
    absorption_coefficient() below relies on exactly this quantity internally (through
    HITRAN_units=False)."""
    return _volume_concentration(P, T)


@functools.lru_cache(maxsize=None)
def _partition_sum(molec_id: int, iso_id: int, T: float) -> float:
    """HAPI computes this again for every line, although it only depends on its arguments.
    Therefore, we keep it in a cache."""
    return PYTIPS(molec_id, iso_id, T)


def window_grid(lo: float, hi: float, step: float, extra_points=()) -> np.ndarray:
    """Regular grid over [lo, hi], plus `extra_points` (for example the exact centres of the
    lines we evaluate), sorted and without duplicates.

    Why the extra points? At low pressure, the FWHM of a line (about 0.008-0.02 cm^-1 at
    30 mbar) is comparable to any practical grid step. As a result, a regular grid alone
    can miss the top of a line by half a step, and underestimate its peak by tens of
    percent. On the contrary, if we add the line centres themselves, alpha AT the line is
    exact, whatever the step. (A centre shifted by the pressure can sit just outside
    [lo, hi]; we keep it anyway.)
    """
    grid = np.arange(lo, hi + step / 2, step)
    return np.unique(np.concatenate([grid, np.asarray(list(extra_points), dtype=float)]))


def absorption_coefficient(table: str, molec_id: int, iso_id: int, mole_fraction: float,
                            grid: np.ndarray, T: float, P: float, s_cutoff: float,
                            abundance: float | None = None):
    """Return alpha (cm^-1) of ONE isotopologue on `grid` (cm^-1).

    mole_fraction: that of the whole molecule (all its isotopologues). It sets both the
    number density and the share of self-broadening. The share of the isotopologue itself
    comes from HITRAN's natural abundance, which is already in its line intensities, or
    from `abundance` if it is given (HAPI then rescales sw by abundance / natural_abundance).

    First, we cut `table` to the range of the grid (plus a margin) and to this
    isotopologue. Indeed, HAPI loops over every row of the table it receives, in pure
    Python (see lines.sliced_table).
    """
    grid = np.asarray(grid, dtype=float)
    table = sliced_table(table, float(grid[0]), float(grid[-1]), iso_id=iso_id)
    # WavenumberWing: otherwise, HAPI cuts every line at 50 half widths from its centre
    # (about 0.3 cm^-1 at 30 mbar). However, for a saturated neighbour (for example an HDO
    # line at 30 % of H2O, alpha ~1e-5), the dropped wing is still about 1e-9 cm^-1, which is
    # as large as the signals of the trace gases, and it shows as steps in the plotted
    # curves. Therefore, we sum every line of the slice over the whole grid (wing = slice
    # margin), so that the result stays consistent.
    component = (molec_id, iso_id) if abundance is None else (molec_id, iso_id, abundance)
    with contextlib.redirect_stdout(io.StringIO()):  # since HAPI prints Diluent and timing on every call
        _, xsect_times_ntotal = absorptionCoefficient_Voigt(
            Components=[component],
            SourceTables=table,
            Environment={"T": T, "p": P},
            Diluent={"air": 1 - mole_fraction, "self": mole_fraction},
            WavenumberRange=[float(grid[0]), float(grid[-1])],
            WavenumberGrid=grid,
            WavenumberWing=SLICE_MARGIN,
            IntensityThreshold=s_cutoff,
            HITRAN_units=False,
            partitionFunction=lambda M, I, T: _partition_sum(int(M), int(I), float(T)),
        )
    return np.asarray(xsect_times_ntotal) * mole_fraction


def optical_depth(alpha_peak: float, L: float) -> float:
    """Optical depth tau = -ln(I/I0) = alpha_peak * L (Beer-Lambert), for a KNOWN, fixed path
    length L (cm). In other words, L is an input (the real length of your cell or cavity),
    and not something we solve for."""
    return alpha_peak * L
