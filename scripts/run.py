"""Entry point: find the spectral windows that measure several gases at once, with one
setting of the instrument that sees all of them. See the docstring of find_combined_windows
in hitran_tool/windows.py for the two-stage algorithm, and for how it differs from searching
each gas separately.

Edit the parameters below, and then run:
    uv run scripts/run.py

This is the validation case of the project, from the supervisors: CH4 (10 ppm), N2O (1 ppm)
and H2O (30 %), with L_cm = c * ringdown_lifetime = 3e10 cm/s * 25e-6 s = 7.5 km (an OF-CEAS
cavity, not a multipass cell). We do NOT narrow sigma_min/sigma_max to any expected answer, on
purpose. Indeed, the point is to check that the search finds it on its own, over a wide range.

We check against two reference answers: a first, rougher answer near 2.273 um (about
4399.5 cm^-1), and the real window used on the SubOcean CH4-N2O instrument, 4398.15 cm^-1. The
search should find the latter, now that transmission_min/max, delta_sigma and P are confirmed
real values rather than placeholders.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the repository, for hitran_tool

from hitran_tool import (ATM_STANDARD_CSV, SearchConfig, TargetSpecies, find_combined_windows, load_background,
                         percent_to_fraction, ppm_to_fraction)
from hitran_tool.report import print_combined_report, save_combined_window_details, save_results_csv

# --- parameters -------------------------------------------------------

targets = [
    TargetSpecies(name="CH4", mole_fraction=ppm_to_fraction(10)),
    TargetSpecies(name="N2O", mole_fraction=ppm_to_fraction(1)),
    TargetSpecies(name="H2O", mole_fraction=percent_to_fraction(30)),
    # Isotopologues are separate targets: the same molecule and the same (total) mole fraction,
    # but a different iso_id, and HITRAN's natural abundance gives their share. For example, 13CH4:
    # TargetSpecies(name="CH4", mole_fraction=ppm_to_fraction(10), iso_id=2),
]

# Background gases, which we check as interferers in every final window (by default, a filter on
# the interference). If a molecule is also a target, it takes the concentration of the target.
background = load_background(ATM_STANDARD_CSV)

config = SearchConfig(
    sigma_min=2000.0,
    sigma_max=9000.0,
    L_cm=7.5e5,  # 7.5 km: OF-CEAS cavity, ring-down time 25 us
    delta_sigma=0.55,  # scan of the DFB laser, cm^-1: confirmed 0.3-0.55 cm^-1 for OF-CEAS, and we use
    # the upper end (more candidate windows survive)
    n_separation=3.0,  # confirmed
    transmission_min=0.80,  # at most 20 % of absorption at the peak of a target (I/I0 >= 0.80)
    spectrum_snr=1000.0,  # typical SNR of a spectrum (Roberto), so the weakest usable absorption is
    snr_min=10.0,  # snr_min / spectrum_snr = 1 % (it replaces transmission_max: I/I0 <= 0.99)
    window_transmission_min=0.0,  # saturation filter on the total I/I0 across the scan: off
    T=313.15,  # 40 C, the temperature of the SubOcean cell
    P=30 / 1013.25,  # 30 mbar, the confirmed value for the SubOcean instrument
    rank_by_interference="filter",  # drop the windows where the interference on a target > interference_max
    interference_max=0.05,  # (the other modes are 'none', 'tiebreak' and 'score', see SearchConfig)
    max_windows=10,
    temperature_step_K=1.0,  # temperature sensitivity: alpha at T, T+1, ..., T+5 K (at constant P)
    temperature_steps=5,
    temperature_stability_K=0.1,  # temperature stability of the cell, to flag isotope ratios above ratio_precision
)

# --- run ----------------------------------------------------------------

if __name__ == "__main__":
    result = find_combined_windows(targets, config, background)
    print_combined_report(result, [t.label for t in targets])

    paths = save_combined_window_details(result, "window_details")
    print(f"\nSaved {len(paths)} per-window plots to window_details/")
    csv_paths = save_results_csv(result, "results")
    print(f"Saved {', '.join(csv_paths)}")
