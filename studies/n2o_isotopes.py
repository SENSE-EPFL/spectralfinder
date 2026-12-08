"""Study C (Oct 2026): N2O isotopes in ambient air, in the measuring conditions of SubOcean.

Targets (from the team): the main N2O isotopologue, and the three minor ones used in
environmental studies, i.e. 14N15N16O (alpha, 15N in the centre), 15N14N16O (beta, 15N at the
end) and 14N14N18O. We leave out the rarer and doubly substituted ones, since they are too rare
to measure. Ambient air: N2O at about 0.34 ppm (today's level, whereas the 1 ppm of the
validation case is a dissolved-gas extract), and the rest of the air from atm_standard.csv as
interferers (the air is not dried).

Conditions: the current SubOcean instrument (run.py: L = 7.5 km, 30 mbar, 40 C, 0.55 cm^-1
scan, 1 % lowest absorption, 5 % maximum interference). Note that outside the range of its
laser, a different wavelength means another laser and other mirrors, so keeping L = 7.5 km
there is an assumption.

Results (Dec 2026, with the current code):
  - Within the reach of the current laser (7 cm^-1 around 4398.15 cm^-1), no window: the
    minor isotopologues never have lines separated from those of the other targets.
  - All four at once over 2000-9000 cm^-1: 142 candidates see every one of them, but in each
    one a minor line is overlapped by more than 5 %, by a line of N2O itself or of water.
  - alpha + beta (site preference): passes, and the best window is at 2187.79 cm^-1.
  - 18O: passes, at 2195.95 cm^-1. However, it is 8 cm^-1 away from the site-preference
    window, so not in the same 0.55 cm^-1 scan.
  - Adding CH4 as a target to alpha + beta: no window passes (61 candidates fail (iii)).

    uv run studies/n2o_isotopes.py

It writes results/n2o_<case>/ (CSV files and one plot per window).
"""
import contextlib
import dataclasses
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))  # run.py

import run  # noqa: E402  (settings of the SubOcean instrument and background air)
from hitran_tool import TargetSpecies, find_combined_windows, ppm_to_fraction  # noqa: E402
from hitran_tool.report import print_combined_report, save_combined_window_details, save_results_csv  # noqa: E402

N2O = ppm_to_fraction(0.34)  # ambient air
CH4 = ppm_to_fraction(1.9)  # ambient air
REFERENCE, DFB_RANGE = 4398.15, 7.0  # SubOcean window and tuning range of its laser, cm^-1
LASER = (REFERENCE - DFB_RANGE / 2, REFERENCE + DFB_RANGE / 2)
FULL = (2000.0, 9000.0)

# isotopologue ids: 1 = 14N2 16O (main), 2 = 14N15N16O (alpha), 3 = 15N14N16O (beta), 4 = 14N2 18O
def n2o(*isos):
    return [TargetSpecies("N2O", N2O, iso_id=i) for i in isos]


CASES = {
    "subocean_laser_all": (LASER, n2o(1, 2, 3, 4)),
    "full_all": (FULL, n2o(1, 2, 3, 4)),
    "full_site_preference": (FULL, n2o(1, 2, 3)),
    "full_18O": (FULL, n2o(1, 4)),
    "full_site_preference_ch4": (FULL, n2o(1, 2, 3) + [TargetSpecies("CH4", CH4)]),
}

if __name__ == "__main__":
    for name, ((lo, hi), targets) in CASES.items():
        config = dataclasses.replace(run.config, sigma_min=lo, sigma_max=hi)
        print(f"\n{'=' * 30} {name}: {lo:g}-{hi:g} cm^-1, "
              f"{', '.join(t.label for t in targets)} {'=' * 30}")
        with contextlib.redirect_stdout(io.StringIO()):
            result = find_combined_windows(targets, config, run.background)
        print_combined_report(result, [t.label for t in targets])
        out = ROOT / "results" / f"n2o_{name}"
        save_results_csv(result, str(out))
        save_combined_window_details(result, str(out))
