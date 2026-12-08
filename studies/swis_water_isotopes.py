"""Study B (Roberto, Oct 2026): SWIS, water isotopes in pure water vapour.

Roberto's numbers: a ring-down time of 15 us, so L = c * tau = 3e10 * 15e-6 = 4.5 km, and 100 %
of water vapour. Targets: H2(16)O, H2(18)O and HD(16)O, i.e. one window that gives delta-18O and
delta-D in a single scan. The cell holds only water, so there is no air background: the
interferers are the minor isotopologues of water itself (H2(17)O, HD(18)O, D2O, ...) and the
targets themselves. Everything that is not given yet (T, scan width, lowest absorption,
criteria, 2000-9000 cm^-1) is taken from SubOcean, in run.py. The pressure is not known either,
although it decides the answer. Indeed, at the 30 mbar of SubOcean, the lines of pure water are
broadened by the pressure, and the wings of H2(16)O cover every HDO and H2(18)O peak. At lower
pressure, however, they shrink to the Doppler width. Therefore, we run the search at 30, 10 and
5 mbar.

    uv run studies/swis_water_isotopes.py

It writes results/swis_<P>mbar/ (CSV files and one plot per window).
"""
import contextlib
import dataclasses
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))  # run.py

import run  # noqa: E402  (SubOcean settings, for everything that Roberto has not given)
from hitran_tool import TargetSpecies, find_combined_windows, percent_to_fraction  # noqa: E402
from hitran_tool.report import print_combined_report, save_combined_window_details, save_results_csv  # noqa: E402

RINGDOWN_S = 15e-6  # Roberto
L_CM = 3e10 * RINGDOWN_S  # 4.5 km
H2O = percent_to_fraction(100)  # pure water vapour (Roberto)
ISOS = [1, 2, 4]  # H2(16)O, H2(18)O, HD(16)O; add 3 for H2(17)O
P_MBAR = [30, 10, 5]  # 30 is the pressure of SubOcean

targets = [TargetSpecies("H2O", H2O, iso_id=i) for i in ISOS]
background = {}  # no air in the cell, but we check the other isotopologues of water anyway

if __name__ == "__main__":  # since docs/make_study_b.py imports the settings above
    for p in P_MBAR:
        config = dataclasses.replace(run.config, L_cm=L_CM, P=p / 1013.25)
        print(f"\n{'=' * 30} P = {p} mbar  (100% H2O, L = {L_CM / 1e5:.1f} km, "
              f"{config.sigma_min:.0f}-{config.sigma_max:.0f} cm^-1) {'=' * 30}")
        with contextlib.redirect_stdout(io.StringIO()):
            result = find_combined_windows(targets, config, background)
        print_combined_report(result, [t.label for t in targets])
        out = ROOT / "results" / f"swis_{p}mbar"
        save_results_csv(result, str(out))
        save_combined_window_details(result, str(out))
