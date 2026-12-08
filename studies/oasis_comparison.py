"""Compare SpectralFinder with OASIS (commit 37dfee7) on the SubOcean gases.

(1) First, the window that OASIS recommends for CH4, N2O and H2O, from its own functions, run
    without any change (we extract them from backend/app.py, without the Streamlit page around
    them), on a fresh install. Since there is no oasis.db in the repository,
    load_hitran_parameters() uses its built-in fallback.
(2) Then, the same spectrum from both tools: CH4 at the sea-level conditions of OASIS, computed
    with the two HAPI calls of OASIS (absorptionCoefficient_Voigt and its mole-fraction
    scaling) and with SpectralFinder.

    git clone https://github.com/Ash25-chahare/OASIS-HITRAN-Spectroscopy <dir>   # commit 37dfee7
    uv run python studies/oasis_comparison.py <dir>/backend/app.py . <scratch dir for HAPI data>

Report, Section 6.1. Result (8 Dec 2026): OASIS recommends 2280-2320 cm-1 for CH4 and H2O, and
2205-2225 cm-1 for N2O, whatever the pressure. In addition, the CH4 spectra agree within 0.43 %
of the peak.
"""
import ast
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

oasis_app, sf_root, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# ---- (1) OASIS's own recommendation functions --------------------------------------------------
KEEP_ASSIGN = {"BASE_DIR", "PROJECT_DIR", "DATA_CACHE_DIR", "DB_PATH", "HITRAN_MOLECULES",
               "DEFAULT_MOLE_FRACTIONS", "SPECTRAL_PRESETS"}
KEEP_FUNC = {"load_hitran_parameters", "standard_atmosphere", "molecule_local_rows",
             "wavenumber_to_microns", "get_recommended_simulation_parameters"}
tree = ast.parse(oasis_app.read_text())
nodes = [n for n in tree.body
         if (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in KEEP_ASSIGN for t in n.targets))
         or (isinstance(n, ast.FunctionDef) and n.name in KEEP_FUNC)]
class _St:  # it stands in for streamlit, and its cache decorator leaves the function unchanged
    @staticmethod
    def cache_data(*_, **__):
        return lambda f: f


ns = {"Path": Path, "np": np, "pd": pd, "sqlite3": sqlite3, "st": _St, "__file__": str(oasis_app)}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(oasis_app), "exec"), ns)

df = ns["load_hitran_parameters"]()
print(f"OASIS local database: {'oasis.db' if ns['DB_PATH'].exists() else 'built-in fallback'}, "
      f"{len(df)} rows")
name_to_id = {v: k for k, v in ns["HITRAN_MOLECULES"].items()}
for gas in ("CH4", "N2O", "H2O"):
    rec = ns["get_recommended_simulation_parameters"](name_to_id[gas], gas, 0.0, 1, df)
    print(f"  {gas}: {rec['start_wavenumber']:.1f}-{rec['end_wavenumber']:.1f} cm-1 "
          f"({rec['end_wavenumber'] - rec['start_wavenumber']:.0f} cm-1 wide), source {rec['source']}, "
          f"T {rec['temperature_k']:.2f} K, P {rec['pressure_atm']:.3f} atm, x {rec['gas_mole_fraction']:.3g}")

# ---- (2) one spectrum from both tools ------------------------------------------------------------
import hapi  # noqa: E402

LO, HI, STEP = 4397.7, 4398.3, 0.002  # the CH4 line of the SubOcean window
T, P = ns["standard_atmosphere"](0.0)[:2]  # OASIS at sea level: 288.15 K, 1 atm
X = ns["DEFAULT_MOLE_FRACTIONS"]["CH4"]
work.mkdir(parents=True, exist_ok=True)
hapi.db_begin(str(work))
hapi.fetch("ch4_oasis", 6, 1, LO - 5, HI + 5)  # as OASIS, we download the HITRAN lines ourselves, iso 1
abundance = float(hapi.ISO[(6, 1)][hapi.ISO_INDEX["abundance"]])
nu, alpha_oasis = hapi.absorptionCoefficient_Voigt(  # OASIS backend/app.py, step 2
    SourceTables="ch4_oasis", Components=[(6, 1, abundance * X)], Environment={"T": T, "p": P},
    WavenumberRange=[LO, HI], WavenumberStep=STEP, HITRAN_units=False)

sys.path.insert(0, str(sf_root))
from hitran_tool.lines import ensure_lines  # noqa: E402
from hitran_tool.spectrum import absorption_coefficient  # noqa: E402

table = ensure_lines("CH4", LO - 5, HI + 5)
alpha_sf = absorption_coefficient(table, 6, 1, X, np.asarray(nu), T, P, 1e-30, None)
peak = np.argmax(alpha_oasis)
rel = np.abs(alpha_sf - alpha_oasis).max() / alpha_oasis.max()
print(f"CH4 at {T:.2f} K, {P:.3f} atm, x = {X:.3g}: peak {nu[peak]:.4f} cm-1, "
      f"alpha OASIS {alpha_oasis[peak]:.4e}, SpectralFinder {alpha_sf[peak]:.4e} cm-1; "
      f"largest difference over the window {100 * rel:.3f} % of the peak")
