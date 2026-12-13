"""Study B (Roberto, Oct and Dec 2026): SWIS, water isotopes in pure water vapour.

Roberto's numbers: a ring-down time of 15 us, so L = c * tau = 3e10 * 15e-6 = 4.5 km, and 100 %
of water vapour. Targets: H2(16)O, H2(18)O and HD(16)O in priority, i.e. one window that gives
delta-18O and delta-D in a single scan, and H2(17)O as a bonus. The cell holds only water, so
there is no air background: the interferers are the minor isotopologues of water itself
(HD(18)O, D2O, ...) and the targets themselves. Everything that is not given (T, scan width,
lowest absorption, criteria, 2000-9000 cm^-1) is taken from SubOcean, in run.py. The pressure
decides the answer, since the lines of pure water are broadened by the pressure and the wings of
H2(16)O can cover the HDO and H2(18)O peaks. SWIS was designed for 8 mbar, but it is operated
today at 12 mbar (the water still flows in cold water, and the lines are a bit wider), so we
run the search at both pressures, with and without H2(17)O.

    uv run studies/swis_water_isotopes.py

It writes results/swis_<P>mbar/ and results/swis_<P>mbar_17O/ (CSV files and one plot per window).
In addition, for the report, it writes the LaTeX rows of the table to results/swis_12mbar/table.tex
and the figure of the best window to results/swis_12mbar/swis_window.pdf, which we copy into the
images/ of the report.
"""
import contextlib
import dataclasses
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))  # run.py

import run  # noqa: E402  (SubOcean settings, for everything that Roberto has not given)
from hitran_tool import TargetSpecies, find_combined_windows, percent_to_fraction  # noqa: E402
from hitran_tool.report import print_combined_report, save_combined_window_details, save_results_csv  # noqa: E402

RINGDOWN_S = 15e-6  # Roberto
L_CM = 3e10 * RINGDOWN_S  # 4.5 km
H2O = percent_to_fraction(100)  # pure water vapour (Roberto)
CASES = {"": [1, 2, 4], "_17O": [1, 2, 3, 4]}  # H2(16)O, H2(18)O, HD(16)O, then with H2(17)O
P_MBAR = [12, 8]  # operated at 12 mbar, designed for 8 mbar (Roberto)
# In pure water, most windows of stage 1 fail on interference, so the default cap of 200 candidates
# leaves only 1 to 3 windows (and a different count at each pressure). With 2000, we get the 10.
MAX_STAGE1 = 2000

background = {}  # no air in the cell, but we check the other isotopologues of water anyway

KEYS = ("H2O", "H2(18O)", "HD(16O)")
COLORS = {"H2O": "#2A78D6", "H2(18O)": "#EB6834", "HD(16O)": "#1BAF7A"}
LABELS = {"H2O": r"H$_2^{16}$O", "H2(18O)": r"H$_2^{18}$O", "HD(16O)": "HDO"}


def absorption(alpha, L_cm):
    return 1 - np.exp(-np.asarray(alpha) * L_cm)


def table_rows(result, other):
    """One LaTeX row per window at 12 mbar with the three targets in range: rank, centre,
    absorption of each target, largest interference, and the rank of the same window at 8 mbar."""
    rows, rank = [], 0
    for w in result.windows:
        if not all(w.transmission_ok.values()):
            continue
        rank += 1
        same = [i for i, v in enumerate(other.windows, 1) if abs(v.center - w.center) < 0.01]
        cells = [str(rank), f"{w.center:.2f}", f"{1e4 / w.center:.3f}"]
        cells += [f"{100 * (1 - w.transmission[k]):.1f}" for k in KEYS]
        cells += [f"{100 * max(w.interference.values()):.1f}", str(same[0]) if same else "--"]
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def figure(results, path):
    """The best window at 12 mbar (solid), with the same window at 8 mbar (dotted)."""
    w = results[12].windows[0]
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    x0 = 6564.0  # the axis is in cm^-1 from here
    ax.axhspan(0.01, 0.20, color="#ECEBE6", zorder=0)
    ax.text(w.lo - x0 + 0.006, 0.045, "absorption\nrange", fontsize=8, color="#6b6a64", va="center")
    for p, ls, lw in ((12, "-", 1.4), (8, ":", 1.1)):
        r = results[p]
        i = next(i for i, v in enumerate(r.windows) if abs(v.center - w.center) < 0.01)
        for k in KEYS:
            sigma, alpha = r.window_spectra[i][k]
            ax.plot(sigma - x0, absorption(alpha, L_CM), color=COLORS[k], lw=lw, ls=ls,
                    label=LABELS[k] if p == 12 else None)
    for k in KEYS:
        ax.plot(w.peak_position[k] - x0, 1 - w.transmission[k], "o", mfc="none", mec=COLORS[k], ms=6, mew=1.2)
    ax.plot([], [], color="0.3", lw=1.1, ls=":", label="8 mbar")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 0.3)
    ax.set_xlim(w.lo - x0, w.hi - x0)
    ax.set_xlabel(r"wavenumber $-$ 6564 (cm$^{-1}$)")
    ax.set_ylabel(r"absorption $A$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main = {}  # {P: result} for the three targets, for the table and the figure
    for p in P_MBAR:
        config = dataclasses.replace(run.config, L_cm=L_CM, P=p / 1013.25,
                                     max_stage1_candidates=MAX_STAGE1)
        for suffix, isos in CASES.items():
            targets = [TargetSpecies("H2O", H2O, iso_id=i) for i in isos]
            print(f"\n{'=' * 30} P = {p} mbar, isotopologues {isos}  (100% H2O, L = {L_CM / 1e5:.1f} km, "
                  f"{config.sigma_min:.0f}-{config.sigma_max:.0f} cm^-1) {'=' * 30}")
            with contextlib.redirect_stdout(io.StringIO()):
                result = find_combined_windows(targets, config, background)
            print_combined_report(result, [t.label for t in targets])
            out = ROOT / "results" / f"swis_{p}mbar{suffix}"
            save_results_csv(result, str(out))
            save_combined_window_details(result, str(out))
            if not suffix:
                main[p] = result
    out = ROOT / "results" / "swis_12mbar"
    (out / "table.tex").write_text(table_rows(main[12], main[8]))
    figure(main, out / "swis_window.pdf")
    print(f"\nWrote {out / 'table.tex'} and {out / 'swis_window.pdf'}")
