"""Report, Section 5.3: SWIS, water isotopes in pure water vapour.

SWIS (Wohleber et al., 2025, doi:10.1002/lom3.10660) measures H2(16)O, H2(18)O, HD(16)O and
H2(17)O in the water vapour extracted from seawater through a membrane, so its cell holds 100 %
of water vapour. Its instrument, from the paper and from Roberto:
  - ring-down time 15 us, so L = c * tau = 3e10 * 15e-6 = 4.5 km (Roberto);
  - DFB laser at 1967 nm, and a fitted spectrum over 1967.50-1967.75 nm, i.e. 0.65 cm^-1;
  - cell at 35 C, designed for 8 mbar, but operated today at 12 mbar (Roberto, Dec 2026);
  - lines with alpha of the order of 1e-6 cm^-1, i.e. already about 36 % of absorption at 4.5 km.
    Therefore, we let the absorption go up to 60 % (alpha up to about 2e-6 cm^-1) instead of the
    20 % of SubOcean, otherwise the lines of SWIS are rejected as too strong.
Targets: H2(16)O, H2(18)O and HD(16)O in priority, and H2(17)O as a bonus (Roberto). The cell
holds no air, so there is no background: the interferers are the targets and the other
isotopologues of water. As for SubOcean, we search over 7 cm^-1 around the window of the
instrument (the tuning range of its laser is not given, so we take the one of SubOcean), and then
over 2000-9000 cm^-1. In pure water, most windows of stage 1 fail on interference, so we pass 2000
candidates to stage 2 instead of 200. Everything else is taken from SubOcean, in run.py.

    uv run studies/swis_water_isotopes.py

It prints where the SWIS window comes, and it writes results/swis_<P>mbar[_17O]/ (CSV files and one
plot per window). In addition, for the report, it writes the LaTeX rows of the table to
results/swis/top10.tex and the figure of the window to results/swis/swis_window.pdf, which we copy
into the images/ of the report.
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

import run  # noqa: E402  (SubOcean settings, for everything that is not given for SWIS)
from hitran_tool import TargetSpecies, find_combined_windows, percent_to_fraction  # noqa: E402
from hitran_tool.lines import ensure_lines  # noqa: E402
from hitran_tool.report import print_combined_report, save_combined_window_details, save_results_csv  # noqa: E402
from hitran_tool.species import molecule_id  # noqa: E402
from hitran_tool.spectrum import absorption_coefficient  # noqa: E402

L_CM = 3e10 * 15e-6  # 4.5 km, from the ring-down time of 15 us (Roberto)
H2O = percent_to_fraction(100)  # pure water vapour
REFERENCE = 1e7 / 1967.625  # centre of the fitted range of SWIS, 1967.50-1967.75 nm, in cm^-1
LASER_RANGE = 7.0  # cm^-1 around it, as for SubOcean
CASES = {"": [1, 2, 4], "_17O": [1, 2, 3, 4]}  # H2(16)O, H2(18)O, HD(16)O, then with H2(17)O
P_MBAR = [8, 12]  # designed for 8 mbar, operated at 12 mbar (Roberto)
CONFIG = dataclasses.replace(
    run.config,
    L_cm=L_CM,
    T=308.15,  # 35 C
    delta_sigma=0.65,  # 1967.50-1967.75 nm
    transmission_min=0.40,  # up to 60 % of absorption, i.e. alpha up to about 2e-6 cm^-1
    max_stage1_candidates=2000,
)
OUT = ROOT / "results" / "swis"

background = {}  # no air in the cell, but we check the other isotopologues of water anyway

KEYS = ("H2O", "H2(18O)", "HD(16O)")
COLORS = {"H2O": "#2A78D6", "H2(18O)": "#EB6834", "HD(16O)": "#1BAF7A"}
LABELS = {"H2O": r"H$_2^{16}$O", "H2(18O)": r"H$_2^{18}$O", "HD(16O)": "HDO"}


def search(isos, p, lo, hi):
    cfg = dataclasses.replace(CONFIG, P=p / 1013.25, sigma_min=lo, sigma_max=hi)
    targets = [TargetSpecies("H2O", H2O, iso_id=i) for i in isos]
    with contextlib.redirect_stdout(io.StringIO()):
        return targets, find_combined_windows(targets, cfg, background)


def is_swis(w):
    return w.lo <= REFERENCE <= w.hi


def report(name, result):
    print(f"\n== {name}: {len(result.windows)} windows "
          f"({result.n_rejected_interference} dropped for interference)")
    for i, w in enumerate(result.windows, 1):
        print(f"{i:2d}  {w.center:9.3f}  " + "  ".join(
            f"{k} {100 * (1 - t):5.1f} %" for k, t in w.transmission.items())
            + f"   interference <= {100 * max(w.interference.values()):.1f} %"
            + ("  <== SWIS" if is_swis(w) else ""))


def table_rows(result):
    """One LaTeX row per window: rank, centre, absorption of each target, and largest interference."""
    rows = []
    for i, w in enumerate(result.windows, 1):
        cells = [str(i), f"{w.center:.2f}", f"{1e4 / w.center:.3f}"]
        cells += [f"{100 * (1 - w.transmission[k]):.1f}" for k in KEYS]
        cells.append(f"{100 * max(w.interference.values()):.1f}")
        row = " & ".join(cells) + r" \\"
        rows.append(r"\rowcolor{band}" + row if is_swis(w) else row)
    return "\n".join(rows) + "\n"


FIGURE_MARGIN = 0.06  # cm^-1 shown on each side of the window, so that a peak at its edge is seen whole
ISO = {"H2O": 1, "H2(18O)": 2, "H2(17O)": 3, "HD(16O)": 4}


def figure(result, path, p_mbar):
    """The SWIS window found at 8 mbar: the three targets (solid) and H2(17)O (dashed). We compute
    the spectra again a little beyond the window (dotted lines), since the peak of H2(18)O lies at
    its very edge."""
    w = result.windows[0]
    grid = np.arange(w.lo - FIGURE_MARGIN, w.hi + FIGURE_MARGIN, 0.0005)
    table = ensure_lines("H2O", CONFIG.sigma_min, CONFIG.sigma_max)

    def absorption(label):
        alpha = absorption_coefficient(table, molecule_id("H2O"), ISO[label], H2O, grid, CONFIG.T,
                                       p_mbar / 1013.25, 1e-30)
        return 1 - np.exp(-alpha * L_CM)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    x0 = 5082.0  # the axis is in cm^-1 from here
    ax.axhspan(0.01, 0.60, color="#ECEBE6", zorder=0)
    ax.text(w.lo - x0 + 0.345, 0.04, "absorption\nrange", fontsize=8, color="#6b6a64", va="center")
    for edge in (w.lo, w.hi):
        ax.axvline(edge - x0, color="0.55", lw=0.8, ls=":", zorder=1)
    for k in KEYS:
        ax.plot(grid - x0, absorption(k), color=COLORS[k], lw=1.4, label=LABELS[k])
        ax.plot(w.peak_position[k] - x0, 1 - w.transmission[k], "o", mfc="none", mec=COLORS[k], ms=6, mew=1.2)
    ax.plot(grid - x0, absorption("H2(17O)"), color="0.45", lw=1.0, ls="--", label=r"H$_2^{17}$O")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1)
    ax.set_xlim(grid[0] - x0, grid[-1] - x0)
    ax.set_xlabel(r"wavenumber $-$ 5082 (cm$^{-1}$)")
    ax.set_ylabel(r"absorption $A$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    laser = (REFERENCE - LASER_RANGE / 2, REFERENCE + LASER_RANGE / 2)
    for p in P_MBAR:
        for suffix, isos in CASES.items():
            for name, (lo, hi) in (("laser range", laser), ("2000-9000 cm^-1", (2000.0, 9000.0))):
                targets, result = search(isos, p, lo, hi)
                report(f"P = {p} mbar, isotopologues {isos}, {name}", result)
                if name == "laser range":
                    if result.windows:
                        print_combined_report(result, [t.label for t in targets])
                    if p == 8 and not suffix:
                        figure(result, OUT / "swis_window.pdf", p)
                else:
                    out = ROOT / "results" / f"swis_{p}mbar{suffix}"
                    save_results_csv(result, str(out))
                    save_combined_window_details(result, str(out))
                    if p == 8 and not suffix:
                        (OUT / "top10.tex").write_text(table_rows(result))
    print(f"\nWrote {OUT / 'swis_window.pdf'} and {OUT / 'top10.tex'}")
