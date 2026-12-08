"""Report, Section 5.1: validation on the SubOcean case.

We use the same instrument, gases and background as run.py (CH4 10 ppm, N2O 1 ppm, H2O 30 %,
30 mbar, 40 C, L = 7.5 km, scan 0.55 cm^-1), and we search twice:
  - over the tuning range of SubOcean's DFB laser, 7 cm^-1 centred on its window (4398.15 cm^-1);
  - over 2000-9000 cm^-1.

    uv run studies/subocean_validation.py

The script prints both rankings (where the SubOcean window comes). In addition, it writes the
LaTeX rows of the table of the report to results/subocean_validation/top10.tex, and the figure of
the window to results/subocean_validation/subocean_window.pdf, which we copy into the images/ of
the report.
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

import run  # noqa: E402  (the SubOcean case: targets, config, background)
from hitran_tool import find_combined_windows  # noqa: E402

REFERENCE = 4398.15  # SubOcean window, cm^-1
DFB_RANGE = 7.0  # cm^-1, the tuning range of its DFB laser around the window
OUT = ROOT / "results" / "subocean_validation"
COLORS = {"CH4": "#2A78D6", "N2O": "#EB6834", "H2O": "#1BAF7A"}  # as in Fig. 1 of the report
LABELS = {"CH4": r"CH$_4$", "N2O": r"N$_2$O", "H2O": r"H$_2$O"}


def search(cfg):
    with contextlib.redirect_stdout(io.StringIO()):
        return find_combined_windows(run.targets, cfg, run.background)


def absorption(alpha, L_cm):
    return 1 - np.exp(-np.asarray(alpha) * L_cm)


def report(name, cfg, result):
    print(f"\n== {name}: {cfg.sigma_min:.2f}-{cfg.sigma_max:.2f} cm^-1, {len(result.windows)} windows")
    for i, w in enumerate(result.windows, 1):
        mark = "  <== SubOcean" if w.lo <= REFERENCE <= w.hi else ""
        print(f"{i:2d}  {w.center:9.3f}  " + "  ".join(
            f"{k} {100 * (1 - t):5.2f} %" for k, t in w.transmission.items()) + mark)


def table_rows(result):
    """One LaTeX row per window: rank, centre, absorption of each target, and largest interference."""
    rows = []
    for i, w in enumerate(result.windows, 1):
        cells = [str(i), f"{w.center:.2f}", f"{1e4 / w.center:.3f}"]
        cells += [f"{100 * (1 - w.transmission[k]):.1f}" for k in ("CH4", "N2O", "H2O")]
        cells.append(f"{100 * max(w.interference.values()):.1f}")
        row = " & ".join(cells) + r" \\"
        rows.append(r"\rowcolor{band}" + row if w.lo <= REFERENCE <= w.hi else row)
    return "\n".join(rows) + "\n"


def figure(cfg, result, path):
    w, spectra, others = result.windows[0], result.window_spectra[0], result.interferer_spectra[0]
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    x0 = 4398.0  # the axis is in cm^-1 from here
    ax.axhspan(0.01, 0.20, color="#ECEBE6", zorder=0)
    ax.text(w.lo - x0 + 0.006, 0.045, "absorption\nrange", fontsize=8, color="#6b6a64", va="center")
    for k in ("CH4", "N2O", "H2O"):
        sigma, alpha = spectra[k]
        ax.plot(sigma - x0, absorption(alpha, cfg.L_cm), color=COLORS[k], lw=1.4, label=LABELS[k])
        ax.plot(w.peak_position[k] - x0, 1 - w.transmission[k], "o", mfc="none", mec=COLORS[k], ms=6, mew=1.2)
    sigma, alpha = others["HD(16O)"]
    ax.plot(sigma - x0, absorption(alpha, cfg.L_cm), color="0.45", lw=1.0, ls="--", label=r"HDO (from H$_2$O)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 0.3)
    ax.set_xlim(w.lo - x0, w.hi - x0)
    ax.set_xlabel(r"wavenumber $-$ 4398 (cm$^{-1}$)")
    ax.set_ylabel(r"absorption $A$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dfb_cfg = dataclasses.replace(run.config, sigma_min=REFERENCE - DFB_RANGE / 2,
                                  sigma_max=REFERENCE + DFB_RANGE / 2)
    dfb = search(dfb_cfg)
    report("DFB tuning range", dfb_cfg, dfb)
    figure(dfb_cfg, dfb, OUT / "subocean_window.pdf")

    full = search(run.config)
    report("2000-9000 cm^-1", run.config, full)
    (OUT / "top10.tex").write_text(table_rows(full))
    print(f"\nWrote {OUT / 'subocean_window.pdf'} and {OUT / 'top10.tex'}")
