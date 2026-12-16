"""Report, Section 5.2: figure of the site-preference window (N2O 446 + 456 + 546 in ambient air).

We use the same settings as studies/n2o_isotopes.py (case full_site_preference), but we search
again only on a narrow range around the window it found (2187.79 cm^-1). As a result, we get the
same window in a few seconds.

    uv run studies/n2o_report_figure.py

It writes results/n2o_report/n2o_site_preference.pdf, which we copy into the images/ of the report.
"""
import contextlib
import dataclasses
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))  # run.py
sys.path.insert(0, str(ROOT / "studies"))

import n2o_isotopes as study  # noqa: E402
import run  # noqa: E402
import report_style as rs  # noqa: E402
from hitran_tool import find_combined_windows  # noqa: E402

CENTER = 2187.79  # cm^-1, the best site-preference window over 2000-9000 cm^-1 (n2o_isotopes.py)
OUT = ROOT / "results" / "n2o_report"
STYLE = {  # from the label in the result to (legend, colour)
    "N2O": (r"$^{14}$N$_2$$^{16}$O (446)", "#2A78D6"),
    "(14N)(15N)(16O)": (r"$^{14}$N$^{15}$N$^{16}$O (456)", "#EB6834"),
    "(15N)(14N)(16O)": (r"$^{15}$N$^{14}$N$^{16}$O (546)", "#1BAF7A"),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (_, targets) = study.CASES["full_site_preference"]
    cfg = dataclasses.replace(run.config, sigma_min=CENTER - 3, sigma_max=CENTER + 3)
    with contextlib.redirect_stdout(io.StringIO()):
        result = find_combined_windows(targets, cfg, run.background)
    w = next(w for w in result.windows if w.lo <= CENTER <= w.hi)
    print(f"window {w.lo:.3f}-{w.hi:.3f}, lowest total I/I0 {w.window_min_transmission:.3f} "
          f"at {w.window_min_position:.3f}")
    for k in STYLE:
        print(f"  {k}: peak {w.peak_position[k]:.4f}, A {100 * (1 - w.transmission[k]):.1f} %, "
              f"interference {100 * w.interference[k]:.1f} % ({w.main_interferer[k]})")

    grid = rs.display_grid(w)  # the spectra a little beyond the window (report_style)
    with plt.rc_context(rs.STYLE):
        fig, ax = plt.subplots(figsize=rs.FIGSIZE)
        x0 = 2187.0
        ax.axhspan(0.01, 0.20, color="#ECEBE6", zorder=0)
        ax.text(0.615, 0.045, "absorption\nrange", fontsize=8, color="#6b6a64", va="center")
        for t in targets:
            label, colour = STYLE[t.label]
            ax.plot(grid - x0, rs.absorption(t.name, t.iso_id, t.mole_fraction, grid, cfg), color=colour, lw=1.4,
                    label=label)
            ax.plot(w.peak_position[t.label] - x0, 1 - w.transmission[t.label], "o", mfc="none", mec=colour, ms=6,
                    mew=1.2, zorder=4)  # above the fade of window_axes, for a peak at the edge
        ax.plot(grid - x0, rs.absorption("H2O", 1, run.background["H2O"], grid, cfg), color="0.45", lw=1.0,
                ls="--", label=r"H$_2$O (air, 1.17 %)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1)
        rs.window_axes(ax, w, x0)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False, ncol=4)
        fig.tight_layout()
        fig.savefig(OUT / "n2o_site_preference.pdf")
    print(f"wrote {OUT / 'n2o_site_preference.pdf'}")


if __name__ == "__main__":
    main()
