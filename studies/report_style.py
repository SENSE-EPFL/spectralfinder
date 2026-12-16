"""Common look of the window figures of the report (Figs. 11-13), so that they match its other
figures: the fonts of the report (Latin Modern), the axes drawn as arrows and labelled by their
symbol only, and the spectra shown a little beyond the window, whose edges are dotted. Indeed, a
selected peak can lie at the very edge of the window (H2(18)O for SWIS, CH4 for SubOcean)."""
from pathlib import Path

import matplotlib.ticker
import matplotlib.transforms
import numpy as np
from matplotlib import font_manager

from hitran_tool.lines import ensure_lines
from hitran_tool.species import molecule_id
from hitran_tool.spectrum import absorption_coefficient

# Latin Modern, the text font of the report and of its TikZ figures (docs/fonts), and cm for the maths,
# as in LaTeX; DejaVu Sans only for the few marks it lacks. Use it with plt.rc_context(STYLE).
for _font in sorted((Path(__file__).resolve().parent.parent / "docs" / "fonts").glob("*.otf")):
    font_manager.fontManager.addfont(str(_font))
# Sizes as in the TikZ figures (11 pt class): \footnotesize labels, \scriptsize ticks and legend, at
# the printed size, since the figures are drawn at the text width of the report (FIGSIZE).
STYLE = {"font.family": ["Latin Modern Roman", "DejaVu Sans"], "mathtext.fontset": "cm", "font.size": 9,
         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.unicode_minus": False, "axes.formatter.use_mathtext": True}
FIGSIZE = (6.69, 2.87)  # inches: the text width of the report (A4, 2 cm margins)
MARGIN = 0.06  # cm^-1 shown on each side of the window
_STEP = 0.0005  # cm^-1, finer than the search grid, since it is only drawn


def display_grid(window) -> np.ndarray:
    return np.arange(window.lo - MARGIN, window.hi + MARGIN + _STEP / 2, _STEP)


def absorption(molecule: str, iso_id: int, mole_fraction: float, grid: np.ndarray, config) -> np.ndarray:
    """A = 1 - exp(-alpha L) of one isotopologue on `grid`, with the same model as the search."""
    table = ensure_lines(molecule, config.sigma_min, config.sigma_max)
    alpha = absorption_coefficient(table, molecule_id(molecule), iso_id, mole_fraction, grid, config.T,
                                   config.P, 1e-30)
    return 1 - np.exp(-alpha * config.L_cm)


def window_axes(ax, window, x0: float) -> None:
    """The window (dotted edges, an arrow labelled "window" at the top, the rest faded), the x range,
    the labels and the arrows. Call it after the y limits are set."""
    lo, hi = window.lo - x0, window.hi - x0
    for edge in (lo, hi):
        ax.axvline(edge, color="0.55", lw=0.8, ls=":", zorder=3)
    for a, b in ((lo - MARGIN, lo), (hi, hi + MARGIN)):  # outside the window: faded
        ax.axvspan(a, b, color="white", alpha=0.55, lw=0, zorder=2.5)
    top = ax.get_xaxis_transform()  # x in data, y in axes fraction
    ax.annotate("", (hi, 0.96), (lo, 0.96), xycoords=top, arrowprops=dict(
        arrowstyle="<->,head_length=0.4,head_width=0.2", color="0.35", lw=0.8, shrinkA=0, shrinkB=0))
    ax.text((lo + hi) / 2, 0.96, "window", transform=top, ha="center", va="center", fontsize=8, color="0.25",
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xlim(lo - MARGIN, hi + MARGIN)
    ax.set_xlabel(rf"$\sigma - {x0:g}$ (cm$^{{-1}}$)")
    ax.set_ylabel("$A$")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:g} %"))
    arrows(ax)


def arrows(ax, beyond: float = 6) -> None:
    """The two axes as arrows, as in the TikZ figures of the report, instead of the spines. They go
    `beyond` points past the plot, so that their heads do not lie on a curve that reaches the edge."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    arrow = dict(arrowstyle="->,head_length=0.4,head_width=0.2", color="black", lw=0.8, shrinkA=0, shrinkB=0)
    for end, dx, dy in (((1, 0), beyond, 0), ((0, 1), 0, beyond)):
        past = matplotlib.transforms.offset_copy(ax.transAxes, fig=ax.figure, x=dx, y=dy, units="points")
        ax.annotate("", end, (0, 0), xycoords=past, textcoords="axes fraction", arrowprops=arrow,
                    annotation_clip=False)
