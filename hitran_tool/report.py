"""Text report, CSV export and quick plots of a CombinedSearchResult."""
from __future__ import annotations

import csv
import os

from .windows import CombinedSearchResult

_TOP_INTERFERERS_TEXT = 5  # number listed per window in the console report
_TOP_INTERFERERS_PLOT = 5  # number drawn per window in the plots...
_PLOT_INTERFERER_MIN = 1e-3  # ...but only if their peak is at least this fraction of the weakest target's alpha
_TOP_LIMITS = 3  # number of most critical background gases listed per window
# Above this value, we show the interference ratio in red (plot) or with '!' (console).
# It only affects the display.
_INTERFERENCE_WARN = 0.01
# We flag ('!' or red) a background gas whose limit is less than this many times its standard
# concentration. Again, it only affects the display.
_LIMIT_WARN_FACTOR = 10
_RED = "#c22b2b"


def _pct(x: float) -> str:
    return f"{100 * x:,.0f}%" if x >= 1 else f"{100 * x:.2g}%"


def conc(x: float) -> str:
    """Mole fraction in the most readable unit, for example '413 ppb', '369 ppm' or '0.723%'."""
    for unit, scale, start in (("%", 1e-2, 1e-3), (" ppm", 1e-6, 1e-6), (" ppb", 1e-9, 1e-9)):
        if x >= start:  # % from 0.1 %, so that we never show more than 999 ppm or ppb
            return f"{x / scale:.3g}{unit}"
    return f"{x / 1e-12:.3g} ppt"


def limit_str(b) -> str:
    """For an interference.BackgroundLimit, e.g. 'NH3 > 0.41 ppm (4.1e+03x standard) at H2O'."""
    return f"{b.molecule} > {conc(b.max_mole_fraction)} ({b.factor:.2g}x standard) at {b.target}"


def print_combined_report(result: CombinedSearchResult, names: list | None = None) -> None:
    """result: as find_combined_windows() returns it."""
    windows = result.windows
    if not windows:
        if result.n_rejected_saturated or result.n_rejected_interference:
            print(f"No window left: candidates had every target distinguishable, but "
                  f"{result.n_rejected_interference} were dropped for interference (> interference_max) "
                  f"and {result.n_rejected_saturated} as saturated (window_transmission_min).")
        else:
            print("No window found where all targets have a mutually distinguishable line "
                  "(separation requirement never satisfied).")
        return

    names = names or list(windows[0].peak_alpha)
    tmin, tmax = result.transmission_range
    print(f"Top {len(windows)} combined window(s) for {' + '.join(names)}")
    if tmin is not None:
        print(f"acceptable I/I0 range: [{tmin:.3f}, {tmax:.3f}]  "
              f"(absorption {100 * (1 - tmax):.2g}-{100 * (1 - tmin):.2g} %)\n")
    header = (
        f"{'#':>2} {'center':>10} {'window':>17} "
        + " ".join(f"{n + ' peak':>14}" for n in names)
        + " " + " ".join(f"{n + ' I/I0':>10}" for n in names)
        + f" {'in range':>9}  worst pair"
    )
    print(header)
    print("-" * len(header))
    for i, c in enumerate(windows, 1):
        peaks = " ".join(f"{c.peak_alpha[n]:>14.3e}" for n in names)
        # We put the values out of range in [brackets]. Indeed, we report them but do not
        # filter on them, so that a run can still return its best candidates even when none
        # reaches [transmission_min, transmission_max]. Moreover, brackets are much easier to
        # spot at a glance than a trailing '*'.
        trans = " ".join(
            (f"[{c.transmission[n]:.3f}]" if not c.transmission_ok[n] else f" {c.transmission[n]:.3f} ").rjust(10)
            for n in names
        )
        n_ok = sum(c.transmission_ok.values())
        in_range_str = f"{n_ok}/{len(names)}"
        pair_str = f"{c.worst_pair[0]}/{c.worst_pair[1]}" if c.worst_pair else "-"  # full labels, since
        # cutting them turned isotopologues such as '(13C)H4' into an unreadable '(1' 
        print(
            f"{i:>2} {c.center:>10.3f} [{c.lo:>7.3f},{c.hi:>7.3f}] {peaks} {trans} "
            f"{in_range_str:>9}  {pair_str}"
        )
    print(
        "\nunits: center/window in cm^-1, peaks = alpha at each species' selected peak in cm^-1,"
        "\n       I/I0 = exp(-alpha*L_cm) = transmission (0-1),"
        "\n       [bracketed] I/I0 = outside [transmission_min, transmission_max] (informational, not filtered)."
        "\n       in range = how many of the species are inside that range, e.g. '1/3'."
        "\n       worst pair = tightest species pair in the window (every listed window already passed the"
        "\n       separation check -- that part IS a hard filter, so there's no pass/fail column for it)."
    )

    if result.n_rejected_interference:
        print(f"\n({result.n_rejected_interference} better-ranked window(s) dropped: a target's "
              f"interference above interference_max.)")
    if result.n_rejected_saturated:
        print(f"({result.n_rejected_saturated} better-ranked window(s) dropped: total I/I0 somewhere in "
              f"the window below window_transmission_min -- saturated.)")

    print("\n=== Per-window detail: selected peaks, temperature sensitivity, interferers ===")
    for i, c in enumerate(windows, 1):
        _print_window_detail(i, c, names, result.interference_max)
    print(
        "\npeak      = top of the species' real curve in the window (between two of its lines if\n"
        "            they overlap) -- the point alpha, I/I0, T coeff and interference are read at.\n"
        "            'X (other)' rows: other tops of X's curve in the window, also inside the\n"
        "            absorption range -- listed for their T coeff, the window isn't ranked on them.\n"
        "T coeff   = (alpha(T+dT) - alpha(T)) / alpha(T) / dT at that peak, constant P (%/K).\n"
        "interf.   = sum of every other species' alpha at that peak / the target's own alpha there\n"
        "            ('!' above 1%); main = the biggest single contributor. Other species = the\n"
        "            other targets, the targets' own minor isotopologues, and atm_standard.csv\n"
        "            gases at their standard concentrations. Not used for ranking.\n"
        "watch     = background gases that would push a target's interference above interference_max\n"
        f"            at the lowest concentration ('!' below {_LIMIT_WARN_FACTOR}x their standard one)."
    )


def _print_window_detail(i: int, c, names: list, interference_max: float | None = None) -> None:
    print(f"\n#{i}  center {c.center:.3f} cm^-1  [{c.lo:.3f}, {c.hi:.3f}]   "
          f"lowest total I/I0 {c.window_min_transmission:.3f} at {c.window_min_position:.4f}")
    print(f"    {'species':<14}{'peak':>12}{'alpha':>11}{'I/I0':>8}{'T coeff':>10}{'interf.':>10}  main interferer")
    for n in names:
        tc = c.temperature_coeff.get(n)
        tc_str = f"{tc:+.3f}" if tc is not None else "-"
        itf = c.interference.get(n)
        itf_str = (_pct(itf) + ("!" if itf > _INTERFERENCE_WARN else " ")) if itf is not None else "-"
        print(f"    {n:<14}{c.peak_position[n]:>12.4f}{c.peak_alpha[n]:>11.2e}{c.transmission[n]:>8.3f}"
              f"{tc_str:>10}{itf_str:>10}  {c.main_interferer.get(n) or '-'}")
        if not c.peak_is_window_max[n]:
            ratio = c.window_max_alpha[n] / c.peak_alpha[n]
            print(f"    {'':<14}! its alpha is {ratio:.1f}x higher at {c.window_max_position[n]:.4f} "
                  f"({_why_not_max(c, n)})")
    for p in c.extra_peaks:
        itf_str = _pct(p.interference) + ("!" if p.interference > _INTERFERENCE_WARN else " ")
        print(f"    {p.species + ' (other)':<14}{p.position:>12.4f}{p.alpha:>11.2e}{p.transmission:>8.3f}"
              f"{p.temperature_coeff:>+10.3f}{itf_str:>10}")
    for pair, coeff in c.ratio_temperature_coeff.items():
        print(f"    ratio {pair}: T coeff {coeff:+.3f} %/K  {_ratio_error_str(c, pair)}")
    if c.background_limits:
        watch = " | ".join(limit_str(b) + ("  !" if b.factor < _LIMIT_WARN_FACTOR else "")
                           for b in c.background_limits[:_TOP_LIMITS])
        print(f"    watch (interference > {_pct(interference_max)}): {watch}" if interference_max
              else f"    watch: {watch}")
    if c.interferers:
        top = " | ".join(
            f"{r.label} {r.peak_alpha:.1e} @{r.peak_position:.3f} (I/I0 {r.transmission:.4f})"
            for r in c.interferers[:_TOP_INTERFERERS_TEXT]
        )
        print(f"    top interferers: {top}")


_NOT_MAX_REASON = {  # from CombinedWindowResult.peak_note to the text we show
    "edge": "wing of a line outside the window",
    "range": "taller peak inside, not used: it absorbs outside the target range",
    "separation": "taller peak inside, not used: too close to another target",
    "width": "taller peak inside, not used: its width can't be measured in this window",
}


def _ratio_error_str(c, pair: str) -> str:
    """'-> 0.32 permil for the cell's T stability', followed by '!' if it is above the target
    precision."""
    err = c.ratio_temperature_error.get(pair)
    if err is None:
        return ""
    return f"-> {1e3 * err:.2g} permil at the cell's T stability" + ("" if c.ratio_temperature_ok[pair] else "  !")


def _why_not_max(c, n: str) -> str:
    return _NOT_MAX_REASON.get(c.peak_note.get(n), "stronger elsewhere in the window")


def save_results_csv(result: CombinedSearchResult, output_dir: str) -> list:
    """Write into output_dir: windows.csv (one row per window x target), interferers.csv (window
    x interferer), temperature.csv (window x target x T), extra_peaks.csv (window x extra peak)
    and background_limits.csv (window x background gas)."""
    os.makedirs(output_dir, exist_ok=True)
    paths = [os.path.join(output_dir, f) for f in ("windows.csv", "interferers.csv", "temperature.csv",
                                                   "extra_peaks.csv", "background_limits.csv")]

    with open(paths[0], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "center", "lo", "hi", "species", "peak_position", "peak_alpha", "fwhm",
                    "tau", "transmission", "transmission_ok", "window_max_alpha", "window_max_position",
                    "peak_is_window_max", "temperature_coeff_pct_per_K", "interference_ratio",
                    "main_interferer", "window_min_transmission", "window_min_position"])
        for i, c in enumerate(result.windows, 1):
            for n in c.peak_alpha:
                w.writerow([i, c.center, c.lo, c.hi, n, c.peak_position[n], c.peak_alpha[n], c.fwhm[n],
                            c.tau[n], c.transmission[n], c.transmission_ok[n], c.window_max_alpha[n],
                            c.window_max_position[n], c.peak_is_window_max[n],
                            c.temperature_coeff.get(n), c.interference.get(n), c.main_interferer.get(n),
                            c.window_min_transmission, c.window_min_position])

    with open(paths[1], "w", newline="") as f:
        w = csv.writer(f)
        target_names = list(result.windows[0].peak_alpha) if result.windows else []
        w.writerow(["window", "interferer", "molecule", "iso_id", "mole_fraction", "peak_alpha",
                    "peak_position", "transmission"]
                   + [f"alpha_at_{n}" for n in target_names]
                   + [f"ratio_to_{n}" for n in target_names])
        for i, c in enumerate(result.windows, 1):
            for r in c.interferers:
                w.writerow([i, r.label, r.molecule, r.iso_id, r.mole_fraction, r.peak_alpha,
                            r.peak_position, r.transmission]
                           + [r.alpha_at_target[n] for n in target_names]
                           + [r.alpha_at_target[n] / c.peak_alpha[n] for n in target_names])

    with open(paths[2], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "species", "T", "alpha", "relative_change_vs_T0"])
        for i, c in enumerate(result.windows, 1):
            for n, sweep in c.temperature_sweep.items():
                a0 = sweep[0][1]
                for T, a in sweep:
                    w.writerow([i, n, T, a, (a - a0) / a0 if a0 > 0 else ""])

    with open(paths[3], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "species", "peak_position", "peak_alpha", "transmission", "interference_ratio",
                    "temperature_coeff_pct_per_K"])
        for i, c in enumerate(result.windows, 1):
            for p in c.extra_peaks:
                w.writerow([i, p.species, p.position, p.alpha, p.transmission, p.interference,
                            p.temperature_coeff])

    with open(paths[4], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "molecule", "standard_mole_fraction", "max_mole_fraction", "factor", "target"])
        for i, c in enumerate(result.windows, 1):
            for b in c.background_limits:
                w.writerow([i, b.molecule, b.mole_fraction, b.max_mole_fraction, b.factor, b.target])
    return paths


def plot_combined_window_detail(result: CombinedSearchResult, index: int):
    """Zoomed report of one CombinedWindowResult. We plot every target separately, with the
    OWN spectra of that window (each window has its own narrow stage-2 range, see the
    CombinedSearchResult docstring). In addition, we mark the SELECTED peak of each target
    (the one the window was picked for), overlay the strongest interferers, and write the
    metrics of each species below. Note that we add no margin beyond [lo, hi]: indeed,
    stage 2 only computes this exact narrow range, so there is no wider context to show.

    index: 0-based position into result.windows (already sorted best-first).
    """
    import matplotlib.pyplot as plt

    c = result.windows[index]
    spectra = result.window_spectra[index]
    names = list(c.peak_alpha)

    # We put the text in a reserved strip BELOW the axes (in figure coordinates, not axes
    # coordinates). In this way, unlike a text box inside the plot, it never sits on top of a
    # curve and never hides it.
    n_lines = 2 + len(names) + len(c.extra_peaks) + len(c.ratio_temperature_coeff) + 2 + bool(c.background_limits)
    fig_h = 5 + 0.22 * n_lines
    fig, ax = plt.subplots(figsize=(11, fig_h))

    colors = {}
    for name, (nu_grid, alpha) in spectra.items():
        (line,) = ax.plot(nu_grid, alpha, label=name, lw=1.5)
        colors[name] = line.get_color()

    # We only draw the strongest interferers, those large enough to matter next to the targets.
    # Otherwise, dozens of curves at 1e-15 would crush the log axis.
    floor = _PLOT_INTERFERER_MIN * min(c.peak_alpha.values())
    int_spectra = result.interferer_spectra[index] if index < len(result.interferer_spectra) else {}
    # Each one gets its own colour (the next ones of the cycle, after those of the targets),
    # since in grey they could not be told apart.
    shown = [r for r in c.interferers if r.peak_alpha >= floor][:_TOP_INTERFERERS_PLOT]
    for j, (r, ls) in enumerate(zip(shown, ["--", "-.", ":", (0, (5, 2, 1, 2)), (0, (1, 1))])):
        nu_grid, alpha = int_spectra[r.label]
        ax.plot(nu_grid, alpha, color=f"C{(len(names) + j) % 10}", ls=ls, lw=1.0, label=f"{r.label} (interferer)")

    ax.axvspan(c.lo, c.hi, color="tab:green", alpha=0.08, label="selected window")

    # The selected peak of each target: a marker and a label, in the colour of the species.
    # If something else in the window is stronger for that species (the wing of a line outside
    # the window, or another line), we also mark it, with an x.
    for name in names:
        pos, a = c.peak_position[name], c.peak_alpha[name]
        ax.axvline(pos, color=colors[name], ls=":", lw=0.8)
        ax.plot(pos, a, "o", ms=8, mfc="none", mec=colors[name], mew=2)
        ax.annotate(f"{name}\n{pos:.4f}", (pos, a), xytext=(0, 10), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=colors[name], fontweight="bold")
        if not c.peak_is_window_max[name]:
            ax.plot(c.window_max_position[name], c.window_max_alpha[name], "x", ms=8,
                    color=colors[name], mew=2)
    for p in c.extra_peaks:  # other usable tops: a smaller circle, with its absorption next to it
        ax.plot(p.position, p.alpha, "o", ms=6, mfc="none", mec=colors[p.species], mew=1.5)
        ax.annotate(f"{100 * (1 - p.transmission):.1f}%", (p.position, p.alpha), xytext=(0, 7),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7, color=colors[p.species])

    ax.set_yscale("log")
    ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    ax.set_ylabel("Absorption coefficient (cm$^{-1}$)")
    ax.set_title(f"Combined window #{index + 1} @ {c.center:.3f} cm$^{{-1}}$ -- {' + '.join(names)}")
    # Legend outside the axes, on the right, since inside it hid the labels of the selected peaks.
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7)
    ax.margins(y=0.15)
    # Without this, matplotlib takes the common offset of about 4400 cm^-1 out of the tick labels
    # and prints it separately (e.g. ticks "-0.3 ... 0.2" plus a "+4.4e3" label in the corner).
    # This is correct but hard to read, so we show the real wavenumber on every tick instead.
    ax.ticklabel_format(useOffset=False, axis="x")

    # axis_label_space keeps room for the x-tick labels and the "Wavenumber..." axis label,
    # BEFORE the text below starts. Without it, the first line of text overlaps the tick
    # labels.
    axis_label_space = 0.12
    text_block_h = 0.028 * n_lines
    bottom_margin = axis_label_space + text_block_h
    fig.subplots_adjust(bottom=bottom_margin, left=0.08, right=0.78)

    pair_str = f"{c.worst_pair[0]}/{c.worst_pair[1]}: {c.worst_pair[2]:.4f} (req {c.worst_pair[3]:.4f})" if c.worst_pair else "-"

    # Vertical layout of the figure, from bottom (0) to top (1): [0, text_block_h] is the text
    # strip; [text_block_h, bottom_margin] is left for the x-tick labels and the
    # "Wavenumber..." axis label; and the axes start above, at bottom_margin. The text runs
    # from top to bottom within its own strip only.
    line_h = (text_block_h - 0.02) / n_lines
    y = text_block_h - 0.01

    def txt(x, text, color="black", bold=False):
        fig.text(x, y, text, ha="left", va="top", fontsize=8, color=color,
                 fontweight="bold" if bold else "normal")

    note = "o = selected peak: top of the curve (alpha and I/I0 = exp(-alpha*L_cm) taken there)"
    flagged = [n for n in names if not c.peak_is_window_max[n]]
    if flagged:
        note += ";  x = same species stronger elsewhere (" + ", ".join(
            f"{n}: {_why_not_max(c, n)}" for n in flagged) + ")"
    txt(0.06, note)
    y -= line_h

    # A small table, with one row per species and fixed columns. Everything is black, except
    # the name of the species (in the colour of its curve, to match the plot) and a value that
    # fails its criterion, in red. As a result, a glance shows WHICH parameter is the problem.
    cols = [0.06, 0.17, 0.28, 0.37, 0.46, 0.57, 0.66]
    for x, h in zip(cols, ["species", "peak (cm$^{-1}$)", "alpha (cm$^{-1}$)", "I/I0",
                           "T coeff (%/K)", "interf.", "main interferer"]):
        txt(x, h, bold=True)
    y -= line_h
    for n in names:
        tc = c.temperature_coeff.get(n)
        itf = c.interference.get(n)
        txt(cols[0], n, color=colors[n], bold=True)
        txt(cols[1], f"{c.peak_position[n]:.4f}")
        txt(cols[2], f"{c.peak_alpha[n]:.2e}")
        txt(cols[3], f"{c.transmission[n]:.3f}", color="black" if c.transmission_ok[n] else _RED,
            bold=not c.transmission_ok[n])
        txt(cols[4], f"{tc:+.3f}" if tc is not None else "-")
        bad_itf = itf is not None and itf > _INTERFERENCE_WARN
        txt(cols[5], _pct(itf) if itf is not None else "-", color=_RED if bad_itf else "black", bold=bad_itf)
        txt(cols[6], c.main_interferer.get(n) or "-")
        y -= line_h
    for p in c.extra_peaks:
        txt(cols[0], f"{p.species} (other)", color=colors[p.species])
        txt(cols[1], f"{p.position:.4f}")
        txt(cols[2], f"{p.alpha:.2e}")
        txt(cols[3], f"{p.transmission:.3f}")
        txt(cols[4], f"{p.temperature_coeff:+.3f}")
        bad_itf = p.interference > _INTERFERENCE_WARN
        txt(cols[5], _pct(p.interference), color=_RED if bad_itf else "black", bold=bad_itf)
        y -= line_h
    for pair, coeff in c.ratio_temperature_coeff.items():
        ok = c.ratio_temperature_ok.get(pair, True)
        txt(0.06, f"ratio {pair}: T coeff {coeff:+.3f} %/K  {_ratio_error_str(c, pair)}",
            color="black" if ok else _RED, bold=not ok)
        y -= line_h
    txt(0.06, f"lowest total I/I0 in the window (all species): {c.window_min_transmission:.3f} "
              f"at {c.window_min_position:.4f}")
    y -= line_h
    txt(0.06, f"tightest pair: {pair_str}")
    if c.background_limits:
        y -= line_h
        critical = c.background_limits[0].factor < _LIMIT_WARN_FACTOR
        txt(0.06, "watch: " + " | ".join(limit_str(b) for b in c.background_limits[:_TOP_LIMITS]),
            color=_RED if critical else "black", bold=critical)

    return fig


def save_combined_window_details(result: CombinedSearchResult, output_dir: str, **kwargs) -> list:
    """Save one PNG per window (plot_combined_window_detail) into output_dir."""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    paths = []
    for i in range(len(result.windows)):
        fig = plot_combined_window_detail(result, i, **kwargs)
        path = os.path.join(output_dir, f"combined_window_{i + 1:02d}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths
