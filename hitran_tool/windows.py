"""Search and ranking of the candidate spectral windows, in TWO STAGES (following the
workflow proposed by the supervisors), plus the diagnostics of each window.

  STAGE 1: a fast and coarse search of candidates, over the FULL search range.
    In this stage, we only use the POSITIONS of the lines and a cheap estimate of their
    intensity (line strength S(T) times number density, without any line shape). We
    never compute the expensive Voigt spectrum. This is what makes it fast enough to
    scan a wide range (thousands of cm^-1), since no HAPI absorptionCoefficient_* call
    happens in this stage.

  STAGE 2: we refine, but only on the few candidates that stage 1 keeps.
    NOW, we compute the real absorption spectrum (Doppler and collisional broadening,
    exact HAPI Voigt profile), but only over the narrow window of each candidate
    (delta_sigma, for example 0.3-0.55 cm^-1, the current-scan range of a DFB laser).
    This is cheap precisely because the range is tiny. Then, we take the peak of each
    target (the top of its real curve), convert it to a transmission
    exp(-alpha * L_cm) at the real, fixed path length of the instrument, and flag
    whether it falls in the acceptable range.

  FILTERS AND DIAGNOSTICS: we go down the ranked list until max_windows windows pass.
    First, we add the interferers (interference.py) and, by default, filter on the
    interference of each target. Then, an optional filter on the TOTAL transmission
    across the window (saturation). Finally, the diagnostics: the temperature
    sensitivity (temperature.py, reported only), the other lines of the targets in the
    window that also fit the absorption range, and how far each background gas can rise
    before the window fails the interference limit.

Doing it the other way around, i.e. computing the full spectra over the whole search
range before even looking for candidates, is what made the first, single-stage version
of this function slow (tens of seconds to minutes). Indeed, HAPI's Python loop over the
lines pays for every line in the range, however little of that range is a plausible
answer.

In addition, the selected lines of every PAIR of targets must be at least
n_separation * max(FWHM) apart; otherwise, their signals cannot be attributed to one gas.
Isotopologues are separate targets (TargetSpecies.iso_id), so for example CH4 and
(13C)H4 are checked against each other like any two gases.

See the docstring of find_combined_windows() for the full algorithm.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from math import exp, inf, log, log10

import numpy as np

from .broadening import doppler_fwhm, lorentz_fwhm, voigt_fwhm, voigt_peak_height
from .interference import (background_limits, compute_interference, ensure_interferer_lines, interferer_list,
                           target_molecules)
from .lines import ensure_lines, line_arrays
from .spectrum import absorption_coefficient, number_density, optical_depth, window_grid
from .species import molecule_id, natural_abundance, species_label
from .temperature import alpha_vs_temperature, coefficient, temperature_dependence

# Stage 2 gives HAPI a narrow window that is already selected. Therefore, this value only keeps
# the lines that are numerically zero out of its sum; it does not decide which lines count
# (that is SearchConfig.proxy_cutoff).
_HAPI_INTENSITY_FLOOR = 1e-30

# We flag the spectrum of a species (CombinedWindowResult.peak_is_window_max = False) when
# something else in the window reaches more than this factor times its selected peak. This can
# be the wing of a strong line just outside the window (maximum at the edge of the window), or a
# taller top inside it that could not be used (because it would break the separation check). In
# addition, it is the threshold above which we switch to that taller top at all.
_WINDOW_MAX_TOLERANCE = 1.05


@dataclass
class TargetSpecies:
    name: str  # HITRAN molecule name, e.g. 'CH4'
    mole_fraction: float  # 0-1, that of the WHOLE molecule (all isotopologues); use ppm_to_fraction() etc.
    iso_id: int = 1  # HITRAN isotopologue number: 1 = principal, e.g. CH4 iso 2 = (13C)H4
    abundance: float | None = None  # share of the molecule for this isotopologue; None = natural
    # (HITRAN) abundance. Therefore, set it only to simulate a non-natural isotopic composition.

    @property
    def label(self) -> str:
        """Key used in every result dict: 'CH4' for iso 1, and the HITRAN formula otherwise."""
        return species_label(self.name, self.iso_id)


@dataclass
class SearchConfig:
    sigma_min: float  # cm^-1
    sigma_max: float  # cm^-1
    L_cm: float  # KNOWN, fixed path length of the real instrument (cm), which we do not optimise
    delta_sigma: float = 0.35  # window width, cm^-1. It is a real hardware constraint (for example,
    # the current-tuning range of a DFB laser is typically about 0.3-0.55 cm^-1), so we NEVER derive it
    T: float = 296.0  # K
    P: float = 1.0  # atm
    # A line counts as "strong" (it proposes a candidate) if its ESTIMATED intensity
    # (sw * n_total(P,T) * mole_fraction, the same quantity as the stage-1 estimate, see the
    # docstring of find_combined_windows) is at least proxy_cutoff. We filter on this estimate
    # rather than on the raw HITRAN sw, because it puts every species on the same physical
    # footing, whatever its concentration. Indeed, a raw-sw cutoff is not comparable between a
    # 1 ppm trace gas and 30 % of H2O (a "weak" H2O line still absorbs more than a "strong" N2O
    # one). On the other hand, comparing each line with the strongest line of the SAME species
    # elsewhere in the range does not work either. Indeed, CH4 and N2O have much stronger
    # fundamental bands elsewhere in 2000-9000 cm^-1 than in a combination-band region such as
    # 2270 or 2570 nm. As a result, such a region looked artificially weak by comparison, and it
    # disappeared from the results.
    proxy_cutoff: float = 1e-12  # cm^-2, the same unit as the stage-1 estimate
    n_separation: float = 3.0  # required gap between targets = n_separation * max(FWHM); we reject closer ones
    # Acceptable range of I/I0 = exp(-alpha*L_cm). Below transmission_min, the absorption is too
    # strong (saturated); above transmission_max, it is too weak to be measured. Note that I/I0
    # is HIGH for a weak absorption and LOW for a strong one. Therefore, aiming at e.g. 5-20 % of
    # absorption means I/I0 in [0.80, 0.95] (= 1-0.20, 1-0.05), and NOT [0.05, 0.20].
    transmission_min: float = 0.80
    transmission_max: float = 0.95
    # It sets CombinedWindowResult.transmission_ok and the ranking, but it does not filter.
    # We can also derive the weak end of the range from the noise, instead of a fixed %. Indeed,
    # with a signal-to-noise ratio of the spectrum (typically about 1000), an absorption A is
    # seen with an SNR of A * spectrum_snr. Therefore, if spectrum_snr is set, the weakest
    # acceptable absorption is snr_min / spectrum_snr, the same rule for every species, and it
    # REPLACES transmission_max (= 1 - snr_min / spectrum_snr, e.g. 1000 and 10 -> 1 % -> 0.99).
    spectrum_snr: float | None = None
    snr_min: float = 10.0
    # Saturation filter: the TOTAL transmission that the detector sees, anywhere across the
    # scanned window (all targets and all interferers summed), must stay at or above this
    # value. By default, it is 0, i.e. off. Indeed, a strong absorption is visible on the
    # spectrum anyway, and how much it matters depends on the technique (baseline). In any
    # case, we always report the value (CombinedWindowResult.window_min_transmission).
    window_transmission_min: float = 0.0
    # How the interference enters the selection (in any case, we always report it):
    #   'filter'   -- (default) we drop the windows where the interference of any target exceeds
    #                 interference_max, using the full interference (background CSV included,
    #                 i.e. the reported value);
    #   'none'     -- not at all (rank = species in the transmission range, then distance to it);
    #   'tiebreak' -- rank = species in the transmission range, then the LOWEST worst interference;
    #   'score'    -- one score, without "species in range" first: distance to the range (in
    #                 decades, see _range_penalty) + interference_weight * log10(1 + worst /
    #                 interference_max). As a result, interference_max costs about 0.3 decade,
    #                 i.e. as much as being a factor 2 away from the range.
    # However, 'tiebreak' and 'score' need the interference of EVERY stage-2 candidate. Therefore,
    # they only use the other targets and the isotopologues of the targets (not the background
    # CSV, which makes it about 10 times cheaper).
    rank_by_interference: str = "filter"
    # Which line or peak represents each gas in a window. With True (default), we take the one
    # whose absorption is CLOSEST TO THE TARGET RANGE (the strongest one among equally good ones).
    # Indeed, at high concentration, the strongest line saturates while weaker ones are usable.
    # With False, we always take the strongest line, and a taller top whenever there is one (the
    # behaviour of the first version, made for trace gases).
    pick_lines_for_range: bool = True
    interference_max: float = 0.05
    interference_weight: float = 1.0
    max_windows: int = 10
    max_stage1_candidates: int = 200  # how many stage-1 candidates get the expensive stage-2 treatment, at most
    # Step of the spectral grid in stage 2 (cm^-1). We refine the top of each peak BETWEEN grid
    # points (parabola through log(alpha), see _refine_top), so the step mostly shapes the
    # plotted curves. However, keep it well below the narrowest FWHM (about 0.008 cm^-1 at
    # 30 mbar), so that the 3 points around a top stay on the peak and the measured widths
    # stay accurate.
    wavenumber_step: float = 0.002
    # Temperature sweep (temperature.py): alpha at T, T+dT, ..., T+steps*dT, at constant P.
    temperature_step_K: float = 1.0
    temperature_steps: int = 5
    # Isotope ratios: we flag them when |T coefficient of the ratio| * temperature_stability_K >
    # ratio_precision. Indeed, a measurement cell is easily stabilised to about 0.1-0.2 K, and to
    # about 0.01 K with effort, while isotope ratios typically need about 1 permil.
    temperature_stability_K: float = 0.1
    ratio_precision: float = 1e-3


@dataclass
class ExtraPeak:
    """Another top of the curve of a target in the window, whose absorption is also inside the
    target range, but which is not the one the window was picked for. We list it with its
    temperature dependence (for example, for an isotope ratio measured on two lines of one
    species)."""
    species: str  # TargetSpecies.label
    position: float  # cm^-1, top of the curve (_refine_top)
    alpha: float  # cm^-1
    transmission: float  # exp(-alpha * L_cm)
    interference: float  # alpha of every other species there / its own, as in CombinedWindowResult
    temperature_coeff: float  # %/K, with the same definition as CombinedWindowResult.temperature_coeff


@dataclass
class CombinedWindowResult:
    """One window in which EVERY target has a line that can be measured and told apart from
    the others, for a single instrument setting that sees several gases at once. Every dict
    uses TargetSpecies.label as key."""
    center: float
    lo: float
    hi: float
    peak_position: dict  # {species: position of its SELECTED peak, i.e. the top of its curve in the
    # window (see step 7 of find_combined_windows), cm^-1}
    peak_alpha: dict  # {species: alpha at that top, cm^-1, from the real Voigt spectrum (stage 2)}
    fwhm: dict  # {species: width of that peak at half height, measured on the curve, cm^-1}
    worst_pair: tuple | None  # (name_a, name_b, separation, required), the tightest pair; None if we
    # searched only one target (no pair to check). It is only a diagnostic: every window here
    # already passed the separation check, so it is not a pass/fail flag.
    tau: dict  # {species: optical depth -ln(I/I0) = peak_alpha * L_cm, at the real L of the instrument}
    transmission: dict  # {species: I/I0 = exp(-tau)}
    transmission_ok: dict  # {species: True if transmission_min <= transmission <= transmission_max}
    window_max_alpha: dict  # {species: max of its alpha anywhere in the window}
    window_max_position: dict  # {species: where that max is}
    peak_is_window_max: dict  # {species: False if something else in the window is clearly stronger
    # than the selected peak, see _WINDOW_MAX_TOLERANCE}
    peak_note: dict = field(default_factory=dict)  # {species: why it is not the maximum of the window,
    # or None: 'edge' (wing of a line outside the window), 'range' (a taller top inside absorbs
    # outside the target range, so we kept a better-suited one), 'separation' (a better top inside
    # would be too close to another target), 'width' (its width cannot be measured in this window)}
    window_min_transmission: float = 1.0  # lowest TOTAL I/I0 (all species) across the window
    window_min_position: float = 0.0  # where it is, cm^-1
    score: float = 0.0  # weakest peak_alpha among the species. It is only a diagnostic, and NOT the
    # ranking key: we rank the windows with _rank_key() (species in the transmission range first,
    # then the distance to the range), and not by the raw strength of the peaks alone.
    # --- diagnostics, filled for the final windows only (never used for the ranking) ---
    interferers: list = field(default_factory=list)  # [InterfererResult], strongest first
    interference: dict = field(default_factory=dict)  # {species: sum of the alpha of every OTHER species
    # (interferers AND the other targets) at its peak / its own alpha there}
    main_interferer: dict = field(default_factory=dict)  # {species: largest contributor there, or None}
    temperature_coeff: dict = field(default_factory=dict)  # {species: d(alpha)/alpha/dT, %/K}
    temperature_sweep: dict = field(default_factory=dict)  # {species: [(T, alpha), ...]}
    ratio_temperature_coeff: dict = field(default_factory=dict)  # {'a/b': %/K} for the pairs of isotopologues
    ratio_temperature_error: dict = field(default_factory=dict)  # {'a/b': relative error on the ratio for
    # +-temperature_stability_K, e.g. 3.2e-4 = 0.32 permil}
    ratio_temperature_ok: dict = field(default_factory=dict)  # {'a/b': error <= ratio_precision}
    rank_interference: dict = field(default_factory=dict)  # {species: interference ratio used for the
    # RANKING, from the other targets and the isotopologues of the targets only; empty unless
    # rank_by_interference is 'tiebreak' or 'score'}
    extra_peaks: list = field(default_factory=list)  # [ExtraPeak], strongest first
    background_limits: list = field(default_factory=list)  # [interference.BackgroundLimit], the most
    # critical first; empty without a background list


@dataclass
class CombinedSearchResult:
    """Return value of find_combined_windows(): the ranked windows and, for the plots, the OWN
    narrow stage-2 spectra of each window. Indeed, every window has its own tiny [lo, hi]
    range, computed independently. `window_spectra[i]` is {target_label: (nu_grid, alpha)} and
    `interferer_spectra[i]` is {interferer_label: (nu_grid, alpha)}, both matching `windows[i]`."""
    windows: list
    window_spectra: list
    interferer_spectra: list = field(default_factory=list)
    n_rejected_saturated: int = 0  # ranked candidates dropped by the window_transmission_min filter
    n_rejected_interference: int = 0  # ranked candidates dropped by the interference filter
    transmission_range: tuple = (None, None)  # the [min, max] range of I/I0 that was actually used
    ratio_precision: float | None = None  # to flag ratio_temperature_error in the reports
    interference_max: float | None = None  # the limit against which we compute background_limits


def _separation(peak_positions: dict, fwhm: dict, n_separation: float) -> tuple:
    """(are all the pairs separated?, tightest pair (a, b, separation, required) or None)."""
    names = list(peak_positions)
    ok, worst_pair, worst_margin = True, None, float("inf")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            sep = abs(peak_positions[a] - peak_positions[b])
            required = n_separation * max(fwhm[a], fwhm[b])
            if sep < required:
                ok = False
            if sep - required < worst_margin:
                worst_margin, worst_pair = sep - required, (a, b, sep, required)
    return ok, worst_pair


def _separation_of(peaks: dict, n_separation: float) -> tuple:
    """_separation() for {species: (position, top, width)}."""
    return _separation({n: v[0] for n, v in peaks.items()}, {n: v[2] for n, v in peaks.items()}, n_separation)


def _climb(alpha: np.ndarray, k: int) -> int:
    """From the grid index k, we walk uphill to the nearest local maximum of alpha."""
    while True:
        if k > 0 and alpha[k - 1] > alpha[k]:
            k -= 1
        elif k < len(alpha) - 1 and alpha[k + 1] > alpha[k]:
            k += 1
        else:
            return k


def _refine_top(grid: np.ndarray, alpha: np.ndarray, k: int) -> tuple:
    """(position, alpha) of the TRUE top of the bump whose highest grid point is k.

    The grid only samples the curve every wavenumber_step, so its highest point can sit
    beside the real top (a few % too low for a line about 0.008 cm^-1 wide). Therefore, we
    fit a parabola through log(alpha) at the 3 grid points around k, which gives the top
    between them. This is exact for a Gaussian (Doppler) line, which is what lines are at
    30 mbar, and close for a Voigt line. It also works the same way for a blend of two
    lines, since it is then the top of the summed curve."""
    if k == 0 or k == len(grid) - 1 or np.any(alpha[k - 1:k + 2] <= 0):
        return float(grid[k]), float(alpha[k])
    x = grid[k - 1:k + 2] - grid[k]
    a2, a1, a0 = np.polyfit(x, np.log(alpha[k - 1:k + 2]), 2)
    if a2 >= 0:
        return float(grid[k]), float(alpha[k])
    dx = float(np.clip(-a1 / (2 * a2), x[0], x[2]))
    return float(grid[k] + dx), float(np.exp(a0 + a1 * dx + a2 * dx * dx))


def _measured_fwhm(grid: np.ndarray, alpha: np.ndarray, k: int, top: float) -> float | None:
    """Full width at half `top` of the bump at grid index k, measured on the curve itself. In
    this way, a blend gets the width of the whole bump, and not that of one of its lines. We
    return None if the curve does not drop to half before the edge of the window, or before it
    climbs into a taller neighbour, since the width cannot be measured in this window then."""
    half = top / 2

    def crossing(step):
        i = k
        while 0 <= i + step < len(alpha):
            if alpha[i + step] > top:
                return None
            if alpha[i + step] <= half:  # the half height is crossed between i and i+step
                x0, x1, y0, y1 = grid[i], grid[i + step], alpha[i], alpha[i + step]
                return float(x0 + (half - y0) * (x1 - x0) / (y1 - y0))
            i += step
        return None

    left, right = crossing(-1), crossing(+1)
    return None if left is None or right is None else right - left


def _extra_peaks(c: CombinedWindowResult, grid: np.ndarray, alphas: dict, targets: list, config) -> list:
    """Every top of the curve of a target inside the window, other than its selected peak,
    whose absorption is inside [transmission_min, transmission_max] (see ExtraPeak).
    alphas: {label: alpha on grid} of the targets AND of the interferers."""
    out = []
    for t in targets:
        alpha = alphas[t.label]
        k_sel = _climb(alpha, int(np.argmin(np.abs(grid - c.peak_position[t.label]))))
        tops = np.nonzero((alpha[1:-1] > alpha[:-2]) & (alpha[1:-1] >= alpha[2:]))[0] + 1
        for i in tops:
            if i == k_sel:
                continue
            pos, top = _refine_top(grid, alpha, int(i))
            transmission = exp(-optical_depth(top, config.L_cm))
            if not config.transmission_min <= transmission <= config.transmission_max:
                continue
            others = sum(float(np.interp(pos, grid, a)) for label, a in alphas.items() if label != t.label)
            out.append(ExtraPeak(t.label, pos, top, transmission, others / top,
                                 coefficient(alpha_vs_temperature(t, pos, config, steps=1))))
    out.sort(key=lambda p: p.alpha, reverse=True)
    return out


def _target_spectra(species: dict, grid: np.ndarray, config) -> dict:
    out = {}
    for name, d in species.items():
        t = d["target"]
        out[name] = absorption_coefficient(d["table"], d["m_id"], t.iso_id, t.mole_fraction, grid,
                                           config.T, config.P, _HAPI_INTENSITY_FLOOR, t.abundance)
    return out


def _range_penalty(tau: float, tmin: float, tmax: float) -> float:
    """0 if the optical depth tau = -ln(I/I0) = alpha*L is inside the transmission range
    [tmin, tmax]; otherwise, by how many DECADES of absorption it is off.

    We measure it on tau (proportional to alpha), and not on I/I0. In this way, being 10 times
    too weak and 10 times too strong both cost exactly 1. On the contrary, on log(I/I0), as in
    the first version, a weak absorption hardly moves I/I0 away from 1 (10 times too weak cost
    0.02, and 10 times too strong 0.87), so windows that were too weak were almost never
    penalised. In addition, we take tau itself (CombinedWindowResult.tau) and not the
    transmission, because exp(-tau) rounds to exactly 1.0 for a tiny tau, which would come
    back as tau = 0. Finally, tmin = 0 and tmax = 1 mean "no strong limit" and "no weak
    limit"."""
    tau_hi = -log(tmin) if tmin > 0 else inf  # the strongest acceptable absorption
    tau_lo = -log(tmax) if tmax < 1 else 0.0  # the weakest acceptable absorption
    if tau > tau_hi:
        return log10(tau / tau_hi)
    if tau < tau_lo:
        return log10(tau_lo / max(tau, 1e-300))
    return 0.0


def _range_penalty_array(tau: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    """_range_penalty() on an array of tau."""
    tau_hi = -log(tmin) if tmin > 0 else inf
    tau_lo = -log(tmax) if tmax < 1 else 0.0
    tau = np.maximum(np.asarray(tau, dtype=float), 1e-300)
    out = np.zeros_like(tau)
    strong, weak = tau > tau_hi, tau < tau_lo
    out[strong] = np.log10(tau[strong] / tau_hi)
    out[weak] = np.log10(tau_lo / tau[weak])
    return out


def _interference_term(c: CombinedWindowResult, config) -> float:
    """log10(1 + worst interference / interference_max): 0 for a clean window, about 0.3 at
    interference_max, and 1 at 9 times it. This is the same scale in 'decades' as
    _range_penalty. Therefore, with interference_weight=1, interference_max costs as much as
    absorbing 2 times too much or too little."""
    worst = max(c.rank_interference.values(), default=0.0)
    return log10(1 + worst / config.interference_max)


def _rank_key_for(config):
    """The ranking key for config.rank_by_interference (see SearchConfig)."""
    tmin, tmax = config.transmission_min, config.transmission_max
    mode = config.rank_by_interference
    if mode in ("none", "filter"):
        return lambda c: _rank_key(c, tmin, tmax)
    if mode == "tiebreak":
        return lambda c: (sum(c.transmission_ok.values()), -max(c.rank_interference.values(), default=0.0))
    if mode == "score":
        if config.interference_max <= 0:
            raise ValueError("rank_by_interference='score' needs interference_max > 0 (it's the scale)")
        return lambda c: -(sum(_range_penalty(t, tmin, tmax) for t in c.tau.values())
                           + config.interference_weight * _interference_term(c, config))
    raise ValueError(f"rank_by_interference must be none/filter/tiebreak/score, not {mode!r}")


def _rank_key(c: CombinedWindowResult, tmin: float, tmax: float) -> tuple:
    """Final ranking of stage 2. First comes how many species fall in the acceptable
    transmission range: a window good for 3/3 gases beats one good for 1/3, even if that one
    has a stronger raw peak. Then, the total distance to the range of the species that are
    still outside it breaks the ties. In other words, the raw strength of the peaks (the only
    criterion of the first version) no longer drives the ranking on its own."""
    n_ok = sum(c.transmission_ok.values())
    penalty = sum(_range_penalty(t, tmin, tmax) for t in c.tau.values())
    return (n_ok, -penalty)


def find_combined_windows(targets: list, config: SearchConfig,
                          background: dict | None = None) -> CombinedSearchResult:
    """Find the windows in which EVERY target has a line that can be measured and told apart
    from the others, for a single instrument setting that measures several gases at once, in
    one scan. This is the actual case of the project: one measurement, in which every target
    gas is visible.

    targets: list of TargetSpecies. Two isotopologues of one molecule are two targets (same
      name, different iso_id).
    background: {molecule: mole_fraction} of the background gases to check as interferers
      (for example species.load_background(species.ATM_STANDARD_CSV)); with None, we skip this
      check. In any case, we always check the minor isotopologues of the targets.

    STAGE 1 (cheap, over the whole range):
      0. First, we load the lines of each target (only its own isotopologue: positions,
         intensity S(T) corrected for the temperature, broadening parameters), without
         computing any spectrum yet.
      1. Then, we estimate the intensity of each line as S(T) * n_total(P,T) * mole_fraction
         (times abundance / natural_abundance if a non-natural abundance is set). Its unit
         is cm^-2, and NOT the cm^-1 of alpha. Indeed, it skips the line shape on purpose
         (no width, no Voigt), so that it is cheap to compute for every line. We only use it
         to RANK the candidates against each other, in the same way for every species, and
         we never report it as a physical alpha.
      2. The centres of the candidates are the positions of the strong lines of every target.
      3. For each candidate, we check whether EVERY species has a strong line within
         delta_sigma of it. If not, we reject it. Otherwise, we take for each species the
         line that represents it: the one whose estimated absorption is closest to the range
         (pick_lines_for_range), or the strongest one. Stage 2 then takes the top of the real
         curve around it (step 7).
      4. Next, we check the separation of every pair (at least n_separation * max(FWHM),
         with the FWHM from the cheap analytic formula of broadening.py, still without any
         spectrum). We reject the candidate if any pair fails.
      5. Finally, we sort the candidates by their stage-1 score (first the fit of their
         lines to the range, if pick_lines_for_range, then the weakest estimated intensity
         among the species). We remove the centres closer than delta_sigma to one already
         kept, and we keep at most max_stage1_candidates.

    STAGE 2 (expensive, but now on a handful of narrow windows):
      6. For each remaining candidate, we compute the REAL absorption spectrum of each
         species (exact HAPI Voigt profile, real Doppler and collisional widths), but ONLY
         over its own range [center - delta_sigma/2, center + delta_sigma/2].
      7. The SELECTED PEAK of each species is the top of its real curve, located between
         grid points (_refine_top), with its width at half height measured on the curve
         (_measured_fwhm). It is not a HITRAN line position, since for two overlapping
         lines the top lies between them. We start from the bump that holds its stage-1
         line, and we switch to a better top elsewhere inside the window if the separation
         check (done again with the measured widths) still passes. A maximum at the edge of
         the window is the wing of a line outside it: we never select it, and only flag it
         (peak_is_window_max). Then, tau = peak_alpha * L_cm and transmission = exp(-tau),
         and we set transmission_ok against [transmission_min, transmission_max].
      8. We drop the candidates whose weakest peak is negligible next to the best one found
         (< 0.1 %). If config.rank_by_interference is 'tiebreak' or 'score', we compute the
         interference of every candidate (other targets and isotopologues of the targets)
         and rank on it as configured. Otherwise, we rank with _rank_key: first by how many
         species fall inside [transmission_min, transmission_max], and then by the total
         distance (in decades) to the range of the species that are still outside it.

    FILTERS AND DIAGNOSTICS (we go down the ranked list until max_windows pass):
      9. Interferers: see interference.py. With rank_by_interference='filter' (default), we
         reject the window if the interference of any target exceeds interference_max.
     10. Total transmission across the window (targets and interferers): we reject the
         window if it drops below window_transmission_min anywhere (off by default, but
         always reported).
     11. Temperature sensitivity (%/K for each species and for each ratio of isotopologues,
         flagged against temperature_stability_K and ratio_precision): see temperature.py.
     12. Extra peaks: every OTHER top of the curve of a target in the window whose
         absorption is also inside the range, with its own interference and temperature
         coefficient (ExtraPeak). We only list them: the selected peaks above are still the
         ones on which the window is checked and ranked.
     13. Background limits: for each background gas, the mole fraction above which the
         interference on some target would exceed interference_max
         (interference.background_limits). We only report them.

    Returns a CombinedSearchResult: .windows is the ranked list of CombinedWindowResult (the
    best first, at most max_windows), together with the spectra of each window for the plots.
    """
    if config.spectrum_snr is not None:  # the noise sets the weak end of the range
        if not 0 < config.snr_min < config.spectrum_snr:
            raise ValueError("need 0 < snr_min < spectrum_snr")
        config = dataclasses.replace(config, transmission_max=1 - config.snr_min / config.spectrum_snr)

    # We check the inputs right away, since these errors used to appear only after stage 2
    # (after minutes).
    labels = [t.label for t in targets]
    if len(set(labels)) != len(labels):
        raise ValueError(f"the same target is listed twice: {labels}")
    target_molecules(targets)  # the isotopologues of one molecule must share its mole fraction
    rank_key = _rank_key_for(config)  # unknown rank_by_interference or wrong interference_max

    delta_sigma = config.delta_sigma
    n_total = number_density(config.P, config.T)

    # ============================== STAGE 1 ==============================
    species = {}
    for t in targets:
        table = ensure_lines(t.name, config.sigma_min, config.sigma_max)
        lines_ = line_arrays(table, config.sigma_min, config.sigma_max, config.T, iso_id=t.iso_id)
        m_id = molecule_id(t.name)
        abundance_scale = 1.0 if t.abundance is None else t.abundance / natural_abundance(t.name, t.iso_id)
        # Estimated intensity: S(T) * N_species, without line shape (see the module docstring).
        proxy = lines_["sw"] * (n_total * t.mole_fraction * abundance_scale)
        strong = proxy >= config.proxy_cutoff
        # The width and the ESTIMATED peak absorption of every line (still without spectrum):
        # intensity x number density x peak of its own Voigt profile x L. We use them to pick, in
        # each window, the line whose absorption best fits the target range
        # (SearchConfig.pick_lines_for_range).
        f_d = doppler_fwhm(lines_["nu"], m_id, t.iso_id, config.T)
        f_l = lorentz_fwhm(lines_["gamma_air"], lines_["gamma_self"], lines_["n_air"],
                           config.T, config.P, t.mole_fraction)
        line_fwhm = voigt_fwhm(f_l, f_d)
        tau_est = proxy * voigt_peak_height(f_l, f_d) * config.L_cm
        line_penalty = _range_penalty_array(tau_est, config.transmission_min, config.transmission_max)
        # Indices of the strong lines, sorted by position, computed only once. In this way, the
        # loop over the candidates below finds the lines of each window with a binary search,
        # instead of going through every line of every species for every candidate (which took
        # most of the time).
        idx_strong = np.nonzero(strong)[0]
        idx_strong = idx_strong[np.argsort(lines_["nu"][idx_strong], kind="stable")]
        species[t.label] = dict(target=t, table=table, m_id=m_id, lines=lines_, strong=strong, proxy=proxy,
                                idx_strong=idx_strong, nu_strong=lines_["nu"][idx_strong],
                                line_fwhm=line_fwhm, line_penalty=line_penalty)

    all_centers = np.sort(np.concatenate(
        [d["lines"]["nu"][d["strong"]] for d in species.values() if np.any(d["strong"])]
    ))

    stage1 = []
    for center in all_centers:
        lo, hi = center - delta_sigma / 2, center + delta_sigma / 2

        peak_positions, fwhm, proxy_val, penalty_val = {}, {}, {}, {}
        complete = True
        for name, d in species.items():
            a = np.searchsorted(d["nu_strong"], lo, side="left")  # the same inclusive bounds [lo, hi] as before
            b = np.searchsorted(d["nu_strong"], hi, side="right")
            if a >= b:
                complete = False
                break
            candidates_here = d["idx_strong"][a:b]
            if config.pick_lines_for_range:  # the best fit to the range first, then the strongest
                order = np.lexsort((-d["proxy"][candidates_here], d["line_penalty"][candidates_here]))
                k = candidates_here[int(order[0])]
            else:
                k = candidates_here[int(np.argmax(d["proxy"][candidates_here]))]
            nu0 = float(d["lines"]["nu"][k])
            # Centre shifted by the pressure, since this is where the line actually peaks (the
            # same shift as HAPI applies in stage 2): about 1e-4 cm^-1 at 30 mbar, and up to about
            # 1e-2 at 1 atm.
            peak_positions[name] = nu0 + float(d["lines"]["delta_air"][k]) * config.P
            proxy_val[name] = float(d["proxy"][k])
            penalty_val[name] = float(d["line_penalty"][k])
            fwhm[name] = float(d["line_fwhm"][k])
        if not complete:
            continue

        separation_ok, worst_pair = _separation(peak_positions, fwhm, config.n_separation)
        if not separation_ok:
            continue

        # Higher is better. With pick_lines_for_range, the windows whose (estimated) lines fit
        # the range come first, and then the strongest weakest line; otherwise, only the
        # strength counts.
        weakest = min(proxy_val.values())
        stage1_score = (-sum(penalty_val.values()), weakest) if config.pick_lines_for_range else (weakest,)
        stage1.append((stage1_score, float(center), lo, hi, peak_positions, fwhm, worst_pair))

    stage1.sort(key=lambda c: c[0], reverse=True)

    stage1_selected = []
    for c in stage1:
        center = c[1]
        if any(abs(center - s[1]) < delta_sigma for s in stage1_selected):
            continue
        stage1_selected.append(c)
        if len(stage1_selected) >= config.max_stage1_candidates:
            break

    # ============================== STAGE 2 ==============================
    candidates = []
    for _, center, lo, hi, peak_positions, fwhm, worst_pair in stage1_selected:
        grid = window_grid(lo, hi, config.wavenumber_step, peak_positions.values())
        alphas = _target_spectra(species, grid, config)

        # We represent each species by the TOP OF ITS CURVE, and not by a HITRAN line position.
        # For an isolated line, it is the same point. However, when two of its lines overlap (a
        # blend), the top lies between them, where no listed line sits. For each species, we
        # consider:
        #   - 'own':  the top of the bump that holds its stage-1 line (always tried first);
        #   - better tops elsewhere inside the window (closer to the range, or taller).
        # A maximum at the first or last point of the grid is not a top, but the wing of a line
        # outside the window. Therefore, we never use it as the point of a species (the
        # interference and saturation filters below deal with it).
        own, best = {}, {}  # best[name]: tops better than own, the best first
        for name, alpha in alphas.items():
            start = int(np.argmin(np.abs(grid - peak_positions[name])))
            k_own = _climb(alpha, start)
            if 0 < k_own < len(grid) - 1:
                pos, top = _refine_top(grid, alpha, k_own)
                width = _measured_fwhm(grid, alpha, k_own, top) or fwhm[name]
                own[name] = (pos, top, width)
            else:  # the stage-1 line is only a shoulder on a slope, so we read the curve right there
                own[name] = (peak_positions[name], float(alpha[start]), fwhm[name])
            options = []
            if config.pick_lines_for_range:
                # every top of its curve inside the window, judged as in the ranking: the
                # closest to the absorption range first, then the tallest
                own_key = (_range_penalty(own[name][1] * config.L_cm, config.transmission_min,
                                          config.transmission_max), -own[name][1])
                tops = np.nonzero((alpha[1:-1] > alpha[:-2]) & (alpha[1:-1] >= alpha[2:]))[0] + 1
                for i in tops:
                    if i == k_own:
                        continue
                    pos, top = _refine_top(grid, alpha, int(i))
                    key = (_range_penalty(top * config.L_cm, config.transmission_min,
                                          config.transmission_max), -top)
                    better = key[0] < own_key[0] or (key[0] == own_key[0]
                                                     and top > _WINDOW_MAX_TOLERANCE * own[name][1])
                    width = _measured_fwhm(grid, alpha, int(i), top) if better else None
                    if width is not None:
                        options.append((key, (pos, top, width)))
                options.sort(key=lambda o: o[0])
            else:
                k = int(np.argmax(alpha))
                if 0 < k < len(grid) - 1 and alpha[k] > _WINDOW_MAX_TOLERANCE * own[name][1]:
                    pos, top = _refine_top(grid, alpha, k)
                    width = _measured_fwhm(grid, alpha, k, top)
                    if width is not None:
                        options.append((None, (pos, top, width)))
            if options:
                best[name] = [o for _, o in options]

        chosen = dict(own)
        sep_ok, worst_pair = _separation_of(chosen, config.n_separation)
        if not sep_ok:  # the measured widths can be larger than the single-line estimate of stage 1
            continue
        for name, alts in best.items():  # we take the best other top that keeps the separation
            for alt in alts:
                trial = dict(chosen, **{name: alt})
                ok_t, worst_t = _separation_of(trial, config.n_separation)
                if ok_t:
                    chosen, worst_pair = trial, worst_t
                    break

        peak_note = {}
        for name, alpha in alphas.items():
            k = int(np.argmax(alpha))
            if alpha[k] <= _WINDOW_MAX_TOLERANCE * chosen[name][1]:
                peak_note[name] = None
            elif k in (0, len(grid) - 1):
                peak_note[name] = "edge"
            elif config.pick_lines_for_range and (
                    _range_penalty(alpha[k] * config.L_cm, config.transmission_min, config.transmission_max)
                    > _range_penalty(chosen[name][1] * config.L_cm, config.transmission_min,
                                     config.transmission_max)):
                peak_note[name] = "range"
            else:
                peak_note[name] = "separation" if name in best else "width"

        peak_positions = {n: v[0] for n, v in chosen.items()}
        fwhm = {n: v[2] for n, v in chosen.items()}
        peak_alpha, window_max_alpha, window_max_position = {}, {}, {}
        window_spectrum = {}
        ok = True
        for name, alpha in alphas.items():
            if chosen[name][1] <= 0:
                ok = False
                break
            k = int(np.argmax(alpha))
            peak_alpha[name] = chosen[name][1]
            window_max_alpha[name] = float(alpha[k])
            window_max_position[name] = float(grid[k])
            window_spectrum[name] = (grid, alpha)
        if not ok:
            continue

        tau = {name: optical_depth(p, config.L_cm) for name, p in peak_alpha.items()}
        transmission = {name: exp(-t) for name, t in tau.items()}
        transmission_ok = {
            name: config.transmission_min <= tr <= config.transmission_max
            for name, tr in transmission.items()
        }

        result = CombinedWindowResult(
            center=center, lo=lo, hi=hi,
            peak_position=peak_positions, peak_alpha=peak_alpha, fwhm=fwhm,
            worst_pair=worst_pair,
            tau=tau, transmission=transmission, transmission_ok=transmission_ok,
            window_max_alpha=window_max_alpha, window_max_position=window_max_position,
            peak_is_window_max={n: peak_note[n] is None for n in peak_alpha},
            peak_note=peak_note,
            score=min(peak_alpha.values()),
        )
        candidates.append((result, window_spectrum))

    if candidates:
        # We judge "negligible" against the best USABLE window. Indeed, with lines picked by
        # their fit to the range, a window with peaks above the range (saturated, for example in
        # pure water) would otherwise set the bar, and drop every window that actually fits it.
        usable = [c for c, _ in candidates
                  if not config.pick_lines_for_range or min(c.transmission.values()) >= config.transmission_min]
        best_weakest = max(c.score for c in usable or [c for c, _ in candidates])
        candidates = [(c, spec) for c, spec in candidates if c.score >= 1e-3 * best_weakest]

    if config.rank_by_interference in ("tiebreak", "score"):
        # We compute the interference of EVERY candidate, so that we can rank on it, but only
        # from the other targets and the isotopologues of the targets (see
        # SearchConfig.rank_by_interference). Note that 'filter' needs no such pass, since we
        # apply it below, while going down the ranked list.
        self_interferers = interferer_list(targets, {})
        for c, spec in candidates:
            grid = next(iter(spec.values()))[0]
            *_, c.rank_interference, _ = compute_interference(
                c, grid, self_interferers, config, {n: a for n, (_, a) in spec.items()})

    candidates.sort(key=lambda cs: rank_key(cs[0]), reverse=True)

    # ========== INTERFERENCE + SATURATION FILTERS, DIAGNOSTICS ==========
    # We go down the list in rank order, and only as far as needed: we compute the interferers
    # only for the candidates that can still enter the final list, until max_windows have
    # passed. Indeed, computing them for every stage-2 candidate would cost about 2 s each, for
    # nothing.
    interferers = interferer_list(targets, background or {})
    ensure_interferer_lines(interferers, config.sigma_min, config.sigma_max)
    molecules = target_molecules(targets)
    background_only = {mol: x for mol, x in (background or {}).items() if mol not in molecules}
    selected, selected_spectra, interferer_spectra = [], [], []
    n_rejected, n_rejected_interference = 0, 0
    for c, spec in candidates:
        if any(abs(c.center - s.center) < delta_sigma for s in selected):
            continue
        grid = next(iter(spec.values()))[0]
        target_alpha = {name: alpha for name, (_, alpha) in spec.items()}
        c.interferers, spectra, c.interference, c.main_interferer = compute_interference(
            c, grid, interferers, config, target_alpha)
        if config.rank_by_interference == "filter" and max(c.interference.values()) > config.interference_max:
            n_rejected_interference += 1
            continue

        total_alpha = sum(target_alpha.values()) + sum(spectra.values(), np.zeros_like(grid))
        total_tr = np.exp(-total_alpha * config.L_cm)
        k = int(np.argmin(total_tr))
        c.window_min_transmission, c.window_min_position = float(total_tr[k]), float(grid[k])
        if c.window_min_transmission < config.window_transmission_min:
            n_rejected += 1
            continue

        c.temperature_coeff, c.temperature_sweep, c.ratio_temperature_coeff = temperature_dependence(
            c, targets, config)
        c.ratio_temperature_error = {pair: abs(k) / 100 * config.temperature_stability_K
                                     for pair, k in c.ratio_temperature_coeff.items()}
        c.ratio_temperature_ok = {pair: err <= config.ratio_precision
                                  for pair, err in c.ratio_temperature_error.items()}
        c.extra_peaks = _extra_peaks(c, grid, {**target_alpha, **spectra}, targets, config)
        c.background_limits = background_limits(c, grid, background_only, config)
        selected.append(c)
        selected_spectra.append(spec)
        interferer_spectra.append({label: (grid, alpha) for label, alpha in spectra.items()})
        if len(selected) >= config.max_windows:
            break

    return CombinedSearchResult(selected, selected_spectra, interferer_spectra, n_rejected,
                                n_rejected_interference,
                                (config.transmission_min, config.transmission_max), config.ratio_precision,
                                config.interference_max)
