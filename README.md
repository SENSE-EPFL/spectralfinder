# SpectralFinder

SpectralFinder finds the spectral windows in which several gases can be measured together, in a
single laser scan, with a given instrument. In other words, it looks for the best setting of a
multi-gas laser absorption sensor: one measurement has to see every target gas at once, instead of
a different setting for each gas. To do this, we use line-by-line [HITRAN](https://hitran.org)
data through [HAPI](https://hitran.org/hapi/).

We develop SpectralFinder independently at EPFL. Therefore, it is not developed, maintained or
endorsed by the HITRAN team.

The web application is available at https://spectralfinder.epfl.ch.

## Citation

If you use SpectralFinder, please cite it as follows:

> Bruttin, L., Grilli, R., Thomas, E., & Chappellaz, J. (2026). *SpectralFinder* [Software].
> Zenodo. https://doi.org/10.5281/zenodo.25151909

This DOI always points to the latest version, and each version also has its own DOI on Zenodo
(for example 10.5281/zenodo.25151910 for version 1.3.0). The same reference is also in
`CITATION.cff`, which GitHub reads for its "Cite this repository" button.

## Data

We download the line data from HITRANonline and keep them locally (`data/`, see
`hitran_tool/lines.py`), together with their retrieval date. Indeed, HITRAN is updated
continuously, also between editions, so the results can change with the version of the data. For
this reason, please give the retrieval date with your results. Please also cite HITRAN and HAPI:

- I. E. Gordon, L. S. Rothman, R. J. Hargreaves et al., *The HITRAN2024 molecular
  spectroscopic database*, J. Quant. Spectrosc. Radiat. Transfer 353, 109807 (2026),
  [doi:10.1016/j.jqsrt.2026.109807](https://doi.org/10.1016/j.jqsrt.2026.109807)
- R. V. Kochanov, I. E. Gordon, L. S. Rothman, P. Wcisło, C. Hill, J. S. Wilzewski,
  *HITRAN Application Programming Interface (HAPI): A comprehensive approach to working
  with spectroscopic data*, J. Quant. Spectrosc. Radiat. Transfer 177, 15-30 (2016),
  [doi:10.1016/j.jqsrt.2016.03.005](https://doi.org/10.1016/j.jqsrt.2016.03.005)

## Setup and run

First, install the dependencies:

```
uv sync
```

Then, you can either open the web interface in your browser:

```
uv run app.py
```

or run the search from a script:

```
uv run scripts/run.py
```

Finally, the tests check the building blocks, the inputs and the SubOcean validation case
(Section "Validation"). They never download anything, so the SubOcean test needs the line lists
in `data/` (`uv run scripts/prefetch.py`, or one search first), and it is skipped without them:

```
uv run pytest
```

### The web interface (`app.py`)

In the page, you set every parameter of the search: the gases and their isotopes, the instrument
(path length or ring-down time, pressure, temperature, scan width), the search range and the
criteria. The page then shows the ranked windows, with an interactive spectrum of each one. By
default, it opens on the SubOcean case around its window, which takes a few seconds.

SpectralFinder is meant for search ranges of a few to a few hundred cm⁻¹, for example the tuning
range of a laser. Indeed, the search time grows with the number of lines in the range, so a range
of thousands of cm⁻¹ takes minutes; the page warns above 500 cm⁻¹. Note also that "absorption"
means 1 − T, and not the absorbance −log₁₀ T.

The background gases come from `hitran_tool/atm_standard.csv` by default. However, you can edit them in the
page, for example to change a concentration or to add or remove a gas for an unusual
environment. Finally, you can save a whole simulation (one JSON file with the parameters, the
background gases and every result, spectra included, see `hitran_tool/saving.py`) and reopen it
later without searching again. Its tables can also be downloaded as a zip of the CSV files listed
below, plus `background.csv`.

### The script (`scripts/run.py`)

To change what `scripts/run.py` searches, edit the parameters at its top: the target species and their
concentrations, the search range, and the real numbers of the instrument (`L_cm`, the path length;
`delta_sigma`, the laser scan width; `P`, the cell pressure). The script then prints a ranked
table and saves one zoomed plot per window under `window_details/`. The first time, it downloads
the HITRAN line lists from hitran.org and keeps them under `data/`.

Everything goes through one function, `find_combined_windows(targets, config, background)`. It
only makes sense when the concentrations of the targets are within a few orders of magnitude of
each other. For example, mixing ppm-level trace gases with 30 % of H2O only works if the path
length is long enough for the trace gases without saturating H2O, which is exactly the validation
case below. If a species must be *measured*, it goes in `targets`; otherwise, it goes in the
background, and we check it as an interferer in every final window.

For each window, the outputs are the ranked console table and a detail block: the selected peak of
each target, its temperature sensitivity in %/K, its interference, the other peaks of the same gas
that also fit the absorption range, and the background gases to watch, that is the concentration
above which each one would break the interference limit. In addition, we save one plot under
`window_details/` and five CSV files under `results/` (`windows.csv`, `interferers.csv`,
`temperature.csv`, `extra_peaks.csv`, `background_limits.csv`).

## How the search works

Computing the real spectrum (Doppler and collisional broadening, exact Voigt profile) over a wide
range is slow. Indeed, HAPI pays for every line in the range, even where no window is plausible.
Therefore, we search in two stages (see the docstring of `hitran_tool/windows.py` for details).

- **Stage 1** (cheap, over the whole range). We only use the line positions and an estimated
  intensity (`S(T) * n_total(P,T) * mole_fraction`, without any line shape). In this way, we find
  the candidate windows in which every target has a line and every pair of targets is far enough
  apart. No spectrum is computed in this stage.
- **Stage 2** (exact, but narrow). For the candidates kept by stage 1 only, we compute the real
  absorption spectrum, but just over the window itself (`delta_sigma`, for example 0.55 cm⁻¹, the
  scan of a DFB laser), which is cheap because the window is small. We then represent each target
  by a **top of its real curve** in the window, and not by a HITRAN line position. Indeed, when two
  of its lines overlap, the top lies between them. We locate this top between grid points and
  measure its width at half height on the curve. Among the tops of a gas, we choose the one whose
  absorption is closest to the target range (the tallest one among equally good ones;
  `pick_lines_for_range`). This matters at high concentration, where the strongest line saturates
  while weaker ones are usable. Stage 1 already chooses each line in the same way, from an
  estimated absorption. Finally, a maximum at the edge of the window, which is the wing of a line
  outside it, is never selected.
- **Ranking.** We rank the windows first by the number of targets whose absorption
  (`1 - exp(-alpha * L_cm)`) lies in the absorption range, and then by how far the others are from
  it.
- **Interference filter** (default). Going down the ranked list, we drop a window if the
  interference of any target exceeds `interference_max` (5 % by default).
- **Saturation filter** (optional, off by default). The total transmission across the whole scan
  (targets and all interferers) must stay above `window_transmission_min`. In any case, we always
  report the lowest value.
- **Diagnostics** (final windows only, reported but not used for the ranking):
  - *Interferers* (`interference.py`). We add every background molecule of `hitran_tool/atm_standard.csv` at its
    standard concentration, each isotopologue separately, and the minor isotopologues of the
    targets at the concentration of the target. For each target, the interference is the sum of the
    absorption of every other species at its peak (interferers *and* the other targets), divided by
    its own absorption there. We also report the main contributor.
  - *Temperature* (`temperature.py`). We compute the absorption at the selected peak at T, T+1, ...,
    T+5 K, at constant pressure, so that the number density also drops with T. The headline
    coefficient is `(alpha(T+1) - alpha(T)) / alpha(T)` in %/K. For two isotopologues of one
    molecule, we give the same coefficient for their ratio, which is to first order the difference
    of their two coefficients, and we flag it when it exceeds `ratio_precision` (1 ‰) for the
    temperature stability of the cell (`temperature_stability_K`).
  - *Other peaks* of each target that also lie in the absorption range, and the *limit
    concentration* of every background gas before the window fails the interference limit.

## Structure

- `hitran_tool/species.py`: molecule name <-> HITRAN id, and ppm/percent -> mole-fraction helpers.
- `hitran_tool/lines.py`: download and local cache of the HITRAN line lists (one table per
  molecule, all isotopologues, stored as `data/{molecule}.lines.npz`, which loads in milliseconds,
  unlike HAPI's own text tables). It also provides `sliced_table()`, which keeps the cost of each
  query tied to the requested range and isotopologue, and not to the size of the cache.
- `hitran_tool/broadening.py`: Doppler, collisional (Lorentz) and Voigt FWHM, in closed form. Stage
  1 uses them for its separation check, so it never calls HAPI's spectrum routine.
- `hitran_tool/spectrum.py`: absorption coefficient alpha(sigma) (exact HAPI Voigt profile), number
  density and Beer-Lambert helper. Only stage 2 calls it.
- `hitran_tool/windows.py`: the two-stage search and the ranking (`find_combined_windows`).
- `hitran_tool/interference.py`: background and isotopologue interferers for each window.
- `hitran_tool/temperature.py`: temperature sensitivity for each window, target and isotopologue
  ratio.
- `hitran_tool/report.py`: text table and detail blocks, CSV export, and zoomed plots of each window
  (selected peak of each target circled and labelled, strongest interferers overlaid).
- `hitran_tool/saving.py`: saves and reopens a whole simulation (inputs and results) as JSON.
- `hitran_tool/worker.py`: runs one search in a separate process (the process pool of the app).
- `hitran_tool/atm_standard.csv`: standard atmospheric mole fractions, used as background interferers.
- `app.py`: the Dash web interface (`uv run app.py`).
- `scripts/run.py`: runs one search from a script (the validation case).
- `scripts/prefetch.py`: fills `data/` with every molecule over 2000-9000 cm⁻¹ (run when the container
  starts).
- `tests/`: regression tests (`uv run pytest`).

## Deployment (public web application)

As the HITRAN team asked, the Docker image (`Dockerfile`) holds no HITRAN data. Instead, when the
container starts, `scripts/prefetch.py` downloads from HITRANonline the line lists that are not in `data/`
yet, with one request per molecule (61 in all, about 410 MB), and then the app starts. Therefore,
mount a volume on `/app/data`, so that the download happens only on the first deployment and not on
every restart. The app itself runs with `HITRAN_OFFLINE=1`, which means that it never downloads
anything: a search outside 2000-9000 cm⁻¹ is refused with a message. Finally, the retrieval date
is stored with each line list and shown at the bottom of the page.

```
docker compose up        # -> http://localhost:8501 (health check: /health)
```

Releases (`.github/workflows/publish-container.yml`): every push to `main` builds the image and
deploys it to the dev site (EPFL network or VPN only) within about 5 minutes. Then, a version tag
such as `1.0.0` (`git tag 1.0.0 && git push origin 1.0.0`) deploys it to the public site, once
approved.

- **Parallel searches.** HAPI keeps its state in global variables, so two searches in the same
  process would overwrite each other's tables. For this reason, each search runs in its own worker
  process (`hitran_tool/worker.py`), with at most `MAX_PARALLEL_SEARCHES` at once (2 by default,
  set with `docker run -e`); further searches wait in line. In addition, identical searches are
  served from the cache of the app without computing them again. As a rough size, count about
  0.5 GB of RAM and one CPU core per worker, plus the server itself (about 70 MB when idle, more
  with many visitors and cached results).
- **`app.py` starts the server only under `if __name__ == "__main__"`.** Indeed, the worker
  processes start with `spawn`, which imports the main script again, and they must not start the
  server.
- **Dependencies** are pinned in `uv.lock`. Note that this project sits in a uv workspace on the
  author's machine, so a plain `uv lock` here updates the lock of the workspace, not this one.
  Therefore, regenerate it from a copy of `pyproject.toml` and `README.md` outside the workspace.

## Inputs (`TargetSpecies` and `SearchConfig`)

- **Targets**: a list of `TargetSpecies(name, mole_fraction, iso_id=1, abundance=None)`, one for
  each gas that must be measured (use `ppm_to_fraction` or `percent_to_fraction` to convert).
  Isotopologues are separate targets. For example, `TargetSpecies("CH4", 10e-6, iso_id=2)` is 13CH4
  in 10 ppm of CH4: `mole_fraction` is always that of the whole molecule, and HITRAN's natural
  abundance gives the share of the isotopologue. You can override it with `abundance`, for example
  to simulate another δ13C.
- **`background`**: the interferers as `{molecule: mole_fraction}`, for example
  `load_background(ATM_STANDARD_CSV)`.
- **`L_cm`**: the real, fixed path length of the instrument (cm). It is an input, and not something
  the tool optimises, since we assume an existing or known setup. For a ring-down cavity,
  `L_cm = c * ringdown_lifetime`.
- **Search range** `sigma_min`/`sigma_max` (cm⁻¹), temperature `T` (K) and pressure `P` (atm). The
  pressure matters a lot: at 1 atm, collisional broadening alone can fill most of a narrow window
  (see the limitations below).
- **`proxy_cutoff`**: a line counts as "strong" if its estimated intensity (`sw * n_total(P,T) *
  mole_fraction`, cm⁻², 1e-12 by default) is at least this value. We filter on this estimate
  rather than on the raw HITRAN `sw`, because it puts every species on the same footing whatever
  its concentration. Indeed, a raw-`sw` cutoff is not comparable between a 1 ppm trace gas and 30 %
  of H2O, since a "weak" H2O line still absorbs more than a "strong" N2O one. On the other hand, a
  cutoff relative to each species does not work either: CH4 and N2O have much stronger bands
  elsewhere in a wide range, so weaker but real regions would disappear.
- **`delta_sigma`**: the width of the window (cm⁻¹), a real hardware constraint such as the
  current-tuning range of a DFB laser (0.35 by default, never derived automatically).
- **`n_separation`**: the required gap between every pair of targets, in units of the larger of
  their two Voigt FWHM. It is a hard filter.
- **`transmission_min`/`transmission_max`**: the acceptable `I/I0 = exp(-alpha * L_cm)` range (0.80 to
  0.99 by default, i.e. 1 to 20 % absorption, as in the web interface). We rank on it, but we
  never filter on it, so a run always returns its best candidates, even when none reaches this range.
- **`spectrum_snr`/`snr_min`**: the lowest absorption measured reliably. If `spectrum_snr` is set,
  this absorption is `snr_min / spectrum_snr`, the same for every species, and it replaces
  `transmission_max`. For example, `scripts/run.py` uses 1000 and 10, i.e. 1 %.
- **`window_transmission_min`**: the optional saturation filter on the total I/I0 anywhere in the
  window (0 by default, i.e. off).
- **`pick_lines_for_range`** (True by default): choose the line or peak of each gas by how well it
  fits the absorption range, rather than by its strength (False gives the strongest line, as in the
  first version).
- **`rank_by_interference`** (`filter` by default, or `none`, `tiebreak`, `score`),
  **`interference_max`** (5 % by default) and **`interference_weight`**: how the interference
  enters the selection (see `SearchConfig` in `windows.py`). `filter` uses the full interference,
  background included. However, `tiebreak` and `score` need it for every candidate, so they only use
  the other targets and the isotopologues of the targets.
- **`temperature_stability_K`** (0.1 K by default) and **`ratio_precision`** (1e-3 by default): the
  flag on the temperature sensitivity of isotope ratios.
- **`max_windows`**: how many ranked windows to return.
- **`max_stage1_candidates`**: how many stage-1 candidates get the expensive stage-2 treatment (200
  by default).
- **`wavenumber_step`**: the grid step of stage 2 (0.002 cm⁻¹ by default). Since we refine the tops
  of the peaks between grid points (checked against a 2e-5 cm⁻¹ grid: within 0.02 %), this step
  mostly shapes the plotted curves.
- **`temperature_step_K`/`temperature_steps`**: the temperature sweep of the sensitivity check (+1 K,
  5 times, by default).

## Key points of physics and units

- **The Doppler width depends on T and on the mass only, not on pressure.** It is a separate
  mechanism from collisional (pressure) broadening, and the two combine into a Voigt profile, not
  into a sum (`broadening.py`).
- **HITRAN's `gamma_air` and `gamma_self` are half widths (HWHM)** at 296 K and 1 atm. Therefore,
  the FWHM is twice that value, scaled to (T, P) with HAPI's own `EnvironmentDependency_Gamma0`.
- **The absorption coefficient needs the number density of the absorber itself, not that of the
  whole gas.** Indeed, HAPI's `absorptionCoefficient_Voigt(..., HITRAN_units=False)` scales by the
  *total* number density from the ideal gas law, as if the absorber were 100 % of the gas. For a
  trace species at mole fraction x, we must therefore still multiply the result by x. We do this
  once, explicitly, in `spectrum.py`; otherwise, a gas at 10 ppm would come out 10⁵ times too strong.
- **We sum the line wings out to 5 cm⁻¹**, and not to HAPI's default of 50 half widths (about
  0.3 cm⁻¹ at 30 mbar). Indeed, the wing of a saturated neighbour (for example HDO at 30 % of H2O)
  cut there is still as strong as a ppm-level target (`spectrum.py`).

## Limitations

- **The pressure** of the cell has a first-order effect on whether a window exists at all. For
  example, at 1 atm, collisional broadening widens the lines so much that three species cannot fit,
  separated, inside a 0.35 cm⁻¹ window. For this reason, `scripts/run.py` uses 30 mbar, the real value of
  SubOcean.
- **Stage 1 only knows the targets.** As a result, it can propose windows next to a strong line of
  a non-target (for example HDO at 30 % of H2O). The interference filter removes those whose
  interference is too high afterwards, but the search itself is not steered away from them.
- **The rank of windows that all meet the criteria is not a measure of their quality.** When every
  target is in the absorption range, windows tie and keep the order of stage 1, which only reflects
  the margin of their weakest line.
- **The search ignores the hardware**, such as which lasers and cavity mirrors exist at a given
  wavelength. Therefore, the user brings these constraints in by restricting the search range.
- **We only include lines within 5 cm⁻¹ around a window.** As a result, a window at the very edge
  of `[sigma_min, sigma_max]` misses the wings of lines beyond it.

## Which change matters? (`studies/compare_variants.py`)

`uv run studies/compare_variants.py` reruns the validation case, adding the changes of this project one at
a time (and the interference-ranking options). At each step, it prints which windows enter or leave
the top 10 (see its docstring). The results are in `results/variants*.csv`.

## Validation

The reference case of the project, from the supervisors, is the following: CH4 (10 ppm), N2O
(1 ppm) and H2O (30 %), `L_cm` = 7.5 km (`c * 25 µs` ring-down time, an OF-CEAS cavity), P =
30 mbar, T = 40 °C, `delta_sigma` = 0.55 cm⁻¹, lowest absorption 1 % (SNR 10 on a spectrum SNR of
1000), and an interference limit of 5 %.

- First, searching over 2000-9000 cm⁻¹ without any hint, the three gases are in range in all the
  top-10 windows, and the real SubOcean window (4398.15 cm⁻¹, inside the window found at 4398.00)
  comes 7th.
- Then, searching only the tuning range of the SubOcean DFB laser (7 cm⁻¹ around 4398.15), it comes
  1st, and it is the only window returned (`studies/subocean_validation.py`).

## Studies (`studies/`)

- `subocean_validation.py`: the validation case above, with the figure and the table of the report.
- `subocean_high_ch4.py`: the same instrument, with CH4 at 10, 1000 and 10000 ppm, within the 7 cm⁻¹
  of the DFB laser. At 10 ppm, the SubOcean window is 1st. However, at 1000 ppm and above, no window
  passes. Indeed, CH4 itself is measurable (on weaker lines, I/I0 0.83-0.94), but CH4 and 13CH4
  absorb under every N2O and H2O peak (interference of at least about 60 % in the best window,
  often above 1000 %; and still at least 28 % on H2O, even without N2O as a target).
- `n2o_isotopes.py` and `n2o_report_figure.py`: the isotopologues of N2O (446, 456, 546, 448) in
  ambient air, with the SubOcean instrument. No window measures the four of them together, but the
  site preference (446, 456, 546) passes at 2187.79 cm⁻¹ and 18O (446, 448) at 2195.95 cm⁻¹.
- `swis_water_isotopes.py`: SWIS (Wohleber et al., 2025), with H2(16)O, H2(18)O and HDO (and
  H2(17)O as a bonus) in 100 % water vapour, with the instrument of the paper and of Roberto:
  L = 4.5 km (15 µs ring-down), 35 °C, a scan of 0.65 cm⁻¹ (1967.50-1967.75 nm), 8 mbar (design)
  and 12 mbar (operated), and an absorption range of 1-60 %, since SWIS uses lines of about
  1e-6 cm⁻¹. Since most candidates fail on interference in pure water, it passes 2000 candidates
  to stage 2 instead of 200. At 8 mbar, the only window within 7 cm⁻¹ of the laser is the one of
  SWIS (5082.19 cm⁻¹), with the same three lines as the paper, and it comes 4th over
  2000-9000 cm⁻¹. At 12 mbar, HDO is overlapped by 6.8 %, and with H2(17)O no window passes. It
  also writes the table and the figure of Section 5.3 of the report to `results/swis/`.
- `oasis_comparison.py`: the comparison with OASIS of the report (its recommended windows for the
  SubOcean gases, and one spectrum computed by both tools).

## License

SpectralFinder is released under the MIT License (see `LICENSE`), Copyright (c) 2026 EPFL/CNRS,
L. Bruttin, R. Grilli, E. Thomas, J. Chappellaz. However, the HITRAN data that it downloads keep
their own terms of use (see [Data](#data)).
