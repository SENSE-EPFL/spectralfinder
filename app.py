"""SpectralFinder web interface: the search of spectral windows in the browser.

    uv run app.py

It uses the same engine as scripts/run.py (hitran_tool.find_combined_windows). We kept it simple on
purpose: only the essential parameters are on the page, while the others keep their
recommended values (separation of 3 widths, interference filter, line picked for its
absorption, no saturation filter) and can be set in scripts/run.py. Outside 2000-9000 cm-1, we first
download the lines (several minutes), and then keep them in data/. However, with
HITRAN_OFFLINE=1 (the public server, see Dockerfile), we never download anything, and only
use data/.

Each search runs in its own process (hitran_tool/worker.py), with at most
MAX_PARALLEL_SEARCHES (2 by default) at once, for all the visitors together.

Finally, a simulation can be saved (one JSON file, hitran_tool/saving.py) and reopened in
the page later, without searching again.
"""
from __future__ import annotations

import base64
import dataclasses
import functools
import io
import math
import multiprocessing
import os
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
from dash.dash_table.Format import Format, Scheme

from hitran_tool import SearchConfig, TargetSpecies, saving, worker
from hitran_tool.lines import retrieval_dates
from hitran_tool.report import conc, save_results_csv
from hitran_tool.species import ATM_STANDARD_CSV, NAME_TO_ID, _ALIASES, isotopologue_ids, isotopologue_name, load_background

UNITS = {"ppm": 1e-6, "ppb": 1e-9, "%": 1e-2}
# The background gases go from 1e-15 to 0.8, so we also need ppt. Each one is shown in the unit
# that conc() would use.
BACKGROUND_UNITS = {"%": (1e-2, 1e-3), "ppm": (1e-6, 1e-6), "ppb": (1e-9, 1e-9), "ppt": (1e-12, 0.0)}
# in alphabetical order, so that a gas is easy to find in the background table
STANDARD_BACKGROUND = sorted(load_background(ATM_STANDARD_CSV).items(), key=lambda b: b[0].lower())
# Gas menus: we use the usual spelling of the ions (NO+, H3+), and not that of HAPI (NOp, H3p).
# Indeed, atm_standard.csv writes NO+, and a value missing from the menu showed as an empty cell.
_SPELLING = {hapi_name: usual for usual, hapi_name in _ALIASES.items()}
MOLECULES = sorted((_SPELLING.get(n, n) for n in NAME_TO_ID), key=str.lower)
MOLECULE_OPTIONS = [{"label": n, "value": n} for n in MOLECULES]
# Validated categorical palette (dataviz skill, references/palette.md), in its fixed order: the
# targets take the first slots, and the interferers the next ones. In addition, dark mode has its
# own steps of the same hues.
SERIES_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SERIES_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
INK_LIGHT = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
                 surface="#fcfcfb")
INK_DARK = dict(primary="#f0efec", secondary="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#383835",
                surface="#1a1a19")
# We hide Plotly's own toolbar, since its small grey icons were hard to find and to understand.
# Instead, labelled buttons above the plot replace it (window_detail, assets/plot_tools.js), and
# dragging over the plot still zooms, while a double click resets. However, there is no zoom with
# the mouse wheel, because on this long page the wheel must scroll.
GRAPH_CONFIG = {"displaylogo": False, "responsive": True, "displayModeBar": False}
RED = {"color": "var(--sf-critical)", "fontWeight": 600}  # out of range: the status colour, never a series colour
# We give the table colours as props, and not in CSS. Indeed, Dash's own table CSS wins over a
# stylesheet, while these inline styles still give way to style_data_conditional (red values, the
# selected row). The borders, however, are in style.css, because Dash merges a border prop badly
# with the alignment of each column.
TABLE_COLORS = dict(
    style_header={"backgroundColor": "var(--sf-surface-2)", "color": "var(--sf-text-2)", "fontWeight": 600},
    style_data={"backgroundColor": "var(--sf-surface)", "color": "var(--sf-text)"},
    style_cell={"textAlign": "left"},  # when right-aligned, the arrow of a dropdown covered the value
)
# Editable tables: the rows and the dropdown columns are big enough to click and to read. However,
# there is no scrolling container (overflow visible), since one would cut off the open dropdown list.
INPUT_TABLE = dict(TABLE_COLORS, style_table={"overflow": "visible"},
                   style_cell={"textAlign": "left", "height": "2.4rem", "padding": "0 6px"},
                   style_header={**TABLE_COLORS["style_header"], "whiteSpace": "normal", "height": "auto"},
                   style_cell_conditional=[{"if": {"column_id": "molecule"}, "minWidth": "6.5rem"},
                                           {"if": {"column_id": "unit"}, "minWidth": "4.5rem"},
                                           {"if": {"column_id": "concentration"}, "width": "4.5rem"},
                                           {"if": {"column_id": "isotope"}, "minWidth": "5rem"}])
# Result tables: text on the left and numbers on the right (aligned digits, see style.css)
RESULT_TABLE = dict(TABLE_COLORS, style_table={"overflowX": "auto"},
                    style_cell={"textAlign": "left", "padding": "6px 12px", "fontFamily": "inherit",
                                "fontSize": "0.875rem"},
                    style_cell_conditional=[{"if": {"column_type": "numeric"}, "textAlign": "right"}])


@functools.cache
def search_pool() -> ProcessPoolExecutor:
    """Shared by every visitor: at most MAX_PARALLEL_SEARCHES searches run at once, while the
    others wait their turn. We use separate processes because the state of HAPI is global (see
    hitran_tool/worker.py), and 'spawn' because forking the threads of the server is not safe."""
    return ProcessPoolExecutor(max_workers=int(os.environ.get("MAX_PARALLEL_SEARCHES", "2")),
                               mp_context=multiprocessing.get_context("spawn"))


class ServerBusy(Exception):
    """Every search slot is taken."""


@functools.cache
def search_slots() -> threading.BoundedSemaphore:
    """Searches running or waiting, for all the visitors together. Beyond that, a new one is
    refused."""
    return threading.BoundedSemaphore(int(os.environ.get("MAX_QUEUED_SEARCHES", "8")))


@functools.lru_cache(maxsize=8)
def run_search(targets: tuple, config: tuple, background: tuple | None):
    """Cached on its (hashable) inputs, so that the same search asked twice (by one visitor or
    several) runs only once. background: ((molecule, mole_fraction), ...) or None."""
    slots = search_slots()
    if not slots.acquire(blocking=False):
        raise ServerBusy
    try:
        future = search_pool().submit(worker.search, targets, config, background)
    except BaseException:
        slots.release()
        raise
    future.add_done_callback(lambda _: slots.release())
    return future.result()


# The results shown in the page (new searches and opened simulations) are kept on the server (one
# process, see the Dockerfile), and the browser only holds their key. Their number is bounded, so a
# result that was dropped has to be searched or opened again. We never search again in the
# callbacks that only show or download a result: on a busy server, that could take minutes, or fail.
# A search result takes about 1 MB, so we keep many. However, an opened file can be up to
# MAX_UPLOAD_MB (a scan of about 5 cm^-1), so we keep fewer of them, to bound the memory.
_KEPT_MAX = {"search": 32, "opened": 8}
_KEPT = {kind: OrderedDict() for kind in _KEPT_MAX}
_KEPT_LOCK = threading.Lock()
MAX_UPLOAD_MB = 20


def keep(saved: tuple, kind: str = "search") -> str:
    """Key for a (targets, config, background, result) tuple, as saving.loads() gives it. kind is
    'search' or 'opened', and the key stays valid until _KEPT_MAX[kind] others of its kind are kept
    after it."""
    key = f"{kind}-{uuid.uuid4().hex}"
    with _KEPT_LOCK:
        store = _KEPT[kind]
        store[key] = saved
        while len(store) > _KEPT_MAX[kind]:
            store.popitem(last=False)
    return key


def load_run(run: dict) -> dict | None:
    """The targets, config, background, result, elapsed time and source of the run (the file
    name, if it was opened from a saved simulation), or None if it is no longer in memory."""
    key = run.get("key") or ""
    store = _KEPT.get(key.split("-", 1)[0])
    with _KEPT_LOCK:
        saved = store.get(key) if store is not None else None
        if saved is not None:
            store.move_to_end(key)  # the results in use are dropped last
    if saved is None:
        return None
    targets, config, background, result = saved
    return dict(targets=targets, config=config, background=background, result=result,
                elapsed=run.get("elapsed"), source=run.get("name"))


def describe_background(background: list | None, most: int = 8) -> str:
    """'standard background (42 gases)', or how it differs from the standard one."""
    if background is None:
        return "no background gases"
    standard, bg = dict(STANDARD_BACKGROUND), dict(background)
    changed = [m for m in bg if m not in standard or not math.isclose(bg[m], standard[m], rel_tol=1e-6)]
    removed = [m for m in standard if m not in bg]
    if not changed and not removed:
        return f"standard background ({len(bg)} gases)"
    parts = [f"{m} {conc(bg[m])}" for m in changed] + [f"no {m}" for m in removed]
    more = f" and {len(parts) - most} more" if len(parts) > most else ""
    return "background: standard except " + ", ".join(parts[:most]) + more


def describe(r: dict) -> str:
    """The parameters of a run in one line. Indeed, for an opened simulation, the form does not
    show them."""
    c = r["config"]
    gases = ", ".join(f"{TargetSpecies(n, x, iso).label} {conc(x)}" for n, x, iso in r["targets"])
    return (f"{gases} · {c.sigma_min:g}–{c.sigma_max:g} cm⁻¹ · L {c.L_cm / 1e5:g} km · "
            f"{c.P * 1013.25:.3g} mbar · {c.T - 273.15:.3g} °C · scan {c.delta_sigma:g} cm⁻¹ · "
            f"absorption {100 * (1 - c.transmission_max):.3g}–{100 * (1 - c.transmission_min):.3g} % · "
            f"max. interference {100 * c.interference_max:.3g} % · {describe_background(r['background'])}")


def file_name(r: dict) -> str:
    labels = [TargetSpecies(n, x, iso).label for n, x, iso in r["targets"]]
    return f"simulation_{'_'.join(labels)}_{r['config'].sigma_min:g}-{r['config'].sigma_max:g}"


def csv_zip(result, background: list | None) -> bytes:
    """The files of save_results_csv(), together with the background gases used, in a zip."""
    buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path in save_results_csv(result, tmp):
            z.write(path, os.path.basename(path))
        if background is not None:
            z.writestr("background.csv", "molecule,mole_fraction\n" + "".join(f"{m},{x!r}\n" for m, x in background))
    return buf.getvalue()


def background_rows(background: list) -> list:
    """Table rows for [(molecule, mole_fraction)], each in the most readable unit."""
    rows = []
    for mol, x in background:
        unit, (scale, _) = next((u, v) for u, v in BACKGROUND_UNITS.items() if x >= v[1])
        rows.append({"molecule": mol, "concentration": float(f"{x / scale:.4g}"), "unit": unit})
    return rows


def background_from_table(rows: list) -> tuple[list, list]:
    """([(molecule, mole_fraction)], errors)."""
    background, errors, seen = [], [], set()
    for row in rows:
        mol = row.get("molecule")
        if not mol:
            continue
        try:
            x = float(row.get("concentration")) * BACKGROUND_UNITS[row.get("unit") or "ppm"][0]
        except (TypeError, ValueError):
            x = 0.0
        if not 0 < x <= 1:
            errors.append(f"background {mol}: concentration missing, zero or above 100 %")
        elif mol in seen:
            errors.append(f"background {mol}: listed twice")
        else:
            seen.add(mol)
            background.append((mol, x))
    return background, errors


def targets_from_table(table: pd.DataFrame) -> tuple[list, list]:
    """(targets as (name, mole_fraction, iso_id), errors)."""
    targets, errors = [], []
    for _, row in table.iterrows():
        name = row.get("molecule")
        if not isinstance(name, str) or not name:
            continue
        amount = row.get("concentration")
        if pd.isna(amount) or amount <= 0:
            errors.append(f"{name}: concentration missing or zero")
            continue
        iso = 1 if pd.isna(row.get("isotope")) else int(row.get("isotope"))
        if iso not in isotopologue_ids(name):
            names = ", ".join(f"{k} = {isotopologue_name(name, k)}" for k in isotopologue_ids(name))
            errors.append(f"{name}: unknown isotope {iso} (possible: {names})")
            continue
        x = float(amount) * UNITS[row.get("unit") or "ppm"]
        if x > 1:  # as for the background gases
            errors.append(f"{name}: concentration above 100 %")
            continue
        targets.append((name, x, iso))
    if not targets and not errors:
        errors.append("add at least one gas to measure")
    return targets, errors


DEFAULT_GASES = [
    {"molecule": "CH4", "concentration": 10.0, "unit": "ppm", "isotope": 1},
    {"molecule": "N2O", "concentration": 1.0, "unit": "ppm", "isotope": 1},
    {"molecule": "H2O", "concentration": 30.0, "unit": "%", "isotope": 1},
]


def isotope_dropdowns(rows: list) -> list:
    """Options of the isotope column of the gases table, for each row: the isotopologues of the
    molecule of that row, by formula. Indeed, HITRAN numbers them 1, 2, 3..., which is easy to
    confuse with the AFGL codes that people know (446, 456, 448...)."""
    out = []
    for row in rows:
        mol = row.get("molecule")
        options = [] if mol not in MOLECULES else [
            {"label": "main" if i == 1 else isotopologue_name(mol, i), "value": i} for i in isotopologue_ids(mol)]
        out.append({"isotope": {"options": options, "clearable": False}})
    return out


def number_input(key, label, value, min_value=None, max_value=None, help=None, hint=False):
    """hint: a line under the field, which a callback fills (id f"{key}-hint"). The browser accepts
    any decimals (step "any"), and a value outside [min_value, max_value] comes back as None."""
    return html.Div([html.Label(label, title=help, className="field-label", id=f"{key}-label"),
                     dcc.Input(id=key, type="number", value=value, min=min_value, max=max_value, step="any",
                               debounce=True)]
                    + ([html.Div(id=f"{key}-hint", className="field-hint")] if hint else []), className="field")


def micrometres(sigma) -> str:
    """'= 2.2753 µm' under a wavenumber field, so that nobody has to convert it by hand."""
    return f"= {1e4 / sigma:.4f} µm" if isinstance(sigma, (int, float)) and sigma > 0 else ""


def wavenumbers(wavelength) -> str:
    """'= 4394.65 cm⁻¹' under a wavelength field (µm)."""
    return f"= {1e4 / wavelength:.2f} cm⁻¹" if isinstance(wavelength, (int, float)) and wavelength > 0 else ""


def range_cm(start, end, unit: str) -> tuple:
    """The search range in cm⁻¹, from the From / To fields in cm⁻¹ or µm. In µm, From is the
    shorter wavelength, i.e. the higher wavenumber, so σ = 10⁴ / λ swaps the ends. We return
    (None, None) if a value in µm is not positive, since it has no wavenumber."""
    if unit != "um":
        return start, end
    if not (isinstance(start, (int, float)) and isinstance(end, (int, float)) and start > 0 and end > 0):
        return None, None
    return 1e4 / end, 1e4 / start


def scan_width_um(delta_sigma, sigma_min, sigma_max) -> str:
    """'≈ 0.284 nm at 2.274 µm': the scan width in wavelength, at the middle of the search range.
    Indeed, Δλ = 10⁷ Δσ / σ² nm, so it changes along the range. We give it in nm, since in the
    near-IR a scan is a fraction of a nm. sigma_min / sigma_max are in cm⁻¹."""
    if not all(isinstance(v, (int, float)) and v > 0 for v in (delta_sigma, sigma_min, sigma_max)):
        return ""
    middle = (sigma_min + sigma_max) / 2
    return f"≈ {1e7 * delta_sigma / middle ** 2:.3g} nm at {1e4 / middle:.3f} µm"  # no break before units


# The search time grows with the number of lines in the range: about 1-2 min for 2000-9000 cm⁻¹
# with the default gases, and more with many gases or isotopologues.
WIDE_RANGE_CM = 500

# "absorption" is 1 - T, and not the absorbance -log10(T) that chemists also call absorption
ABSORPTION_HELP = "Absorption = 1 − transmission (not the absorbance −log₁₀ T)"

FIELDS = ["L_km", "delta_sigma", "P_mbar", "T_C", "sigma_min", "sigma_max", "min_abs", "max_abs",
          "interference_max", "with_background", "range_unit"]

# As the HITRAN team asked, we cite HITRAN and HAPI, we give the retrieval date of the data
# (since HITRAN is updated continuously), and we make clear that this tool is not official
# HITRAN software.
CITATIONS = [
    ("I. E. Gordon, L. S. Rothman, R. J. Hargreaves et al., The HITRAN2024 molecular spectroscopic database, "
     "J. Quant. Spectrosc. Radiat. Transfer 353, 109807 (2026)", "https://doi.org/10.1016/j.jqsrt.2026.109807"),
    ("R. V. Kochanov, I. E. Gordon, L. S. Rothman, P. Wcisło, C. Hill, J. S. Wilzewski, HITRAN Application "
     "Programming Interface (HAPI): A comprehensive approach to working with spectroscopic data, "
     "J. Quant. Spectrosc. Radiat. Transfer 177, 15–30 (2016)", "https://doi.org/10.1016/j.jqsrt.2016.03.005"),
]


def data_note() -> str:
    dates = retrieval_dates()
    when = "not downloaded yet" if dates is None else (
        f"retrieved on {dates[0]}" if dates[0] == dates[1] else f"retrieved between {dates[0]} and {dates[1]}")
    return (f"Line data: HITRANonline, {when}. However, HITRAN is updated continuously, also between "
            "editions, so the results can change with the version of the data.")


# the README of the repository: how to use the app, how the method works, and how to cite it
README_URL = "https://github.com/SENSE-EPFL/spectralfinder#readme"


def footer() -> html.Footer:
    return html.Footer([
        html.P(["How to use SpectralFinder, how the method works and how to cite it: ",
                html.A("README on GitHub", href=README_URL, target="_blank", rel="noopener")]),
        html.P(id="data-note"),  # filled at each page load (show_data_note)
        html.P("SpectralFinder uses HITRAN data through HAPI. Therefore, please also cite:"),
        html.Ul([html.Li([text, " ", html.A(url, href=url, target="_blank")]) for text, url in CITATIONS]),
        html.P("We develop SpectralFinder independently at EPFL. In other words, it is not developed, "
               "maintained or endorsed by the HITRAN team."),
    ], className="footer")

app = Dash(__name__, title="SpectralFinder")
# Dash only finds a favicon.ico by itself, so we point the page at our SVG icon (assets/favicon.svg)
app.index_string = app.index_string.replace(
    "{%favicon%}", f'<link rel="icon" type="image/svg+xml" href="{app.get_asset_url('favicon.svg')}">')
server = app.server
# it replaces Streamlit's /_stcore/health, and the Dockerfile HEALTHCHECK and the Kubernetes probes use it
server.route("/health")(lambda: "ok")

app.layout = html.Div([
    html.Header([
        html.Div([
            # the logo: three absorption peaks framed by brackets, i.e. the window found in the spectrum
            # (one file per theme, swapped in style.css)
            html.Img(src=app.get_asset_url("logo.svg"), alt="", className="brand-logo logo-light"),
            html.Img(src=app.get_asset_url("logo-dark.svg"), alt="", className="brand-logo logo-dark"),
            html.Div([html.H1(["Spectral", html.Span("Finder", className="brand-accent")]),
                      html.P("Spectral windows where several gases can be measured in one scan.",
                             className="tagline")]),
        ], className="brand"),
        html.Div([
            # text size, which the browser remembers (assets/text_size.js)
            html.Button("A−", title="Smaller text", className="tool", **{"data-text-size": "-1"}),
            html.Button("A+", title="Larger text", className="tool", **{"data-text-size": "+1"}),
            html.A("Documentation", href=README_URL, target="_blank", rel="noopener", className="tool",
                   title="How to use SpectralFinder: the README on GitHub (new tab)"),
            dcc.Checklist([" Dark mode"], [], id="dark", className="theme-switch"),
        ], className="head-tools"),
    ], className="page-head"),

    # ------------------------------------------------------------------ inputs ----

    html.Section([
        html.Div([
            html.Div([
                html.H3("Gases to measure"),
                dash_table.DataTable(
                    DEFAULT_GASES, editable=True, row_deletable=True, id="gases",
                    dropdown_data=isotope_dropdowns(DEFAULT_GASES),
                    columns=[
                        {"name": "gas", "id": "molecule", "presentation": "dropdown"},
                        {"name": "amount", "id": "concentration", "type": "numeric"},
                        {"name": "unit", "id": "unit", "presentation": "dropdown"},
                        {"name": "isotope", "id": "isotope", "presentation": "dropdown"},
                    ],
                    dropdown={
                        "molecule": {"options": MOLECULE_OPTIONS, "clearable": False},
                        "unit": {"options": [{"label": u, "value": u} for u in UNITS], "clearable": False},
                    },
                    tooltip_header={"isotope": "isotopologue, e.g. for N2O: (14N)(15N)(16O) = 456, (14N)2(18O) = 448"},
                    **INPUT_TABLE,
                ),
                html.Button("+ Add gas", id="add", className="ghost"),
            ], className="group"),

            html.Div([
                html.H3("Instrument"),
                html.Div([
                    number_input("L_km", "Effective L (km)", value=7.5, min_value=1e-5,
                                 help="L = c·τ (ringdown)"),
                    number_input("delta_sigma", "Scan width (cm⁻¹)", value=0.55, min_value=0.01, hint=True,
                                 help="Width of one laser scan. In wavelength, this width depends on the "
                                      "wavelength, so we show it below for the middle of the search range."),
                    number_input("P_mbar", "Pressure (mbar)", value=30.0, min_value=0.01),
                    number_input("T_C", "Temperature (°C)", value=40.0, min_value=-273),
                ], className="pair"),
            ], className="group"),

            html.Div([
                html.H3("Search"),
                html.Div([
                    dcc.RadioItems([{"label": " cm⁻¹", "value": "cm"}, {"label": " µm", "value": "um"}], "cm",
                                   id="range_unit", inline=True, className="unit-switch field"),
                    html.Div(className="field"),  # keeps From and To side by side, below the switch
                    number_input("sigma_min", "From (cm⁻¹)", value=4394.65, hint=True),
                    number_input("sigma_max", "To (cm⁻¹)", value=4401.65, hint=True,
                                 help="The full 2000–9000 cm⁻¹ range takes about one to two minutes."),
                    number_input("min_abs", "Min. absorption (%)", value=1.0, min_value=0.01,
                                 help=f"{ABSORPTION_HELP}. This is the lowest absorption that can be "
                                      "measured reliably, i.e. required SNR / spectrum SNR (10 / 1000)."),
                    number_input("max_abs", "Max. absorption (%)", value=20.0, min_value=0.1, max_value=99.0,
                                 help=ABSORPTION_HELP),
                    number_input("interference_max", "Max. interference (%)", value=5.0, min_value=0.1),
                    dcc.Checklist([{"label": " Background gases", "value": "on"}], ["on"], id="with_background",
                                  className="field check"),
                ], className="pair"),
            ], className="group"),
        ], className="columns"),

        html.Details([
            html.Summary("Edit background gases"),
            html.P("We check these interferers in every window, at these concentrations. By default, they "
                   "follow a standard atmosphere (atm_standard.csv). However, a gas that is also measured takes "
                   "the concentration given above instead.", className="caption"),
            dash_table.DataTable(
                background_rows(STANDARD_BACKGROUND), id="background", editable=True, row_deletable=True,
                columns=[
                    {"name": "gas", "id": "molecule", "presentation": "dropdown"},
                    {"name": "amount", "id": "concentration", "type": "numeric"},
                    {"name": "unit", "id": "unit", "presentation": "dropdown"},
                ],
                dropdown={
                    "molecule": {"options": MOLECULE_OPTIONS, "clearable": False},
                    "unit": {"options": [{"label": u, "value": u} for u in BACKGROUND_UNITS], "clearable": False},
                },
                **INPUT_TABLE,
            ),
            html.Div([html.Button("+ Add gas", id="add-background", className="ghost"),
                      html.Button("Reset to standard", id="reset-background", className="ghost")],
                     className="actions"),
        ], className="background-box"),

        html.Div(id="errors"),
        html.Div([
            html.Button("Run search", id="go", className="primary"),
            dcc.Upload(html.Span("Open saved simulation…", className="secondary"), id="open",
                       accept=".json,application/json", max_size=MAX_UPLOAD_MB * 1024 * 1024, className="upload"),
        ], className="run-row"),
        html.Div(id="open-error"),
    ], className="card", **{"aria-label": "Parameters"}),
    dcc.Store(id="run"),

    # ------------------------------------------------------------------ results ----

    dcc.Loading([
        html.Div(id="search-error"),
        html.Section([
            html.Div([
                html.H2("Results"),
                html.Div([
                    html.Button("Save simulation", id="save", className="secondary",
                                title="parameters and results, to reopen here later"),
                    html.Button("Tables (CSV)", id="save-csv", className="secondary",
                                title="windows, interferers, temperature, other lines, gases to watch"),
                    dcc.Download(id="download"),
                ], className="actions"),
            ], className="section-head"),
            html.Div(id="download-error"),
            html.Div(id="summary"),
            # one window at a time (the best first); the others are one click away, or all of them
            # can be compared in a collapsed table
            html.Div([
                html.Button("‹ Previous", id="prev", className="nav-prev"),
                html.Span(id="window-pos", className="window-pos"),
                html.Button("Next ›", id="next", className="nav-next"),
                dcc.Dropdown(id="window-select", clearable=False, searchable=False, className="window-select"),
            ], id="window-nav", className="window-nav"),
            html.Div(id="detail"),
            html.Details([
                html.Summary(id="compare-summary"),
                dash_table.DataTable(id="windows", data=[], columns=[], selected_rows=[0], **RESULT_TABLE),
                html.P("Click a row to show that window. The table gives the absorption (1 − T) of each gas "
                       "at its peak, and the values in red are outside the target range.", className="caption"),
            ], id="windows-box", className="compare"),
        ], id="results-section", className="card", hidden=True),
    ],
        # the mascot while a search runs; delay_show keeps it away from the quick updates (Next,
        # dark mode), which only redraw the page
        custom_spinner=html.Div([
            html.Img(src=app.get_asset_url("robot-search.svg"), alt="", className="robot"),
            html.P("Searching for windows…", className="searching-title"),
            html.P("A wide range can take a few minutes.", className="caption"),
        ], className="searching", role="status"),
        delay_show=600, parent_className="results-loading"),
    footer(),
], className="page")

# dark mode follows the setting of the system, as Streamlit did, and the switch toggles it in the browser
app.clientside_callback("() => matchMedia('(prefers-color-scheme: dark)').matches ? [' Dark mode'] : []",
                        Output("dark", "value"), Input("dark", "id"))
app.clientside_callback("v => (document.documentElement.classList.toggle('dark', v.length > 0), 'theme-switch')",
                        Output("dark", "className"), Input("dark", "value"))


@app.callback(Output("sigma_min-hint", "children"), Output("sigma_max-hint", "children"),
              Input("sigma_min", "value"), Input("sigma_max", "value"), Input("range_unit", "value"))
def wavelengths(start, end, unit):
    """Under each range field, the same value in the other unit. In addition, under To, a warning
    when the range is wide enough to take minutes."""
    other = wavenumbers if unit == "um" else micrometres
    lo, hi = range_cm(start, end, unit)
    wide = isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi - lo > WIDE_RANGE_CM
    return other(start), [other(end)] + ([html.Br(), "wide range: the search can take minutes"] if wide else [])


@app.callback(Output("delta_sigma-hint", "children"), Input("delta_sigma", "value"),
              Input("sigma_min", "value"), Input("sigma_max", "value"), Input("range_unit", "value"))
def scan_width_hint(delta_sigma, start, end, unit):
    """Under Scan width, the same width in wavelength, at the middle of the search range."""
    return scan_width_um(delta_sigma, *range_cm(start, end, unit))


@app.callback(Output("sigma_min", "value"), Output("sigma_max", "value"),
              Output("sigma_min-label", "children"), Output("sigma_max-label", "children"),
              Input("range_unit", "value"), State("sigma_min", "value"), State("sigma_max", "value"),
              prevent_initial_call=True)
def switch_range_unit(unit, start, end):
    """The same range, in the other unit. From stays the smaller number, so the ends swap."""
    symbol = "µm" if unit == "um" else "cm⁻¹"
    labels = f"From ({symbol})", f"To ({symbol})"
    if not all(isinstance(v, (int, float)) and v > 0 for v in (start, end)):
        return no_update, no_update, *labels
    # enough digits, so that switching back and forth gives the same numbers again
    if unit == "um":
        return round(1e4 / end, 7), round(1e4 / start, 7), *labels
    return round(1e4 / end, 3), round(1e4 / start, 3), *labels


@app.callback(Output("gases", "data"), Output("gases", "dropdown_data"),
              Input("add", "n_clicks"), Input("gases", "data"), State("gases", "data_previous"),
              prevent_initial_call=True)
def edit_gases(_, rows, previous):
    """A new row with '+ Add gas'. In addition, a row whose molecule changed goes back to its main
    isotopologue, since the same number means another isotopologue for another molecule (CH4 3 is
    (12C)H3D, while CO2 3 is (16O)(12C)(18O)). Finally, each row's isotope menu lists the
    isotopologues of that row's molecule."""
    if ctx.triggered_id == "add":
        rows = rows + [{"molecule": None, "concentration": None, "unit": "ppm", "isotope": 1}]
    elif previous and len(rows) >= len(previous):
        # The same rows, or rows added at the end by a paste: the rows that were already there
        # keep their place, so we compare them one by one. After a deletion, the rows below
        # move up, so we compare nothing.
        changed = [i for i, (old, new) in enumerate(zip(previous, rows))
                   if old.get("molecule") != new.get("molecule") and new.get("isotope") != 1]
        if not changed:
            return no_update, isotope_dropdowns(rows)
        rows = [dict(row, isotope=1) if i in changed else row for i, row in enumerate(rows)]
    else:
        return no_update, isotope_dropdowns(rows)
    return rows, isotope_dropdowns(rows)


@app.callback(Output("data-note", "children"), Input("data-note", "id"))
def show_data_note(_):
    """The retrieval date of the line data, read at each page load: new downloads change it."""
    return data_note()


@app.callback(Output("background", "data"), Input("add-background", "n_clicks"),
              Input("reset-background", "n_clicks"), State("background", "data"), prevent_initial_call=True)
def edit_background(_, __, rows):
    if ctx.triggered_id == "reset-background":
        return background_rows(STANDARD_BACKGROUND)
    return rows + [{"molecule": None, "concentration": None, "unit": "ppm"}]


@app.callback(Output("with_background", "options"), Input("background", "data"))
def background_label(rows):
    """' Background gases (42)', or '(43, edited)' once it differs from the standard list."""
    background, _ = background_from_table(rows)
    edited = describe_background(background).startswith("background: standard except")
    return [{"label": f" Background gases ({len(background)}{', edited' if edited else ''})", "value": "on"}]


def check(gases, background_table, L_km, delta_sigma, P_mbar, T_C, sigma_min, sigma_max, min_abs, max_abs,
          interference_max, with_background, range_unit="cm"):
    """(targets, background or None if it is switched off, errors). sigma_min / sigma_max are the
    From / To fields, in range_unit."""
    sigma_min, sigma_max = range_cm(sigma_min, sigma_max, range_unit)
    targets, errors = targets_from_table(pd.DataFrame(gases))
    background = None
    if with_background:
        background, background_errors = background_from_table(background_table)
        errors += background_errors
    if None in (L_km, delta_sigma, P_mbar, T_C, sigma_min, sigma_max, min_abs, max_abs, interference_max):
        return targets, background, errors + ["a value is missing or invalid"]
    if not 1 <= T_C + 273.15 <= 2500:  # the range of HITRAN's partition functions (TIPS)
        errors.append("the temperature must be between -272 and 2226 °C")
    if min_abs >= max_abs:
        errors.append("min. absorption must be below max. absorption")
    if sigma_min >= sigma_max:
        errors.append("the spectral range is empty")
    return targets, background, errors


@app.callback(Output("errors", "children"), Output("go", "disabled"),
              Input("gases", "data"), Input("background", "data"), [Input(f, "value") for f in FIELDS])
def show_errors(*values):
    errors = check(*values)[2]
    return [html.Div(e, className="error") for e in errors], bool(errors)


@app.callback(Output("run", "data"), Output("search-error", "children"),
              Input("go", "n_clicks"), State("gases", "data"), State("background", "data"),
              [State(f, "value") for f in FIELDS], prevent_initial_call=True)
def search(_, gases, background_table, L_km, delta_sigma, P_mbar, T_C, sigma_min, sigma_max, min_abs, max_abs,
           interference_max, with_background, range_unit):
    targets, background, errors = check(gases, background_table, L_km, delta_sigma, P_mbar, T_C, sigma_min,
                                        sigma_max, min_abs, max_abs, interference_max, with_background, range_unit)
    if errors:
        return no_update, no_update
    sigma_min, sigma_max = range_cm(sigma_min, sigma_max, range_unit)
    config = SearchConfig(
        sigma_min=float(sigma_min), sigma_max=float(sigma_max), L_cm=float(L_km) * 1e5,
        delta_sigma=float(delta_sigma), T=float(T_C) + 273.15, P=float(P_mbar) / 1013.25,
        transmission_min=1 - max_abs / 100, transmission_max=1 - min_abs / 100,
        interference_max=float(interference_max) / 100,
    )
    t0 = time.time()
    try:
        result = run_search(tuple(targets), tuple(sorted(dataclasses.asdict(config).items())),
                            None if background is None else tuple(background))
    except ValueError as exc:
        return None, html.Div(f"Invalid parameters: {exc}", className="error")
    except ServerBusy:
        return None, html.Div("The server is busy with other searches, so please try again in a few minutes.",
                              className="error")
    except BrokenProcessPool:  # a worker died (e.g. out of memory), so we start a new pool
        search_pool.cache_clear()
        return None, html.Div("The search failed, maybe because the server is overloaded. Please try again, or narrow the spectral range.",
                              className="error")
    except Exception as exc:  # e.g. HITRANonline unreachable during a download, or a bug
        traceback.print_exc()  # into the server log, so that a bug does not go unnoticed
        return None, html.Div(f"The search failed because of an unexpected error ({type(exc).__name__}: {exc}).",
                              className="error")
    return dict(key=keep((targets, config, background, result)), elapsed=time.time() - t0), None


@app.callback(Output("run", "data", allow_duplicate=True), Output("open-error", "children"),
              Output("open", "contents"),  # cleared, so that opening the same file again triggers this
              Input("open", "contents"), State("open", "filename"), prevent_initial_call=True)
def open_simulation(contents, name):
    if contents is None:
        return no_update, no_update, no_update
    try:
        saved = saving.loads(base64.b64decode(contents.split(",", 1)[1]), STANDARD_BACKGROUND)
    except (ValueError, IndexError) as exc:  # binascii.Error is also a ValueError
        return no_update, html.Div(f"Can't open {name}: {exc}", className="error"), None
    return dict(key=keep(saved, "opened"), name=name), None, None


@app.callback(Output("download", "data"), Output("download-error", "children"),
              Input("save", "n_clicks"), Input("save-csv", "n_clicks"), State("run", "data"),
              prevent_initial_call=True)
def download(_, __, run):
    r = load_run(run) if run else None
    if r is None:
        return no_update, html.Div("This result is no longer in the server's memory, so please run the search "
                                   "again or reopen the file before saving it.", className="warning")
    if ctx.triggered_id == "save":
        return dcc.send_string(saving.dumps(r["targets"], r["config"], r["background"], r["result"]),
                               f"{file_name(r)}.json", type="application/json"), None
    return dcc.send_bytes(csv_zip(r["result"], r["background"]), f"{file_name(r)}_csv.zip",
                          type="application/zip"), None


def numeric(col: str, decimals: int) -> dict:
    return {"name": col, "id": col, "type": "numeric", "format": Format(precision=decimals, scheme=Scheme.fixed)}


RESULT_OUTPUTS = [  # what results() fills, in this order (see _empty())
    ("summary", "children"), ("results-section", "hidden"), ("window-nav", "hidden"), ("windows-box", "hidden"),
    ("window-pos", "children"), ("prev", "disabled"), ("next", "disabled"),
    ("window-select", "options"), ("window-select", "value"), ("compare-summary", "children"),
    ("windows", "data"), ("windows", "columns"), ("windows", "style_data_conditional"), ("windows", "selected_rows"),
    ("detail", "children"),
]


def _empty(**values) -> dict:
    """Every output of results() with nothing to show, except those given in `values`
    ({'id.prop': value})."""
    out = {f"{c}.{p}": None for c, p in RESULT_OUTPUTS}
    out.update({"summary.children": [], "results-section.hidden": True, "window-nav.hidden": True,
                "windows-box.hidden": True, "window-pos.children": "", "prev.disabled": True,
                "next.disabled": True, "window-select.options": [], "compare-summary.children": "",
                "windows.data": [], "windows.columns": [], "windows.style_data_conditional": [],
                "windows.selected_rows": [0], "detail.children": []})
    out.update(values)
    return out


@app.callback([Output(c, p) for c, p in RESULT_OUTPUTS],
              # we clear the clicked cell right away, and highlight the whole row instead
              Output("windows", "active_cell"), Output("windows", "selected_cells"),
              Input("run", "data"), Input("windows", "active_cell"), Input("prev", "n_clicks"),
              Input("next", "n_clicks"), Input("window-select", "value"), Input("dark", "value"),
              State("windows", "selected_rows"))
def results(run, cell, _prev, _next, picked, dark, selected):
    out = _results(run, cell, picked, dark, selected)
    return [out[f"{c}.{p}"] for c, p in RESULT_OUTPUTS] + [None, []]


def _results(run, cell, picked, dark, selected) -> dict:
    if run is None:
        return _empty()

    # the browser only keeps the key of the result (dcc.Store), and the result itself stays on the
    # server (keep())
    r = load_run(run)
    if r is None:
        return _empty(**{"results-section.hidden": False, "summary.children": [html.Div(
            "This result is no longer in the server's memory, so please run the search again or reopen the file.",
            className="warning")]})
    result, config = r["result"], r["config"]
    labels = [TargetSpecies(n, x, iso).label for n, x, iso in r["targets"]]
    palette = SERIES_DARK if dark else SERIES_LIGHT
    color = {n: palette[i % len(palette)] for i, n in enumerate(labels)}

    summary = []
    if r["source"]:  # since the form above still shows its own values, and not those of the file
        summary.append(html.Div([html.B(f"Opened from {r['source']}"), f": {describe(r)}"], className="info"))
    n, dropped = len(result.windows), result.n_rejected_interference
    stats = [html.Span([html.B(n), f" window{'s' * (n != 1)} found"], className="stat")]
    if dropped:
        stats.append(html.Span([html.B(dropped), " dropped for interference"], className="stat"))
    if r["elapsed"] is not None and r["elapsed"] >= 1:
        stats.append(html.Span([html.B(f"{r['elapsed']:.0f} s")], className="stat"))
    summary.append(html.Div(stats, className="stats"))
    background_note = describe_background(r["background"])
    if not r["source"] and not background_note.startswith("standard"):  # otherwise, the banner already says it
        summary.append(html.P(background_note[0].upper() + background_note[1:], className="caption"))
    if not result.windows:
        summary.append(html.Div([
            html.Img(src=app.get_asset_url("robot-empty.svg"), alt="", className="robot"),
            html.Div([html.B("No window meets the criteria."),
                      html.Span(" Therefore, try another spectral range or a higher interference limit.")]),
        ], className="warning empty-result"))
        return _empty(**{"summary.children": summary, "results-section.hidden": False})

    # a new search shows the best window; then, the buttons, the menu or a row of the table choose it
    current = (selected or [0])[0]
    choice = {"run": 0, "prev": current - 1, "next": current + 1,
              "windows": cell["row"] if cell else current,
              "window-select": picked if picked is not None else current}.get(ctx.triggered_id, current)
    choice = max(0, min(choice, n - 1))

    rows, red = [], []
    for i, c in enumerate(result.windows):
        row = {"#": i + 1, "center (cm⁻¹)": c.center, "λ (nm)": 1e7 / c.center}
        for g in labels:
            row[f"{g} (%)"] = 100 * (1 - c.transmission[g])
            if not c.transmission_ok[g]:
                red.append({"if": {"row_index": i, "column_id": f"{g} (%)"}, **RED})
        row["max. interference (%)"] = 100 * max(c.interference.values())
        rows.append(row)
    columns = ([{"name": "#", "id": "#"}, numeric("center (cm⁻¹)", 3), numeric("λ (nm)", 2)]
               + [numeric(f"{g} (%)", 2) for g in labels] + [numeric("max. interference (%)", 2)])
    styles = [{"if": {"row_index": choice}, "backgroundColor": "var(--sf-selected)", "fontWeight": 600}] + red

    options = []
    for i, c in enumerate(result.windows):
        ok = sum(c.transmission_ok.values())
        options.append({"label": f"#{i + 1} · {c.center:.3f} cm⁻¹ · {ok}/{len(labels)} gases in range",
                        "value": i})
    return _empty(**{
        "summary.children": summary, "results-section.hidden": False,
        "window-nav.hidden": n == 1, "windows-box.hidden": n == 1,
        "window-pos.children": [html.B(f"Window {choice + 1}"), f" of {n}"],
        "prev.disabled": choice == 0, "next.disabled": choice == n - 1,
        "window-select.options": options, "window-select.value": choice,
        "compare-summary.children": f"Compare all {n} windows",
        "windows.data": rows, "windows.columns": columns, "windows.style_data_conditional": styles,
        "windows.selected_rows": [choice],
        "detail.children": window_detail(result, choice, labels, color, config, bool(dark)),
    })


def window_detail(result, choice: int, labels: list, color: dict, config, dark: bool) -> list:
    c = result.windows[choice]
    spectra, others = result.window_spectra[choice], result.interferer_spectra[choice]
    ink = INK_DARK if dark else INK_LIGHT

    fig = go.Figure()
    # Interferers are dashed, in the palette slots after those of the targets (in grey, they could not
    # be told apart)
    palette = SERIES_DARK if dark else SERIES_LIGHT
    for j, itf in enumerate([i for i in c.interferers if i.label in others][:3]):
        grid, alpha = others[itf.label]
        fig.add_trace(go.Scatter(x=grid, y=alpha, name=f"{itf.label} (interferer)",
                                 line=dict(color=palette[(len(labels) + j) % len(palette)], dash="dash", width=1.5),
                                 hovertemplate="α = %{y:.2e}"))
    for g, (grid, alpha) in spectra.items():
        fig.add_trace(go.Scatter(x=grid, y=alpha, name=g, line=dict(color=color[g], width=2),
                                 hovertemplate="α = %{y:.2e}"))
    # selected peaks: a ring in the colour of the gas, and the label in ink (text never takes the
    # colour of a series)
    peaks = [(g, c.peak_position[g], c.peak_alpha[g], c.transmission[g], 14) for g in labels]
    peaks += [(p.species, p.position, p.alpha, p.transmission, 9) for p in c.extra_peaks]
    for g, pos, a, tr, size in peaks:
        main = size == 14
        fig.add_trace(go.Scatter(
            x=[pos], y=[a], mode="markers+text", showlegend=False, hoverinfo="skip", cliponaxis=False,
            marker=dict(symbol="circle-open", size=size, color=color[g], line=dict(width=2.5 if main else 2)),
            text=[f"<b>{g}</b> {100 * (1 - tr):.1f} %" if main else f"{100 * (1 - tr):.1f} %"],
            textposition="top center", textfont=dict(color=ink["primary"] if main else ink["secondary"],
                                                     size=12 if main else 11)))
    fig.update_yaxes(type="log", title="α (cm⁻¹)", exponentformat="power", dtick=1,  # decades only
                     gridcolor=ink["grid"], linecolor=ink["axis"], tickfont=dict(color=ink["muted"]))
    # zooming out stops at the edges of the window, since we only compute the spectrum over its scan width
    fig.update_xaxes(title="wavenumber (cm⁻¹)", tickformat=".2f", range=[c.lo, c.hi], showspikes=True,
                     minallowed=c.lo, maxallowed=c.hi,
                     spikemode="across", spikethickness=1, spikedash="solid", spikecolor=ink["muted"],
                     gridcolor=ink["grid"], linecolor=ink["axis"], tickfont=dict(color=ink["muted"]))
    fig.update_layout(height=440, margin=dict(t=48, b=50, l=60, r=48), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=ink["secondary"])),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=ink["secondary"]),
                      template="plotly_dark" if dark else "plotly_white",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=ink["surface"],
                      hoverlabel=dict(bgcolor=ink["surface"], font=dict(color=ink["primary"])))

    # the key numbers first: where the window is, how much each gas absorbs, and the worst interference
    lo_abs, hi_abs = 100 * (1 - config.transmission_max), 100 * (1 - config.transmission_min)
    tiles = [html.Div([html.Span("Center", className="tile-label"),
                       html.Span(f"{c.center:.3f} cm⁻¹", className="tile-value"),
                       html.Span(f"{1e7 / c.center:.2f} nm", className="tile-note")], className="tile")]
    for g in labels:
        ok = c.transmission_ok[g]
        tiles.append(html.Div([
            html.Span([html.I(className="dot", style={"background": color[g]}), g], className="tile-label"),
            html.Span(f"{100 * (1 - c.transmission[g]):.1f} %", className="tile-value" + ("" if ok else " bad")),
            html.Span("absorption" if ok else f"⚠ outside {lo_abs:g}–{hi_abs:g} %",
                      className="tile-note" + ("" if ok else " bad")),
        ], className="tile"))
    worst = max(c.interference, key=c.interference.get)
    over = c.interference[worst] > config.interference_max
    tiles.append(html.Div([
        html.Span("Max. interference", className="tile-label"),
        html.Span(f"{100 * c.interference[worst]:.1f} %", className="tile-value" + (" bad" if over else "")),
        html.Span(f"on {worst}" + (f" ⚠ above {100 * config.interference_max:g} %" if over else ""),
                  className="tile-note" + (" bad" if over else "")),
    ], className="tile"))

    tools = html.Div([
        html.Span("Zoom", className="tools-label"),
        html.Button("−", title="Zoom out", className="tool", **{"data-plot-tool": "out"}),
        html.Button("+", title="Zoom in", className="tool", **{"data-plot-tool": "in"}),
        html.Button("Reset", title="Show the whole window", className="tool", **{"data-plot-tool": "reset"}),
        html.Span("or drag over the plot", className="tools-hint"),
        html.Button("Download PNG", className="tool tool-right",
                    **{"data-plot-tool": "png", "data-filename": f"window_{c.center:.3f}"}),
    ], className="plot-tools")
    detail = [html.Div(tiles, className="tiles"), tools,
              dcc.Graph(id="spectrum", figure=fig, config=GRAPH_CONFIG, className="graph")]

    gas_rows, red = [], []
    for i, g in enumerate(labels):
        gas_rows.append({"gas": g, "peak (cm⁻¹)": c.peak_position[g], "absorption (%)": 100 * (1 - c.transmission[g]),
                         "interference (%)": 100 * c.interference.get(g, float("nan")),
                         "main interferer": c.main_interferer.get(g) or "–",
                         "T (%/K)": c.temperature_coeff.get(g, float("nan"))})
        if not c.transmission_ok[g]:
            red.append({"if": {"row_index": i, "column_id": "absorption (%)"}, **RED})
    for p in c.extra_peaks:  # they are in the absorption range by construction
        gas_rows.append({"gas": f"{p.species} (other line)", "peak (cm⁻¹)": p.position,
                         "absorption (%)": 100 * (1 - p.transmission), "interference (%)": 100 * p.interference,
                         "main interferer": "–", "T (%/K)": p.temperature_coeff})
    for i, row in enumerate(gas_rows):
        if row["interference (%)"] > 100 * config.interference_max:
            red.append({"if": {"row_index": i, "column_id": "interference (%)"}, **RED})
    detail.append(dash_table.DataTable(
        gas_rows, [{"name": "gas", "id": "gas"}, numeric("peak (cm⁻¹)", 4), numeric("absorption (%)", 2),
                   numeric("interference (%)", 2), {"name": "main interferer", "id": "main interferer"},
                   numeric("T (%/K)", 2)],
        style_data_conditional=red, **RESULT_TABLE))
    notes = []
    if c.extra_peaks:
        notes.append("“Other line” rows: the same gas has a second usable peak in this window, inside the "
                     "absorption range (small ring on the plot). However, it does not change which window is "
                     "shown or its rank. We list it with its own temperature dependence, in case it suits the "
                     "measurement better, for example for an isotope ratio.")
    notes += [f"Ratio {pair}: {k:+.3f} %/K → {1e3 * c.ratio_temperature_error[pair]:.2g} ‰ for "
              f"±{config.temperature_stability_K:g} K" for pair, k in c.ratio_temperature_coeff.items()]
    detail += [html.P(t, className="caption") for t in notes]

    if c.background_limits:
        shown = c.background_limits[:5]
        detail.append(html.H3("Background gases to watch"))
        detail.append(dash_table.DataTable(
            [{"gas": b.molecule, "standard": conc(b.mole_fraction), "limit": conc(b.max_mole_fraction),
              "× standard": times(b.factor), "disturbs": b.target} for b in shown],
            [{"name": col, "id": col} for col in ("gas", "standard", "limit", "× standard", "disturbs")],
            **dict(RESULT_TABLE, style_cell_conditional=[{"if": {"column_id": col}, "textAlign": "right"}
                                                         for col in ("standard", "limit", "× standard")]),
            style_data_conditional=[{"if": {"row_index": i, "column_id": "limit"}, **RED}
                                    for i, b in enumerate(shown) if b.factor < 10]))
        detail.append(html.P(f"Above its limit, the interference on the measured gas exceeds "
                             f"{100 * config.interference_max:g} %, and as a result the window fails. In red: "
                             "less than 10× the standard concentration.", className="caption"))
    return detail


def times(factor: float) -> str:
    """'×2,600': 2 significant digits, with separated thousands, instead of '2.6e+03'."""
    return f"×{float(f'{factor:.2g}'):,.0f}" if factor >= 10 else f"×{factor:.2g}"


# A search worker (spawn) imports this file again as __mp_main__. Therefore, it must not start
# the server, but only see the definitions above.
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501)
