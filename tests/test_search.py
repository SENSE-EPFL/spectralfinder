"""Regression tests: uv run pytest

The fast tests check the building blocks and the validation of the inputs. The SubOcean test
runs the validation case of the report (Section 5.1) over the tuning range of the laser, in
about 5 s, with the line lists cached in data/ (fill it once with uv run scripts/prefetch.py).
Without them, it is skipped."""
from pathlib import Path

import pandas as pd
import pytest

from hitran_tool import SearchConfig, TargetSpecies, find_combined_windows
from hitran_tool.broadening import voigt_fwhm
from hitran_tool.species import ATM_STANDARD_CSV, load_background, percent_to_fraction, ppm_to_fraction
from hitran_tool.windows import _range_penalty

DATA = Path(__file__).resolve().parent.parent / "data"


def test_range_penalty_counts_decades():
    """Distance to the absorption range: 10 times too weak or too strong both cost 1, inside costs 0."""
    tmin, tmax = 0.80, 0.99
    tau_lo, tau_hi = 0.01005033585, 0.2231435513  # -ln(0.99), -ln(0.80)
    assert _range_penalty(0.1, tmin, tmax) == 0.0
    assert _range_penalty(tau_lo / 10, tmin, tmax) == pytest.approx(1.0)
    assert _range_penalty(tau_hi * 100, tmin, tmax) == pytest.approx(2.0)


def test_voigt_fwhm_limits():
    """Olivero and Longbothum: a pure Gaussian or a pure Lorentzian keeps its own width."""
    assert voigt_fwhm(0.0, 0.012) == pytest.approx(0.012)
    assert voigt_fwhm(0.012, 0.0) == pytest.approx(0.012, rel=1e-4)


def test_default_absorption_range_is_1_to_20_percent():
    """The same defaults as the web app and Table 1 of the report."""
    config = SearchConfig(sigma_min=4394.65, sigma_max=4401.65, L_cm=7.5e5)
    assert 1 - config.transmission_max == pytest.approx(0.01)
    assert 1 - config.transmission_min == pytest.approx(0.20)


def test_mole_fraction_above_one_is_rejected():
    config = SearchConfig(sigma_min=4394.65, sigma_max=4401.65, L_cm=7.5e5)
    with pytest.raises(ValueError, match="at most 1"):
        find_combined_windows([TargetSpecies("H2O", 1.5)], config)


def test_app_rejects_concentration_above_100_percent():
    import app

    rows = pd.DataFrame([{"molecule": "H2O", "concentration": 150.0, "unit": "%", "isotope": 1},
                         {"molecule": "CH4", "concentration": 10.0, "unit": "ppm", "isotope": 1}])
    targets, errors = app.targets_from_table(rows)
    assert targets == [("CH4", pytest.approx(1e-5), 1)]
    assert errors == ["H2O: concentration above 100 %"]


@pytest.mark.skipif(not all((DATA / f"{m}.lines.npz").exists() for m in ("CH4", "N2O", "H2O")),
                    reason="no line lists cached in data/ (uv run scripts/prefetch.py)")
def test_subocean_window_is_found():
    """Report, Section 5.1: over the tuning range of its laser, the only window returned is the
    one of SubOcean, with the absorptions of the report."""
    targets = [TargetSpecies("CH4", ppm_to_fraction(10)), TargetSpecies("N2O", ppm_to_fraction(1)),
               TargetSpecies("H2O", percent_to_fraction(30))]
    config = SearchConfig(sigma_min=4394.65, sigma_max=4401.65, L_cm=7.5e5, delta_sigma=0.55,
                          T=313.15, P=30 / 1013.25)
    result = find_combined_windows(targets, config, load_background(ATM_STANDARD_CSV))

    assert len(result.windows) == 1
    w = result.windows[0]
    assert w.lo <= 4398.15 <= w.hi
    assert w.center == pytest.approx(4397.997, abs=0.01)
    assert all(w.transmission_ok.values())
    assert max(w.interference.values()) <= 0.05
    absorption = {name: 100 * (1 - tr) for name, tr in w.transmission.items()}
    assert absorption["CH4"] == pytest.approx(7.84, abs=0.1)
    assert absorption["N2O"] == pytest.approx(3.80, abs=0.1)
    assert absorption["H2O"] == pytest.approx(1.75, abs=0.1)
