"""Line-width physics.

All the widths returned here are FULL widths at half maximum (FWHM), in cm^-1.
However, HITRAN's gamma_air / gamma_self columns are HALF widths (HWHM) at
T_ref = 296 K and p_ref = 1 atm. Therefore, we double them explicitly below, and
this step must not be skipped.

Note that we corrected the initial sketch here: the Doppler broadening depends on
the temperature and the molecular mass ONLY, and never on pressure (so
"gamma_dop * P_atm" does not exist). On the other hand, the pressure (collisional)
broadening is the air + self term. The two mechanisms are independent, and as a
result they combine into a Voigt profile, not into a plain sum.
"""
from __future__ import annotations

from math import log, sqrt

import numpy as np

from hapi import EnvironmentDependency_Gamma0, cBolts, cc, molecularMass

from .constants import P_REF, T_REF

_AMU_TO_G = 1.66053873e-24  # 1 amu in grams (CGS, so that it matches hapi.cBolts and cc)


def doppler_fwhm(nu0: float, molec_id: int, iso_id: int, T: float) -> float:
    """Gaussian Doppler FWHM (cm^-1) at temperature T (K). It does not depend on pressure."""
    m_grams = molecularMass(molec_id, iso_id) * _AMU_TO_G
    return nu0 * sqrt(8 * log(2) * cBolts * T / (m_grams * cc**2))


def lorentz_fwhm(gamma_air: float, gamma_self: float, n_air: float,
                  T: float, P: float, self_fraction: float) -> float:
    """Collisional (pressure) FWHM (cm^-1).

    gamma_air, gamma_self: the HITRAN reference HWHM (cm^-1/atm at 296 K and 1 atm).
    self_fraction: the mole fraction of the absorber itself. In other words, its
    partial pressure is self_fraction * P, and we treat the rest of P as air.
    We apply n_air to both terms. Indeed, the HITRAN .par files do not give a
    separate n_self, so this is the standard approximation.
    """
    gamma0_ref = (1 - self_fraction) * gamma_air + self_fraction * gamma_self
    hwhm = EnvironmentDependency_Gamma0(gamma0_ref, T, T_REF, P, P_REF, n_air)
    return 2 * hwhm


def voigt_fwhm(fwhm_lorentz, fwhm_gauss):
    """Voigt FWHM from the approximation of Olivero & Longbothum (1977), accurate to about
    0.02 %. It works on scalars as well as on numpy arrays."""
    return 0.5346 * fwhm_lorentz + np.sqrt(0.2166 * fwhm_lorentz**2 + fwhm_gauss**2)  # arrays work too


def voigt_peak_height(fwhm_lorentz, fwhm_gauss):
    """Peak value (cm) of the area-normalised Voigt profile, from the pseudo-Voigt
    approximation (mixing of Ida, Ando & Toraya 2000). It is accurate to about 1 %, which is
    enough to ESTIMATE the peak absorption of a line from its intensity, before we compute
    any spectrum. It works on scalars as well as on arrays."""
    f_v = voigt_fwhm(fwhm_lorentz, fwhm_gauss)
    r = fwhm_lorentz / f_v
    eta = 1.36603 * r - 0.47719 * r**2 + 0.11116 * r**3
    return eta * 2 / (np.pi * f_v) + (1 - eta) * 2 * np.sqrt(log(2) / np.pi) / f_v
