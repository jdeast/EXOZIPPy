"""The extinction law: CCM89 + O'Donnell 94 joined to a near-IR power law
(review 8.9.2) and, past 2.2 micron, to Gordon et al. (2021)'s mid-IR
shape with the silicate features (at the end of this module), used by
EVERY path that reddens a spectrum.

ONE LAW, ONE CONSTANT (review 2.9.26 and the atmosphere review of
2026-12).  The bolometric-correction tables (their A_V axis), the
on-demand column synthesis, the PHOENIX limb-darkening tables (their A_V
axis), the SED figure and Mann's A_Ks all redden with ``TABLE_LAW``: this
family at R_V = ``TABLE_RV`` = 3.1 and alpha = ``TABLE_NIR_ALPHA`` = 1.85
(``a_lambda_over_av_table``).  The fitted-R_V mode reddens with the same
family at the star's own R_V and the sight line's sampled alpha, so at its
start values (R_V 3.1, alpha at its prior center 1.85) it IS the table
mode, up to how the spectrum is sampled.  Magnitudes and optical depths
convert with ``MAG_PER_TAU`` = 2.5 / ln 10 exactly, never a rounded 1.086.

Before this, the tables, the figure and Mann read
``models/extinction_law.ascii`` (EXOFASTv2's table, from Keivan Stassun,
uncited there; byte-identical to $EXOFAST_PATH/sed/extinction_law.ascii).
Its shape matches CCM89 at R_V = 3.1 to ~2% in the optical but runs ~6%
HIGH in J, H and Ks, so a reddened star moved by up to ~0.1 mag in a band
at A_V = 8 when ``fit_rv_dust`` was switched on, even at R_V = 3.1.  The
file is still shipped, read by nothing in the model: it is the law the
2018 Data Challenge's extinctions were measured against
(components/mulensing/conventions.md, "The 2018 Data Challenge is
monochromatic").

THE CONVENTION THAT MATTERS, measured 2026-09-16.  A band's extinction
quoted by a catalog or simulation is usually evaluated at the band's
EFFECTIVE WAVELENGTH, not by integrating across the passband.  For Roman's
W149 (0.90-2.07 micron) the two differ by 17%: effective-wavelength gives
A_Z087/A_W149 = 1.922 and the integral gives 2.250, and the DC2018
simulation's own ratio is 1.924.  The forward model integrates the reddened
spectrum through each passband (conventions.md C29), which is what a real
measurement is.

DO NOT derive R_V from a curve as k_V/(k_B - k_V): R_V is defined on a
REDDENED STAR's B-V, which depends on the star's spectrum, not on the
curve alone.
"""

from __future__ import annotations

import numpy as np

#: Magnitudes per unit optical depth, 2.5 / ln 10 = 1.0857...: A = MAG_PER_TAU
#: tau.  The ONE spelling; the rounded 1.086 put every applied A short by
#: 2.4e-4 relative (review 2.9.26).
MAG_PER_TAU = 2.5 / float(np.log(10.0))

# ---------------------------------------------------------------------------
# The R_V family the SED's fitted-R_V mode builds its law on (sed.md, "The
# spectral mode"; the near-IR power law below replaces its infrared
# segment): Cardelli, Clayton & Mathis (1989), with the optical
# coefficients of O'Donnell (1994).  A_lambda / A_V = a(x) + b(x) / R_V,
# x = 1/lambda in inverse microns, so the law is LINEAR in 1/R_V and the
# SED evaluates it as two fixed arrays and one division -- differentiable in
# R_V and A_V everywhere.  It is normalized at x = 1.82 (0.5495 micron),
# where a = 1 and b = 0 exactly.
#
# Range.  CCM is defined on 0.3 <= x <= 10.  ``ccm89_ab`` extends its IR
# power law (x^1.61) redward of 3.3 micron; the SED's law (below) does not
# use that extension -- it replaces CCM's infrared with a near-IR power law
# and, past 2.2 micron, a measured mid-IR shape with the silicate features.
# Blueward of 0.1 micron (x > 10) x is clamped at 10; the model spectra
# carry essentially no flux there for the stars the grid covers.
# ---------------------------------------------------------------------------

CCM_X_RANGE = (0.0, 10.0)


def _odonnell_optical_ab(x):
    """O'Donnell (1994)'s optical polynomial (a, b) at x = 1/lambda,
    inverse micron (CCM's 1.1 <= x < 3.3 segment)."""
    y = np.asarray(x, float) - 1.82
    a = np.polyval(
        [-0.505, 1.647, -0.827, -1.718, 1.137, 0.701, -0.609, 0.104, 1.0], y
    )
    b = np.polyval(
        [3.347, -10.805, 5.491, 11.102, -7.985, -3.989, 2.908, 1.952, 0.0], y
    )
    return a, b


def ccm89_ab(wavelength_micron):
    """CCM89 + O'Donnell 94 coefficients (a, b), A_lam/A_V = a + b / R_V."""
    x = np.clip(1.0 / np.asarray(wavelength_micron, float), *CCM_X_RANGE)
    a = np.zeros_like(x)
    b = np.zeros_like(x)
    ir = x < 1.1
    a[ir] = 0.574 * x[ir] ** 1.61
    b[ir] = -0.527 * x[ir] ** 1.61
    op = (x >= 1.1) & (x < 3.3)
    a[op], b[op] = _odonnell_optical_ab(x[op])
    uv = (x >= 3.3) & (x < 8.0)
    xu = x[uv]
    hi = xu >= 5.9
    fa = np.where(
        hi, -0.04473 * (xu - 5.9) ** 2 - 0.009779 * (xu - 5.9) ** 3, 0.0
    )
    fb = np.where(hi, 0.2130 * (xu - 5.9) ** 2 + 0.1207 * (xu - 5.9) ** 3, 0.0)
    a[uv] = 1.752 - 0.316 * xu - 0.104 / ((xu - 4.67) ** 2 + 0.341) + fa
    b[uv] = -3.090 + 1.825 * xu + 1.206 / ((xu - 4.62) ** 2 + 0.263) + fb
    fu = x >= 8.0
    xf = x[fu] - 8.0
    a[fu] = -1.073 - 0.628 * xf + 0.137 * xf**2 - 0.070 * xf**3
    b[fu] = 13.670 + 4.257 * xf - 0.420 * xf**2 + 0.374 * xf**3
    return a, b


def a_lambda_over_av_ccm(wavelength_micron, rv):
    """A(lambda)/A_V of the CCM89 + O'Donnell 94 law at R_V = ``rv``."""
    a, b = ccm89_ab(wavelength_micron)
    return a + b / float(rv)


# ---------------------------------------------------------------------------
# THE SED's LAW: CCM89 + O'Donnell 94 blueward of the join, a free near-IR
# power law redward of it (review 8.9.2, ruled 2026-11-09; sed.md, "The
# near-infrared slope").
#
#   x >= 1.1 / micron   A_lam/A_V = a(x) + b(x) / R_V                 (CCM/O'D)
#   x <  1.1 / micron   A_lam/A_V = [a(1.1) + b(1.1) / R_V] (x/1.1)**alpha
#
# The join is CCM's OWN segment boundary, x = 1.1 / micron (0.909 micron),
# and the law is CONTINUOUS there by construction (in value; not in slope,
# like any piecewise law): the power law starts from the optical
# polynomial's value AT the join, a(1.1) and b(1.1) evaluated on the
# optical side.  CCM89 itself is not continuous there -- its infrared
# segment (a = 0.574 x**1.61, b = -0.527 x**1.61) and its optical
# polynomial disagree at x = 1.1 by 0.05% of A_lam/A_V at R_V = 3.1 and
# 0.34% at R_V = 1.5 -- so alpha = CCM_NIR_ALPHA = 1.61 reproduces CCM's
# infrared segment times that one constant, (a(1.1) + b(1.1)/R_V) /
# (0.574 + -0.527/R_V) / 1.1**1.61, and the optical exactly.  The ruling
# asked for both continuity and an exact alpha = 1.61 identity; they cannot
# both hold, and continuity was kept (the optical side is the unchanged,
# fitted part; the near-IR is the free part that starts from it).
# alpha is the sight line's sed.nir_alpha; R_V stays the optical knob.  The
# two separate cleanly: alpha leaves A_I/E(V-I) unchanged and carries
# E(I-J)/E(V-I) and A_V/A_Ks.  Why a second parameter at all: toward the
# bulge one CCM R_V cannot match the optical and near-IR red-clump ratios at
# once (Nataf et al. 2016 find >= 2 degrees of freedom), and the measured
# bulge near-IR slopes are steeper than CCM's 1.61 (Nishiyama et al. 2009,
# ~2.0).  Nataf et al. (2013, sec. 10) tested exactly this family
# (O'Donnell with a modified near-IR exponent).
#
# THE FORM THE GRAPH NEEDS.  The bin centers are fixed, so
#   k(R_V, alpha) = (a + b / R_V) * exp(alpha * L)
# with, per bin, (a, b) = CCM/O'D's own coefficients and L = 0 blueward of
# the join, and (a, b) = the optical polynomial's (a(1.1), b(1.1)) and
# L = ln(x / 1.1) < 0 redward.
# No mask, no branch, no pt.where: one product, smooth in R_V and alpha
# everywhere, and still LINEAR in 1/R_V at fixed alpha -- so the dust
# profile's near/far R_V mix (1/R_eff = f/R_near + (1-f)/R_far) remains an
# exact sum of two layers that share the sight line's alpha.
#
# THE MID-INFRARED SEGMENT (2026-12).  Redward of MID_IR_JOIN_MICRON
# = 2.2 micron the power law gives way to the SHAPE of Gordon et al.
# (2021, ApJ 916, 33)'s Milky Way average 1-32 micron curve -- a power law
# (0.366 lambda**-1.480) plus two modified-Drude silicate features at 9.865
# and 19.973 micron, fit to Spitzer IRS spectra of 75 sight lines -- scaled
# to the family's own value at the join:
#
#   lambda > 2.2   A_lam/A_V = [A/A_V of the family at 2.2] G21(lam)/G21(2.2)
#
# Measured mid-IR curves are GRAYER than any near-IR power law (Indebetouw
# et al. 2005; Wang & Chen 2019; G21), and they carry the 9.7 and 18 micron
# silicate features: at alpha = 1.85 the power law alone gave A_W3/A_V =
# 0.004, against 0.034 here and 0.037 in EXOFASTv2's table.  Only the SHAPE
# is taken from G21, normalized at 2.2 micron, so R_V and alpha still set
# the mid-IR's level through A_2.2/A_V (the mid-IR literature quotes
# A_lam/A_Ks for the same reason: the shape varies far less between sight
# lines than A_Ks/A_V does).  The join sits at the red edge of Ks so the
# Ks/A_V ratio is the power law's.  The law is continuous at the join (in
# value, not slope).  G21's own fit spans 1-32 micron; past 32 micron its
# formula is EXTENDED (a smooth power law plus the 20 micron feature's tail),
# where stellar SEDs carry negligible flux.
#
# In the (a, b, L) form: redward of the join L is frozen at its join value
# and (a, b) are the join's coefficients times G21(lam)/G21(2.2) -- still one
# product, smooth in R_V and alpha and linear in 1/R_V, with no branch in the
# graph (the segment is chosen per FIXED bin center, in numpy).
#
# SEAM: NATAF'S ROMAN-BAND BULGE CURVE.  Nataf's group has announced a mean
# bulge extinction curve in the Roman filters (a table, "late 2026").  When
# it is published it REPLACES this family's role as the bulge law (or, if
# the family reproduces it to the table's stated precision, re-centers the
# sed.nir_alpha prior on it).  The swap point is this function: SpectralBC
# consumes only the per-bin (a, b, L) it returns, so a tabulated curve
# enters as another basis builder of the same contract (and its own law
# name in spectral_bc.LAWS), with no change to the graph.  Reconcile its
# convention first: a table in filter bands is effective-wavelength or
# spectrum-specific, while this model integrates the reddened spectrum
# through each passband (conventions.md C7.1).
# ---------------------------------------------------------------------------

#: CCM's own optical/infrared segment boundary, in inverse microns: the join.
NIR_JOIN_X = 1.1
#: The join as a wavelength, micron (1 / 1.1 = 0.909).
NIR_JOIN_MICRON = 1.0 / NIR_JOIN_X
#: CCM89's infrared exponent (Rieke & Lebofsky 1985): the identity alpha.
CCM_NIR_ALPHA = 1.61


#: Where the near-IR power law gives way to the mid-IR shape, micron.
MID_IR_JOIN_MICRON = 2.2
#: Gordon et al. (2021, ApJ 916, 33), G21_MWAvg: A_lam/A_V = scale
#: lam**-alpha + two modified Drude profiles (amp, center, fwhm, asym), lam
#: in micron.  Values as fit in that paper (dust_extinction's G21_MWAvg).
G21_POWER_LAW = (0.366, 1.480)
G21_SILICATES = (
    (0.06893, 9.865, 2.507, -0.232),
    (0.02684, 19.973, 16.989, -0.273),
)


def _modified_drude(lam, amp, center, fwhm, asym):
    """G21's modified Drude profile: a Drude whose width varies smoothly
    across the feature, ``asym`` = 0 being a standard Drude."""
    gamma = 2.0 * fwhm / (1.0 + np.exp(asym * (lam - center)))
    g = gamma / center
    return amp * g**2 / ((lam / center - center / lam) ** 2 + g**2)


def g21_mid_ir_shape(wavelength_micron):
    """Gordon et al. (2021)'s Milky Way average A_lam/A_V (power law plus
    the 10 and 20 micron silicate features).  Only its SHAPE is used, as
    ``g21_mid_ir_shape(lam) / g21_mid_ir_shape(MID_IR_JOIN_MICRON)``."""
    lam = np.asarray(wavelength_micron, float)
    scale, slope = G21_POWER_LAW
    out = scale * lam ** (-slope)
    for sil in G21_SILICATES:
        out = out + _modified_drude(lam, *sil)
    return out


def ccm89_nir_basis(wavelength_micron):
    """Per-wavelength (a, b, L) of the SED's law:
    A_lam/A_V = (a + b / R_V) exp(alpha L).  Blueward of 0.909 micron (a, b)
    are CCM/O'Donnell's and L = 0; from 0.909 to 2.2 micron they are the
    join's and L = ln(x / 1.1); redward of 2.2 micron L is frozen at its
    2.2 micron value and (a, b) are the join's times Gordon et al. (2021)'s
    mid-IR shape, normalized to 1 at 2.2 micron."""
    wl = np.asarray(wavelength_micron, float)
    if np.any(~np.isfinite(wl)) or np.any(wl <= 0.0):
        raise ValueError(
            "ccm89_nir_basis: wavelengths must be finite and positive "
            f"(micron), got min {np.min(wl)!r}."
        )
    a, b = ccm89_ab(wl)
    x = 1.0 / wl
    ir = x < NIR_JOIN_X
    # The optical side's value AT the join (not ccm89_ab(1/1.1), which
    # round-off can land on the infrared segment).
    a_j, b_j = _odonnell_optical_ab(NIR_JOIN_X)
    a = np.where(ir, a_j, a)
    b = np.where(ir, b_j, b)
    L = np.where(ir, np.log(np.where(ir, x, NIR_JOIN_X) / NIR_JOIN_X), 0.0)
    mid = wl > MID_IR_JOIN_MICRON
    L = np.where(mid, np.log(1.0 / (MID_IR_JOIN_MICRON * NIR_JOIN_X)), L)
    shape = np.where(
        mid,
        g21_mid_ir_shape(np.where(mid, wl, MID_IR_JOIN_MICRON))
        / g21_mid_ir_shape(MID_IR_JOIN_MICRON),
        1.0,
    )
    return a * shape, b * shape, L


def a_lambda_over_av_nir(wavelength_micron, rv, alpha):
    """A(lambda)/A_V of the SED's law (CCM89 + O'Donnell 94 blueward of
    0.909 micron, a lambda**-alpha power law to 2.2 micron, Gordon et al.
    2021's mid-IR shape redward) at R_V = ``rv``."""
    a, b, L = ccm89_nir_basis(wavelength_micron)
    return (a + b / float(rv)) * np.exp(float(alpha) * L)


# ---------------------------------------------------------------------------
# THE TABLES' LAW: the family above at fixed (R_V, alpha).  Every path with
# no sampled R_V reddens with it (module docstring).  TABLE_NIR_ALPHA is
# the center of sed.nir_alpha's prior (sed/defaults.yaml) and TABLE_RV the
# start of sed.rv_dust, so a fitted-R_V run starts on the tables' law; a
# test holds the numbers together (tests/test_one_extinction_law.py).
# TABLE_LAW is recorded in every BC column's provenance (filter_meta
# "extinction"), so a column reddened with any other law -- every column
# before this law, published or synthesized -- is recomputed, never reused.
# ---------------------------------------------------------------------------

TABLE_RV = 3.1
TABLE_NIR_ALPHA = 1.85
TABLE_LAW = (
    "CCM89 + O'Donnell 94, near-IR power law redward of 0.909 micron, "
    "Gordon et al. 2021 mid-IR shape redward of 2.2 micron; "
    f"R_V = {TABLE_RV}, alpha = {TABLE_NIR_ALPHA}"
)


def a_lambda_over_av_table(wavelength_micron):
    """A(lambda)/A_V of the tables' law (``TABLE_LAW``)."""
    return a_lambda_over_av_nir(wavelength_micron, TABLE_RV, TABLE_NIR_ALPHA)
