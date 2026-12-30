import numpy as np
import pytensor.tensor as pt

from ...constants import (
    C_LIGHT_RSUN_PER_DAY,
    C_MPS,
    DENSITY_CONST,
    EARTH_INSOLATION_CGS,
    KEPLER_CONST,
    LOGG_CONST,
    SIGMA_SB_CGS,
    SOLRAD_PER_DAY_TO_MPS,
    TWOPI,
    G,
)
from ...physics_registry import register_physics

# Sphere geometry is not planet-specific, and PHYSICS_REGISTRY is a flat
# namespace keyed by function name -- so "calc_density" must have exactly one
# owner. planet/defaults.yaml still resolves it by name through the registry;
# this import just keeps the name available here too.
from ..star.physics import calc_density  # noqa: F401


@register_physics
def calc_logg_from_mass(mass, radius):
    """
    Calculates surface gravity (logg) from mass and radius.
    mass: planet mass, in solar masses
    radius: solar radii
    returns: cgs (log10)
    Note: this odd form of logg is designed to simplify the symbolic math and chain rule derivatives
    """
    return LOGG_CONST + pt.log10(mass) - 2.0 * pt.log10(radius)


@register_physics
def calc_mass_from_log_q(log_q, star_mass):
    """Planet mass from the sampled log10 mass ratio and the host mass.

    log_q: log10(m_planet / m_host), dimensionless
    star_mass: solar masses
    returns: solar masses (always positive -- see
    Planet._resolve_mass_parameterization for when this coordinate applies)
    """
    return pt.power(10.0, log_q) * star_mass


# Floor on the radicand 1 - cos^2 i of the `fitmsini` coordinate change
# (review 2.14.9).  The CLAUDE.md where-trap rule, and the orbit family's
# ECC_FLOOR / CHORD_RADICAND_FLOOR: the floor goes on the RADICAND, never on
# sin i afterwards, and it must be STRICTLY POSITIVE -- `pt.maximum(x, 0.0)`
# has zero gradient on the clamped side while sqrt'(0) and log'(0) are
# infinite, so a zero floor would rebuild the 0 * inf it exists to prevent.
# cos i is logit-bounded to (-1, 1) and never reaches +/-1 exactly, but
# 1 - cos^2 i rounds to 0.0 in float64 once |cos i| > 1 - 1.1e-16, which the
# logit tail does reach.  1e-30 gives sin i = 1e-15 there: a finite (huge)
# mass that the soft barrier on planet.mass's bounds pulls back, and a finite
# Jacobian.  pt.maximum returns any real radicand bit-for-bit, so no
# inclination a fit can resolve is moved.
SINI_RADICAND_FLOOR = 1e-30


def _sini_radicand(cosi):
    """``1 - cos^2 i``, floored at `SINI_RADICAND_FLOOR`."""
    return pt.maximum(1.0 - pt.sqr(cosi), SINI_RADICAND_FLOOR)


@register_physics
def calc_mass_from_msini(msini, cosi):
    """Planet mass from the sampled minimum mass and the orbit's cos i.

    The `fitmsini` coordinate (review 2.14.9): an RV-only orbit measures
    `m sin i`, so that is what is sampled, and the mass is `msini / sin i`.
    Never divides by an unfloored sin i -- see SINI_RADICAND_FLOOR.  Internal
    units in and out (solMass), signed like `msini` (a linear-mass planet may
    cross zero, and so may its minimum mass).
    """
    return msini / pt.sqrt(_sini_radicand(cosi))


def msini_log_jacobian(cosi):
    """``log sin i`` -- what sampling `(msini, cos i)` costs the mass prior.

    `mass = msini / sin i` at fixed cos i, so `|d mass / d msini| = 1/sin i`
    and a density flat in `(mass, cos i)` is `1/sin i` in `(msini, cos i)`.
    `Planet.build_likelihood` therefore ADDS `-log sin i` (i.e. subtracts
    what this returns) to keep the prior uniform in linear mass and in cos i
    -- the prior a `linear` planet has, so the switch moves no posterior.
    Same floored radicand as `calc_mass_from_msini`.
    """
    return 0.5 * pt.log(_sini_radicand(cosi))


# Floor on the host radius inside the planet-radius base prior's log.  The
# CLAUDE.md where-trap rule again: the floor goes on the log's ARGUMENT and is
# STRICTLY POSITIVE.  star.radius defaults to a logit bound of [0.1, 2000]
# solRad and never reaches 0 there, but a user may widen the bound to 0 or
# drop it for a Gaussian, and log(R*) of a non-positive radius is -inf/NaN.
# pt.maximum returns every physical radius bit-for-bit.  Internal unit solRad.
STAR_RADIUS_LOG_FLOOR = 1e-30


def radius_base_prior_logp(star_radius):
    """The base prior on a SAMPLED planet radius -- THE one place it is chosen.

    `Parameter`'s logit transform already makes a bounded, sampled
    `planet.radius` exactly uniform in physical R_P (its section-C
    correction).  What this returns is ADDED on top of that, per planet, by
    `Planet._add_radius_prior`, so it is the log-density of the chosen base
    prior RELATIVE TO uniform in R_P.

    Today: uniform in p = R_P / R_* (EXOFASTv2's convention, which steps in
    p with a flat prior).  At fixed R_*, `|dp/dR_P| = 1/R_*`, so a density
    flat in (p, R_*) is `1/R_*` in (R_P, R_*): the term is `-log R_*`.
    Without it the prior is uniform in R_P, i.e. `R_*` times uniform in p,
    which tilts a transit fit toward a larger, less dense star (and so a
    larger impact parameter and a larger p).

    A different base prior is a change HERE (and to the three strings next to
    the call in `Planet._add_radius_prior`, which describe it): e.g. uniform
    in log R_P would be `-log R_P`, which needs the planet radius as an
    argument.  ``star_radius`` is the host radius per planet, solRad.

    A planet that SAMPLES p (`fitp`, #624) needs no term at all: its logit
    transform is already uniform in p, which is exactly this prior.  A
    different base prior would need its own term there too (this function
    plus log R_*), and `tests/test_fitp.py` fails until it gets one.
    """
    return -pt.log(pt.maximum(star_radius, STAR_RADIUS_LOG_FLOOR))


@register_physics
def calc_m_total(planet_mass, star_mass):
    return pt.maximum(star_mass + planet_mass, 1e-9)


@register_physics
# The parameter this feeds is named `a` (user unit AU); the FUNCTION keeps
# the arsun name because it computes the internal value, which is in solRad
# -- the one layer where the unit is fixed by convention rather than config.
def calc_arsun(m_total, period):
    m13 = pt.power(m_total, 1.0 / 3.0)
    p2 = pt.sqr(period)
    p23 = pt.power(p2, 1.0 / 3.0)
    return KEPLER_CONST * m13 * p23


@register_physics
def calc_arstar(a, rstar):
    return a / rstar


@register_physics
def calc_p(radius, star_radius):
    return radius / star_radius


@register_physics
def calc_radius_from_p(p, star_radius):
    """Planet radius from the sampled radius ratio (`fitp`, #624).

    Internal units: `star_radius` in solRad, so the radius is in solRad.
    """
    return p * star_radius


@register_physics
def calc_msini(mass, sini):
    """Minimum mass, M_P sin i (EXOFASTv2 derivepars.pro's msini).

    Internal units in and out (solMass), like `mass`; defaults.yaml converts
    to the user's unit.  Signed like `mass`: a linear-mode planet may cross
    zero, and so does its minimum mass.
    """
    return mass * sini


@register_physics
# Not `calc_q`: PHYSICS_REGISTRY is a flat namespace and mulensing owns that
# name for the lens mass ratio (see components.md, "Physics registry").
def calc_planet_mass_ratio(mass, star_mass):
    """q = M_P / M_*, in linear form for EVERY planet (derivepars.pro's q).

    The log_q mass mode samples log10 of this and reports that coordinate,
    but a linear-mode planet has no log_q at all, so without this row the
    mass ratio of every RV- or astrometry-measured planet went unreported.
    """
    return mass / star_mass


@register_physics
def calc_K(mass, m_total, ecc, a, sini, period):
    ecc_factor = 1.0 / pt.sqrt(1.0 - pt.sqr(ecc))
    return 2.0 * np.pi * (a * sini * (mass / m_total) * ecc_factor / period)


# ----------------------------------------------------------------------
# Transit and occultation durations (review 8.8.7).
#
# Winn (2010, "Transits and Occultations", arXiv:1001.2010) eqs 14-16, with
# the eccentricity correction of his eq 16:
#
#   T_14 = (P/pi) arcsin[ sqrt((1+p)^2 - b^2) / (a/R* sin i) ] * K_e
#   T_23 = (P/pi) arcsin[ sqrt((1-p)^2 - b^2) / (a/R* sin i) ] * K_e
#
# with K_e = sqrt(1-e^2)/(1 + e sin omega) at the PRIMARY transit and
# sqrt(1-e^2)/(1 - e sin omega) at the occultation, because the planet sits
# at r = a(1-e^2)/(1 +/- e sin omega) at the two conjunctions.  From those
# two, EXOFASTv2's derivepars.pro convention:
#
#   T_FWHM = (T_14 + T_23)/2      tau = (T_14 - T_23)/2
#
# i.e. the half-depth duration and the ingress/egress duration.
#
# These moved here from `transit.py`, which built them inline as bare
# Deterministics.  They are geometry, not photometry: every input is a
# planet or orbit parameter, nothing about a light curve enters, and an
# RV-only fit has just as well-defined a transit duration -- which is the
# whole point of review 8.8.7's inference path, where a published duration
# CONSTRAINS e and omega through a Gaussian on the derived parameter.  Having
# them on `planet` also gives them table rows, LaTeX macros, units and a
# user-settable prior, none of which a hand-built Deterministic has.
#
# EXOFASTv2's `tt` (the time of minimum projected separation) is not here:
# it is a time on the orbit, checked against tc2tt.pro and sampled by
# default on a transit-timed orbit (orbit/physics.py `tt_minus_tc`;
# orbit.md, "Sampling the transit time").
#
# The floor below is `transit.py`'s `_GEOM_EPS`, carried over unchanged: it
# keeps the arcsin arguments strictly inside (-1, 1), where the derivative is
# finite, and the denominators away from zero, so a leapfrog excursion cannot
# put a NaN in the gradient.  Values at any real posterior mode are orders of
# magnitude away from it.
# ----------------------------------------------------------------------

_GEOM_EPS = 1e-6

# Floor on the contact-duration radicand `(1 +/- p)^2 - b^2` (review 1.8.11).
# It was 0.0, which obeys half of the house rule (floor the radicand, never
# the result) and breaks the other half (the floor must be STRICTLY
# POSITIVE; CLAUDE.md's where-trap invariant, reviews 1.8.2/1.8.5/1.8.10):
# the clip's zero gradient on the clamped side times `sqrt'(0) = inf` made
# every derived duration's gradient NaN across the grazing regime (T_23) and
# off the disc (T_14), so a user `{mu, sigma}` on a duration -- review 8.8.7's
# inference path -- NaN'd the whole logp gradient there.  1e-30 as for
# CHORD_RADICAND_FLOOR: sqrt gives 1e-15, a duration of ~P * 1e-16 / (a/R*),
# i.e. zero to working precision, and any real radicand passes the clip
# bit-for-bit.  The value is no longer EXACTLY zero where no contact exists,
# so a caller that needs to know whether one does asks `contact_radicand`
# rather than testing a duration against 0.0.
CONTACT_RADICAND_FLOOR = 1e-30


def _conjunction_denominator(esinw, secondary, xp=pt):
    """`1 + e sin omega` at the transit, `1 - e sin omega` at the eclipse."""
    signed = -esinw if secondary else esinw
    return xp.clip(1.0 + signed, _GEOM_EPS, np.inf)


def contact_radicand(ar, cosi, ecc, esinw, p, secondary, edge, xp=pt):
    """``(1 + edge p)^2 - b^2`` at one conjunction, UNFLOORED.

    Positive iff the contacts `edge` names exist (1st/4th for `edge = +1`,
    2nd/3rd for `-1`).  The sibling of `chord_radicand` and
    `vcve_discriminant`: `contact_duration` floors it at
    CONTACT_RADICAND_FLOOR, so its duration is only ~0 where no contact
    exists, and this is what a caller asks when it needs the honest answer
    (the timing seed in `orbit/symbolic_physics.py`).
    """
    denom = _conjunction_denominator(esinw, secondary, xp=xp)
    impact = ar * cosi * (1.0 - ecc * ecc) / denom
    edge_sum = 1.0 + edge * p
    return edge_sum * edge_sum - impact * impact


def contact_duration(
    ar, cosi, sini, ecc, esinw, p, period, secondary, edge, xp=pt
):
    """One of Winn 2010's two arcsin durations.

    `edge` is `+1` for the 1st-to-4th contact duration (radius sum, T_14) and
    `-1` for the 2nd-to-3rd (radius difference, T_23).  `secondary` selects
    the occultation conjunction.

    Backend-agnostic through `xp=`, the `skyframe.py` idiom, and that is not
    decoration: review 8.8.7's seed solver has to evaluate exactly the
    duration the likelihood does, from inside the relaxation engine, where
    there is no tensor graph.  A numpy transcription would be a second copy
    of the physics free to drift from this one -- and the seed and the
    likelihood disagreeing about the duration is precisely the failure the
    seeding exists to prevent.  Only `xp.clip`, `xp.sqrt`, `xp.abs` and
    `xp.arcsin` are used, which numpy and pytensor spell identically;
    `pt.sqr` deliberately is not.
    """
    denom = _conjunction_denominator(esinw, secondary, xp=xp)
    ecc_factor = xp.sqrt(xp.clip(1.0 - ecc * ecc, _GEOM_EPS, 1.0))
    radicand = xp.clip(
        contact_radicand(ar, cosi, ecc, esinw, p, secondary, edge, xp=xp),
        CONTACT_RADICAND_FLOOR,
        np.inf,
    )
    arg = xp.clip(
        xp.sqrt(radicand) / xp.clip(xp.abs(sini * ar), _GEOM_EPS, np.inf),
        -1.0 + _GEOM_EPS,
        1.0 - _GEOM_EPS,
    )
    return (period / np.pi) * xp.arcsin(arg) * ecc_factor / denom


def _contact_duration(ar, cosi, sini, ecc, esinw, p, period, secondary, edge):
    return contact_duration(
        ar, cosi, sini, ecc, esinw, p, period, secondary, edge, xp=pt
    )


def duration_pair(ar, cosi, sini, ecc, esinw, p, period, secondary, xp=pt):
    """`(T_14, T_23)` at one conjunction -- the pair every duration is made of."""
    kw = dict(secondary=secondary, xp=xp)
    return (
        contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=1.0, **kw
        ),
        contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=-1.0, **kw
        ),
    )


@register_physics
def calc_impact_secondary(ar, cosi, ecc, esinw):
    """Occultation impact parameter -- `calc_b` at the other conjunction.

    The planet is at `r = a(1-e^2)/(1 - e sin omega)` there, so this is
    `calc_b` with the sign of `e sin omega` flipped.  A separate function and
    not a flag on `calc_b`, because a manifest entry names one function and
    the two are different parameters (`b` and `bs`).
    """
    return (
        ar * cosi * (1.0 - pt.sqr(ecc)) / _conjunction_denominator(esinw, True)
    )


@register_physics
def calc_t14(ar, p, cosi, sini, ecc, esinw, period):
    """Total transit duration, 1st to 4th contact."""
    return _contact_duration(
        ar, cosi, sini, ecc, esinw, p, period, secondary=False, edge=1.0
    )


@register_physics
def calc_t14s(ar, p, cosi, sini, ecc, esinw, period):
    """Total occultation duration, 1st to 4th contact."""
    return _contact_duration(
        ar, cosi, sini, ecc, esinw, p, period, secondary=True, edge=1.0
    )


@register_physics
def calc_tfwhm(ar, p, cosi, sini, ecc, esinw, period):
    """FWHM transit duration, `(T_14 + T_23)/2`."""
    kw = dict(secondary=False)
    return 0.5 * (
        _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=1.0, **kw
        )
        + _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=-1.0, **kw
        )
    )


@register_physics
def calc_tfwhms(ar, p, cosi, sini, ecc, esinw, period):
    """FWHM occultation duration, `(T_{S,14} + T_{S,23})/2`."""
    kw = dict(secondary=True)
    return 0.5 * (
        _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=1.0, **kw
        )
        + _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=-1.0, **kw
        )
    )


@register_physics
def calc_tau(ar, p, cosi, sini, ecc, esinw, period):
    """Ingress/egress transit duration, `(T_14 - T_23)/2`."""
    kw = dict(secondary=False)
    return 0.5 * (
        _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=1.0, **kw
        )
        - _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=-1.0, **kw
        )
    )


@register_physics
def calc_taus(ar, p, cosi, sini, ecc, esinw, period):
    """Ingress/egress occultation duration, `(T_{S,14} - T_{S,23})/2`."""
    kw = dict(secondary=True)
    return 0.5 * (
        _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=1.0, **kw
        )
        - _contact_duration(
            ar, cosi, sini, ecc, esinw, p, period, edge=-1.0, **kw
        )
    )


@register_physics
def calc_max_ecc(ar, p):
    return 1.0 - 1.0 / ar - p / ar


# ----------------------------------------------------------------------
# A priori transit and eclipse probabilities (Winn 2010 eq 9; EXOFASTv2
# derivepars.pro's pt/ptg/ps/psg).  For an isotropic orientation, the
# probability that the planet's disk overlaps the star's at conjunction is
#
#   P = (R_* +/- R_P) / r_conj = (1 +/- p)/(a/R_*) * (1 +/- e sin omega)/(1 - e^2)
#
# with `+p` counting grazing geometries (any overlap) and `-p` only full
# ones (non-grazing), and r_conj = a(1-e^2)/(1 +/- e sin omega) the
# star-planet separation at the transit (+) or eclipse (-) conjunction --
# the same two denominators the durations above use, so
# `_conjunction_denominator` is reused for the sign.  The (1 - e^2) floor is
# `contact_duration`'s.  These are probabilities only for ar large enough
# that the expression stays below 1; Winn's formula is not clipped and
# neither is this, since a value above 1 at a grazing-geometry start is a
# legitimate readout, not a NaN.
# ----------------------------------------------------------------------


def _conjunction_probability(ar, p, ecc, esinw, secondary, edge):
    """One of the four Winn 2010 eq 9 probabilities.

    `edge` is `+1` for any overlap (grazing included) and `-1` for a full
    transit; `secondary` selects the eclipse conjunction.
    """
    numer = _conjunction_denominator(esinw, secondary)
    one_minus_e2 = pt.clip(1.0 - pt.sqr(ecc), _GEOM_EPS, 1.0)
    return (1.0 + edge * p) / ar * numer / one_minus_e2


@register_physics
def calc_ptg(ar, p, ecc, esinw):
    """A priori transit probability, grazing geometries included."""
    return _conjunction_probability(
        ar, p, ecc, esinw, secondary=False, edge=1.0
    )


@register_physics
def calc_pt(ar, p, ecc, esinw):
    """A priori non-grazing (full) transit probability."""
    return _conjunction_probability(
        ar, p, ecc, esinw, secondary=False, edge=-1.0
    )


@register_physics
def calc_psg(ar, p, ecc, esinw):
    """A priori eclipse probability, grazing geometries included."""
    return _conjunction_probability(
        ar, p, ecc, esinw, secondary=True, edge=1.0
    )


@register_physics
def calc_ps(ar, p, ecc, esinw):
    """A priori non-grazing (full) eclipse probability."""
    return _conjunction_probability(
        ar, p, ecc, esinw, secondary=True, edge=-1.0
    )


# ----------------------------------------------------------------------
# Irradiation (EXOFASTv2 derivepars.pro's teq and fave).
#
#   T_eq = T_eff * sqrt(R_* / (2 a))
#
# is the equilibrium temperature of a zero-albedo planet that re-radiates
# over its whole surface (f = 1, A_B = 0 in the general
# T_eff sqrt(R_*/a) [f (1 - A_B)]^(1/4)); it is evaluated at the semi-major
# axis, i.e. without the eccentricity average -- both as EXOFASTv2 has it.
#
#   <F> = sigma_sb T_eff^4 (R_*/a)^2 / sqrt(1 - e^2)
#
# is the time-averaged incident flux over an eccentric orbit: by Kepler's
# second law (r^2 dnu/dt = 2 pi a b / P) the time average of (a/r)^2 is
# exactly (1 - e^2)^(-1/2) (Williams & Pollard 2002, IJAsB 1, 61), so
# the average flux RISES with e.  Do not "restore" the 1/(1 + e^2/2)^2
# that EXOFASTv2's derivepars.pro carried until 2026-10: that is the flux at the time-averaged separation
# a (1 + e^2/2), which falls with e, is wrong already at O(e^2) and is
# low by 1.46x at e = 0.5 and 5.2x at e = 0.92.  EXOFASTv2 reports it in
# 10^9 erg s-1 cm-2; this one reports it in units of Earth's insolation
# (constants.EARTH_INSOLATION_CGS, 1361 W m-2), so the sigma_sb and the
# unit both live in cgs and the ratio is dimensionless.  No conversion is
# declared in defaults.yaml because "Earth insolation" is not an astropy
# unit -- the physics function IS the unit.
# ----------------------------------------------------------------------


@register_physics
def calc_delta(p):
    """Geometric transit depth, (R_P/R_*)^2 -- no limb darkening.

    EXOFASTv2's `delta`.  Its `depth` (the flux decrement at mid-transit
    with the band's limb darkening) is a different quantity and is not
    ported here: it needs a band, and a planet may transit in several.
    """
    return pt.sqr(p)


# Tidal circularization timescale, Adams & Laughlin (2006) eq 2 as
# EXOFASTv2's derivepars.pro evaluates it, with the planet's tidal quality
# factor fixed at Q_P = 1e6:
#
#   tau_circ = (4 Q_P / 63) sqrt(a^3 / (G M_*)) (M_P / M_*) (a / R_P)^5
#              (1 - e^2)^(13/2) / (1 + 6 e^2)
#
# sqrt(a^3 / (G M_*)) is in DAYS in the internal unit system (a in solRad,
# M_* in solMass, G in solRad^3 solMass^-1 d^-2), so the only conversion is
# days -> Gyr, which the physics applies because "Gyr" IS the declared unit
# (defaults.yaml keeps user and internal unit both Gyr, like fave).  Q_P is
# not a fitted or configurable quantity in either code: a planet's tidal Q
# is unknown to an order of magnitude, and the reported timescale carries
# that caveat by construction.
TIDAL_QP = 1.0e6
DAYS_PER_GYR = 365.25e9


@register_physics
def calc_tcirc(a, ar, p, mass, star_mass, ecc):
    """Tidal circularization timescale (Gyr); signed like mass."""
    e2 = pt.sqr(ecc)
    tau_days = (
        (4.0 * TIDAL_QP / 63.0)
        * pt.sqrt(pt.power(a, 3) / (G * star_mass))
        * (mass / star_mass)
        * pt.power(ar / p, 5)
        * pt.power(1.0 - e2, 6.5)
        / (1.0 + 6.0 * e2)
    )
    return tau_days / DAYS_PER_GYR


@register_physics
def calc_omegagr(a, star_mass, period, ecc):
    """General-relativistic apsidal precession rate, in rad/day.

    omega_dot = 3 G M_* n / (a c^2 (1 - e^2)), n = 2 pi / P -- the
    Einstein precession as derivepars.pro writes it (host mass alone in
    the numerator; the mean motion carries the total mass through P).
    Internal rad/day; defaults.yaml reports deg/century, EXOFASTv2's unit,
    through the `century` unit exozippy/units.py registers with astropy.
    Mercury: 43 arcsec/century.
    """
    n = TWOPI / period
    return (
        3.0
        * G
        * star_mass
        * n
        / (a * pt.sqr(C_LIGHT_RSUN_PER_DAY) * (1.0 - pt.sqr(ecc)))
    )


@register_physics
def calc_teq(teff, ar):
    """Equilibrium temperature (K): zero albedo, full redistribution."""
    return teff * pt.sqrt(1.0 / (2.0 * ar))


@register_physics
def calc_fave(teff, ar, ecc):
    """Time-averaged incident flux, in units of Earth's insolation."""
    flux_cgs = (
        SIGMA_SB_CGS
        * pt.power(teff, 4)
        / pt.sqr(ar)
        / pt.sqrt(1.0 - pt.sqr(ecc))
    )
    return flux_cgs / EARTH_INSOLATION_CGS


# Bolometric approximation of the Doppler beaming factor (Faigler & Mazeh
# 2011, eq. 1: A_beam = (4-alpha)*K/c, with the bandpass-dependent spectral
# index alpha set to 0). Confirmed against EXOFASTv2's step2pars.pro line
# 260, which uses beam = 4*K/c -- i.e. alpha_beam=1, not alpha=0 as the
# 2011 paper's bolometric case would give. alpha_beam's true value runs
# 0.8-1.2 depending on bandpass, but EXOFASTv2 fixes it at 1 (factor of 4),
# so we match that rather than the paper's exact bolometric limit.
BEAM_FACTOR = 4.0


@register_physics
def calc_beam_from_K(K):
    """Doppler beaming amplitude (ppm) from the RV semi-amplitude K.

    K arrives in its internal unit (solRad/d, see planet/defaults.yaml);
    converted to m/s before forming the dimensionless K/c ratio.

    step2pars.pro:258 itself stores the dimensionless 4*K/c straight into
    a field documented (and later consumed elsewhere) as ppm -- it never
    multiplies by 1e6, so downstream code that treats it as ppm silently
    divides by 1e6 again to compensate. That's a bug in EXOFASTv2, not a
    convention to match: the `* 1e6` here is the physically correct ppm
    value, so a future exofast_tran.pro parity check should NOT "fix"
    this back down to match step2pars.pro's unscaled number.
    """
    k_mps = K * SOLRAD_PER_DAY_TO_MPS
    return BEAM_FACTOR * (k_mps / C_MPS) * 1e6


# --- Chen & Kipping 2017 mass-radius relation -------------------------------
# Ported from EXOFASTv2's massradius_chen.pro (Chen & Kipping 2017, ApJ 834,
# 17, Table 2).
# https://ui.adsabs.harvard.edu/abs/2017ApJ...834...17C/abstract
# A continuous broken power law R(M) in Earth units: the segment
# normalizations chain so adjacent segments meet at the break masses.
# Segments: Terran worlds (<= 2.04 Mearth) / Neptunian worlds (<= 0.414
# Mjup) / Jovian worlds (<= 0.08 Msun) / Stars.

CHEN_MASS_BREAKS = (2.04, 131.58079, 26644.8321)  # Mearth
CHEN_EXPONENTS = (0.279, 0.589, -0.044, 0.881)
# Per-segment scatter, as a fraction of the predicted radius.
CHEN_RP_FRAC = (0.0403, 0.1460, 0.0737, 0.0443)

_CHEN_T1, _CHEN_T2, _CHEN_T3 = CHEN_MASS_BREAKS
_CHEN_S1, _CHEN_S2, _CHEN_S3, _CHEN_S4 = CHEN_EXPONENTS
# Table 1's C = 0.00346 (log10 Rearth at 1 Mearth), so the Terran
# normalization is 10**C = 1.008, not EXOFASTv2's former 1.0 (0.8%, about
# 0.2 sigma of the Terran scatter; every chained segment moves with it).
_CHEN_N1 = 10**0.00346
_CHEN_N2 = _CHEN_N1 * _CHEN_T1 ** (_CHEN_S1 - _CHEN_S2)
_CHEN_N3 = _CHEN_N2 * _CHEN_T2 ** (_CHEN_S2 - _CHEN_S3)
_CHEN_N4 = _CHEN_N3 * _CHEN_T3 ** (_CHEN_S3 - _CHEN_S4)

# The radius above which the relation stops naming one mass (review 2.8.18).
# Below the Jovian segment's smallest radius, R(T3) = 11.33 Rearth (1.011
# RJ), R(M) rises monotonically and a radius picks one mass.  At and above it
# the Jovian segment (slope -0.044, nearly flat), the top of the Neptunian
# one and the stellar one all reach the same radius, so a radius-only
# constraint leaves the mass spread over decades with kinks at the breaks,
# and NUTS does not mix it.  The edge is R(T3) less three of the Jovian
# segment's fractional scatters, 8.82 Rearth (0.79 RJ): a planet that size
# reaches the degenerate band within the relation's own 3 sigma.
CHEN_DEGENERATE_RPEARTH = (
    _CHEN_N3 * _CHEN_T3**_CHEN_S3 * (1.0 - 3.0 * CHEN_RP_FRAC[2])
)


@register_physics
def calc_chen_radius(mpearth):
    """Chen & Kipping 2017 predicted radius (Rearth) from mass (Mearth).

    mpearth must be positive: every switch branch (and its gradient) is
    evaluated for every input, and a non-integer power of a negative mass
    is NaN.  Callers clip first (EXOFASTv2 uses mpearth > 1d-10).
    """
    return pt.switch(
        mpearth <= _CHEN_T1,
        _CHEN_N1 * mpearth**_CHEN_S1,
        pt.switch(
            mpearth <= _CHEN_T2,
            _CHEN_N2 * mpearth**_CHEN_S2,
            pt.switch(
                mpearth <= _CHEN_T3,
                _CHEN_N3 * mpearth**_CHEN_S3,
                _CHEN_N4 * mpearth**_CHEN_S4,
            ),
        ),
    )


@register_physics
def calc_chen_radius_sigma(mpearth):
    """Scatter (Rearth) of the Chen & Kipping prediction at mass mpearth.

    Fractional per segment, so it scales with the prediction.  Same
    positive-mass requirement as calc_chen_radius.
    """
    frac = pt.switch(
        mpearth <= _CHEN_T1,
        CHEN_RP_FRAC[0],
        pt.switch(
            mpearth <= _CHEN_T2,
            CHEN_RP_FRAC[1],
            pt.switch(
                mpearth <= _CHEN_T3,
                CHEN_RP_FRAC[2],
                CHEN_RP_FRAC[3],
            ),
        ),
    )
    return calc_chen_radius(mpearth) * frac


@register_physics
def calc_epoch_offsets(coeff, basis):
    """Per-epoch transit offsets from their sampled coefficients:
    ``basis @ coeff`` (components/planet/ttv.md).  ``basis`` is the
    planet's fixed block-diagonal map (``EpochOffsets.block_basis``),
    orthonormal columns that span only the non-degenerate combinations
    where every observed epoch carries the offset."""
    return pt.dot(basis, coeff)
