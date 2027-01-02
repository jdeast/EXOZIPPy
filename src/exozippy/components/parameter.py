"""
- Provide a single entrypoint to "materialize" the parameter inside a pm.Model() context: Parameter.build_pymc().
- Make user overrides explicit and predictable: users can only tighten bounds; sigma==0 means fixed/deterministic at mu/initval.
- Clean up posterior summarization using quantiles (median, +/- 1σ by default).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import (
    Any,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pymc as pm
import pytensor
import pytensor.graph.traversal
import pytensor.tensor as pt
from astropy import units as u

from exozippy import reporting
from exozippy.config import user_entry
from exozippy.manifest import normalize_selector
from exozippy.outputs.texutils import (
    DIGIT_WORDS,
    idx_to_words,
    known_bib_keys,
    latex_escape,
    mode_suffix,
)
from exozippy.potentials import soft_lower_bound, soft_upper_bound
from exozippy.units import CENTURY

logger = logging.getLogger(__name__)

# Pass-through citations already reported, so a table regenerated at every
# checkpoint logs each one once, not once per regeneration.
_PASSTHROUGH_LOGGED = set()


class SeedBoundViolation(Exception):
    """Raised by Parameter.raw_from_initval when a seed's solved start falls
    outside a parameter's hard bounds. Multi-seed sampling skips such seeds
    rather than clipping them (a clipped start is in no posterior basin)."""


Number = Union[int, float, np.floating]


def derived_constraint_message(field, sources=None):
    """Say that ``field`` cannot constrain a derived value, and what can.

    ONE WORDING, TWO CALLERS.  ``build_pymc`` says this for ``sigma: 0``
    (a pin on a value that IS an expression cannot pin anything) and
    ``diagnostics.ModelAuditor.check_user_starts`` says it for ``initval``
    -- the field that silently moved a derived ``planet.mass`` by 1047x
    while the report called it "approximate" (review 2.3.17).  The rule is
    the same in both places and the sentence is deliberately not
    paraphrased: two spellings of one rule is how these drift.

    ``sources``, when the caller can name them, are the SAMPLED parameters
    the value is computed from -- the only things that can move it.  With
    none the message names the class instead, which is what the sigma
    warning has always done.
    """
    remedy = (
        "To hold it constant, you must fix the corresponding sampled "
        "parameter(s)"
    )
    if sources:
        remedy += " it is derived from: " + ", ".join(sources)
    return f"{field} has no effect on a derived parameter. {remedy}."


# THE RAW COORDINATE OF A LOGIT ELEMENT IS FLAT, AND THAT IS THE FIX FOR THE
# PTDE RUNAWAY, NOT A LOOSENING OF IT (review 1.2.9).  Do not give it back an
# N(0, 1) density, and do not re-add a clip.
#
# Every sampled element has a raw coordinate in ONE vector RV per parameter
# (`<label>_raw`, a name that trace reuse, restart files, the polish and the
# persisted whitening all key on).  What that raw coordinate's density is
# depends on the element's path:
#
#   * NON-LOGIT elements (fewer than two finite bounds, admitted only with a
#     sigma -- review 1.2.10): x = mu + sigma*raw, and raw ~ N(0, 1) IS the
#     prior N(mu, sigma).  They keep exactly that density.
#   * LOGIT elements (two finite bounds): the prior is U(lower, upper), and
#     section C's `logit_uniform_prior.<label>` potential supplies all of it:
#     the Jacobian log(q(1-q)) of the sigmoid (plus the saturation guard past
#     _LOGIT_SATURATION_LQ).  The raw density contributes NOTHING but the
#     constant -ln sqrt(2 pi).
#
# Until 2026-10 the raw vector was a plain pm.Normal(0, 1) for both kinds and
# section C added +0.5*raw**2 back on the logit elements to cancel it.  That
# pair was bookkeeping that summed to zero, and it was not harmless: the two
# terms are separate float64 graphs summed among dozens of others, so their
# "zero" was a residual of ~raw**2 * 2**-52 nats.  PTDE accepts logp
# increases, so on examples/DC2018_128 it selected that residual whenever it
# came out positive and ratcheted |raw| to 1e17 and the stored lp to 1e39
# (tests/test_runaway_logp_regression.py).  The 2026-07 fix CLIPPED raw at
# 1e4 inside the cancellation, which bounded the residual by putting a
# -0.5*(raw**2 - 1e8) wall in the "uniform" prior at 1e4 whitened widths from
# SEED 0's anchor.  That wall then had to be raised during the whitening
# probe (review 1.2.1, the ob140939 divergences) and was still in force
# while sampling, where it cost a multi-seed microlensing start -1.5e8 nats
# (OGLE-2013-BLG-0341: the close seeds' t_0 sat 2e4 widths from the wides').
#
# Declaring the raw density flat on the logit elements deletes both terms
# instead of balancing them: there is no large quantity left to cancel, so
# there is no residual for PTDE to ratchet, and nothing to clip.  Far from
# the anchor the logit element's logp is log_jac ~ -|lq| plus the quadratic
# saturation guard, both computed directly and both MONOTONE in |raw| past
# the logistic peak, and never above the prior's own maximum, so a runaway
# proposal only ever sees logp fall (tests/test_flat_logit_raw.py).  The
# uniform prior is now uniform out to the bounds wherever the anchor sits.
#
# The constant -ln sqrt(2 pi) per logit element is kept deliberately: it is
# what pm.Normal's own normalization contributed, so every start logp, every
# logged lp, every pinned per-term value (RV:<label>_raw at raw = 0) and the
# evidence normalization (parameter.md, "The model logp is a prior density
# only up to a constant"; samplers/nested.py's u-space likelihood) are
# unchanged.  Like that section's constants it moves nothing a sampler does.
#
# The density is one function on the WHOLE vector with a CONSTANT 0/1 mask
# (1 on the non-logit elements), never a pt.where -- the where-trap
# (CLAUDE.md).  mask * value**2 still propagates a NaN on every element,
# which mulensing/physics.py's NaN-reject argument relies on.


def _raw_logp(value, gaussian_mask):
    """Elementwise log density of a ``<label>_raw`` vector (see above).

    ``-0.5*raw**2`` on the non-logit elements (``gaussian_mask == 1``), flat
    on the logit ones, ``-ln sqrt(2 pi)`` on every element.  Module-level so
    a model carrying it pickles like one built from ``pm.Normal``.
    """
    return gaussian_mask * (-0.5 * pt.pow(value, 2)) - pt.log(
        pt.sqrt(2.0 * np.pi)
    )


def _raw_random(gaussian_mask, rng=None, size=None):
    """Forward draws for a ``<label>_raw`` vector: N(0, 1) on EVERY element.

    This is NOT the prior of a logit element -- its raw density is flat and
    improper on its own (the uniform comes from the logit_uniform_prior
    potential, which no forward draw sees), exactly as for pm.Flat.  It
    exists only so a graph evaluated with its RVs left in (``.eval()`` on a
    value that depends on them, the "Parameter.value draws from the prior"
    trap) behaves as it did under pm.Normal.  Nothing in exozippy samples a
    prior predictive; a fit never calls this.
    """
    return rng.normal(0.0, 1.0, size=size)


# phys_logit clips the sigmoid's argument to +/-30: sigmoid(30) = 1 - 9.4e-14,
# closer to 1.0 than float64 can distinguish for any practical downstream use.
# Every raw value that pushes |lq| past this is therefore physically identical
# to the boundary value already -- no additional posterior mass lives out
# there that isn't already accounted for at the boundary itself. Section C
# adds a penalty beyond this same threshold (_LOGIT_SATURATION_PENALTY_K
# below) so a data-unconstrained direction's chain can't wander arbitrarily
# far into that degenerate, numerically-unsafe plateau -- without touching
# the exact-uniform correction anywhere inside it.
_LOGIT_SATURATION_LQ = 30.0

# Quadratic-in-excess coefficient for the above penalty: -k*(|lq|-30)**2.
# Picked to bite gently (a few nats) just past the threshold -- consistent
# with ordinary sampling noise -- and overwhelmingly (thousands of nats) by
# |lq| ~ 100, so it stops a runaway without shifting probability mass on
# the representable [-30, 30] interior it leaves untouched.
#
# Tempering note: PTDE tempers the FULL logp (ptde.py accepts on
# dlogp / T), so a rung at temperature T sees this wall softened to a
# Gaussian of width sigma_lq = sqrt(T / (2k)) past the clip. The quadratic
# (not linear) growth is what makes the guard survive tempering at all --
# a bounded-slope penalty just rescales under 1/T. With k = 0.5 the
# hottest default rung (T_max = 200) stays within |lq| ~ 70, comparable to
# the +/-30 interior; if T_max is ever pushed to O(10^4), scale k with it
# (k ~ T_max / 400 keeps the 3-sigma excursion at the interior width).
# Raising k costs nothing statistically -- the posterior-invariance
# argument is k-independent (the wall lives entirely where phys is the
# same clipped value) -- so when in doubt, larger is safe.
_LOGIT_SATURATION_PENALTY_K = 0.5

# Placeholder scale for a NON-sampled (fixed or inactive) bounded element
# with no init_scale: this fraction of (upper - lower).  It never reaches the
# posterior.  A SAMPLED element without an init_scale raises instead (review
# 3.14.22); this used to be its fallback too.
_PRELIM_SCALE_SPAN_FRACTION = 0.1

# The labels ConfigManager.initval_source may return.  Both start-value
# errors key an advice table on one of these, so an unrecognized label is
# normalized to "default" rather than KeyError-ing while rendering the very
# message it is decorating.
_INITVAL_SOURCES = frozenset({"user", "data", "solved", "default"})


# ----------------------------
# Helper functions
# ----------------------------


def _log_normal_mass(alpha, beta):
    """log(Phi(beta) - Phi(alpha)) for standardized bounds, symbolically.

    Built from erf/erfc with a branch selected per side, never as a plain
    difference of Phi CDFs: when both bounds sit on the same tail, Phi is
    1 - eps on both and the subtraction throws away nearly every significant
    digit (the same trap galacticmodel's truncated-lognormal bracket
    documents).  Phi(x) = 0.5*erfc(-x/sqrt(2)), so on the upper tail the mass
    is a difference of two SMALL erfc values and on the lower tail the
    mirror; only a straddling interval is safe with erf.

    Both branches are evaluated (erf/erfc are finite everywhere, so the
    unselected branch cannot poison the gradient with a NaN) and the mass is
    floored at the smallest normal double before the log: an interval that
    far out is already a ~700-nat penalty, and the floor keeps the potential
    finite rather than inserting a -inf with no gradient to follow.
    """
    root2 = math.sqrt(2.0)
    a, b = alpha / root2, beta / root2
    upper_tail = 0.5 * (pt.erfc(a) - pt.erfc(b))  # 0 <= alpha
    lower_tail = 0.5 * (pt.erfc(-b) - pt.erfc(-a))  # beta <= 0
    straddling = 0.5 * (pt.erf(b) - pt.erf(a))
    mass = pt.switch(
        pt.ge(alpha, 0.0),
        upper_tail,
        pt.switch(pt.le(beta, 0.0), lower_tail, straddling),
    )
    return pt.log(pt.maximum(mass, np.finfo(float).tiny))


def _log_normal_mass_np(alpha, beta):
    """Float twin of ``_log_normal_mass``: same per-side branches, same floor.

    Used where the bounds are constants (the evidence normalization), so no
    graph is needed.  Kept beside the symbolic one so the two cannot drift
    about which branch is safe where.
    """
    root2 = math.sqrt(2.0)
    a, b = alpha / root2, beta / root2
    if alpha >= 0.0:
        mass = 0.5 * (math.erfc(a) - math.erfc(b))
    elif beta <= 0.0:
        mass = 0.5 * (math.erfc(-b) - math.erfc(-a))
    else:
        mass = 0.5 * (math.erf(b) - math.erf(a))
    return math.log(max(mass, np.finfo(float).tiny))


def _tighten_bounds(
    lower: Optional[Number],
    upper: Optional[Number],
    user_lower: Optional[Number],
    user_upper: Optional[Number],
) -> Tuple[Optional[Number], Optional[Number]]:
    """Users may only tighten bounds, never expand them."""
    if user_lower is not None:
        lower = user_lower if lower is None else max(lower, user_lower)
    if user_upper is not None:
        upper = user_upper if upper is None else min(upper, user_upper)
    return lower, upper


def _latex_varname(label: str, prefix: str = "ez") -> str:
    """
    Create a LaTeX-safe macro name from a label:
    - remove underscores and periods
    - replace digits with words (outputs.texutils.DIGIT_WORDS -- the same
      table idx_to_words uses, because this builds the <varname> half of
      the very name idx_to_words builds the <idx> half of)
    - prefix to avoid global collisions

    The digit substitutions are safe in any order: no replacement word
    contains a digit, so none of them can be re-processed by a later rule.
    """
    var = label.replace(".", "").replace("_", "")
    for digit, word in DIGIT_WORDS.items():
        var = var.replace(digit, word)
    return prefix + var


def _as_flat_array(x: Any) -> np.ndarray:
    """Flatten posterior-like input to a 1D numpy array."""
    if x is None:
        raise ValueError("posterior is None")
    # Supports xarray / arviz objects via `.values`, and raw arrays/lists.
    arr = getattr(x, "values", x)
    arr = np.asarray(arr, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("posterior has zero size")
    return arr


def _refuse_over_long_vector(size, n_elements, where):
    """Refuse a value array LONGER than the parameter's element count.

    SHORTER is legal and load-bearing: ``ConfigManager.resolve`` leaves the
    elements nobody named as NaN and ``to_vec`` fills the tail, which is what
    ``_initval_present`` reads as "this element was never set".  LONGER has no
    reading at all -- ``to_vec`` copied the first ``n_elements`` and dropped
    the rest with no message, so a wrongly sized array produced a model built
    from the values that happened to land first.

    The user's vectors are sized upstream (``resolve`` returns one entry per
    element, and a per-seed ``initval`` list collapses to seed 0 there), and a
    component ``"overrides"`` array is indexed element by element, so the live
    caller is a component writing a manifest OPTION -- ``lower``/``upper``/
    ``sigma`` straight onto the entry, which win outright and reach
    ``Parameter`` unsized.  Sizing such an array from the component's config
    list rather than from the parameter's own ``shape`` is review 1.1.1's
    hazard, and every other spelling of it RAISES: 1.1.1 itself
    (``_check_broadcast_covers_vector``), 2.5.2 (an ambiguous inline mask) and
    ``manifest.normalize_selector`` (a per-element mask sized from the wrong
    count).  This is the same class and gets the same answer.
    """
    if size <= n_elements:
        return
    who = where or "to_vec"
    raise ValueError(
        f"{who}: a value vector of length {size} was supplied for a "
        f"parameter with {n_elements} element(s); the last "
        f"{size - n_elements} would be dropped silently. Size the array from "
        f"the PARAMETER's element count (its manifest 'shape'), not from the "
        f"component's config list. A SHORTER array is legal (the unnamed "
        f"elements stay unset); a longer one has no reading."
    )


def to_vec(val, n_elements, fill=np.nan, where=None):
    """One value per element, from a scalar, an array or a symbolic node.

    ``where`` names the field for the error message an over-long array now
    raises (``_refuse_over_long_vector``); it is otherwise unused.
    """
    if val is None:
        return np.full(n_elements, fill, dtype=float)

    # 1. Unpack Astropy Quantities first
    # If it's a Quantity, we want the internal value (which might be a Tensor)
    raw_val = getattr(val, "value", val)

    # 2. Check if the underlying value is a Tensor
    if hasattr(raw_val, "owner") or "TensorVariable" in str(type(raw_val)):
        return raw_val

    # 3. Handle evaluate-able tensors (for initvals)
    if hasattr(raw_val, "eval"):
        try:
            raw_val = raw_val.eval()
        except Exception:
            return np.full(n_elements, fill, dtype=float)

    arr = np.atleast_1d(raw_val)

    # 4. Handle arrays of tensors (rare, but happens in stacking)
    if arr.size > 0 and hasattr(arr[0], "eval"):
        try:
            arr = np.array(
                [
                    float(x.eval()) if hasattr(x, "eval") else float(x)
                    for x in arr
                ]
            )
        except Exception:
            return np.full(n_elements, fill, dtype=float)

    # 5. Scalar conversion (This is where the crash was!)
    if arr.size == 1:
        # Bypass float() if it's STILL a tensor (e.g. a 1-element tensor)
        if hasattr(arr[0], "owner"):
            return arr[0]
        return np.full(n_elements, float(arr[0]), dtype=float)

    _refuse_over_long_vector(arr.size, n_elements, where)
    res = np.full(n_elements, fill, dtype=float)
    n_to_copy = min(n_elements, arr.size)
    res[:n_to_copy] = arr.astype(float)[:n_to_copy]
    return res


def sampled_bounds(param):
    """(lower, upper) of a Parameter's hard support as float arrays.

    Returns ``None`` when the bounds are missing, non-finite, or symbolic.
    Every caller so far is a prior NORMALIZER (the galacticmodel IMF
    branches, ``star``'s volume prior), and all of them treat ``None`` as
    "leave this prior unnormalized" -- a constant offset never changes the
    sampling, so a bound the component cannot read is not worth failing a
    fit over.

    NOTE this reads the STATIC bounds.  An element carrying a dynamic
    (linked) ``lower``/``upper`` -- ``element_links`` -- has its real
    support re-mapped inside ``build_pymc``; callers that care must check
    ``param.element_links`` themselves.
    """
    try:
        # atleast_1d: a scalar bound must still broadcast against the
        # (n_elements,) sampled vector, and np.select wants real arrays.
        lower = np.atleast_1d(np.asarray(param.lower, dtype=float))
        upper = np.atleast_1d(np.asarray(param.upper, dtype=float))
    except (AttributeError, TypeError, ValueError):
        return None

    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None
    return lower, upper


# The advice half of _derived_link_error, kept separate only because it is the
# half that has nothing to do with WHICH link was written: both spellings that
# DO work on a derived value are listed, because the two mechanisms that share
# the params-file words `lower:`/`upper:` are easy to confuse and the user's
# instinct (constrain a derived quantity) is a reasonable one.
_DERIVED_LINK_ADVICE = (
    "Two things do work on a derived element: a NUMERIC 'lower'/'upper', "
    "which becomes a soft barrier whose gradient acts on the parameters this "
    "element is derived FROM -- the only thing that can move a derived value "
    "-- with 'bound_scale' setting its steepness; and a 'mu' link with a "
    "'sigma', which is a soft Gaussian pull toward a tensor-valued center."
)

_DERIVED_LINK_KINDS = {
    # kind -> (what was written, what applying it would do)
    "bound": (
        "a dynamic bound link ('lower'/'upper' naming another parameter)",
        "replace the derived value with the MIDPOINT of the linked interval "
        "(a dynamic bound re-maps the element's own sampling coordinate into "
        "that interval, and a derived element has none, so the coordinate "
        "sits at its center)",
    ),
    "hard": (
        "a hard link (an 'initval' link with sigma: 0)",
        "replace the derived value with the link expression's own value",
    ),
    "whole_vector": (
        "a hard or bound ('lower'/'upper') link",
        "replace the derived value with the link's own",
    ),
}


def _derived_link_error(label, kind, index=None, name=None):
    """The ONE message refusing a hard or bound LINK on a derived value.

    Shared by the whole-vector refusal and the per-element one so the two
    cannot drift apart: they refuse the same thing for the same reason, and
    the per-element path exists only because element ROLES are per element.

    A `lower:`/`upper:` LINK is NOT a bound.  It is a reparameterization --
    the element's value becomes the image of its own logit coordinate inside
    the linked interval -- so on a derived element, which has no coordinate of
    its own, the logit raw sits at its center and the remap hands back the
    interval's midpoint in place of the physics.  A hard link overwrites the
    expression outright.  A NUMERIC bound is the other mechanism entirely (a
    soft barrier, section B) and is deliberately still legal here.
    """
    who = f"Parameter '{label}'"
    if index is not None:
        who += f"[{index}]"
        if name:
            who += f" ('{name}')"
    what, effect = _DERIVED_LINK_KINDS[kind]
    return ValueError(
        f"{who}: {what} is not supported here: this element's value comes "
        f"from an expression (it is DERIVED), so a link cannot constrain it "
        f"-- it can only take its place.  Applying this one would {effect}.  "
        f"{_DERIVED_LINK_ADVICE}"
    )


class UnitTranslator:
    # Essential "Pretty" Mapping
    SOLAR_DENSITY_UNIT = u.def_unit(
        "rho_sun", 3.0 * u.M_sun / (4.0 * np.pi * u.R_sun**3)
    )

    PRETTY_MAP = {
        u.solMass: r"M_\odot",
        u.solRad: r"R_\odot",
        u.solLum: r"L_\odot",
        u.jupiterMass: r"M_{\rm J}",
        u.jupiterRad: r"R_{\rm J}",
        u.earthMass: r"M_\oplus",
        u.earthRad: r"R_\oplus",
        u.day: r"\rm days",
        u.Gyr: r"\rm Gyr",
        u.dimensionless_unscaled: "",
        u.Unit(""): "",
        u.dex: "",
        # combined units
        u.m / u.s: r"\rm m~s^{-1}",
        u.dex(u.cm / u.s**2): r"\rm cgs",
        u.g / u.cm**3: r"\rm g~cm$^{-3}$",
        SOLAR_DENSITY_UNIT: r"\rho_\odot",
        u.erg / u.second / u.cm**2: r"\rm erg~s$^{-1}$~cm$^{-2}$",
        # EXOFASTv2's spelling for omegagr; `century` is EXOZIPPy's own
        # registered unit (exozippy/units.py).
        u.deg / CENTURY: r"{}^{\circ}/{\rm century}",
    }

    @classmethod
    def get_latex(cls, unit, label=None):
        """Strict translator: returns pretty string or raises ValueError.

        `label` is only used to name the offending parameter in the error
        message; it is optional so the translator stays usable standalone.
        """
        # Check direct hits (handles aliases like u.R_sun vs u.solRad)
        if unit in cls.PRETTY_MAP:
            return cls.PRETTY_MAP[unit]

        # 2. Check if it's a valid Astropy unit
        try:
            # Cast to Unit object to ensure it's valid
            valid_unit = u.Unit(unit)

            # If valid, return the standard inline LaTeX string
            # We strip the $ symbols so it can be wrapped in \ensuremath or
            # placed inside existing math environments.
            return valid_unit.to_string("latex_inline").replace("$", "")

        except (TypeError, ValueError, AttributeError):
            # 3. If it's not a unit object or a string astropy understands
            where = f" for {label}" if label is not None else ""
            raise ValueError(
                f"Unit '{unit}' is not a recognized Astropy unit. "
                f"Specify valid units or set 'user_unit_latex'{where} "
                f"manually in your parameter files."
            )


# ----------------------------
# Data containers
# ----------------------------


class FormattedSummary(NamedTuple):
    """What ``PosteriorSummary.format`` returns, in ITS OWN order.

    A plain 3-tuple of strings is trivially mis-unpacked, and was: the two
    error columns of every ``<prefix>_results.csv`` were transposed from the
    day the file was added (2026-07-01) until 2026-09-11, because
    ``outputs/latex.py`` bound the result as ``med, ep, em`` (review 1.11.4,
    the third positional-unpack defect in the outputs layer).  A
    NamedTuple is a tuple -- every positional unpack and every index keeps
    working -- but it also lets a call site say ``.err_plus`` and be immune.
    Prefer the field names at any new call site.
    """

    median: str
    err_minus: str
    err_plus: str


# ---------------------------------------------------------------------------
# Periodic parameters: recenter the draws about their mode before summarizing
# ---------------------------------------------------------------------------
#
# A parameter defined modulo a period -- an angle (omega, Omega, lambda,
# alpha), or an epoch of a recurring event (tp, ts) -- comes out of its
# expression on ONE fixed branch cut: arctan2 puts an angle in (-180, 180],
# and a periastron time lands wherever the Tc -> Tp inversion puts it.  A
# posterior that happens to sit on that cut is reported in two pieces, half
# at each end of the range, and its median falls in the EMPTY middle with an
# interval spanning the whole period.  The physics is invariant to the cut
# (every consumer sees the angle through sin/cos and the epoch through
# n (t - tp) mod 2 pi), so it is purely a reporting artifact -- and a silent
# one, because a median near zero with a +/- 180 interval is a plausible
# number for a poorly constrained omega.
#
# EXOFASTv2 handles this in exofast_recenter.pro (times; derivepars.pro) and
# summarizepar.pro (angles): find the histogram mode, then shift every draw by
# whole periods into (mode - P/2, mode + P/2].  This is the same rule.  The
# shift is by WHOLE periods, and the period is one number per element (the
# constant 360 deg, or the median of the sibling orbital period), so the
# recentered draws are the same distribution translated piecewise -- the
# shape, and every within-piece difference, is preserved to the bit.
#
# JDE, 2026-09-25: "when deterministic periodic parameters (tp, omega, ts,
# etc) are derived, we need to make sure artificial boundaries don't split
# them and skew the reported 68% CI.  In exofastv2, we center any periodic
# parameter at its mode before reporting."

# EXOFASTv2's estimator: the tallest of 100 equal-width bins.
_RECENTER_HIST_BINS = 100


def _histogram_mode(x):
    """Center of the tallest of ``_RECENTER_HIST_BINS`` bins over ``x``."""
    hist, edges = np.histogram(x, bins=_RECENTER_HIST_BINS)
    k = int(np.argmax(hist))
    return 0.5 * (edges[k] + edges[k + 1])


def recenter_periodic_1d(x, period, label=""):
    """Shift ``x`` by whole periods into ``[mode - period/2, mode + period/2]``.

    Two passes, not EXOFASTv2's one.  The first histogram spans whatever the
    raw draws span; if a runaway chain put them across many periods its bins
    are wider than the period and the mode is only located to within a bin,
    so the first wrap may still leave the bulk straddling its own boundary.
    After that wrap the draws span at most one period, the second histogram's
    bins are ``period/100`` wide, and the second wrap is exact.  On the
    ordinary case (draws already within one period) the second pass recenters
    about the same mode and moves nothing.

    Non-finite draws are left in place.  Returns ``x`` itself (not a copy)
    when nothing can or need be done, so a caller may test identity.
    """
    x = np.asarray(x, dtype=float)
    period = float(period)
    if not np.isfinite(period) or period <= 0.0:
        return x
    finite = np.isfinite(x)
    if finite.sum() < 2:
        return x
    xf = x[finite]
    if xf.max() == xf.min():
        return x
    # EXOFASTv2's guard: a period below the value's floating-point
    # resolution cannot be applied (a Tp in BJD with a period of nanoseconds).
    scale = float(np.max(np.abs(xf)))
    if scale + period / 2.0 == scale:
        logger.warning(
            f"{label or 'recenter_periodic'}: period {period:g} is below the "
            f"floating-point resolution of values ~{scale:g}; the periodic "
            "recentering is skipped."
        )
        return x
    for _ in range(2):
        mode = _histogram_mode(xf)
        # Whole-period shifts only: a draw needing none is returned bit-exact.
        xf = xf - np.round((xf - mode) / period) * period
    out = x.copy()
    out[finite] = xf
    return out


def recenter_periodic(arr, period, label=""):
    """Recenter every element of ``arr`` (samples on the LAST axis) about its mode.

    ``period`` is one number per element (or one for all), in the units of
    ``arr``.  A NaN or non-positive period leaves that element untouched.
    """
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 0 or arr.shape[-1] < 2:
        return arr
    n_elem = int(np.prod(arr.shape[:-1])) if arr.ndim > 1 else 1
    per = np.asarray(period, dtype=float).ravel()
    if per.size == 1:
        per = np.repeat(per, n_elem)
    elif per.size != n_elem:
        raise ValueError(
            f"{label or 'recenter_periodic'}: {per.size} periods for "
            f"{n_elem} elements -- cannot recenter."
        )
    out = arr.copy()
    flat = out.reshape(n_elem, arr.shape[-1])
    for i in range(n_elem):
        flat[i] = recenter_periodic_1d(flat[i], per[i], label=label)
    return out


@dataclass(slots=True)
class PosteriorSummary:
    """Numeric + formatted summary for tables."""

    median: float
    err_minus: float
    err_plus: float

    def format(self, sigfigs: int = 2) -> FormattedSummary:
        """
        Return (median_str, err_minus_str, err_plus_str) with sensible rounding:
        - errors rounded to `sigfigs` significant figures
        - median rounded to match the more precise error
        """
        if (
            math.isnan(self.median)
            or math.isnan(self.err_minus)
            or math.isnan(self.err_plus)
        ):
            return FormattedSummary("NaN", "NaN", "NaN")

        em = abs(self.err_minus)
        ep = abs(self.err_plus)
        if em == 0 and ep == 0:
            # A pinned element reaching this path (e.g. a Deterministic of
            # fixed inputs): full-precision repr here put
            # '0.31622776601683794 +/- 0' in the table.
            return FormattedSummary(f"{self.median:.6g}", "0", "0")

        # Determine decimal places from error sig figs
        def decimals_from_sigfigs(val: float) -> int:
            if val == 0:
                return 0
            return -int(math.floor(math.log10(abs(val)))) + (sigfigs - 1)

        n_minus = decimals_from_sigfigs(em)
        n_plus = decimals_from_sigfigs(ep)

        # Choose a rounding for the median that matches the tighter error
        n_med = max(n_minus, n_plus)

        med_s = str(round(self.median, n_med))
        # A zero on ONE side only (the both-zero case returned above): a mode
        # slice whose draws pile on a quantile edge, e.g. a mode pinned at a
        # bound, where the 15.865% quantile and the median coincide.  Render
        # it the way the both-zero path renders a zero -- the bare "0" -- and
        # not through decimals_from_sigfigs(0), whose 0 decimal places print
        # it as "0.0" and reach the published table as "^{+0.05}_{-0.0}"
        # (review 2.2.5).  A rounded zero is a claim about precision, and
        # there is none to claim.
        em_s = "0" if em == 0 else str(round(em, n_minus))
        ep_s = "0" if ep == 0 else str(round(ep, n_plus))
        return FormattedSummary(med_s, em_s, ep_s)

    def latex_value(self, sigfigs: int = 2) -> str:
        """The value cell of the table, for math mode.

        `format` with no 'e': '3.2e-07' typesets as an italic e plus a
        spaced binary minus 7.  A result that is tiny as a whole (a flux in
        cgs) goes over one power of ten; a small error on an ordinary value
        (a period) is written out.
        """
        med_s, em_s, ep_s = self.format(sigfigs=sigfigs)
        size = max(abs(self.median), abs(self.err_minus), abs(self.err_plus))
        has_e = any("e" in s for s in (med_s, em_s, ep_s))
        if size > 0 and (
            (has_e and size < 1e-4) or ("e" in med_s and size >= 1e6)
        ):
            exp = math.floor(math.log10(size))
            scaled = PosteriorSummary(
                *(
                    v / 10.0**exp
                    for v in (self.median, self.err_minus, self.err_plus)
                )
            ).latex_value(sigfigs=sigfigs)
            equiv = scaled.startswith("\\equiv ")
            body = scaled.removeprefix("\\equiv ")
            if equiv:
                return rf"\equiv {body}\times10^{{{exp}}}"
            return rf"({body})\times10^{{{exp}}}"
        med_s, em_s, ep_s = (
            np.format_float_positional(float(v), trim="-") if "e" in v else v
            for v in (med_s, em_s, ep_s)
        )
        if em_s == ep_s == "0":
            # Zero spread = effectively fixed; render like the fixed path
            # rather than 'x \pm 0'.
            return f"\\equiv {med_s}"
        if em_s == ep_s:
            return f"{med_s}\\pm{ep_s}"
        return f"{med_s}^{{+{ep_s}}}_{{-{em_s}}}"


def _broadcast_to_shape(val, shape, label, name):
    """
    Standardizes input to match 'shape'.
    - If shape is (), returns a float.
    - If shape is (N,), returns an array of length N.
    """
    if val is None:
        return None

    # Ensure it's a numpy array to handle both scalars and lists
    arr = np.atleast_1d(val)

    # 1. Scalar Case
    if shape == ():
        return float(arr[0])

    # 2. Vector Case (shape is (N,))
    n_target = shape[0]

    if arr.size == 1:
        # User gave one value (e.g. 1.0) -> Broadcast to [1.0, 1.0, ...]
        return np.full(shape, float(arr[0]))

    if arr.size == n_target:
        # User gave a vector of the correct length
        return arr.astype(float)

    raise ValueError(
        f"Dimension mismatch for {label} ({name}): "
        f"Expected scalar or length {n_target}, got {arr.size}"
    )


def _fmt_prior_value(val, is_latex=True):
    """Format one number for the Prior column (shared by every branch).

    Out-of-range magnitudes render as powers of ten -- '-1.00e+05' set the
    Prior column's width on every galactic-kinematic row, and in math mode
    the raw 'e+05' typesets as an italic e plus a spaced binary '+'.
    """
    if val is None or np.isnan(val):
        return "nan"
    if np.isinf(val):
        return (
            (r"\infty" if val > 0 else r"-\infty")
            if is_latex
            else ("inf" if val > 0 else "-inf")
        )
    if val == 0 or 0.001 <= abs(val) < 10000:
        return f"{val:.4f}".rstrip("0").rstrip(".")
    mant, exp = f"{val:.2e}".split("e")
    mant = mant.rstrip("0").rstrip(".")
    exp = int(exp)
    if not is_latex:
        return f"{mant}e{exp}"
    if mant == "1":
        return rf"10^{{{exp}}}"
    if mant == "-1":
        return rf"-10^{{{exp}}}"
    return rf"{mant}\times10^{{{exp}}}"


def _normalize_prior_elements(elements):
    """Element selector for a PriorContribution -> frozenset of ints, or None.

    Accepts None (every element), a boolean mask, or any iterable of indices.
    """
    if elements is None:
        return None
    arr = np.atleast_1d(np.asarray(elements))
    if arr.dtype == bool:
        return frozenset(int(i) for i in np.nonzero(arr)[0])
    return frozenset(int(i) for i in arr.ravel())


@dataclass(frozen=True, slots=True)
class PriorContribution:
    """A prior term a COMPONENT adds, declared against a Parameter.

    ``Parameter.get_prior_str`` describes a prior from the Parameter's own
    fields -- ``sigma``, ``mu``, ``lower``/``upper``.  A ``pm.Potential`` a
    component adds in stage 7 is invisible to that, so a parameter carrying
    one was reported as whatever its own fields implied, which for a bounded
    no-sigma element is "Uniform".  Three shipped priors were misreported
    that way: ``star.distance``'s d^2 volume prior, ``star.logmass``'s IMF,
    and the free-floating-planet mass function that replaces the IMF per
    star.

    A component declares one of these next to the potential it is adding
    (``Parameter.add_prior_contribution``) and both report paths -- run.py's
    startup audit table and the LaTeX ``\\...prior`` macros -- compose it
    with the parameter's own fields.  Reporting therefore stays completely
    component-agnostic: ``parameter.py`` never learns a component's name,
    and a component that adds a prior and forgets to declare it is the only
    way to get a wrong table.

    Fields:

    ``latex`` / ``text``
        The two renderings of the term.

    ``elements``
        Which elements of a vector parameter the term covers, as a frozenset
        of indices, or None for all of them.  Per-element because the choice
        genuinely is per element: ``mass_function: ffp`` swaps ONE star off
        the stellar IMF.

    ``supersedes_bounds``
        True when the term replaces the uniform-over-bounds prior the logit
        transform would otherwise imply, rather than multiplying a prior the
        Parameter states itself.  The volume prior and the IMFs are of this
        kind -- they are densities over exactly the parameter's own support,
        which they normalize over -- so the rendered text is the term plus
        that support, and the word "Uniform" never appears.  An explicit
        Gaussian ``sigma`` is NOT dropped: a parallax measurement times the
        volume prior is two statements and the table must make both.

    ``support_phrase``
        How the table NOTE joins the term to the interval, when
        ``supersedes_bounds`` is set: "<term>, <support_phrase> [lo, hi]".
        The default says "normalized on", which is exactly right for the
        volume prior and the IMFs -- they ARE normalized densities over
        that interval.  It is NOT right for every superseding term: the
        SED's soft bound on ``star.loggsed`` supersedes the same false
        "Uniform" but is a barrier at the interval's edges, not a density
        over it, and a note claiming normalization would be a wrong
        statement in the place this mechanism exists to make right ones.
    """

    latex: str
    text: str
    elements: Optional[frozenset] = None
    supersedes_bounds: bool = False
    support_phrase: str = "normalized on"


class OwnPrePatchRef:
    """Sentinel dependency: element(s) of the parameter BEING BUILT.

    A same-parameter element dep (fitmurel's pm[lens] <- pm[source] +
    mu_rel) cannot be resolved to a node at wiring time -- the parameter's
    tensor does not exist yet, and as a build-order edge it would be an
    unorderable self-loop (graph.py skips it).  Component._resolve_dep_node
    returns this sentinel instead; Parameter._patch_elements hands the
    expression closure the PRE-PATCH tensor at patch time, whose SAMPLED
    and FIXED elements are already final (the same guarantee the
    same-parameter element LINKS rely on).

    Fixed counts as final, and deliberately: a `sigma: 0` pin takes the
    constant-0 raw coordinate and the linear branch, so its pre-patch slot
    holds exactly `inits[i]` -- its pin -- and the pin rule guarantees that
    number exists.  What build_pymc refuses is a reference to a DERIVED,
    REPORTED or INACTIVE element: the first two slots hold the transform's
    placeholder until an expression overwrites them, and an inactive one
    holds a bookkeeping pin that may be anything it resolved to.  The guard
    is `_non_sampled = inactive | (every expression mask)` -- read it as
    "not yet final", not as "not sampled".

    The one element the guard does NOT cover is a HARD-LINKED one: it is
    `sigma: 0` too, but section 5b writes its value AFTER 5a's patch, so its
    pre-patch slot holds its resolved initval rather than the link's value.
    Nothing combines a hard link with a same-parameter element dep today; if
    something does, widen the mask rather than trusting this paragraph.
    """

    def __init__(self, idx):
        self.idx = np.asarray(idx, dtype=int)


@dataclass(frozen=True)
class ElementExpression:
    """One expression and the ELEMENTS of a parameter vector it supplies.

    The per-element generalization of ``Parameter.expression``: a component
    hands ``build_pymc`` a list of these when different instances take their
    value from different physics (``ecc`` from sqrt(e)cos/sin(omega) on one
    orbit and from V_c/V_e on the next; ``mass`` derived from ``log_q`` for
    some planets and sampled linearly for others).  Elements no entry claims
    keep their own sampled coordinate.

    ``mask`` is a boolean array over the parameter's elements.  ``expr`` is a
    callable (or node) exactly as ``Parameter.expression`` is, evaluated over
    the elements the mask selects.  ``output_only`` marks a REPORTED element:
    derived, consumed by nothing, and therefore built in the DEFERRED pass
    (``finalize_deferred``) rather than in build order -- contributing no
    dependency edge is what dissolves the cycle when two parameterizations
    derive each other in opposite directions.  It still takes the Gaussian
    prior and the soft bounds a USER wrote for it; those are built there, on
    the patched vector.  Until 2026-09 they were not built at all, which
    discarded a user's ``orbit.b.chord: {mu, sigma}`` in silence.
    """

    mask: Any
    expr: Any
    output_only: bool = False
    # True when the component already SLICED the expression's dependencies to
    # this mask, so the result has one entry per selected element rather than
    # one per element of the parameter.  Slicing is how an unused instance's
    # inputs are kept out of the expression entirely (no 0*NaN from a domain
    # the other parameterization never promised); see
    # Component._element_expression, which proves the alignment before it
    # slices and verifies the sliced result numerically.
    sliced: bool = False


# ----------------------------
# Parameter
# ----------------------------


@dataclass(slots=True)
class Parameter:
    """
    A single model parameter with:
    - metadata for documentation/tables
    - optional bounds/prior specification
    - a method to create a PyMC random variable or Deterministic in-model

    IMPORTANT:
    - __init__ has no PyMC side effects.
    - Call build_pymc(...) inside a `with pm.Model():` context.
    """

    label: str
    unit: Any = None  # astropy Unit or None (kept as metadata)
    unit_latex: Optional[str] = (
        ""  # I'll keep a look up table for units, but this can be specified by the user ->
    )

    internal_unit: Any = (
        None  # this is the internally used unit that simplifies the math
    )
    # Extra INTERNAL -> USER multiplier (scalar, or one per element), for a
    # coordinate change the astropy unit system cannot express: multiplied
    # into _get_conversion_factors, which is the internal -> user direction
    # (NOT config.py's reciprocal -- see that method's comment).  Its one use
    # today is the detrend coefficients, whose design-matrix columns are
    # whitened at ingestion (Instrument._build_block_detrend): the sampler
    # gets the well-conditioned coordinate while lower/upper/sigma go in, and
    # the table reads out, per RAW column unit.  A component sets it through
    # a manifest option; it is not user-facing.
    internal_to_user_scale: Optional[Number] = None
    initval: Optional[Number] = None
    # Preliminary whitening scale (physical units). Optional: None falls back
    # to a fraction of the bound span in build_pymc; either way the probe-based
    # rescale (set_whitening) supersedes it before sampling.
    init_scale: Optional[Number] = None
    # Optional user override for soft-bound barrier steepness (physical
    # units): the barrier's transition width is 0.01 * bound_scale.  Only
    # meaningful on elements that get a soft barrier (derived or half-bounded
    # sampled, with a finite bound); pins the element against the measured
    # update (set_barrier_scales).
    bound_scale: Optional[Number] = None
    force_node: bool = False
    # Manifest option: this derived parameter's node is a REPORTING addition
    # (review 2.6.14), so it is report-only (see `report_only_node`) even
    # where it is built by a role that always gets a node -- a point-source
    # event's REPORTED rho.  Component-set, never a user's.
    report_only: bool = False
    names: Optional[Sequence[str]] = None
    # ACTIVITY selector (manifest `mask`): which elements are parameters of
    # their instance's parameterization at all.  Elements outside it are
    # INACTIVE -- a non-MIST star's EEP, a linear-law band's
    # u2: held at `inactive_value` (or their resolved initval) purely so the
    # vector has a number, never sampled, given no potential, and suppressed
    # from every report, because a value nothing reads is at best meaningless
    # and at worst read as a result.  None (the default, and every parameter
    # that predates the vocabulary) means every element is active.
    mask: Any = None
    # The value inactive elements are held at.  None = whatever the element
    # resolved to; set it where the other parameterization DEFINES the value
    # (u2 == 0 exactly under a linear limb-darkening law).
    inactive_value: Optional[Number] = None
    # Per element, the SAMPLED coordinate whose pin holds this DERIVED
    # element constant, where a component applied the user's `sigma: 0` on
    # the derived element to that coordinate (an unambiguous translation,
    # JDE 2026-10-31; today only Planet's planet.mass -> log_q, review
    # 2.1.26(e)).  None, or None on an element, means no such translation:
    # a `sigma: 0` there is the no-op build_pymc warns about.  The user's
    # own entry is never rewritten; this only says the pin is honored.
    pin_held_by: Optional[list] = None

    # If expression is provided, parameter becomes deterministic (pm.Deterministic).
    # You can pass expression at build time too.
    expression: Any = None
    # Per-ELEMENT expressions: a list of ElementExpression, for a vector whose
    # instances take their values from different physics.  Mutually exclusive
    # with `expression` (which is the whole-vector case and keeps its own,
    # byte-for-byte unchanged, build path).
    element_expressions: Optional[Sequence[ElementExpression]] = None
    shape: tuple = ()

    # User-defined per-element links (see linking.py), wired up by
    # Component.add_parameter: {"hard"|"mu"|"lower"|"upper": {elem_idx:
    # {"fn": callable(phys_internal_vector) -> scalar tensor (internal units),
    #  "intra_deps": set of same-parameter element indices referenced}}}.
    element_links: Any = None

    # "Physical" bounds (can be tightened by user_params, not expanded).
    lower: Optional[Number] = None
    upper: Optional[Number] = None

    # Optional Gaussian prior
    mu: Optional[Number] = None
    sigma: Optional[Number] = None

    print_to_table: bool = True
    debug_print: Optional[bool] = None
    user_modified: bool = False
    user_prior_modified: bool = False
    # Per-element role masks, written by build_pymc (see element_is_sampled,
    # element_is_derived, element_is_active).  They start as scalar False so a
    # Parameter that was never built answers conservatively.
    is_derived: Any = False
    is_sampled: Any = False
    is_reported: Any = False
    is_active: Any = True
    # Raw-space starting values for the sampled elements (set in build_pymc):
    # 0 for logit elements, (initval - mu)/sigma for Gaussian-path elements.
    raw_initval: Optional[np.ndarray] = None
    # Frozen per-element forward transform (set in build_pymc); lets
    # raw_from_initval map an alternate physical initval (a different
    # multi-seed start) to raw space using this build's bounds/scale. See
    # raw_from_initval for the dict schema.
    _raw_transform: Optional[dict] = field(default=None, init=False)
    # Whitening state (set in build_pymc when any element is sampled): the
    # pytensor.shared handles carrying the whitening scales plus the numpy
    # context set_whitening needs to update them in place. See set_whitening.
    _whiten_state: Optional[dict] = field(default=None, init=False)
    # Soft-bound barrier state (set in build_pymc when any element gets a
    # barrier): the shared barrier-scale vector plus the pinned/needs masks
    # set_barrier_scales consults. See set_barrier_scales.
    _barrier_state: Optional[dict] = field(default=None, init=False)
    # The startup probe's measured width of each GAUSSIAN-prior sampled
    # element, in units of its prior sigma ({element index: factor}); the
    # probe never rescales those elements, so this is the only record of
    # what it measured.  Reset by every build_pymc.  See start_width.
    _probed_width_factor: dict = field(default_factory=dict, init=False)
    # REPORTED elements awaiting their second build phase (set in build_pymc,
    # consumed by finalize_deferred): the expressions to patch in and the shape
    # to broadcast to.  None for every parameter without role-3 elements, which
    # is every parameter that does not flip a parameterization.
    _deferred_reported: Optional[dict] = field(default=None, init=False)
    # Prior/barrier inputs for REPORTED elements, whose potentials cannot be
    # created until finalize_deferred has patched the value.  See build_pymc
    # section A.
    _deferred_potentials: Optional[dict] = field(default=None, init=False)
    # Numpy-only record of the prior terms build_pymc added, from which
    # evidence_log_norm_terms computes the constant that turns the model's
    # raw-space logp into a NORMALIZED prior density (the logit branch's
    # 1/(sqrt(2 pi) * scale_logit) and the unnormalized Gaussians).  Reset
    # on every build.  See evidence_log_norm_terms and parameter.md.
    _evidence_spec: Optional[dict] = field(default=None, init=False)
    # True when build_pymc made this parameter's Deterministic ONLY so the
    # early-saved trace carries a reported derived quantity (review 2.6.14),
    # as opposed to a node the parameter always had (something sampled, a
    # force_node, a link, a deferred reported role).  The wrap-up consumers
    # that enumerate the trace read it -- via System.report_only_labels and
    # the trace stamp -- to leave such nodes out of what they always saw.
    report_only_node: bool = field(default=False, init=False)
    # generate_posterior's compiled evaluators, keyed by the tuple of input
    # names it found in the posterior.  Compiling is the expensive half of
    # evaluating a derived parameter over a trace, and distribute_posterior is
    # called again for every mode report and on every GUI re-solve.
    _posterior_fns: dict = field(default_factory=dict, init=False)

    user_params: Optional[Mapping[str, Mapping[str, Any]]] = None
    # The SINK for ConfigManager.resolve()'s "auto_estimated" key, not a field
    # anything here reads (review 5.2.1).  Kept deliberately: resolve() returns
    # a dict meant to be splatted straight into this constructor -- as
    # Component.add_parameter and several tests do -- so removing the field
    # would turn `Parameter(**resolve(...))` into a TypeError, and the flag's
    # real reader is that dict.  Consume it here if provenance reporting ever
    # wants it; do not delete it without also removing the key.
    auto_estimated: bool = False
    # Params file these values came from, if any (Component.add_parameter
    # forwards ConfigManager.param_file).  Metadata only -- it is quoted in
    # the "pinned with no value" error so the user is told which file to edit.
    source_file: Optional[str] = None
    # Optional callable (component, param, element=i) -> "user" | "data" |
    # "solved" | "default": ConfigManager.initval_source, forwarded by
    # Component.add_parameter.  Metadata only -- it is quoted in the
    # "start value outside its hard bounds" error so the message can say
    # whether the offending number was written by the user or derived.
    initval_source: Any = None

    # LaTeX/table metadata
    latex: Optional[str] = ""
    description: Optional[str] = ""
    # The component's own sentence about what a value against this
    # parameter's bound MEANS and what to do about it, appended to the
    # near-bound warnings (the post-polish wall warning in
    # recenter_on_start, and diagnostics.warn_posterior_near_bounds at
    # wrap-up).  Declared in defaults.yaml, never by a user: the generic
    # half of those warnings can only say "revisit the bound", and for a
    # nuisance scale like err_scale that is the wrong advice (review 8.2.2).
    near_bound_remedy: Optional[str] = None
    # Its start-time twin: the component's sentence about how a value on
    # this parameter has to be SEEDED, appended by
    # diagnostics.ModelAuditor.check_user_starts when a user initval here
    # is not what the model is built at.  Declared in defaults.yaml, never
    # by a user.  The worked example is mulensevent.t_E / pi_E_N / pi_E_E:
    # derived from the mass/distance/proper-motion chain, so a seed on them
    # alongside the leaf seeds is reconciled by moving whichever leaves were
    # left unseeded, and the generic "fix the sampled parameter(s)" names
    # five parameters without saying which recipe works (review 8.6.15).
    seed_remedy: Optional[str] = None
    latex_prefix: str = "ez"

    # Runtime fields
    value: Any = field(
        default=None, init=False
    )  # pm RV or pm.Deterministic after build_pymc()
    latex_varname: str = field(default="", init=False)
    # Backing slot for the `posterior` property below.  Assign through the
    # property (`param.posterior = ...`), never to `_posterior`: the setter
    # is what drops the summaries derived from the OLD draws.
    _posterior: Any = None
    summary: Optional[PosteriorSummary] = field(default=None, init=False)
    # one entry per posterior mode (same structure as summary), filled by
    # compute_mode_summaries when a mode report exists
    mode_summaries: Optional[list] = field(default=None, init=False)
    # The reporting interval width (exozippy.reporting) each cache above was
    # computed at.  A summary belongs to the draws it came from -- which is
    # what the `posterior` setter below enforces -- AND to the width it was
    # computed at, which is what these enforce: `summary_is_current` and
    # `mode_summaries_are_current` compare against the ACTIVE width and the
    # `ensure_*` path recomputes when it has moved.  None means "nothing
    # cached yet".  Without them, re-reporting one live System at a second
    # width (exozippy-modes, the GUI, any script that fits and then
    # re-reports) would publish the FIRST width's intervals under the second
    # width's caption -- the same silent-staleness shape as review 3.14.7,
    # and worse, because an interval is plausible at ANY width.
    #
    # TWO stamps, not one, even though every call site today computes both
    # caches at the same width in the same pass.  One shared stamp is wrong
    # the moment they are computed at different widths: stamping it from
    # `compute_mode_summaries` would mark a `summary` built at the OLD width
    # current, which is precisely the failure these fields exist to catch.
    # The coupling is invisible while the call order happens to prevent it.
    _summary_ci: Optional[float] = field(default=None, init=False)
    _mode_summaries_ci: Optional[float] = field(default=None, init=False)
    table_note: Optional[str] = None
    # A component-declared qualifier the startup table prints after the
    # unit, one string per element ("" for none) or one for all: the
    # mulensing zeropoint's magnitude system, "mag (AB)" (issue #313).  A
    # manifest option, never a params-file key; display only.
    unit_qualifier: Any = None
    # What justifies this parameter's prior, from the params file
    # (config.CITATION_KEYS): a tuple of citations, or one tuple per element
    # for a vector.  Rendered as a Prior-column table note by
    # prior_cell_and_notes; never a posterior term.
    citation: Any = ()
    # This parameter is defined modulo a period, so its posterior is
    # recentered about its mode before it is summarized (see the module
    # comment above `recenter_periodic` and `recenter_posterior` below).
    # Declared in defaults.yaml, never by a user, as ONE of two dicts:
    #   periodic: {value: 360.0, unit: "deg"}   a constant period, with the
    #       unit it is written in (the parameter's own `unit:` is
    #       user-overridable, so the constant cannot assume it);
    #   periodic: {param: "period"}             a SIBLING parameter of the
    #       same component whose per-element posterior median is the period
    #       (an epoch of a recurring event: tp, ts).
    # Validated in __post_init__ so a typo fails at build, not at wrap-up.
    periodic: Any = None
    # This parameter is an EPOCH of an event that repeats with a sibling
    # parameter's period, and it is REPORTED at the epoch that minimizes its
    # covariance with that period (EXOFASTv2's T_0; see
    # `shift_to_optimal_epoch`).  Declared in defaults.yaml, never by a user,
    # as `optimal_epoch: {param: "<sibling>"}`, or with `epoch_of:
    # "<sibling epoch>"` to move by THAT sibling's shift rather than measure
    # its own (orbit.tt0 rides t0's epoch); validated in __post_init__.
    optimal_epoch: Any = None
    # The whole number of periods `shift_to_optimal_epoch` moved each
    # element's draws by (None until it has run).  Read by the log line and
    # the tests; the reported posterior already carries the shift.
    optimal_epoch_shift: Any = field(default=None, init=False)
    # The DERIVED sibling a restart file writes this SAMPLED parameter's
    # start value as (mkparam; `orbit.tc_sampled` -> `tc`).  Declared in
    # defaults.yaml, never by a user.  See run.md.
    restart_as: Optional[str] = None
    # One of the (x, y) latents an angle is sampled through (defaults.yaml
    # `direction_latents:` on the angle; config.resolve sets it).  The
    # whitening sets its scale to its N(0, 1) prior's width instead of the
    # probe's (whitening.md, "Direction latents take their prior's width").
    direction_latent: bool = False
    # Per sampled element of a direction latent: the probe's 1-sigma step
    # in the current raw units, which measure_barrier_scales steps by
    # (whitening.py); None on every other parameter.
    _barrier_step: Any = field(default=None, init=False)
    # The elements of an ANGLE sampled directly instead of through its
    # direction latents (src/exozippy/angles.py; parameter.md, "Structural
    # priors"): {"center": [...], "halfwidth": [...], "scale": [...]}, one
    # entry per element in INTERNAL units, NaN on every element that keeps
    # its latents.  On the others the element is a logit-uniform angle on
    # [center - halfwidth, center + halfwidth], started at the center with
    # `scale` as its preliminary whitening scale.  Internal units on purpose:
    # the window is computed from an internal-unit start, and a user-unit
    # spelling would need a conversion factor outside this class.  A
    # manifest option set by the generic angle layer, never a user's.
    direct_window: Any = None
    # The resolved per-element period in USER units, set by
    # recenter_posterior for the summaries to reuse on any SUBSET of the
    # draws (a mode split by the cut needs its own recentering).  Dropped by
    # the `posterior` setter with the other draw-derived caches.
    _recenter_period: Any = field(default=None, init=False)
    # The model node of the sibling a `periodic: {param: ...}` names, set by
    # Component.add_parameter before build_pymc: a Gaussian prior or a
    # two-sided bound on a recurring epoch is taken modulo that period.
    periodic_node: Any = field(default=None, init=False)
    # Per element (or one bool for all): this element's UPPER bound is a
    # modelling cap rather than a physical or validity limit -- the hogg
    # mixture's out_scale (10x the median error) and out_frac (0.5) -- so a
    # posterior piled against it is an alarm, not a result.  Set by a
    # component through a manifest option (Instrument._register_robust);
    # read at wrap-up by diagnostics.cap_alarm_findings via
    # ``cap_saturation``.  Never user-facing.
    cap_alarm: Any = None
    # Per element: the NAME of the component instance the element belongs
    # to, for a vector whose elements are not one per instance (a manifest
    # `shape` override).  The live case is `detrend_coeffs`, one element per
    # detrend COLUMN over every file (Instrument.add_parameter).  Such an
    # element is spelled `comp.<owner>.param_<k>` EVERYWHERE -- params file,
    # restart file, results.csv, the startup table -- k being its position
    # among its owner's elements (`get_display_label`).  Internally element e
    # is still `comp.<e>.param`: ConfigManager.adopt_element_owners
    # translates the user spelling into that form after stage 3, and refuses
    # `comp.<name|i>.param`, which names an instance, not an element (#440).
    # A manifest option, declared at stage 3 (Instrument.
    # _detrend_manifest_entry); component-set, never a user's.
    element_owners: Optional[Sequence[str]] = None
    # Per element: the SUFFIX that names it among its owner's elements, in
    # place of its position k -- for a vector whose elements carry a
    # meaningful label of their own.  The live case is the planet's
    # per-epoch transit offsets (`planet.ttv`/`tiv`/`tdeltav`), whose
    # elements are named by their epoch relative to the user's `tc`
    # (`planet.b.ttv_12`, `planet.b.ttv_m3`; components/planet/ttv.md).
    # Requires `element_owners`; one label per element, unique per owner,
    # letters and digits only (every path parser splits on `.`, the owned
    # spelling on the last `_`).  A params-file key naming a label the
    # vector no longer has is STALE (the labels come from the data and the
    # start ephemeris) and is dropped with a warning rather than refused
    # (ConfigManager.adopt_element_owners).  A manifest option, component-
    # set, never a user's.
    element_suffixes: Optional[Sequence[str]] = None
    # Prior terms added from OUTSIDE this Parameter -- a component's
    # pm.Potential -- declared via add_prior_contribution so the reported
    # tables can describe them. See PriorContribution.
    prior_contributions: List["PriorContribution"] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        """
        Minimalist Identity Setup.
        Parses string units to Astropy objects strictly and enforces list structure.
        Applies universal unit conversion to move everything to internal math space.
        """

        def parse_u(val):
            if not isinstance(val, str):
                return val
            if val == "":
                return u.dimensionless_unscaled
            # Strict mode: Let Astropy raise an error if the string is invalid
            return u.Unit(val)

        # 1. INTERNAL UNIT: Always a single scalar
        if isinstance(self.internal_unit, str):
            self.internal_unit = parse_u(self.internal_unit)
        elif self.internal_unit is None:
            self.internal_unit = u.dimensionless_unscaled

        # 2. USER UNIT: Parse strings AND enforce list structure
        if isinstance(self.unit, str):
            self.unit = [parse_u(self.unit)]
        elif isinstance(self.unit, (list, np.ndarray)):
            self.unit = [parse_u(x) for x in self.unit]
        else:
            self.unit = [
                u.dimensionless_unscaled if self.unit is None else self.unit
            ]

        # 3. GET LATEX DISPLAY NAME (Use the first unit in the list)
        try:
            self.unit_latex = UnitTranslator.get_latex(
                self.unit[0], label=self.label
            )
        except (TypeError, ValueError, AttributeError):
            self.unit_latex = ""

        # 4. STRUCTURAL NAMING
        self.latex_varname = _latex_varname(
            self.label, prefix=self.latex_prefix
        )
        self._validate_periodic()
        self._validate_optimal_epoch()

        # --- 5. THE GATEKEEPER CONVERSION ---
        # Convert ALL numeric fields from User Units to Internal Units ONCE upon creation.
        # This catches YAML defaults AND dynamic data-driven kwargs.
        factors = self._get_conversion_factors()

        def convert(val):
            if val is None:
                return None

            # Unpack Astropy Quantities first
            raw_val = getattr(val, "value", val)

            # Symbolic nodes (has 'owner') cannot be numerically scaled — preserve as-is.
            # Unit conversion is a concrete operation; bounds/scales must be numeric.
            if hasattr(raw_val, "owner"):
                return raw_val

            # Evaluate constant tensor nodes (e.g. pt.constant(5.0))
            if hasattr(raw_val, "eval"):
                try:
                    raw_val = raw_val.eval()
                except Exception:
                    # Free-variable tensor that can't eval: not valid as a bound/scale
                    return np.full(np.atleast_1d(factors).shape, np.nan)

            arr = np.atleast_1d(raw_val)

            # Final check: Ensure we aren't storing an object-array of Tensors
            if arr.dtype == object:
                arr = np.array(
                    [
                        float(x.eval()) if hasattr(x, "eval") else float(x)
                        for x in arr
                    ]
                )

            return arr.astype(float) / factors

        # --- APPLY THE CONVERSION ---
        self.initval = convert(self.initval)
        self.init_scale = convert(self.init_scale)
        self.bound_scale = convert(self.bound_scale)
        self.lower = convert(self.lower)
        self.upper = convert(self.upper)
        self.mu = convert(self.mu)
        self.sigma = convert(self.sigma)
        self._apply_direct_window()

    def _apply_direct_window(self):
        """Put the DIRECT elements of an angle on their window (internal units).

        After the unit conversion, so the window -- computed by
        ``exozippy.angles`` from an internal-unit start -- is written in the
        unit the transform uses and nothing outside this class needs a
        conversion factor (CLAUDE.md).  An element with a NaN center keeps
        whatever it resolved to: it is still derived from its latents.
        """
        if self.direct_window is None:
            return
        n = self._n_elements()
        win = self.direct_window
        center = np.asarray(win["center"], dtype=float).reshape(-1)
        half = np.asarray(win["halfwidth"], dtype=float).reshape(-1)
        scale = np.asarray(win["scale"], dtype=float).reshape(-1)
        if not (center.size == half.size == scale.size == n):
            raise ValueError(
                f"[{self.label}] direct_window has {center.size}/{half.size}/"
                f"{scale.size} center/halfwidth/scale entries for {n} "
                f"element(s); the angle layer sizes it per element."
            )
        direct = np.isfinite(center)
        if not np.all(np.isfinite(half[direct]) & (half[direct] > 0)) or (
            not np.all(np.isfinite(scale[direct]) & (scale[direct] > 0))
        ):
            raise ValueError(
                f"[{self.label}] direct_window needs a positive halfwidth and "
                f"scale on every direct element; got halfwidth "
                f"{half[direct].tolist()}, scale {scale[direct].tolist()}."
            )

        def put(field_value, values):
            vec = np.array(
                to_vec(
                    field_value, n, fill=np.nan, where=f"{self.label}.window"
                ),
                dtype=float,
            ).reshape(-1)
            vec[direct] = values[direct]
            return vec

        self.initval = put(self.initval, center)
        self.lower = put(self.lower, center - half)
        self.upper = put(self.upper, center + half)
        self.init_scale = put(self.init_scale, scale)

    def start_width(self, index=0):
        """The best per-element width (1 sigma, INTERNAL units) known at the
        start, or None for an element the sampler does not move.

        For a bounded (logit) element it is ``init_scale``, which after the
        startup probe is the measured 0.5-nat step, i.e. the 1-sigma
        conditional width at the start (whitening.md).  For a Gaussian-prior
        element ``init_scale`` stays the PRIOR sigma (the probe never
        rescales it), so the probe's measured factor, when there is one, is
        applied here.  Before any probe (``measure_scales: false``) both are
        the preliminary scale -- still the best width available then.

        Read by run.inspect_start to judge how far the seed polish moved a
        user's start in units of the parameter's own uncertainty
        (docs/logging.md).
        """
        if not self.element_is_sampled(index):
            return None
        n = self._n_elements()
        width = to_vec(
            self.init_scale, n, fill=np.nan, where=f"{self.label}.init_scale"
        )[index]
        factor = self._probed_width_factor.get(index)
        if factor is not None:
            width = width * factor
        width = abs(float(width))
        if not np.isfinite(width) or width <= 0.0:
            raise ValueError(
                f"Parameter '{self.label}': sampled element {index} has no "
                f"finite positive start width (init_scale {width!r})."
            )
        return width

    def element_is_sampled(self, index=0):
        """True if element ``index`` is a FREE sampled element of this vector.

        ``build_pymc`` writes the per-element ``is_sampled`` mask (neither
        pinned by ``sigma: 0`` nor derived from an expression), so this is the
        authoritative answer to "will the sampler move this?" -- as opposed to
        guessing from the topology, which cannot see a user's ``sigma: 0`` or
        a component's per-element ``"overrides"`` pin.

        Callable only after the model has been built (stage 6 onwards); before
        that the mask does not exist and this conservatively returns False.
        """
        return self._element_role("is_sampled", index, default=False)

    def element_is_derived(self, index=0):
        """True if element ``index``'s value comes from an expression.

        The per-element form of ``expression is not None``, which is a
        WHOLE-VECTOR question and the wrong one for a vector whose instances
        chose different parameterizations.  REPORTED elements count as
        derived here -- their value is an expression, and they ARE a kind of
        derived -- and are told apart by ``element_is_reported`` where the
        difference matters (their value, and so any potential built on it, is
        patched in after stage 7).

        Callable only after the model has been built; before that the mask does
        not exist and this falls back to the whole-vector answer.
        """
        if not self._built_roles():
            return self.expression is not None or bool(
                self.element_expressions
            )
        return self._element_role("is_derived", index, default=False)

    def element_is_reported(self, index=0):
        """True if element ``index`` is derived but consumed by nothing."""
        return self._element_role("is_reported", index, default=False)

    def element_is_active(self, index=0):
        """False if element ``index`` is not a parameter of its instance.

        INACTIVE elements are held at a bookkeeping value and
        must be suppressed from every report; see the ``mask`` field.  Answered
        from the ``mask`` field before the build and from the build's own array
        after it, so the reporting layer gets the same answer either way.
        """
        if not self._built_roles():
            if self.mask is None:
                return True
            n = self._n_elements()
            return bool(normalize_selector(self.mask, n, self.label)[index])
        return self._element_role("is_active", index, default=True)

    def _n_elements(self):
        """Element count from ``shape`` (1 for a scalar), as build_pymc reads it.

        The ONE implementation (review 4.2.1).  It was hand-copied six times
        in two spellings that were not equivalent -- one crashed on
        ``shape=None``, the other did not -- so it accepts every spelling any
        of them did: a tuple, a bare int, ``()`` and ``None``.
        """
        shape = self.shape
        if shape is None or shape == ():
            return 1
        if not isinstance(shape, tuple):
            shape = (shape,)
        return int(np.prod(shape))

    def _built_roles(self):
        """Has build_pymc written the per-element role masks yet?

        Keyed on the TYPE, not on the size: the dataclass defaults are scalar
        bools (so an unbuilt Parameter answers conservatively) and build_pymc
        replaces them with arrays.
        """
        return isinstance(getattr(self, "is_sampled", None), np.ndarray)

    def _element_role(self, attr, index, default):
        """One element's entry in a role mask, with the pre-build fallback."""
        mask = getattr(self, attr, None)
        if mask is None:
            return default
        mask = np.atleast_1d(mask)
        if mask.size == 0:
            return default
        return bool(mask[index] if mask.size > index else mask[0])

    def element_start(self, index=0):
        """Element ``index``'s start value, in INTERNAL units.

        Prefer this over ``float(param.value[index].eval())`` whenever a
        build-time constant is wanted: ``value`` of a *sampled* element is a
        random variable, so ``.eval()`` DRAWS FROM ITS PRIOR rather than
        returning the start value.  Falls back to evaluating the node only
        when ``initval`` is not a plain number (a linked/symbolic initval).
        """
        init = getattr(self, "initval", None)
        if init is not None:
            try:
                arr = np.atleast_1d(np.asarray(init, dtype=float))
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.size:
                return float(arr[index] if arr.size > index else arr[0])
        return float(np.atleast_1d(self.value[index].eval())[0])

    def _initval_present(self, n_elements):
        """Per-element mask: does this parameter actually carry a start value?

        ``build_pymc`` reads ``initval`` through ``to_vec(..., fill=0.0)``, so
        by the time it has a vector, "no value" and "the value 0.0" look
        identical.  This answers the question *before* that fill, mirroring
        ``to_vec``'s own broadcasting rules so the mask lines up element for
        element with the vector ``to_vec`` returns:

        - ``None``          -> nothing anywhere; every element absent.
        - a symbolic node   -> a value (a linked/derived start); every element
                               present.  It is deliberately not evaluated.
        - a length-1 array  -> broadcast, so every element takes its value.
        - a longer array    -> element-wise; elements past its end are absent
                               (``to_vec`` fills them), and ``NaN`` means
                               absent (``ConfigManager.resolve`` writes NaN
                               into an array for "this element was never set").

        An array LONGER than ``n_elements`` raises, exactly as ``to_vec``
        does, so the mask and the vector cannot disagree about which element
        is which (review 2.2.4).
        """
        init = self.initval
        if init is None:
            return np.zeros(n_elements, dtype=bool)
        raw = getattr(init, "value", init)
        if hasattr(raw, "owner") or "TensorVariable" in str(type(raw)):
            return np.ones(n_elements, dtype=bool)
        try:
            arr = np.atleast_1d(np.asarray(raw, dtype=float))
        except (TypeError, ValueError):
            # Not numeric and not obviously symbolic: assume it is a value.
            return np.ones(n_elements, dtype=bool)
        if arr.size == 0:
            return np.zeros(n_elements, dtype=bool)
        if arr.size == 1:
            return np.full(n_elements, not bool(np.isnan(arr[0])))
        _refuse_over_long_vector(arr.size, n_elements, f"{self.label}.initval")
        present = np.zeros(n_elements, dtype=bool)
        n_copy = min(n_elements, arr.size)
        present[:n_copy] = ~np.isnan(arr[:n_copy])
        return present

    def get_display_label(self, index=0):
        """Element ``index``'s user-facing key: the params-file spelling, the
        results.csv row, the startup-table row.

        An element of a vector that is one per instance is
        ``comp.<names[index]>.param``.  An element of a vector with
        ``element_owners`` (``detrend_coeffs``, one per COLUMN over every
        file) is ``comp.<owner>.param_<k>``: the owning instance and the
        element's position among that instance's elements.  Naming instance
        ``index`` there would name another file's coefficient, or a file with
        no columns at all (#440).
        """
        parts = self.label.split(".")
        # If it's something like 'star.radius' (len 2) -> 'star.0.radius'
        # If it's already 'inst.gamma' -> 'inst.EXPERT.gamma'
        prefix = parts[0]
        attr = parts[-1]

        slot = self.owner_slot(index)
        if slot is not None:
            owner, k, _ = slot
            return f"{prefix}.{owner}.{attr}_{k}"

        if self.names and index < len(self.names):
            return f"{prefix}.{self.names[index]}.{attr}"

        # If no names, use the index: star.0.radius
        n_elements = self._n_elements()
        if n_elements > 1:
            return f"{prefix}.{index}.{attr}"

        return self.label

    def index_key(self, index=0):
        """Element ``index``'s INDEX-form params-file key, the spelling
        ``standardize_param_names`` folds every name form into:
        ``comp.<index>.param``, or ``comp.<j>.param_<k>`` for an element of
        a vector with ``element_owners`` (j the owning instance's index).
        The diagnostics match a params-file key against this and
        ``get_display_label``, so the two must describe the same element.
        """
        parts = self.label.split(".")
        slot = self.owner_slot(index)
        if slot is None:
            return f"{parts[0]}.{index}.{parts[-1]}"
        owner, k, _ = slot
        names = [str(n) for n in (self.names or [])]
        if owner not in names:
            raise ValueError(
                f"{self.label}: element {index} is owned by {owner!r}, which "
                f"is not one of the component's instances {names}"
            )
        return f"{parts[0]}.{names.index(owner)}.{parts[-1]}_{k}"

    def owner_slot(self, index):
        """``(owner, k, n)`` for element ``index`` of a vector with
        ``element_owners``: the owning instance's name, the element's
        position among that instance's elements (or its label, when the
        vector declares ``element_suffixes``), and their count.  None when
        the elements are one per instance."""
        if self.element_owners is None:
            return None
        owners = [str(o) for o in self.element_owners]
        if len(owners) != self._n_elements():
            raise ValueError(
                f"{self.label}: element_owners names {len(owners)} elements "
                f"but the parameter has {self._n_elements()}"
            )
        owner = owners[index]
        if self.element_suffixes is not None:
            suffixes = [str(x) for x in self.element_suffixes]
            if len(suffixes) != len(owners):
                raise ValueError(
                    f"{self.label}: element_suffixes names {len(suffixes)} "
                    f"elements but the parameter has {len(owners)}"
                )
            return owner, suffixes[index], owners.count(owner)
        return owner, owners[:index].count(owner), owners.count(owner)

    def _owned_symbol(self, index, with_owner):
        """The table symbol of an owned element: subscripted with the owner
        (when the rows are not under its sub-head) and with its position
        among the owner's elements (when it has several)."""
        owner, k, n = self.owner_slot(index)
        sub = []
        if with_owner:
            sub.append(r"{\rm " + latex_escape(owner) + "}")
        if n > 1:
            sub.append(str(k))
        return self.latex + "_{" + ",".join(sub) + "}" if sub else self.latex

    # What to do about an out-of-bounds start, keyed on where the number came
    # from (ConfigManager.initval_source).  The user wrote one of these
    # numbers; they did not write the other three, and telling them to "fix
    # the initval in your params file" for a value the relaxation engine
    # derived sends them looking for a line that is not there.
    _OUT_OF_BOUNDS_ADVICE = {
        "user": (
            "This start value is the 'initval' in your params file. Change it "
            "to a value inside the bounds, or -- if the value is right -- "
            "widen the bound. Note bounds may only be TIGHTENED by a params "
            "file, so a value outside the range in the component's "
            "defaults.yaml cannot be reached by editing bounds alone."
        ),
        "solved": (
            "This start value was DERIVED by the relaxation engine from your "
            "other inputs -- it is not written anywhere, so there is no line "
            "to edit. Landing outside the bound means the inputs it was "
            "solved from are inconsistent with that bound. Either seed this "
            "parameter directly with an in-bounds 'initval' (that outranks "
            "the derivation), or revisit the values it was derived from."
        ),
        "data": (
            "This start value was estimated from your DATA by the component "
            "that loaded it, not written in your params file. Either seed "
            "this parameter directly with an in-bounds 'initval' (a user "
            "value outranks a data-derived hint), or widen the bound if the "
            "estimate is right."
        ),
        "default": (
            "This start value is the default from the component's "
            "defaults.yaml, and the bound excluding it was tightened "
            "elsewhere (most likely a 'lower'/'upper' in your params file). "
            "Add an explicit 'initval' inside the new bound, or relax the "
            "bound."
        ),
    }

    def _user_constraint_fields(self, i):
        """Constraint fields the USER wrote for element ``i``, as a sorted list.

        Only ``mu``/``sigma``/``lower``/``upper`` -- the fields that state a
        posterior term or a support, as opposed to ``initval``, which is a
        start value and cannot move a posterior.  Read from the params file
        entries the ConfigManager forwarded (``user_params``), never from the
        resolved vectors: every parameter has bounds and many have a sigma from
        defaults.yaml, so a resolved value says nothing about who asked for it.

        All three spellings ConfigManager.resolve accepts are checked (index,
        instance name, and the 2-part broadcast), because a user may write any
        of them and the specific ones win.  Metadata for a warning only: any
        lookup fault degrades to "the user wrote nothing".
        """
        params = self.user_params or {}
        if not params:
            return []
        try:
            comp, pname = self.label.split(".", 1)
        except ValueError:
            return []
        keys = [f"{comp}.{int(i)}.{pname}", f"{comp}.{pname}"]
        names = self.names
        if names is not None and len(np.atleast_1d(names)) > i:
            keys.insert(1, f"{comp}.{np.atleast_1d(names)[i]}.{pname}")
        found = set()
        for key in keys:
            entry = user_entry(params, key)
            if entry is not None:
                found |= {
                    f for f in ("mu", "sigma", "lower", "upper") if f in entry
                }
        return sorted(found)

    def element_initval_source(self, i):
        """Where element ``i``'s start value came from, or None.

        "user", "data", "solved" or "default" when a provenance ledger is
        attached (``initval_source``, forwarded by Component.add_parameter
        from ConfigManager); None when there is none -- a bare Parameter
        built in a test or a script has no ledger, and a caller that wants
        to REFUSE a default (GalacticModel's anchor position) must not
        mistake "no ledger" for "left at the default".
        """
        if not callable(self.initval_source):
            return None
        return self._element_initval_source(i)

    def _element_initval_source(self, i):
        """Classify where element ``i``'s start came from.

        Returns "user", "data", "solved" or "default" (see
        ConfigManager.initval_source).  Pure metadata for an error message,
        so a fault in the lookup must never replace the diagnosis it is
        decorating: anything that goes wrong degrades to "default".  That
        includes an unrecognized label -- both callers key an advice table on
        the result, and a KeyError raised while rendering an error message
        would replace the diagnosis with a traceback about the decoration.
        """
        if not callable(self.initval_source):
            return "default"
        comp, _, pname = self.label.rpartition(".")
        name = (
            self.names[i]
            if self.names is not None and i < len(self.names)
            else None
        )
        try:
            src = self.initval_source(comp, pname, element=int(i), name=name)
        except Exception:  # noqa: BLE001 -- metadata only, never fatal
            return "default"
        return src if src in _INITVAL_SOURCES else "default"

    def _unit_suffix(self):
        """The user unit as a message suffix (e.g. ' solMass'), or ''."""
        try:
            unit_str = str(self.unit[0]) if self.unit else ""
        except (TypeError, IndexError):
            return ""
        if not unit_str or unit_str == "dimensionless":
            return ""
        return f" {unit_str}"

    def _out_of_bounds_message(self, offenders, inits, lowers, uppers):
        """Render the fatal 'start value outside its hard bounds' error.

        ``offenders`` is the list of element indices; the three arrays are the
        build's internal-unit vectors.  Values are reported in the USER unit
        so the numbers match what the user typed, and every offending element
        is listed.
        """

        def user_units(val, i):
            return self.from_internal(val, index=i)

        unit = self._unit_suffix()
        sources = set()
        lines = []
        for i in offenders:
            src = self._element_initval_source(i)
            sources.add(src)
            lines.append(
                f"  {self.get_display_label(int(i))}: start "
                f"{user_units(inits[i], i):.10g}{unit} is outside its bounds "
                f"[{user_units(lowers[i], i):.10g}, "
                f"{user_units(uppers[i], i):.10g}]{unit} (start value from: "
                f"{src})"
            )

        where = (
            f" (params file: {self.source_file})" if self.source_file else ""
        )
        advice = "\n".join(
            self._OUT_OF_BOUNDS_ADVICE[s] for s in sorted(sources)
        )
        return (
            f"Start value outside its hard bounds{where}:\n"
            + "\n".join(lines)
            + "\n"
            + f"These bounds are the parameter's SUPPORT, not a preference: "
            f"'{self.label}' is sampled through a logit transform onto "
            f"[lower, upper], so a start outside it has no raw coordinate at "
            f"all. EXOZIPPy used to move such a start onto the bound and "
            f"carry on, which produced a plausible-looking fit from a point "
            f"nobody chose; it now refuses.\n" + advice
        )

    # What to do about a SAMPLED element with no start value, keyed on the
    # provenance ConfigManager recorded for it.  For the overwhelmingly common
    # case nothing recorded anything and the label is "default"; the other
    # three mean some channel is on record as the source while no number
    # actually landed, which is worth saying out loud because it points at the
    # channel rather than at the user.
    _NO_START_ADVICE = {
        "default": (
            "Nothing supplied a start value: not your params file, not the "
            "component's defaults.yaml, not a component hint or manifest "
            "'overrides' entry, and the relaxation engine derived none. "
            "Fix: add an 'initval' for this element to your params file -- or, "
            "if every fit of this topology needs one, add an 'initval' to the "
            "parameter's entry in the component's defaults.yaml."
        ),
        "user": (
            "Your params file names this parameter, but the entry supplies no "
            "usable 'initval' -- a 'lower'/'upper', a 'sigma', or a link on "
            "some other field is not a start value. Fix: add 'initval:' to "
            "that same entry."
        ),
        "solved": (
            "The relaxation engine is on record as this element's source, but "
            "it left the element itself unsolved, so no number reached the "
            "model. Fix: seed it directly with an 'initval' (a user value "
            "outranks a derivation), or supply the inputs the derivation "
            "needs."
        ),
        "data": (
            "A data-derived hint from the component that loaded your data is "
            "on record as this element's source, but no number reached the "
            "model -- most likely the hint covered other elements of the same "
            "vector and not this one. Fix: seed this element directly with an "
            "'initval'."
        ),
    }

    def _no_start_value_message(self, offenders, lowers, uppers):
        """Render the fatal 'sampled element with no start value' error.

        Same family as the out-of-bounds error, but a genuinely different
        mistake, so it says so.  A sampled element's start is ``initval`` and
        there is no second channel for it: ``to_vec``'s ``fill=0.0`` used to
        turn "nobody said" into the number 0.0 in whatever internal unit the
        parameter happens to carry -- a start nobody chose, indistinguishable
        downstream from a deliberate one -- and where the missing value was
        spelled ``NaN`` instead it went on to build ``log(NaN/(1-NaN))`` into
        the transform, so the fit died later inside PyMC's initial-point check
        naming a raw variable rather than the parameter the user has to fix.

        Bounds are quoted (in the user unit) only where they are finite; an
        unbounded sampled element reaches this too.
        """

        def user_units(val, i):
            return self.from_internal(val, index=i)

        unit = self._unit_suffix()
        sources = set()
        lines = []
        for i in offenders:
            src = self._element_initval_source(i)
            sources.add(src)
            if np.isfinite(lowers[i]) and np.isfinite(uppers[i]):
                bounds = (
                    f" (bounds [{user_units(lowers[i], i):.10g}, "
                    f"{user_units(uppers[i], i):.10g}]{unit};"
                )
            else:
                bounds = " (unbounded;"
            lines.append(
                f"  {self.get_display_label(int(i))}: no start value"
                f"{bounds} provenance: {src})"
            )

        where = (
            f" (params file: {self.source_file})" if self.source_file else ""
        )
        advice = "\n".join(self._NO_START_ADVICE[s] for s in sorted(sources))
        return (
            f"Sampled parameter with no start value{where}:\n"
            + "\n".join(lines)
            + "\n"
            + "A sampled element has to start SOMEWHERE, and 'initval' is the "
            "only thing that says where. EXOZIPPy used to fill a missing one "
            "with 0.0 in internal units and carry on, which produced a "
            "plausible-looking fit from a point nobody chose; it now "
            "refuses.\n" + advice
        )

    def _no_prior_message(self, offenders, inits, lowers, uppers):
        """Render the fatal 'sampled element with no stated prior' error.

        A sampled element needs two finite bounds (uniform prior, logit
        path) or a ``sigma > 0`` (explicit Gaussian).  Anything else used to
        fall through to a linear path whose raw N(0,1) made the prior
        N(initval, init_scale) -- centered on a start value, with a width
        from defaults.yaml: a prior nobody stated (review 1.2.10).  Values
        are reported in the USER unit; the missing side(s) are named.
        """

        def user_units(val, i):
            return self.from_internal(val, index=i)

        def bound(val, i):
            return f"{user_units(val, i):.10g}" if np.isfinite(val) else "none"

        unit = self._unit_suffix()
        lines = []
        for i in offenders:
            src = self._element_initval_source(i)
            missing = [
                f
                for f, b in (("lower", lowers[i]), ("upper", uppers[i]))
                if not np.isfinite(b)
            ]
            lines.append(
                f"  {self.get_display_label(int(i))}: start "
                f"{user_units(inits[i], i):.10g}{unit}, lower "
                f"{bound(lowers[i], i)}, upper {bound(uppers[i], i)}{unit}, "
                f"no sigma (start value from: {src}; missing: "
                f"{' and '.join(missing)})"
            )
        where = (
            f" (params file: {self.source_file})" if self.source_file else ""
        )
        return (
            f"Sampled parameter with no stated prior{where}:\n"
            + "\n".join(lines)
            + "\n"
            + "Every sampled element needs either two finite bounds (a "
            "uniform prior on [lower, upper]) or a 'sigma' > 0 (an explicit "
            "Gaussian prior). Without either, the only prior left would be "
            "one nobody stated -- EXOZIPPy used to center a Gaussian on the "
            "START value with the defaults.yaml init_scale as its width, "
            "which silently biased the fit toward wherever it began; it now "
            "refuses.\n"
            "Fix: add the missing 'lower'/'upper' for this element to your "
            "params file, or give it a 'sigma' (with a 'mu') to state a "
            "Gaussian prior. If every fit of this parameter needs the bound, "
            "the parameter's entry in the component's defaults.yaml should "
            "carry it at its physical or code-validity limit."
        )

    def _element_expression_specs(self, expr_raw, n_elements):
        """``(per-element specs, whole-vector expression)`` for this build.

        Exactly one of the two is populated.  A single expression covering
        EVERY element -- whether it arrived as ``expression`` or as one
        all-True ``ElementExpression`` -- is returned as the whole-vector case,
        so it keeps ``build_pymc``'s original code path and produces a
        bit-identical graph; anything genuinely mixed comes back as specs.
        """
        specs = list(self.element_expressions or ())
        if expr_raw is not None and specs:
            raise ValueError(
                f"Parameter '{self.label}': both a whole-vector 'expression' "
                f"and per-element 'element_expressions' were supplied. An "
                f"element takes its value from exactly one of them; declare "
                f"the whole-vector case as a single ElementExpression if the "
                f"parameter needs both spellings."
            )
        if not specs:
            return [], expr_raw

        out = []
        for spec in specs:
            mask = normalize_selector(spec.mask, n_elements, self.label)
            if not mask.any():
                continue  # a mode nothing selected: nothing to build
            out.append(
                (mask, spec.expr, bool(spec.output_only), bool(spec.sliced))
            )
        if (
            len(out) == 1
            and not out[0][2]
            and not out[0][3]
            and bool(out[0][0].all())
            and not self._inactive_mask(n_elements).any()
        ):
            return [], out[0][1]
        return out, None

    # (verify_element_slices lives on System; see it for why both graphs are
    # kept.  Nothing about the patching below depends on that check passing --
    # it is a claim about the physics, not about the assembly.)

    def _patch_elements(self, phys_val, mask, expr, sliced):
        """Overwrite ``mask``'s elements of ``phys_val`` with ``expr``'s value.

        ``sliced`` says the expression was evaluated on dependencies already
        cut down to these elements, so its result has one entry per selected
        element; otherwise it spans the whole vector and is indexed here.  A
        scalar result broadcasts (a one-element mask, or physics that returns a
        scalar for a whole group).
        """
        if callable(expr):
            # A closure carrying same-parameter element deps
            # (OwnPrePatchRef) declares a `prepatch` kwarg and
            # substitutes prepatch[idx] for the sentinels; every other
            # closure keeps its historical zero-argument signature.
            import inspect

            if "prepatch" in inspect.signature(expr).parameters:
                val = expr(prepatch=phys_val)
            else:
                val = expr()
        else:
            val = expr
        if hasattr(val, "value") and hasattr(val, "unit"):
            val = (
                val.value
            )  # strip astropy units, as the whole-vector path does
        if isinstance(val, (list, tuple)):
            val = pt.stack(list(val))
        elif isinstance(val, np.ndarray) and val.dtype == object:
            val = pt.stack(val.tolist())
        val = pt.as_tensor_variable(val)

        idx = np.nonzero(mask)[0]
        if val.ndim == 0:
            piece = (
                pt.tile(val, idx.size) if idx.size > 1 else val.reshape((1,))
            )
        elif sliced:
            piece = val
        else:
            piece = val[idx]
        return pt.set_subtensor(phys_val[idx], piece)

    def _inactive_mask(self, n_elements):
        """Boolean mask of the INACTIVE elements (the ``mask`` complement)."""
        if self.mask is None:
            return np.zeros(int(n_elements), dtype=bool)
        return ~normalize_selector(self.mask, n_elements, self.label)

    def _reported_derived_needs_node(self, is_derived, is_inactive, value):
        """Does this derived parameter need a Deterministic so the trace keeps it?

        Yes when it is REPORTED (``print_to_table``), at least one ACTIVE
        element is derived, and the value actually depends on a free random
        variable of the model being built -- a derived quantity of pinned
        inputs is a constant, and a node for it would only put a column of
        identical numbers in the trace.  See build_pymc section 6 and
        review 2.6.14.
        """
        if not self.print_to_table:
            return False
        if not np.any(np.asarray(is_derived) & ~np.asarray(is_inactive)):
            return False
        free = set(pm.modelcontext(None).free_RVs)
        if not free:
            return False
        ancestors = pytensor.graph.traversal.ancestors(
            [pt.as_tensor_variable(value)]
        )
        return any(v in free for v in ancestors)

    def build_pymc(self, ndx=0, expression=None):
        """
        Materializes the Parameter in the PyMC graph.

        Sampling cases:
          - Bounded (lower+upper finite): logit transform — hard bounds.
            raw flat, val = lower + (upper-lower)*sigmoid(logit_init + scale_logit*raw).
            raw=0 maps exactly to initval; no soft barriers. The raw
            coordinate has no density of its own (_raw_logp) and section C's
            potential is the sigmoid's Jacobian, so the implied prior is
            exactly U(lower, upper); with sigma > 0 a Gaussian
            potential on the physical value makes it a truncated normal, and
            sigma sets the whitening scale.
          - Unbounded with sigma > 0: raw ~ N(0,1), val = mu + sigma * raw.
            The raw prior IS the Gaussian; no separate potential needed.
          - Not two finite bounds and NO sigma: RAISES (no_prior_idx below,
            review 1.2.10).  The linear path's raw N(0,1) would make the
            prior N(initval, init_scale) -- centered on a start value, a
            prior nobody stated.  A single finite bound WITH a sigma takes
            the Gaussian path above, its bound enforced by section B's soft
            barrier.

        Raw variables are N(0,1) on the linear path and flat on the
        logit one. init_scale is always in physical units;
        for logit params it is converted to logit-space internally via the
        Jacobian and affects only tuning/conditioning, never the posterior --
        that is the flat raw coordinate plus section C's Jacobian giving
        U(lower, upper) for ANY scale, and it is
        why the startup whitening rescale is provably posterior-preserving
        THERE.  The claim is scoped to that branch and does not extend to the
        linear (sigma) one above, where the raw N(0,1) is the prior itself; so
        on a logit element init_scale is only PRELIMINARY (the whitening
        scales live in pytensor.shared variables, and set_whitening()
        replaces them in place with the probe-measured posterior scales
        before sampling, no rebuild needed), while on a linear element
        set_whitening deliberately leaves the scale alone.

        ROLES ARE PER ELEMENT.  Every case above is chosen element by element,
        and so is whether an element is sampled at all: an expression may
        supply SOME elements of the vector (``element_expressions``) and the
        ``mask`` may declare others to be no parameter of their instance at
        all.  The whole-vector paths are preserved exactly -- all elements
        derived by one expression, or none derived -- so a build that does not
        use the per-element vocabulary produces a bit-identical graph.
        """
        import pymc as pm
        import pytensor.tensor as pt

        expr_raw = self.expression if expression is None else expression
        expr_specs, expr_raw = self._element_expression_specs(
            expr_raw, self._n_elements()
        )

        # 1. SETUP SHAPES
        actual_shape = (
            self.shape if isinstance(self.shape, tuple) else (self.shape,)
        )
        n_elements = self._n_elements()

        # `where=` only names the field in the error an over-long array
        # raises (review 2.2.4); it changes nothing about the vector.
        inits = to_vec(
            self.initval,
            n_elements,
            fill=0.0,
            where=f"{self.label}.initval",
        )
        scales = to_vec(
            self.init_scale,
            n_elements,
            fill=np.nan,
            where=f"{self.label}.init_scale",
        )
        mus = to_vec(
            self.mu, n_elements, fill=np.nan, where=f"{self.label}.mu"
        )
        sigmas = to_vec(
            self.sigma, n_elements, fill=np.nan, where=f"{self.label}.sigma"
        )
        lowers = to_vec(
            self.lower,
            n_elements,
            fill=-np.inf,
            where=f"{self.label}.lower",
        )
        uppers = to_vec(
            self.upper, n_elements, fill=np.inf, where=f"{self.label}.upper"
        )

        # 2. IDENTIFY ROLES, PER ELEMENT
        #
        # `is_derived` covers every element whose value comes from an
        # expression, whether the whole vector shares one (the historical case)
        # or each instance names its own; `is_reported` is the subset of those
        # that nothing consumes, which differ only in being BUILT LATE -- same
        # kind, same potentials, a later pass.  `is_inactive` is the `mask`
        # complement: not a
        # parameter of that instance's parameterization at all, held
        # at a bookkeeping value and reported nowhere.
        is_derived = np.full(n_elements, expr_raw is not None, dtype=bool)
        is_reported = np.zeros(n_elements, dtype=bool)
        for mask, _expr, output_only, _sliced in expr_specs:
            is_derived |= mask
            if output_only:
                is_reported |= mask
        is_inactive = self._inactive_mask(n_elements)
        if np.any(is_inactive & is_derived):
            clash = np.nonzero(is_inactive & is_derived)[0].tolist()
            raise ValueError(
                f"Parameter '{self.label}': element(s) {clash} are masked out "
                f"as inactive AND claimed by an expression. An element is "
                f"either not a parameter of its instance or it has a value; "
                f"fix the component's mask or its expression selector."
            )
        # An inactive element is pinned at a value nothing reads.  Where the
        # other parameterization DEFINES that value (u2 == 0 under a linear
        # limb-darkening law) the component says so and it lands here, ahead of
        # every check below -- including the pin-must-say-what-it-pins-to one,
        # which such a pin now satisfies by construction.
        if np.any(is_inactive) and self.inactive_value is not None:
            fill = to_vec(
                self.inactive_value,
                n_elements,
                fill=np.nan,
                where=f"{self.label}.inactive_value",
            )
            take = is_inactive & np.isfinite(fill)
            inits = np.where(take, fill, inits)
        # sigma == 0 is the ONE way for a USER to pin an element.  A tiny
        # init_scale used to pin one too (`scales <= 1e-12`), which contradicted
        # the premise that init_scale never affects the posterior -- it is a
        # preliminary whitening scale the startup probe supersedes, not a
        # modeling statement -- and gave pinning a second, undocumented
        # spelling.  An inactive element is fixed regardless of its sigma: the
        # component has said it is not a parameter here, and honoring a
        # leftover sigma would sample a dimension no likelihood term reads.
        is_fixed = ((sigmas == 0) | is_inactive) & ~is_derived
        is_sampled = ~(is_fixed | is_derived)

        # A PIN MUST SAY WHAT IT PINS TO.  `sigma: 0` is the one way to fix an
        # element, and there is no second channel for the value it is fixed
        # AT: the physical value of a fixed element is exactly inits[i], and
        # to_vec fills a missing initval with 0.0.  So an element pinned with
        # no value from ANY source -- the params file, defaults.yaml, a
        # component "overrides" entry or hint, a link, or the relaxation
        # engine's solution -- is silently held at zero in whatever internal
        # unit it happens to carry, and nothing downstream can tell that apart
        # from a deliberate pin at zero.  It also cannot be reported: for a
        # fixed element with no initval to_latex_def emits no macro at all
        # while latex.py's _value_cells still references one, so the generated
        # table is an undefined control sequence by construction.
        #
        # Refuse, for the same reason validate_sigma_has_center refuses a
        # sigma with no center: it does not describe a model.  If the user is
        # fixing a parameter they should know what they are fixing it to.
        #
        # This runs at stage 6, which is deliberate: it is the earliest point
        # that sees EVERY channel a value can arrive through.  The manifest
        # "overrides" channel that pins whole vectors (GP, robust likelihood,
        # band LD) and the plain manifest options are both applied inside
        # this stage; a check at ConfigManager construction or at stage 4
        # would have to guess about them and would fire falsely.
        #
        # Three exemptions, all because the value comes from somewhere other
        # than initval, or because nothing reads it:
        #   - DERIVED elements: their value is the expression.  `sigma: 0`
        #     there is a no-op, already warned about below -- a different
        #     mistake with a different fix, so it keeps its own message.
        #   - HARD-LINKED elements: the link expression IS the value.
        #   - INACTIVE elements: the pin is bookkeeping for a parameter that
        #     does not exist on that instance.  The error's whole argument is
        #     that a pinned value is a modeling statement nobody made -- but
        #     here nothing reads the value, nothing reports it, and the user
        #     never asked for the pin, so there is no statement to get wrong
        #     and no fix to advise.  (Where the value IS defined, the component
        #     supplies `inactive_value` and the exemption never applies.)
        has_value = self._initval_present(n_elements)
        hard_linked = set((self.element_links or {}).get("hard", {}))
        pinned_no_value = [
            i
            for i in np.where(is_fixed & ~has_value & ~is_inactive)[0]
            if i not in hard_linked
        ]
        if pinned_no_value:
            where = (
                f" (params file: {self.source_file})"
                if self.source_file
                else ""
            )
            offenders = ", ".join(
                self.get_display_label(int(i)) for i in pinned_no_value
            )
            raise ValueError(
                f"Pinned parameter with no value{where}: {offenders}. "
                f"'sigma: 0' fixes a parameter, but no start value was "
                f"supplied for it anywhere -- not in the params file, not in "
                f"{self.label.split('.')[0]}/defaults.yaml, and nothing "
                f"derived one -- so it would be held at 0.0 in internal "
                f"units, a value nobody chose. "
                f"Fix: add an explicit 'initval' (the value you mean to fix "
                f"it at) to the same params-file entry as the 'sigma: 0', or "
                f"drop the 'sigma: 0' and let it be fitted."
            )

        # A SAMPLED ELEMENT MUST SAY WHERE IT STARTS.  The sibling of the pin
        # check above, and for the same reason: `initval` is the ONLY channel
        # for a start value, and `to_vec`'s `fill=0.0` turns "nobody said" into
        # the number 0.0 in whatever internal unit the parameter carries.  For
        # a pinned element that is the whole answer; for a sampled one it is
        # the chain's starting point, the point the whitening probe measures
        # around and the point every multi-seed start is derived from -- and
        # 0.0 is a perfectly ordinary-looking value, so nothing downstream can
        # tell it apart from a start the user chose.  Where the missing value
        # arrives spelled NaN instead (ConfigManager.resolve writes NaN into a
        # vector for "this element was never set"), the logit branch built
        # log(NaN/(1-NaN)) and the fit died much later inside PyMC's
        # initial-point check, naming a raw variable instead of the parameter.
        #
        # Stage 6 for the same reason the pin check is: it is the earliest
        # point that sees EVERY channel a value can arrive through --
        # defaults.yaml, the params file, a component hint, the manifest
        # "overrides" and "options" channels, and the relaxation engine's
        # solution have all landed in `initval` by now, so a check here cannot
        # fire falsely on a value that was simply going to arrive later.
        #
        # No exemption list is needed here, unlike the pin check.  A DERIVED
        # element is excluded already (`is_sampled` is false for it), and so
        # is a HARD-LINKED one: Component._wire_user_links only classifies an
        # initval link as "hard" when that element's sigma is 0, so a hard
        # link implies a pin and the pin check above owns it.  A SOFT link
        # (an initval link with sigma > 0, or a `mu` link) does reach here,
        # and should: it adds a Gaussian potential tying the element to an
        # expression, but the element is still sampled and still has to start
        # somewhere.  A symbolic initval counts as present and is deliberately
        # not evaluated.
        sampled_no_value = [
            int(i) for i in np.where(is_sampled & ~has_value)[0]
        ]
        if sampled_no_value:
            raise ValueError(
                self._no_start_value_message(sampled_no_value, lowers, uppers)
            )

        # Warn if user tried to fix a derived parameter -- sigma=0 has no
        # effect on derived params.  The sentence lives in
        # `derived_constraint_message` because check_user_starts says the
        # same thing about `initval` (review 2.3.17).
        if (
            self.pin_held_by is not None
            and len(self.pin_held_by) != n_elements
        ):
            raise ValueError(
                f"Parameter '{self.label}': pin_held_by has "
                f"{len(self.pin_held_by)} entries for {n_elements} elements."
            )
        held = np.array(
            [
                bool(self.pin_held_by is not None and self.pin_held_by[i])
                for i in range(n_elements)
            ],
            dtype=bool,
        )
        if np.any(held & ~(is_derived & (sigmas == 0))):
            raise ValueError(
                f"Parameter '{self.label}': pin_held_by names elements "
                f"{np.nonzero(held & ~(is_derived & (sigmas == 0)))[0].tolist()}"
                " that are not derived elements with sigma: 0."
            )
        if np.any(is_derived & (sigmas == 0) & ~held):
            logger.warning(
                f"Parameter '{self.label}': "
                + derived_constraint_message("sigma=0")
            )
        # A CONSTRAINT ON AN INACTIVE ELEMENT IS DROPPED, so say so.  This is
        # the one genuinely lossy case in a parameterization switch: a prior or
        # a bound on an element that flipped to DERIVED still applies (section
        # A's Gaussian, section B's barrier), and a start value still feeds the
        # relaxation engine -- but an element that is no longer a parameter at
        # all has nothing to carry the constraint, so the user has to know.
        # Deliberately not an error: the point of per-element roles is that one
        # params file can be carried across a parameterization toggle.
        for i in np.nonzero(is_inactive)[0]:
            where = f" ({self.source_file})" if self.source_file else ""
            fields = self._user_constraint_fields(int(i))
            if fields:
                logger.warning(
                    f"Parameter '{self.get_display_label(int(i))}': your "
                    f"{'/'.join(fields)}{where} is DROPPED: this element is "
                    f"not a parameter of its instance's parameterization, so "
                    f"it is held at a bookkeeping value with no prior.  Put "
                    f"the constraint on the quantity this instance samples, "
                    f"or change its parameterization to fit it."
                )

            # A START VALUE IS DROPPED JUST AS SILENTLY, and until 2026-09
            # nothing said so.  `_user_constraint_fields` excludes `initval`
            # on the grounds that a start cannot move a posterior -- true of
            # an ACTIVE element, and precisely why the loss goes unnoticed
            # here.  Measured on the mulensevent split: a seed set
            # put log10(s) and alpha on the masked primary and produced no
            # diagnostic of any kind, while the design's stated mitigation
            # was "grep the run log for DROPPED".
            #
            # Keyed on the PROVENANCE, not on `user_params`: a params-file
            # lookup would catch a user's own typo and miss every
            # `add_hint`/`add_seed_hints` write, which is where the real risk
            # is -- a component seeding a path that moved.  "user" and "data"
            # each mean somebody deliberately supplied a start; "solved" is
            # the engine's own bookkeeping, not lost intent, so it is quiet.
            #
            # ONLY FOR A *MIXED* PARAMETER, and that restriction is the
            # difference between a useful warning and noise.  A WHOLLY
            # inactive parameter means this parameterization does not use the
            # quantity -- `star.radius`/`teff`/`feh` on a point-source event,
            # where a hint pushed for every star legitimately lands on an
            # unused element.  Warning there fired six times on a clean
            # build, which would teach everyone to ignore the message.  A
            # MIXED parameter is the dangerous shape: the value went to the
            # wrong ELEMENT of a live vector, which is precisely the
            # masked-primary off-by-one this exists to catch.
            if is_inactive.all():
                continue
            start_src = self._element_initval_source(int(i))
            if start_src in ("user", "data"):
                whose = (
                    "your start value"
                    if start_src == "user"
                    else "a component's data-derived start value"
                )
                logger.warning(
                    f"Parameter '{self.get_display_label(int(i))}': "
                    f"{whose}{where if start_src == 'user' else ''} is "
                    f"DROPPED: this element is not a parameter of its "
                    f"instance's parameterization, while other elements of "
                    f"this parameter are live, so the value most likely went "
                    f"to the wrong element.  Check the key (for a "
                    f"data-derived start, the path the component pushed)."
                )
        self.is_sampled = is_sampled
        self.is_derived = is_derived
        self.is_reported = is_reported
        self.is_active = ~is_inactive

        if np.any(is_sampled):
            if self.lower is None or self.upper is None:
                raise ValueError(
                    f"Developer Error: Sampled parameter '{self.label}' MUST have explicit "
                    f"'lower' and 'upper' bounds defined in its defaults.yaml."
                )

        # A START OUTSIDE THE HARD BOUNDS IS FATAL.  Two finite bounds mean the
        # element is logit-transformed below and [lower, upper] IS its support
        # -- there is no representable raw coordinate for a value outside it,
        # and the transform's own inverse diverges at the wall.  The old code
        # clipped such a start onto the wall (np.clip on q) behind a warning
        # that described a different, benign situation, so a fit that began
        # somewhere the user never asked for looked exactly like a fit that
        # began where they did.  Refuse instead: a start value nobody chose is
        # not a model, and no amount of sampling recovers the fact that the
        # question asked was not the question answered.
        #
        # Deliberately NOT covered here:
        #   - SOFT barriers (a single finite bound, or a derived element):
        #     those are penalties, not support.  A start on the wrong side of
        #     one is legal and merely improbable, and the barrier's gradient
        #     is what pulls it back.
        #   - EXACTLY ON a bound: representable as a physical value, just
        #     infinitely far away in logit space, so such a start HAS to move.
        #     Section 3 nudges those inward to the q_floor and logs the exact
        #     displacement; see the q_floor comment there.
        #   - FIXED elements (`sigma: 0`): not sampled, so no transform and no
        #     barrier ever reads their bounds.  Nothing is clipped there.
        # Every offending element of a vector is reported, not just the first.
        #
        # A NON-FINITE start never reaches here: NaN satisfies no bound either,
        # but "you asked to start outside the bounds" is the wrong diagnosis
        # for "nothing gave this element a start at all", and the fixes differ.
        # The no-start-value check above catches every spelling of that
        # (missing, NaN, or short of the vector's length) before this one runs.
        two_finite = np.isfinite(lowers) & np.isfinite(uppers)
        checkable = is_sampled & two_finite & (uppers > lowers)
        bound_violations = [
            int(i)
            for i in np.where(checkable)[0]
            if not (lowers[i] <= inits[i] <= uppers[i])
        ]
        if bound_violations:
            raise ValueError(
                self._out_of_bounds_message(
                    bound_violations, inits, lowers, uppers
                )
            )

        # init_scale is a PRELIMINARY whitening scale (the probe-based
        # rescale in set_whitening supersedes it) -- but a SAMPLED element
        # must have one from a real source: defaults.yaml, a component scale
        # hint, the relaxation engine's propagated scale, or the user's sigma
        # (review 3.14.22, JDE 2026-10-14).  An unbounded sampled element with
        # no sigma takes init_scale as its PRIOR WIDTH, and the relaxation
        # engine splits corrections in it, so a constant invented here would
        # be a silent modeling choice.  It used to be exactly that: a tenth of
        # the bound span, else 1.0.  Non-sampled elements just need a finite
        # placeholder (a NaN scale would poison phys_linear via NaN * raw=0),
        # and a non-POSITIVE scale on one -- `sigma: 0` is synced into
        # init_scale -- is a placeholder too: that element is fixed and the
        # number never reaches the posterior.
        no_scale = ~(np.isfinite(scales) & (scales > 0))
        for i in np.where(no_scale & is_sampled)[0]:
            if not np.isnan(sigmas[i]) and sigmas[i] > 0:
                scales[i] = sigmas[i]
                continue
            raise ValueError(
                f"Parameter '{self.label}': element {int(i)} is SAMPLED but "
                f"has no init_scale from any source -- no init_scale in its "
                f"defaults.yaml, no component scale hint, no scale the "
                f"relaxation engine propagated from the relations, and no "
                f"user sigma.  Declare an init_scale for it in its "
                f"defaults.yaml (review 3.14.22: no constant is substituted)."
            )
        for i in np.where(no_scale & ~is_sampled)[0]:
            if np.isfinite(lowers[i]) and np.isfinite(uppers[i]):
                scales[i] = _PRELIM_SCALE_SPAN_FRACTION * (
                    uppers[i] - lowers[i]
                )
            else:
                scales[i] = 1.0

        # 3. PER-ELEMENT PARAMETERIZATION
        # use_logit[i]: finite bounds → logit transform (hard bounds). A sigma
        #   prior on a bounded element is applied as a Gaussian potential on
        #   the physical value (section A), giving truncated-normal semantics.
        # has_sigma_prior[i]: explicit Gaussian prior (sigma > 0)
        use_logit = np.zeros(n_elements, dtype=bool)
        has_sigma_prior = np.zeros(n_elements, dtype=bool)

        # Logit transform: logit_q_init + init_scale_logit * raw → sigmoid → physical
        logit_q_inits = np.zeros(n_elements)
        init_scale_logits = np.zeros(n_elements)
        # Per-element clip floor on q = (val-lower)/span; stored so
        # raw_from_initval can re-derive a raw start for an alternate initval
        # (multi-seed sampling) using the SAME transform as this build.
        q_floors = np.zeros(n_elements)

        # Gaussian: val = gaussian_mus + gaussian_scales * raw
        gaussian_mus = np.copy(inits)
        gaussian_scales = np.copy(scales)

        # Sampled elements with neither two finite bounds nor a sigma: fatal
        # (no stated prior), collected so the error lists every one.
        no_prior_idx = []

        for i in range(n_elements):
            if not is_sampled[i]:
                continue

            has_sigma = not np.isnan(sigmas[i]) and sigmas[i] > 0
            has_bounds = not np.isinf(lowers[i]) and not np.isinf(uppers[i])
            has_sigma_prior[i] = has_sigma

            if has_bounds:
                use_logit[i] = True
                span = uppers[i] - lowers[i]
                if span <= 0:
                    raise ValueError(
                        f"Parameter '{self.label}'[{i}]: lower bound equals or exceeds "
                        f"upper bound ({lowers[i]} >= {uppers[i]}). To hold a parameter "
                        f"at a fixed value, set 'sigma: 0' instead of collapsing the bounds."
                    )
                q_raw = (inits[i] - lowers[i]) / span
                # Use the tighter of sigma and init_scale as the whitening scale.
                # The raw coordinate is flat and section C supplies the
                # Jacobian (leaving a flat prior in physical space), so the prior shape is determined solely by the
                # Gaussian potential in section A — always N(mu, sigma) regardless
                # of whiten.  Using min(sigma, init_scale) makes chain initialization
                # spread by init_scale in physical space when init_scale < sigma
                # (e.g. xalpha/yalpha where sigma=1 encodes a uniform-angle
                # prior but init_scale reflects the actual alpha uncertainty).
                whiten = min(sigmas[i], scales[i]) if has_sigma else scales[i]
                # Keep the start off the exact bound. The floor is in units of
                # the whitening scale (1e-6*scale inside the bound is
                # "essentially at the bound" in problem units); a span-based
                # floor would be arbitrarily large for wide bounds. The 1e-12
                # absolute floor keeps logit(q) within the ±30 sigmoid clip.
                #
                # q_raw is guaranteed to be in [0, 1] here: the pre-pass above
                # made anything outside the bounds fatal.  So this clip is
                # exactly and only the ON-THE-BOUND case -- a value that IS in
                # the support but sits at (or unrepresentably close to) a
                # wall, where logit(q) diverges and there is no raw coordinate
                # to start from.  Such a start HAS to move; a start from
                # outside does not have to be moved, it has to be refused,
                # which is why one warns and the other raises.  A default that
                # sits on its own bound (an angle defaulting to 0 on a
                # [0, 2pi) range) is common and legitimate; raising on it
                # would be noise.  The warning reports the actual displacement
                # rather than a rule of thumb: the floor is the LARGER of
                # 1e-6 * whitening scale and 1e-12 * span, and on a parameter
                # whose span dwarfs its scale (transit jitter_variance, span
                # 1e5, scale ~1e-8) it is the span term that binds, so the
                # move can be a sizeable fraction of the start value itself.
                q_floor = min(max(1e-6 * whiten / span, 1e-12), 0.25)
                q_floors[i] = q_floor
                q_init = np.clip(q_raw, q_floor, 1.0 - q_floor)
                if q_init != q_raw:
                    nudged_to = lowers[i] + q_init * span
                    logger.warning(
                        f"Parameter '{self.get_display_label(i)}': start "
                        f"value {float(inits[i])} sits on (or unrepresentably "
                        f"close to) its bounds [{float(lowers[i])}, "
                        f"{float(uppers[i])}], where no raw start exists, so "
                        f"it is nudged inward to {float(nudged_to)} (a move "
                        f"of {abs(nudged_to - inits[i]):.3g}, internal "
                        f"units).  Set an 'initval' further inside the bound."
                    )
                logit_q_inits[i] = np.log(q_init / (1.0 - q_init))
                jac = (
                    q_init * (1.0 - q_init) * span
                )  # dval/d(logit_q) at initval
                # Near a wall jac → 0 and whiten/jac would explode, saturating
                # the sigmoid within one tiny raw step (parameter frozen at the
                # wall). Flooring jac at min(whiten, span/4) caps the logit
                # step at ~1, so a pinned start escapes multiplicatively —
                # one e-fold in (val - bound) per unit raw step — while
                # interior starts are unaffected.
                init_scale_logits[i] = whiten / max(
                    jac, min(whiten, span / 4.0)
                )
            elif has_sigma:
                # Unbounded with sigma: non-centered Gaussian; the raw N(0,1)
                # IS the prior.
                has_mu = not np.isnan(mus[i])
                gaussian_mus[i] = mus[i] if has_mu else inits[i]
                gaussian_scales[i] = sigmas[i]
            else:
                # No two finite bounds and no sigma: no stated prior.  The
                # linear path's raw N(0,1) would make it N(initval,
                # init_scale) -- a stealth prior centered on the start
                # (review 1.2.10, JDE 2026-11-01: raise).
                no_prior_idx.append(i)

        if no_prior_idx:
            raise ValueError(
                self._no_prior_message(no_prior_idx, inits, lowers, uppers)
            )

        # 4. BUILD RAW VARIABLES
        raw_elements = [None] * n_elements

        # Fixed / derived: constant 0 in raw space.  dtype is explicit
        # because a bare 0.0 autocasts to float32 and these are stacked with
        # the sampled elements -- harmless while at least one element is
        # sampled (the stack upcasts), but a vector whose elements are ALL
        # fixed or derived would come out float32 end to end (review 2.14.2).
        for i in np.where(is_fixed | is_derived)[0]:
            raw_elements[i] = pt.constant(0.0, dtype="float64")

        if np.any(is_sampled):
            idx = np.where(is_sampled)[0]
            # Start each raw element so the physical value equals initval.
            # Logit elements: raw=0 maps to initval by construction.
            # Gaussian elements: val = mu + sigma*raw, so raw must start at
            # (initval - mu)/sigma (0 when mu is absent, since mu falls back
            # to initval).  The prior stays exactly N(mu, sigma); only the
            # starting point moves.
            raw_initvals = np.zeros(len(idx))
            for j, i in enumerate(idx):
                if not use_logit[i]:
                    raw_initvals[j] = (inits[i] - gaussian_mus[i]) / max(
                        gaussian_scales[i], 1e-30
                    )
            # Saved so run.py can override model.initial_point() with the correct raw start.
            self.raw_initval = raw_initvals
            # Freeze the per-element forward transform so raw_from_initval can
            # map an ALTERNATE physical initval (a different seed) to raw space
            # using exactly the bounds/scale this build used. Only the start
            # moves between seeds; the transform (and hence bounds) is fixed.
            self._raw_transform = {
                "sampled_idx": idx,
                "use_logit": use_logit.copy(),
                "lowers": lowers.copy(),
                "uppers": uppers.copy(),
                "logit_q_inits": logit_q_inits.copy(),
                "init_scale_logits": init_scale_logits.copy(),
                "q_floors": q_floors.copy(),
                "gaussian_mus": gaussian_mus.copy(),
                "gaussian_scales": gaussian_scales.copy(),
            }
            # The raw density: N(0, 1) on the non-logit elements, flat on the
            # logit ones (see _raw_logp at the top of this module for why the
            # old N(0, 1)-then-cancel pair must not come back).  A vector
            # with no logit element keeps the plain pm.Normal it always had.
            logit_raw = use_logit[idx]
            if np.any(logit_raw):
                par_raw = pm.CustomDist(
                    f"{self.label}_raw",
                    pt.as_tensor_variable(
                        np.where(logit_raw, 0.0, 1.0).astype("float64")
                    ),
                    logp=_raw_logp,
                    random=_raw_random,
                    shape=len(idx),
                    initval=raw_initvals,
                )
            else:
                par_raw = pm.Normal(
                    f"{self.label}_raw",
                    mu=0,
                    sigma=1.0,
                    shape=len(idx),
                    initval=raw_initvals,
                )
            for j, actual_idx in enumerate(idx):
                raw_elements[actual_idx] = par_raw[j]

        # 5. RECONSTRUCT PHYSICAL VALUE
        raw_vector = pt.stack(raw_elements)

        if expr_raw is not None:
            phys_val = expr_raw() if callable(expr_raw) else expr_raw
        else:
            # The whitening constants enter the graph as pytensor.shared
            # variables (not baked constants) when anything is sampled, so
            # set_whitening can replace the preliminary scales with the
            # measured ones in place -- every function compiled from this
            # model picks up the new values without a rebuild.  The posterior
            # is invariant to these values by construction: the logit raw
            # coordinate is flat and section C's Jacobian makes the prior
            # U(lower, upper) for ANY scale, so they affect conditioning only.
            if np.any(is_sampled):
                sv_logit_q_inits = pytensor.shared(
                    logit_q_inits.astype(float),
                    name=f"{self.label}_logit_q_init",
                    shape=logit_q_inits.shape,
                )
                sv_scale_logits = pytensor.shared(
                    init_scale_logits.astype(float),
                    name=f"{self.label}_scale_logit",
                    shape=init_scale_logits.shape,
                )
                sv_gaussian_scales = pytensor.shared(
                    gaussian_scales.astype(float),
                    name=f"{self.label}_gaussian_scale",
                    shape=gaussian_scales.shape,
                )
                self._probed_width_factor = {}
                self._whiten_state = {
                    "sv_logit_q_inits": sv_logit_q_inits,
                    "sv_scale_logits": sv_scale_logits,
                    "sv_gaussian_scales": sv_gaussian_scales,
                    "has_sigma_prior": has_sigma_prior.copy(),
                }
            else:
                sv_logit_q_inits = pt.as_tensor_variable(logit_q_inits)
                sv_scale_logits = pt.as_tensor_variable(init_scale_logits)
                sv_gaussian_scales = pt.as_tensor_variable(gaussian_scales)

            # Logit branch: lower + (upper-lower)*sigmoid(logit_init + scale_logit*raw)
            #
            # The bound constants are SANITIZED on the non-logit elements
            # (dummy [0, 1]) before they enter the graph.  Their real bounds
            # are infinite there, and -inf + inf*sigmoid = NaN (or +inf for a
            # half-bounded element): a NaN/inf sitting in the UNSELECTED
            # branch of the pt.where below, which is the where-trap -- the
            # switch VJP multiplies it by a zero and 0*inf = NaN poisons the
            # gradient of the whole vector on every backend.  (A
            # canonicalization rewrite currently sinks that zero into the
            # switch and hides it, but a rewriter is not a correctness
            # guarantee; with rewrites off the NaN is right there.)  Section
            # A already sanitizes its sigmas the same way.  keep_bounds is a
            # superset of use_logit, so every logit element is untouched and
            # the selected branch is bit-for-bit what it always was.
            keep_bounds = use_logit | (
                np.isfinite(lowers) & np.isfinite(uppers)
            )
            safe_lowers = np.where(keep_bounds, lowers, 0.0)
            safe_uppers = np.where(keep_bounds, uppers, 1.0)
            lq = sv_logit_q_inits + sv_scale_logits * raw_vector
            phys_logit = pt.as_tensor_variable(
                safe_lowers
            ) + pt.as_tensor_variable(safe_uppers - safe_lowers) * pt.sigmoid(
                pt.clip(lq, -_LOGIT_SATURATION_LQ, _LOGIT_SATURATION_LQ)
            )

            # Gaussian / linear branch: mu + sigma * raw  (or initval + scale * raw)
            phys_linear = (
                pt.as_tensor_variable(gaussian_mus)
                + sv_gaussian_scales * raw_vector
            )

            if np.all(use_logit):
                phys_val = phys_logit
            elif not np.any(use_logit):
                phys_val = phys_linear
            else:
                phys_val = pt.where(
                    pt.as_tensor_variable(use_logit), phys_logit, phys_linear
                )

            # 5a. PER-ELEMENT EXPRESSIONS.  The transform above already
            # supplied every element (a derived element's raw is the constant
            # 0, so its slot holds a harmless finite number); each expression
            # now overwrites the elements it supplies.
            #
            # pt.set_subtensor, never pt.where over the two VALUE vectors: an
            # expression evaluated at an unused element's bookkeeping pin may
            # legitimately be NaN (sqrt of a negative eccentricity the other
            # parameterization never promised), and where's VJP multiplies the
            # unselected branch by zero -- 0*NaN poisons the gradient of the
            # whole vector on every backend.  set_subtensor keeps the unused
            # entries out of the output entirely, and the component's own
            # dependency slicing (Component._element_expression) keeps them out
            # of the expression in the first place wherever it can prove the
            # alignment.
            # REPORTED elements are deliberately NOT patched here --
            # see finalize_deferred.  Their expressions read quantities that,
            # on other elements, are derived from THIS parameter, so they can
            # only be built once every parameter exists.
            # Same-parameter element deps read the PRE-PATCH tensor, which
            # is final on SAMPLED and FIXED elements but not on the rest:
            # derived/reported slots still hold the transform's placeholder
            # and inactive ones a bookkeeping pin.  A `sigma: 0` pin IS
            # final here -- its raw is the constant 0 and the linear branch
            # returns exactly its initval -- so the mask below refuses
            # derived | reported | inactive, per element, before anything is
            # assembled.  (The deferred/reported pass patches against the
            # FINAL tensor and carries no such refs today.)
            _all_masks = [
                np.asarray(m, dtype=bool) for m, _e, _o, _s in expr_specs
            ]
            _non_sampled = (
                self._inactive_mask(_all_masks[0].size) if _all_masks else None
            )
            for _m in _all_masks:
                _non_sampled = _non_sampled | _m
            for _m, _expr, _o, _s in expr_specs if _all_masks else ():
                _own = getattr(_expr, "_own_ref_idx", None)
                if _own is None:
                    continue
                _own = np.asarray(_own, dtype=int)
                if _non_sampled[_own].any():
                    bad = sorted(set(_own[_non_sampled[_own]].tolist()))
                    raise ValueError(
                        f"Parameter '{self.label}': a same-parameter "
                        f"element dep references element(s) {bad}, "
                        f"which are DERIVED, REPORTED or INACTIVE -- the "
                        f"pre-patch tensor is final only on sampled "
                        f"elements and on active 'sigma: 0' pins; those "
                        f"slots still hold a placeholder or a bookkeeping "
                        f"pin.  Reference a sampled or fixed element, or "
                        f"derive through a separate parameter."
                    )
            for mask, expr, output_only, sliced in expr_specs:
                if output_only:
                    continue
                phys_val = self._patch_elements(phys_val, mask, expr, sliced)

        # Strip Astropy units
        if hasattr(phys_val, "value") and hasattr(phys_val, "unit"):
            phys_val = phys_val.value

        if isinstance(phys_val, (list, tuple)):
            phys_val = pt.stack(list(phys_val))
        elif isinstance(phys_val, np.ndarray) and phys_val.dtype == object:
            phys_val = pt.stack(phys_val.tolist())

        # 5b. USER-DEFINED ELEMENT LINKS (dynamic bounds + hard links)
        links = self.element_links or {}
        dyn_bounds = {}  # element index -> (lo_t, up_t, span_t) tensors
        if links:
            if expr_raw is not None and any(
                k in links for k in ("hard", "lower", "upper")
            ):
                raise _derived_link_error(self.label, "whole_vector")

            # ...and the same refusal PER ELEMENT.  The check above predates
            # per-element roles and reads the WHOLE-VECTOR expression only, so
            # an element derived by an `element_expressions` spec sailed
            # through both loops below: `is_sampled[i]` is False there, which
            # is exactly what the dynamic-bound loop's own guard tests, and
            # the pt.set_subtensor then replaced the expression's value with
            # the interval midpoint (measured: a derived 7.77 became 6.5) or,
            # where the element has no finite static upper, with +inf.  The
            # hard loop overwrote it outright.  Neither warned.
            #
            # Refused as a PRE-PASS over both loops rather than inside each,
            # so nothing is partially re-mapped before the error, and the
            # element reported is the first one the user wrote rather than
            # whichever loop ran first.  `is_derived` covers REPORTED elements
            # too, which is right: their patch is deferred and would
            # overwrite the link anyway.
            #
            # NOT refused: a numeric `lower:`/`upper:` (a different mechanism
            # -- section B's soft barrier, which is the right answer on a
            # derived element and works today), and a 'mu' link (the soft
            # Gaussian channel, legal here exactly as it is whole-vector).
            for _field in ("lower", "upper", "hard"):
                for _i in sorted(links.get(_field, {})):
                    if is_derived[_i]:
                        raise _derived_link_error(
                            self.label,
                            "hard" if _field == "hard" else "bound",
                            index=_i,
                            name=(
                                self.names[_i]
                                if self.names is not None
                                and _i < len(self.names)
                                else None
                            ),
                        )

            # Dynamic bounds: re-map the element's sigmoid coordinate q into
            # the tensor-valued interval.  q comes from the same logit raw
            # coordinate, so the bound is a hard constraint by construction.
            dyn_idx = sorted(
                set(links.get("lower", {})) | set(links.get("upper", {}))
            )
            for i in dyn_idx:
                if not use_logit[i] and is_sampled[i]:
                    raise ValueError(
                        f"Parameter '{self.label}'[{i}]: a dynamic bound link "
                        f"requires finite static lower/upper bounds (used to "
                        f"set up the logit transform)."
                    )
                lo_t = (
                    links["lower"][i]["fn"](phys_val)
                    if i in links.get("lower", {})
                    else pt.constant(lowers[i])
                )
                up_t = (
                    links["upper"][i]["fn"](phys_val)
                    if i in links.get("upper", {})
                    else pt.constant(uppers[i])
                )
                span_t = pt.maximum(up_t - lo_t, 1e-12)
                q_i = pt.sigmoid(
                    pt.clip(lq[i], -_LOGIT_SATURATION_LQ, _LOGIT_SATURATION_LQ)
                )
                phys_val = pt.set_subtensor(phys_val[i], lo_t + span_t * q_i)
                # Kept for section A3: with a sigma the conditional prior is a
                # TRUNCATED normal, whose mass depends on these tensors.
                dyn_bounds[i] = (lo_t, up_t, span_t)
                # NO -log(span) normalization term here, deliberately.  The
                # reparameterization already supplies it: with lq = c + s*raw
                # and the raw coordinate flat (_raw_logp), the raw-space
                # density is q(1-q), and dval/draw = span*q*(1-q)*s, so
                # p(val) = 1/(sqrt(2pi)*s*span) -- exactly U(lo, up), whose
                # integral over the interval is independent of span for ANY
                # span, dynamic or not.  Adding -log(span) would multiply the
                # joint by another 1/span and reward the bound-source
                # parameter for shrinking the interval (an ordering link
                # lower: star.B.av over av in [0, 100] would give av_B a
                # spurious 1/(100 - av_B) factor pushing it to the wall).

            # Hard links (initval link with sigma=0): the element deterministically
            # tracks its expression.  Same-parameter references are applied in
            # dependency order so chains (A := f(B), B := g(C)) resolve correctly.
            hard = links.get("hard", {})
            if hard:
                import graphlib

                intra_graph = {
                    i: (set(spec.get("intra_deps", ())) & set(hard))
                    for i, spec in hard.items()
                }
                try:
                    order = list(
                        graphlib.TopologicalSorter(intra_graph).static_order()
                    )
                except graphlib.CycleError as e:
                    raise ValueError(
                        f"Parameter '{self.label}': circular hard links between "
                        f"elements: {e}"
                    )
                for i in order:
                    phys_val = pt.set_subtensor(
                        phys_val[i], hard[i]["fn"](phys_val)
                    )

        # 6. ASSIGN TO SELF.VALUE
        track_node = bool(np.any(is_sampled)) or self.force_node or bool(links)
        # A REPORTED derived quantity is a node too, so the trace the run
        # writes BEFORE wrap-up carries it (review 2.6.14).  Until then a
        # pure expression (mulens t_E/theta_E/pi_rel/mu_rel_mag, a planet's
        # teq, a star's luminosity ...) existed only as the Parameter.posterior
        # that distribute_posterior -> generate_posterior rebuilt at REPORT
        # time, so a wrap-up that died -- three OOM kills on one microlensing
        # model -- lost exactly the quantities the fit exists to measure while
        # the sampled draws it was told to protect survived.  Such a node is
        # flagged `report_only_node`: it exists for durability, and the
        # wrap-up consumers that enumerate the trace (the convergence /
        # burn-in scan, the global corner, the trace plots, the summary, the
        # plotting draws) leave it out, so they see the variable set they
        # always did.  Not for a value that depends on no free RV (a derived
        # quantity of pinned inputs is a constant, which generate_posterior
        # reports as one), not for print_to_table: false (not reported), and
        # not for a vector every element of which is inactive.
        report_only = False
        if not track_node and self._reported_derived_needs_node(
            is_derived, is_inactive, phys_val
        ):
            track_node = True
            report_only = True

        if actual_shape == ():
            val_to_save = phys_val if expr_raw is not None else phys_val[0]
        else:
            val_to_save = pt.broadcast_to(
                pt.as_tensor_variable(phys_val), actual_shape
            )

        # REPORTED elements defer BOTH their patch and the Deterministic (see
        # finalize_deferred).  Consumers built between here and there read this
        # phase's tensor, which is correct by construction: every element they
        # could read is identical in both phases, because a reported element is
        # consumed by nothing.  A Deterministic created now would record the
        # unpatched vector, so it waits.
        deferred = [
            (mask, expr, sliced)
            for mask, expr, output_only, sliced in expr_specs
            if output_only
        ]
        # Reset on every build (the GUI builds one System more than once).  A
        # deferred parameter's node is finalize_deferred's, which every
        # REPORTED role always had, so it is report-only only when the
        # component declares it so (`report_only`, the point-source rho).
        self.report_only_node = bool(report_only and not deferred) or bool(
            self.report_only
        )
        if deferred:
            # `expr` is None for the ordinary path: Component.add_parameter
            # hands over the mask now and the wiring later (see
            # finalize_reported), because resolving a reported expression's
            # deps mid-build would recurse.  A spec that DOES carry its
            # expression (a Parameter built directly, as the tests do) is
            # applied by finalize_deferred with no argument.
            self._deferred_reported = {
                "specs": deferred,
                "shape": actual_shape,
            }
            self.value = val_to_save
        elif report_only:
            # A SIDE output: registered so the trace records it, while every
            # consumer keeps reading the bare tensor.  Handing consumers the
            # Deterministic instead puts its view_op into their graphs, which
            # left the start logp bit-identical but moved the dlogp of
            # examples/hat3 (transit-only) by ~1e-13 relative on two
            # elements -- enough to change a NUTS trajectory.  As a side
            # output the logp/dlogp graphs are exactly master's.
            pm.Deterministic(self.label, val_to_save)
            self.value = val_to_save
        elif track_node:
            self.value = pm.Deterministic(self.label, val_to_save)
        else:
            self.value = val_to_save

        # 7. PRIORS AND SOFT BOUNDS
        val_flat = pt.flatten(self.value)

        # A. Gaussian potential on the physical value for:
        #    - derived parameters with sigma, and
        #    - bounded (logit-transformed) sampled parameters with sigma, whose
        #      raw coordinate is flat and section C makes them uniform ->
        #      uniform x this Gaussian
        #      = truncated normal.
        #    Unbounded sampled Gaussian params encode their prior in raw ~
        #    N(0,1); no double-count.
        #
        #    REPORTED elements USED TO BE EXCLUDED HERE, on the reasoning that
        #    "nothing consumes them, so a prior there would be a logp term on a
        #    quantity the model never uses -- and the same statement is already
        #    being made on the coordinate that instance samples".  The first
        #    clause is a non-sequitur (a reported element is a deterministic
        #    function of sampled ones, so a Gaussian on it is a perfectly
        #    well-defined statement about the sampled space) and the second is
        #    simply false: nothing translates the user's prior onto the sampled
        #    coordinate.  The effect was that `orbit.b.chord: {mu, sigma}` -- a
        #    transit-duration prior, on a DEFAULT config -- was discarded in
        #    silence.  They are included now; what still cannot happen in this
        #    phase is CREATING the potential, because the value is a
        #    placeholder until finalize_deferred patches it after stage 7.  So
        #    the mask is computed here, with everything else, and the term is
        #    built there.
        #
        #    WHAT A LATE-BUILT ELEMENT GETS IS WHAT THE USER WROTE, and only
        #    that.  Full parity with an ordinary derived element would also
        #    make its defaults.yaml bounds and sigma live, and those were
        #    never active before -- `orbit.md` picks `vcve`'s upper bound
        #    knowing it is inert on a sqrt(e) orbit, "which is also why
        #    widening it moved no shipped example".  Measured: turning them on
        #    left every shipped logp unchanged (the barriers evaluate to ~0)
        #    and put NaN in the GRADIENT of every V_c/V_e system, through six
        #    barriers nobody asked for.  So the rule is the one the
        #    inactive-element warning already uses: key on `user_params`, via
        #    `_user_constraint_fields`.
        user_fields = [
            set(self._user_constraint_fields(i)) for i in range(n_elements)
        ]
        user_prior = np.array(
            [bool({"mu", "sigma"} & f) for f in user_fields], dtype=bool
        )
        user_lower = np.array(["lower" in f for f in user_fields], dtype=bool)
        user_upper = np.array(["upper" in f for f in user_fields], dtype=bool)

        gaussian_prior_mask = (
            (
                (is_derived & ~is_reported)
                | (is_reported & user_prior)
                | (is_sampled & use_logit & has_sigma_prior)
            )
            & ~np.isnan(sigmas)
            & (sigmas > 0)
        )
        # Elements with a dynamic (linked) prior center get their Gaussian
        # potential below with a tensor-valued mu — exclude them here so the
        # penalty is not double-counted against the static center.
        mu_links = links.get("mu", {}) if links else {}
        for i in mu_links:
            gaussian_prior_mask[i] = False
        prior_mus = np.where(~np.isnan(mus), mus, inits)
        # Split, not skipped: the reported elements' term is identical in form
        # and is built by finalize_deferred against the patched vector.
        prior_now = gaussian_prior_mask & ~is_reported
        if np.any(gaussian_prior_mask & is_reported):
            self._deferred_potentials = {
                "prior_mask": gaussian_prior_mask & is_reported,
                "prior_mus": prior_mus.copy(),
                "sigmas": sigmas.copy(),
            }
        if np.any(prior_now):
            mask = pt.as_tensor_variable(prior_now)
            penalty = (
                -0.5
                * (
                    self._periodic_residual(
                        val_flat - pt.as_tensor_variable(prior_mus)
                    )
                    / pt.as_tensor_variable(np.where(sigmas > 0, sigmas, 1.0))
                )
                ** 2
            )
            pm.Potential(
                f"gaussian_prior.{self.label}",
                pm.math.sum(pt.where(mask, penalty, 0.0)),
            )

        # A2. Gaussian potentials with LINKED (tensor-valued) centers: soft
        #     links tie this element to an expression of other parameters,
        #     penalizing the difference at every step of the chain.
        for i, spec in mu_links.items():
            sig_i = sigmas[i]
            if np.isnan(sig_i) or sig_i <= 0:
                raise ValueError(
                    f"Parameter '{self.label}'[{i}]: a soft link (Gaussian "
                    f"penalty on a linked center) requires sigma > 0; got "
                    f"sigma={sig_i}. Use sigma: 0 for a hard link."
                )
            mu_t = spec["fn"](val_flat)
            pm.Potential(
                f"link_mu.{self.label}.{i}",
                -0.5
                * (self._periodic_residual(val_flat[i] - mu_t, i) / sig_i)
                ** 2,
            )

        # A3. TRUNCATION NORMALIZATION for a DYNAMIC (linked) bound combined
        #     with a Gaussian prior.  Sections A/A2 add an UNNORMALIZED
        #     Gaussian on top of the reparameterization's exact U(lo, up), so
        #     the conditional prior on this element is a truncated normal
        #     whose mass depends on the bound-source parameter b -- and an
        #     unaccounted conditional mass reweights b's own posterior.
        #
        #     The correction is +log(span) - log(Phi(beta) - Phi(alpha)).
        #     Derivation: with lq = c + s*raw, p(val | b) as built is
        #     exp(-0.5 z^2) / (span * s * sqrt(2 pi)) (see the dynamic-bound
        #     block above for the U(lo, up) half), which integrates over
        #     [lo, up] to sigma*Z/(span*s), Z = Phi(beta) - Phi(alpha).
        #     Dividing by that leaves the normalized truncated normal, so the
        #     added term is log(span) - log(Z) up to a constant.
        #
        #     The +log(span) is NOT the -log(span) double-count review 1.5
        #     removed -- it has the opposite sign and it belongs to the
        #     Gaussian, not to the uniform.  The sigma -> infinity limit is
        #     the check: there Z -> span/(sigma*sqrt(2 pi)), the whole
        #     correction collapses to a CONSTANT, and the pure-uniform case
        #     is recovered exactly.  Adding -log(Z) alone would leave
        #     -log(span) behind in that limit, i.e. reintroduce precisely the
        #     bias review 1.5 removed (it rewards the bound source for
        #     shrinking the interval).
        #
        #     Static bounds need none of this: Z is then a constant.
        for i, (lo_t, up_t, span_t) in dyn_bounds.items():
            if is_reported[i]:
                # A LINKED bound on a reported element: the truncation mass
                # would have to be computed against the patched vector, and
                # nothing in the tree does this.  Left unsupported rather than
                # built against the placeholder, which would be silently wrong
                # in exactly the way this whole block was.
                continue
            if i in mu_links:
                mu_i = mu_links[i]["fn"](val_flat)
            elif gaussian_prior_mask[i]:
                # np.float64, NOT a bare Python float: pytensor autocasts
                # a Python float to the SMALLEST dtype that represents it,
                # so `float(...)` here produced a float32 constant and this
                # truncation-mass logp term carried a mu rounded to ~1e-7
                # relative (docs/testing.md's autocast trap; review 2.14.2).
                mu_i = pt.as_tensor_variable(np.float64(prior_mus[i]))
            else:
                continue  # no Gaussian on this element: U(lo, up) already
            sig_i = float(sigmas[i])
            alpha = (lo_t - mu_i) / sig_i
            beta = (up_t - mu_i) / sig_i
            pm.Potential(
                f"trunc_norm.{self.label}.{i}",
                pt.log(span_t) - _log_normal_mass(alpha, beta),
            )

        # A4. EVIDENCE NORMALIZATION RECORD (no logp term).  What sections A,
        #     A2, A3 and C add is a prior density correct only UP TO A
        #     CONSTANT -- harmless for sampling, wrong for an evidence.  The
        #     constant depends on the whitening scale, which moves after this
        #     build, so only its INPUTS are recorded here and
        #     evidence_log_norm_terms evaluates it on demand.  See that method
        #     and parameter.md, "The model logp is a prior density only up to
        #     a constant".
        logit_now = (
            is_sampled & use_logit
            if (np.any(use_logit) and expr_raw is None)
            else np.zeros(n_elements, dtype=bool)
        )
        self._evidence_spec = {
            "logit": logit_now.copy(),
            "lowers": lowers.copy(),
            "uppers": uppers.copy(),
            "sigmas": sigmas.copy(),
            "prior_mus": prior_mus.copy(),
            # static-centre Gaussians (section A, both phases)
            "gauss": gaussian_prior_mask.copy(),
            "mu_link": np.array(
                [i in mu_links for i in range(n_elements)], dtype=bool
            ),
            "dyn": np.array(
                [i in dyn_bounds for i in range(n_elements)], dtype=bool
            ),
        }

        # B. Soft bounds for derived params (and the rare half-bounded sampled
        #    param, where only one bound is finite so the logit transform does
        #    not apply). Fully-bounded sampled params: sigmoid is a hard
        #    constraint — no barrier needed.
        #    Fixed params: constant, so barrier adds only a harmless constant — skip.
        #    LATE-BUILT (reported) elements enter only where the USER wrote
        #    the bound -- section A gives the reason and the measurement.
        #    They are in `needs_barrier` so that `_barrier_state` covers them
        #    and the whitening probe measures a scale for them like any other
        #    barrier element; only the potential waits for finalize_deferred.
        needs_barrier = (
            (is_derived & ~is_reported)
            | (is_reported & (user_lower | user_upper))
            | (is_sampled & ~use_logit)
        ) & ~is_fixed
        # np.isfinite, not ~np.isinf: `resolve` writes NaN into a vector for
        # "this element was never given one", which is exactly what a
        # PER-ELEMENT bound on a derived vector leaves behind on the elements
        # the user did not name -- `orbit.BC.period: {lower: 3}` on a
        # three-orbit system gives `lowers = [nan, 3, nan]`.  `~np.isinf(nan)`
        # is True, so those elements took the barrier, `soft_lower_bound(v,
        # nan)` returned NaN, and the WHOLE logp was NaN with nothing naming
        # the parameter (measured on examples/kelt4's hierarchical triple,
        # review 8.8.8(c)).  A bound nobody stated is no bound.
        has_lower = np.isfinite(lowers) & needs_barrier
        has_upper = np.isfinite(uppers) & needs_barrier
        if np.any(has_lower | has_upper):
            # PRELIMINARY barrier steepness: gaussian_scales, which is
            # init_scale except on the elements that carry an explicit sigma
            # (where it IS sigma) -- see section 3.  These are replaced after
            # the whitening rescale by the measured 1-sigma response of this
            # parameter to unit raw steps (whitening.measure_barrier_scales ->
            # set_barrier_scales), via the shared variable below.  A user
            # bound_scale pins an element (a modeling choice: barrier
            # transition width = 0.01 * scale).
            #
            # This was `np.where(use_logit, scales, gaussian_scales)`, whose
            # first arm cannot be selected on any element the barrier reads
            # and made no difference anywhere even so (review 5.2.3).  Both
            # halves are proven by construction and were measured on all 31
            # shipped configs (1771 parameters, 980 logit elements, 422
            # barrier elements: zero overlap, zero difference).  Do not
            # reintroduce it as "defensive": (1) `use_logit` is set only
            # inside `if is_sampled[i]` while needs_barrier's sampled arm is
            # `is_sampled & ~use_logit` and its derived arm is disjoint from
            # is_sampled, so needs_barrier & use_logit is empty; and (2) even
            # off the barrier's elements, gaussian_scales starts as a copy of
            # `scales` and is written ONLY in the two branches a logit element
            # never takes, so the two arms hold the same number there anyway.
            barrier_scales = gaussian_scales.copy()
            # A missing scale (e.g. a derived vector element the relaxation
            # engine never resolved) must soften the barrier, not poison the
            # whole logp with NaN.
            barrier_scales = np.where(
                np.isfinite(barrier_scales) & (barrier_scales > 0),
                barrier_scales,
                1.0,
            )
            user_bound = to_vec(
                self.bound_scale,
                n_elements,
                fill=np.nan,
                where=f"{self.label}.bound_scale",
            )
            pinned = np.isfinite(user_bound) & (user_bound > 0)
            barrier_scales = np.where(pinned, user_bound, barrier_scales)

            sv_barrier = pytensor.shared(
                barrier_scales.astype(float),
                name=f"{self.label}_barrier_scale",
                shape=barrier_scales.shape,
            )
            self._barrier_state = {
                "sv": sv_barrier,
                "pinned": pinned,
                "needs_barrier": (has_lower | has_upper).copy(),
            }

            # SANITIZED bounds for the tensor, and the mask is not enough on
            # its own: `pt.where` discards the unselected element's VALUE but
            # its VJP multiplies that branch by zero, so a NaN there poisons
            # the GRADIENT of the whole vector (the where-trap).  +/-inf is
            # the honest stand-in and is already the path a genuinely
            # unbounded element takes -- `soft_lower_bound(v, -inf)` is a
            # clipped log-sigmoid of +inf, i.e. exactly 0 with zero gradient.
            # Sanitized PER PHASE.  The mask alone is not enough (the
            # where-trap: its VJP multiplies the unselected branch by zero and
            # 0*NaN poisons the whole gradient), and a late-built element's
            # pre-patch value is LEGITIMATELY NaN -- sqrt of a negative
            # eccentricity the other parameterization never promised.  So this
            # phase's bounds must be infinite wherever this phase does not
            # penalize, which includes every deferred element; the deferred
            # pass builds its own.  Getting this wrong put NaN in the gradient
            # of every V_c/V_e system (tests/test_vcve.py).
            safe_lowers = np.where(has_lower & ~is_reported, lowers, -np.inf)
            safe_uppers = np.where(has_upper & ~is_reported, uppers, np.inf)
            has_lower = has_lower & (~is_reported | user_lower)
            has_upper = has_upper & (~is_reported | user_upper)

            if np.any((has_lower | has_upper) & is_reported):
                state = self._deferred_potentials or {}
                state.update(
                    {
                        "has_lower": has_lower & is_reported,
                        "has_upper": has_upper & is_reported,
                        "lowers": lowers.copy(),
                        "uppers": uppers.copy(),
                        "sv_barrier": sv_barrier,
                    }
                )
                self._deferred_potentials = state

            low_now = has_lower & ~is_reported
            up_now = has_upper & ~is_reported

            if np.any(low_now):
                mask = pt.as_tensor_variable(low_now)
                penalty = soft_lower_bound(
                    self._periodic_in_window(val_flat, lowers, uppers),
                    pt.as_tensor_variable(safe_lowers),
                    sv_barrier,
                )
                pm.Potential(
                    f"low_bound.{self.label}",
                    pm.math.sum(pt.where(mask, penalty, 0.0)),
                )

            if np.any(up_now):
                mask = pt.as_tensor_variable(up_now)
                penalty = soft_upper_bound(
                    self._periodic_in_window(val_flat, lowers, uppers),
                    pt.as_tensor_variable(safe_uppers),
                    sv_barrier,
                )
                pm.Potential(
                    f"up_bound.{self.label}",
                    pm.math.sum(pt.where(mask, penalty, 0.0)),
                )

        # C. Uniform prior for logit-transformed sampled parameters.
        #    The raw coordinate of a logit element is FLAT (_raw_logp), so
        #    the whole prior is the sigmoid's Jacobian log(q*(1-q)): with it,
        #    the prior is exactly uniform on [lower, upper] -- the same logp
        #    PyMC's Interval transform gives pm.Uniform, but in our
        #    initval-centered, init_scale-whitened raw coordinate.
        #    init_scale then only affects tuning/conditioning, not the
        #    posterior.  Nothing here cancels a raw N(0, 1) any more, and
        #    nothing may: see _raw_logp for the runaway that pair caused.
        if np.any(use_logit) and expr_raw is None:
            logit_mask = pt.as_tensor_variable(use_logit)
            # log(q*(1-q)) from the *unclipped* logit: smooth, and decays ~ -|lq|
            # at the walls so the sampler always feels a restoring gradient
            # (computing it through the clipped sigmoid would plateau, leaving
            # a flat region where a chain could drift unboundedly).
            # |lq| is capped at 700: pytensor's JAX softplus NaNs in the
            # gradient once exp(|lq|) overflows (an unselected jnp.where
            # branch; see potentials.py) -- beyond 700 the exact value is
            # linear in lq anyway, so the restoring slope is unchanged.
            lq_safe = pt.clip(lq, -700.0, 700.0)
            log_jac = (
                -pt.softplus(lq_safe)
                - pt.softplus(-lq_safe)
                - pt.maximum(pt.abs(lq) - 700.0, 0.0)
            )
            # Saturation guard: log_jac's restoring slope approaches a
            # constant (not a growing one) as |lq| -> infinity, so a
            # data-unconstrained direction (whitening sets a large scale_logit
            # for it) can push |lq| far past _LOGIT_SATURATION_LQ before
            # feeling much resistance -- even though phys_logit has already
            # clipped there, so no distinguishable physical state, and no
            # posterior mass, lives beyond it. This adds a quadratic-in-excess
            # penalty only past that threshold: exactly zero (and the
            # correction above stays an exact uniform prior) on the
            # representable interior, growing sharply beyond it so the raw
            # coordinate can't wander into that degenerate, numerically
            # unsafe plateau. Independent of scale_logit and of any
            # component's physics -- keyed on lq, the same coordinate
            # phys_logit's clip already uses.
            saturation_excess = pt.maximum(
                pt.abs(lq) - _LOGIT_SATURATION_LQ, 0.0
            )
            saturation_penalty = -_LOGIT_SATURATION_PENALTY_K * pt.sqr(
                saturation_excess
            )
            correction = pt.where(
                logit_mask,
                log_jac + saturation_penalty,
                pt.zeros_like(raw_vector),
            )
            pm.Potential(
                f"logit_uniform_prior.{self.label}", pt.sum(correction)
            )

        return self.value

    def _period_internal(self, index=None):
        """The period of a `periodic:` quantity in INTERNAL units, or None.

        A constant period is converted from the unit it is declared in; a
        sibling period (`periodic: {param: ...}`) is that parameter's model
        node, `periodic_node`, which Component.add_parameter supplies.
        """
        spec = self.periodic
        if spec is None:
            return None
        if "param" in spec:
            node = self.periodic_node
            return node if node is None or index is None else node[index]
        value = float(spec["value"])
        if spec["unit"]:
            value = float(
                u.Quantity(value, u.Unit(spec["unit"]))
                .to(self.internal_unit)
                .value
            )
        return value

    def _periodic_residual(self, resid, index=None):
        """`resid` less whole periods, in [-P/2, P/2]; unchanged if aperiodic.

        A prior center on an angle or a recurring epoch names every
        equivalent value: omega = 200 deg IS -160 deg, which is what arctan2
        returns.  EXOFASTv2 does the same (exofast_chi2v2.pro).
        """
        period = self._period_internal(index)
        if period is None:
            return resid
        return resid - period * pt.round(resid / period, mode="half_to_even")

    def _periodic_in_window(self, val, lowers, uppers, index=None):
        """`val`, each two-sided-bounded periodic element represented by its
        equivalent nearest the center of [lower, upper].

        A one-sided bound on a cyclic quantity has no such center and is left
        a statement about the reported branch.
        """
        both = np.isfinite(lowers) & np.isfinite(uppers)
        if self._period_internal() is None or not np.any(both):
            return val
        sub = np.flatnonzero(both)
        sub_t = pt.as_tensor_variable(sub)
        per_idx = sub_t if index is None else index[sub_t]
        center = 0.5 * (lowers[sub] + uppers[sub])
        near = center + self._periodic_residual(val[sub_t] - center, per_idx)
        return pt.set_subtensor(val[sub_t], near)

    def finalize_deferred(self, specs=None):
        """Patch REPORTED elements and create this parameter's Deterministic.

        The second half of a two-phase build, called by ``System.build_model``
        once every parameter exists (inside the model context).  A REPORTED
        element is derived from a quantity that, on OTHER
        elements of some parameter, is derived from this one -- a V_c/V_e orbit
        reports ``secosw`` computed from its ``ecc``/``omega``, while a
        sqrt(e)cos/sin orbit derives its ``ecc`` from ``secosw``.  Per element
        that is perfectly acyclic; per PARAMETER it is a cycle, which is why
        the build order cannot place these expressions and why they wait here.
        ``graph.py`` contributes no edge for them, for the same reason.

        Safe by construction, in both directions:

        * Nothing can have consumed the patched values.  A reported element is
          consumed by nothing (the vocabulary's definition, and what makes the
          cycle dissolve), so every consumer that read ``self.value`` during
          stage 6 or 6 read an element this patch does not touch.
        * The patch adds the logp terms the reported elements OWE, and could
          not have added them earlier.  A reported element is derived, so it
          takes a Gaussian on its value and a soft barrier from its bounds
          exactly as any other derived element does (``build_pymc`` sections A
          and B compute the masks); what it cannot do is build those terms
          against the pre-patch placeholder, which is why they are created
          here.  It carries no raw coordinate, so section C is not owed.

          Until 2026-09 they were not created at all, and a user's
          ``orbit.b.chord: {mu, sigma}`` -- a transit-duration prior on a
          DEFAULT config -- was discarded without a word.

        ``specs`` are the wired ``ElementExpression``s, supplied by
        ``Component.finalize_reported`` (which could only build them now).  With
        no argument, the specs recorded at build time are used, which is the
        path a Parameter built directly takes.

        Idempotent: the deferred state is cleared, so a second call is a no-op
        (the GUI builds a model more than once per System).
        """
        import pymc as pm
        import pytensor.tensor as pt

        state = self._deferred_reported
        if not state:
            return self.value

        n_elements = self._n_elements()
        if specs is not None:
            patches = [
                (
                    normalize_selector(s.mask, n_elements, self.label),
                    s.expr,
                    bool(s.sliced),
                )
                for s in specs
            ]
        else:
            patches = state["specs"]

        missing = [
            i for i, (_m, expr, _s) in enumerate(patches) if expr is None
        ]
        if missing:
            raise ValueError(
                f"Parameter '{self.label}': reported element group(s) {missing} "
                f"have no expression to apply. Component.finalize_reported "
                f"supplies them; a Parameter built directly must pass its own "
                f"ElementExpression list to finalize_deferred."
            )

        phys_val = pt.flatten(pt.as_tensor_variable(self.value))
        for mask, expr, sliced in patches:
            phys_val = self._patch_elements(phys_val, mask, expr, sliced)

        shape = state["shape"]
        if shape == ():
            val_to_save = phys_val[0]
        else:
            val_to_save = pt.broadcast_to(phys_val, shape)

        self._deferred_reported = None
        self.value = pm.Deterministic(self.label, val_to_save)
        self._add_deferred_potentials(phys_val)
        return self.value

    def _add_deferred_potentials(self, val_flat):
        """The Gaussian prior and soft bounds owed by REPORTED elements.

        Same two terms, same spellings, same masks as ``build_pymc``'s
        sections A and B -- only the vector is different, because this one has
        been patched and theirs had not been. Split rather than duplicated:
        every array here was computed there, beside the elements it shares a
        parameter with, so the two halves cannot drift about what a bound or a
        sigma means.

        Idempotent with ``finalize_deferred``, which clears the state.
        """
        state = self._deferred_potentials
        if not state:
            return
        self._deferred_potentials = None

        import pymc as pm
        import pytensor.tensor as pt

        # INDEXED, never masked.  `pt.where(mask, penalty, 0)` is what
        # build_pymc uses, and it is safe there only because that phase
        # sanitizes the unselected elements' BOUNDS to +/-infinity.  Here the
        # unselected elements include ordinary derived ones whose bounds are
        # finite and whose penalty would therefore be a real number -- but
        # also, on the same vector, elements a sibling expression may have
        # left NaN.  Taking the elements out by index removes the question:
        # nothing is evaluated off the mask, and the VJP is a scatter.
        prior_mask = state.get("prior_mask")
        if prior_mask is not None and np.any(prior_mask):
            idx = np.flatnonzero(prior_mask)
            idx_t = pt.as_tensor_variable(idx)
            sigmas = state["sigmas"][idx]
            centres = state["prior_mus"][idx]
            pm.Potential(
                f"gaussian_prior.{self.label}.late",
                pm.math.sum(
                    -0.5
                    * (
                        self._periodic_residual(
                            val_flat[idx_t] - pt.as_tensor_variable(centres),
                            idx_t,
                        )
                        / pt.as_tensor_variable(
                            np.where(sigmas > 0, sigmas, 1.0)
                        )
                    )
                    ** 2
                ),
            )

        sv_barrier = state.get("sv_barrier")
        if sv_barrier is None:
            return
        for key, bound_key, helper, name in (
            ("has_lower", "lowers", soft_lower_bound, "low_bound"),
            ("has_upper", "uppers", soft_upper_bound, "up_bound"),
        ):
            mask = state.get(key)
            if mask is None or not np.any(mask):
                continue
            idx = np.flatnonzero(mask)
            idx_t = pt.as_tensor_variable(idx)
            pm.Potential(
                f"{name}.{self.label}.late",
                pm.math.sum(
                    helper(
                        self._periodic_in_window(
                            val_flat[idx_t],
                            state["lowers"][idx],
                            state["uppers"][idx],
                            idx_t,
                        ),
                        pt.as_tensor_variable(state[bound_key][idx]),
                        sv_barrier[idx_t],
                    )
                ),
            )

    def _posterior_evaluator(self, expr, inputs):
        """The compiled per-sample evaluator for ``expr``, cached.

        Compiling is the expensive half of evaluating a derived parameter over
        a trace, and it used to happen on EVERY call -- once per derived
        parameter per ``distribute_posterior``, which runs again for each mode
        report and on every GUI re-solve (review 6.2.1).  The cache is keyed on
        the tuple of input names, which is what decides the positional
        signature; the graph is rebuilt deterministically from the same
        captured nodes each time, and every scale the model can change at
        runtime lives in a ``pytensor.shared`` the compiled function reads by
        reference, so a cached function is never stale.

        WHY THERE IS NO BATCHED EVALUATOR, having been asked for one: the
        obvious implementation is ``pytensor.graph.replace.vectorize_graph``
        over one extra leading axis, and it is CORRECT (bit-identical results)
        but a large pessimization.  Measured here on a 4-element derived
        parameter over 20 000 draws: the per-sample loop costs 0.078 s total
        (~4 us a call -- pytensor's compiled-function call overhead is simply
        not the bottleneck the item assumed), while compiling the vectorized
        Blockwise graph costs 16 s with a warm compile cache and 112 s cold.
        That is a ~200x loss per parameter, and it scales with the number of
        derived parameters rather than with the number of draws.  The cheap
        alternative, ``clone_replace`` with wider inputs, is rejected by
        pytensor's type check (a (?, ?) matrix cannot stand in for a (4,)
        vector) and would in any case only be valid for a wholly elementwise
        graph, which nothing guarantees.  Do not re-attempt it without
        re-measuring those two numbers.
        """
        key = tuple(n.name for n in inputs)
        fn = self._posterior_fns.get(key)
        if fn is None:
            fn = pytensor.function(inputs, expr, on_unused_input="ignore")
            self._posterior_fns[key] = fn
        return fn

    def _element_expression_value(self):
        """The built tensor of a vector derived ENTIRELY by element expressions.

        A vector whose elements were supplied one at a time
        (``element_expressions``) has no whole-vector ``expression``, and it
        only gets a ``pm.Deterministic`` -- the trace's copy -- when at least
        one element is SAMPLED (``build_pymc``'s ``track_node``).  With every
        element derived there is NEITHER, so the reporting layer found
        ``posterior is None`` and fell back to the initval: on the
        observable-coordinates arm ``results.csv`` showed ``star.Lens.logmass``
        as its defaults.yaml start with blank errors, while its value was in
        fact derived from ``log_theta_E``/``pi_rel`` (review 1.10.9).

        The tensor ``build_pymc`` assembled into ``self.value`` IS the whole
        vector's expression, in internal units exactly like ``self.expression``,
        so ``generate_posterior``'s ancestor walk evaluates it with no other
        change.

        Restricted to the all-derived case deliberately.  With a sampled
        element the Deterministic exists and is the right source; if a REUSED
        trace somehow lacks it, that element's own draws are missing from the
        bundle too, so there is nothing to evaluate and ``None`` -- the fixed
        path -- is the honest answer rather than a number assembled around a
        hole.
        """
        if self.expression is not None or not self.element_expressions:
            return None
        if not self._built_roles() or np.any(self.is_sampled):
            return None
        # A plain array here would carry no ancestors and no .eval(); only a
        # symbolic value can be walked.
        if not isinstance(self.value, pytensor.graph.basic.Variable):
            return None
        return self.value

    def generate_posterior(self, posterior_bundle, param_lookup=None):
        """Evaluate this parameter's expression over the posterior.

        Parameters
        ----------
        posterior_bundle : mapping of name → array
            Posterior draws.  When ``param_lookup`` is provided the values are
            assumed to be in *user* units (as stored in the trace); they are
            converted to internal units before evaluating the PyTensor expression
            and the result is converted back to user units before returning.
            When ``param_lookup`` is ``None`` the bundle is assumed to already
            be in internal units (e.g. single-point evaluation during
            ``inspect_start``).
        param_lookup : dict[str, Parameter], optional
            Map from parameter label to Parameter object, used to look up
            conversion factors for the input variables.
        """
        if self.label in posterior_bundle:
            return posterior_bundle[self.label]
        source = self.expression
        if source is None:
            source = self._element_expression_value()
        if source is None:
            return None

        expr = source() if callable(source) else source

        # --- Strip Astropy Units before graph walking ---
        if hasattr(expr, "value") and hasattr(expr, "unit"):
            expr = expr.value

        all_nodes = pytensor.graph.traversal.ancestors([expr])

        inputs_in_posterior = [
            n
            for n in all_nodes
            if hasattr(n, "name") and n.name in posterior_bundle
        ]

        # fixed parameter, just return the scalar (convert output to user units)
        if not inputs_in_posterior:
            val = np.asarray(expr.eval(), dtype=float)
            if param_lookup is not None:
                val = val * np.squeeze(
                    np.asarray(self._get_conversion_factors(), dtype=float)
                )
            if val.size > 1:
                # Keep the posterior convention: elements first, SAMPLES
                # last.  A bare (n_el,) array is indistinguishable from
                # n_el samples of a scalar, and _summarize_array then pools
                # the ELEMENTS into one summary -- star.luminosity with
                # pinned teff/radius reported one pooled '3.0 +/- 1.4' for
                # two constant per-star values, and the single unsuffixed
                # macro it emitted left the table's per-element references
                # undefined.
                return val.reshape(-1, 1)
            return val.item()

        # 1. Extract the data arrays and align dimensions
        input_data = []
        n_samples = None

        for n in inputs_in_posterior:
            data = posterior_bundle[n.name]
            val = getattr(data, "values", data)

            # az.extract puts the 'sample' dimension LAST.
            # Move it to the FIRST dimension so we can loop over it safely: (n_samples, *shape)
            val = np.moveaxis(val, -1, 0)

            # When the posterior is in user units, convert each input to internal
            # units so the PyTensor expression (compiled with internal-unit nodes)
            # receives the values it expects.
            if param_lookup is not None and n.name in param_lookup:
                in_factor = np.squeeze(
                    np.asarray(
                        param_lookup[n.name]._get_conversion_factors(),
                        dtype=float,
                    )
                )
                val = val / in_factor

            if n_samples is None:
                n_samples = val.shape[0]

            input_data.append(val)

        # 2. Compile, once per input signature (see _posterior_evaluator).
        calc_func = self._posterior_evaluator(expr, inputs_in_posterior)

        # 3. Evaluate the first sample to dynamically determine the output dimension
        # Reshape each sample slice to match the PyTensor node's expected ndim.
        # A scalar variable lands as 0-D after arr[0], but build_pymc may have
        # compiled calc_func with a 1-D (n=1) input; atleast_nd fixes that.
        def _match_ndim(val, node):
            target = node.ndim if hasattr(node, "ndim") else 0
            while np.ndim(val) < target:
                val = np.atleast_1d(val)
            return val

        first_args = [
            _match_ndim(arr[0], n)
            for arr, n in zip(input_data, inputs_in_posterior)
        ]
        first_result = np.asarray(calc_func(*first_args))

        # 4. Loop through the remaining samples.  Deliberately still a loop:
        #    see _posterior_evaluator for the measurement that rejected
        #    batching the sample axis.
        # Create an array of shape (n_samples, *shape)
        result = np.zeros((n_samples,) + first_result.shape)
        result[0] = first_result

        for i in range(1, n_samples):
            args = [
                _match_ndim(arr[i], n)
                for arr, n in zip(input_data, inputs_in_posterior)
            ]
            result[i] = calc_func(*args)

        # Convert internal-unit result to user units when the inputs came from a
        # user-unit posterior (param_lookup provided).
        if param_lookup is not None:
            out_factor = np.squeeze(
                np.asarray(self._get_conversion_factors(), dtype=float)
            )
            result = result * out_factor

        # Return the proper shape with 'sample' at the end again to match ArviZ's format
        return np.moveaxis(result, 0, -1)

    # ---------
    # Units (metadata convenience)
    # ---------

    def _get_conversion_factors(self):
        """
        Calculates the numerical conversion factor from internal -> user units.
        Safely handles self.unit as a single Unit, a scalar Quantity, or a list/array.
        Halts immediately on invalid linear unit conversions.
        """
        is_sequence = isinstance(self.unit, (list, tuple)) or (
            isinstance(self.unit, np.ndarray)
            and getattr(self.unit, "ndim", 0) > 0
        )

        def _process_single(u_user):
            target_u = getattr(u_user, "unit", u_user)
            i_str = str(self.internal_unit)
            u_str = str(target_u)

            # 1. Protection: Ignore Dex math completely.
            # If both are log-space (dex), treat the multiplier as 1.0.
            if "dex" in u_str and "dex" in i_str:
                return 1.0

            # 2. Protection: Strict Linear conversion
            try:
                return float(self.internal_unit.to(target_u))
            except Exception as e:
                # Halt immediately if units are incompatible (e.g., mass to
                # time).  The direction in the message is INTERNAL -> USER,
                # matching the `internal_unit.to(target_u)` above: this
                # function is the internal -> user multiplier, the reciprocal
                # of ConfigManager.get_conversion_factor.  It used to name the
                # two units the other way round, which is the one mistake the
                # reciprocal-factor rule in CLAUDE.md exists to prevent.
                raise ValueError(
                    f"[{self.label}] Conversion failure from '{i_str}' to '{u_str}'. "
                    f"Either a unit is not a valid astropy string, or the two are "
                    f"dimensionally incompatible (e.g. a dex internal unit against "
                    f"a linear user one). Original error: {e}"
                )

        if is_sequence:
            factors = np.array(
                [_process_single(u) for u in self.unit], dtype=np.float64
            )
        else:
            factors = _process_single(self.unit)

        # A component-declared coordinate change layered on top of the unit
        # one, in the SAME internal -> user direction (see the field).
        if self.internal_to_user_scale is not None:
            extra = np.asarray(self.internal_to_user_scale, dtype=np.float64)
            if extra.ndim == 0:
                return factors * float(extra)
            return np.atleast_1d(factors) * extra

        return factors

    def set_whitening(self, raw_scale):
        """Rescale the whitening in place from a measured raw-space scale.

        ``raw_scale`` has one entry per SAMPLED element (shaped like
        ``self.raw_initval``): the distance, in the CURRENT raw coordinate,
        of the 0.5-nat logp contour along that element (as measured by the
        whitening probe).  Multiplying the whitening scale by it puts that
        contour at exactly one raw unit, which is the "curvature = -1"
        conditioning the old init_scale tuning loop approximated by hand.

        Deliberately does NOT move the anchor (``logit_q_inits``) or
        recompute ``q_floors``: this is the SCALE half of the whitening, and
        the anchor half belongs to ``recenter_on_start``, which runs once
        BEFORE the probe.  Both are legal to move for the same reason, and
        it is a statement about the DENSITY rather than about invariance:
        a logit element's raw coordinate is flat and section C's Jacobian
        makes its prior uniform, so ``sv_logit_q_inits`` and ``sv_scale_logits`` are BOTH
        pure parameterization and neither enters the posterior.

        What the rescale has to preserve is therefore not the density but
        the physical START, and after ``recenter_on_start`` that is free:
        ``raw_initval`` is 0 on every logit element, the start is at the
        anchor, and ``lq = lq0 + scale*0 == lq0`` for ANY scale -- so the
        start cannot move however far the scale does.  (This retires the
        older argument, which read "the anchor stays where build_pymc put
        it, so the update is a pure scale change in logit space", and leaned
        on ``lq = lq0 + scale*raw`` being invariant under ``(scale, raw) ->
        (scale*m, raw/m)``.  That invariance is still what makes the
        ``raw_initval /= m`` line below correct, and it is still exercised
        -- by a caller that rescales a displaced start WITHOUT recentering
        first, which is what a tool or a test may legitimately do -- but it
        is no longer what carries the production path.)
        Elements whose raw N(0,1) IS the prior -- every NON-LOGIT element,
        i.e. anything without two finite bounds, which build_pymc admits
        only with a sigma -- are never touched.  Their scale is the prior
        width sigma, not a whitening choice; only
        the logit branch's raw coordinate is flat (its prior is section C's
        Jacobian), and only there is the rescale provably posterior-preserving.  Non-finite
        or non-positive entries (a failed probe) leave that element's scale
        unchanged.

        Because the scales live in pytensor.shared variables, every function
        already compiled from this model sees the new values immediately;
        anything compiled afterwards (dlogp, JAX/nutpie traces, PTDE worker
        pools) does too.  ``_raw_transform`` and ``init_scale`` are synced so
        multi-seed raw starts and diagnostics stay consistent.

        Returns the post-rescale scale of each sampled element in the NEW
        raw units (1.0 where the multiplier was applied; the measured value
        where the element is deliberately untouched) -- the per-element
        dispersion PTDE's chain initialization can use directly instead of
        re-probing.  Returns None when nothing is sampled.
        """
        ws = self._whiten_state
        tf = self._raw_transform
        if ws is None or tf is None:
            return None
        idx = tf["sampled_idx"]
        raw_scale = np.asarray(raw_scale, dtype=float).reshape(-1)
        if raw_scale.size != len(idx):
            raise ValueError(
                f"Parameter '{self.label}': set_whitening got {raw_scale.size} "
                f"scales for {len(idx)} sampled elements."
            )

        scale_logits = ws["sv_scale_logits"].get_value().copy()
        gauss_scales = ws["sv_gaussian_scales"].get_value().copy()
        # Post-rescale scale of each sampled element in the NEW raw units:
        # 1.0 where the multiplier was applied (the contour now sits at one
        # raw unit); the measured value where the element is deliberately not
        # rescaled (Gaussian-prior elements); 1.0 where the probe failed.
        post = np.ones(len(idx))
        rescaled = np.zeros(len(idx), dtype=bool)
        for j, i in enumerate(idx):
            m = raw_scale[j]
            if not np.isfinite(m) or m <= 0:
                continue
            if tf["use_logit"][i]:
                scale_logits[i] *= m
                rescaled[j] = True
            else:
                # Not a rescale: the probe's own measurement of this
                # element's width, in units of its (prior) sigma, kept for
                # start_width() -- the posterior width the data imply, which
                # the prior sigma alone overstates.
                self._probed_width_factor[i] = m
                # NON-LOGIT elements are never rescaled.  Their raw N(0,1)
                # is kept (only logit raws are flat, _raw_logp), so
                # the raw prior IS this element's prior, N(mu, sigma) (a
                # sampled element with neither two finite bounds nor a sigma
                # is refused by build_pymc, review 1.2.10).  The multiplier is measured from
                # the data, so rescaling would make the prior WIDTH
                # data-dependent -- circular, and a violation of the
                # "posterior provably unchanged" invariant that only holds
                # for the logit branch.  Report the measured scale instead
                # (PTDE uses it to disperse chains).
                post[j] = m

        # Keep a DISPLACED (nonzero) raw start pinned to the same physical
        # point through the rescale, via the (scale, raw) -> (scale*m, raw/m)
        # invariance.  On the production path this is a no-op again, and this
        # time by construction rather than by accident: recenter_on_start has
        # already folded the polish into the anchor and zeroed raw_initval on
        # every logit element, and 0/m == 0.  It is live for any caller that
        # rescales without recentering first (whitening's own toy fixtures,
        # tests/test_polish.py's invariance test), and dropping it would make
        # such a rescale silently move the start.
        if self.raw_initval is not None:
            ri = np.asarray(self.raw_initval, dtype=float).reshape(-1).copy()
            if ri.size == len(idx):
                for j in np.nonzero(rescaled)[0]:
                    ri[j] /= raw_scale[j]
                self.raw_initval = ri

        self._apply_whitening_state(scale_logits, gauss_scales)
        return post

    def recenter_on_start(self):
        """Fold a displaced raw start into the ANCHOR, so raw = 0 IS the start.

        The whitening has two halves and this is the anchor half (review
        4.3.1); ``set_whitening`` is the scale half.  Called once, from
        ``System.recenter_whitening_anchor``, between the seed polish and the
        whitening probe -- so the probe measures its contours around the new
        anchor, which is also the polished point.

        WHY THIS IS FREE, and why it is done here rather than by adding an
        offset: on a LOGIT element the raw coordinate is flat and section C's
        Jacobian alone makes the prior uniform, so ``lq = anchor + scale*raw`` is
        PURE PARAMETERIZATION -- the anchor is no more a posterior term than
        the scale is, and moving it changes no density.  ``raw = 0`` then maps
        to the polished physical value by construction, and every consumer of
        the start (``Model.initial_point()`` included) is correct without
        being handed anything.

        NON-LOGIT elements are deliberately untouched, and the reason is the
        mirror image.  There ``val = gaussian_mus + gaussian_scales * raw``
        with ``raw ~ N(0,1)`` AS THE PRIOR, and ``gaussian_mus`` is the prior
        MEAN whenever the user gave an explicit ``mu``: folding a start
        displacement into it would move the prior, i.e. change the model
        rather than the coordinates.  An added offset fails the same way by a
        longer route -- ``val = mu + scale*(raw + off)`` with ``raw ~ N(0,1)``
        has prior ``N(mu + scale*off, scale)``.  Those elements keep their
        nonzero ``raw_initval``, and ``System.recenter_whitening_anchor``
        hands it to ``Model.set_initval`` instead.

        THE PHYSICAL START DOES NOT MOVE: the new anchor is the old ``lq`` AT
        the start, so the value ``raw = 0`` decodes to is the value the
        displaced coordinate decoded to, up to the rounding of one
        multiply-add.  ``lq_start`` below is computed in numpy with two
        roundings, while the compiled graph may contract ``anchor +
        scale*raw`` into a fused multiply-add with one, depending on the C
        compiler and the code around it (pytensor 3.4's float64 clip bounds
        were enough to switch it on), so a re-centered build's start can
        differ from the same physical start in the old coordinates by an
        ulp or so -- never by a physical amount.

        Returns the list of element indices whose anchor moved (empty when
        nothing was displaced, which is every unpolished run).
        """
        ws = self._whiten_state
        tf = self._raw_transform
        if ws is None or tf is None or self.raw_initval is None:
            return []
        idx = tf["sampled_idx"]
        ri = np.asarray(self.raw_initval, dtype=float).reshape(-1)
        if ri.size != len(idx):
            return []

        anchors = ws["sv_logit_q_inits"].get_value().copy()
        scale_logits = ws["sv_scale_logits"].get_value()
        new_ri = ri.copy()
        moved = []
        for j, i in enumerate(idx):
            if not tf["use_logit"][i] or ri[j] == 0.0:
                continue
            lq_start = anchors[i] + scale_logits[i] * ri[j]
            if not np.isfinite(lq_start):
                # Nothing to fold: a non-finite raw start has no anchor to
                # move to, and silently pinning it at raw = 0 would invent a
                # physical start.  Leave the displacement where it is so the
                # existing start-value checks keep reporting it.
                logger.debug(
                    f"Parameter '{self.get_display_label(int(i))}': raw start {ri[j]} puts "
                    f"the logit anchor at {lq_start}; leaving the anchor "
                    f"where it is rather than re-centering on a "
                    f"non-representable point."
                )
                continue
            anchors[i] = lq_start
            new_ri[j] = 0.0
            moved.append(int(i))

            # The q_floor nudge has to stay MEANINGFUL when the anchor moves
            # (review 4.3.1).  Its threshold is unchanged -- it is a property
            # of the BOUNDS and the whitening scale, not of the anchor -- and
            # it still does its job for an alternate seed's physical value in
            # raw_from_initval.  What is new is that the anchor itself can now
            # land inside it, if the polish drove this element onto a wall.
            # Warn, do not clamp: clamping would move the polished physical
            # start (breaking the bit-identity above) and would override an
            # optimizer result with a guess, which is the opposite of this
            # codebase's rope-not-gates rule.  build_pymc's own nudge stands
            # unchanged for the START VALUE a user or the engine supplies.
            qf = tf["q_floors"][i]
            if qf > 0.0:
                q = 1.0 / (1.0 + np.exp(-np.clip(lq_start, -100.0, 100.0)))
                if q < qf or q > 1.0 - qf:
                    logger.warning(
                        f"Parameter '{self.get_display_label(int(i))}': the "
                        f"polished start sits within q_floor ({qf:.3g}) of "
                        f"its bounds [{float(tf['lowers'][i])}, "
                        f"{float(tf['uppers'][i])}] (q={q:.3g}).  A start on "
                        f"a wall usually means the bound, not the start, is "
                        f"the thing to revisit." + self.remedy_suffix()
                    )

        if not moved:
            return []
        self.raw_initval = new_ri
        # Through _apply_whitening_state so the shared variable and the frozen
        # transform's copy move together, and init_scale is re-derived at the
        # new anchor (numerically identical: it was already evaluated at the
        # START, which is where the anchor now is).
        self._apply_whitening_state(
            scale_logits,
            ws["sv_gaussian_scales"].get_value(),
            logit_q_inits=anchors,
        )
        return moved

    def _apply_whitening_state(
        self, scale_logits, gauss_scales, logit_q_inits=None
    ):
        """Push new whitening vectors into the shared variables and keep
        every mirror consistent: the frozen forward transform
        (raw_from_initval / phys_from_raw for multi-seed starts) and the
        physical-units init_scale used for reporting (diagnostics table,
        get_mcmc_init) -- dphys/draw at the start, i.e. scale_logit *
        q_init*(1-q_init)*span for logit elements, the scale itself for
        linear elements.

        ``logit_q_inits`` is the logit-space ANCHOR (the physical value raw =
        0 maps to).  It moves in exactly two situations -- ``recenter_on_start``
        folding a polished displacement into it, and ``load_whitening``
        restoring the anchor a reused trace was sampled under -- and both go
        through here so the shared variable and ``_raw_transform`` can never
        disagree about where raw = 0 is.  Omitted means "unchanged", which is
        what every scale-only update (``set_whitening``) passes.
        """
        ws = self._whiten_state
        tf = self._raw_transform
        scale_logits = np.asarray(scale_logits, dtype=float)
        gauss_scales = np.asarray(gauss_scales, dtype=float)
        ws["sv_scale_logits"].set_value(scale_logits)
        ws["sv_gaussian_scales"].set_value(gauss_scales)
        tf["init_scale_logits"] = scale_logits.copy()
        tf["gaussian_scales"] = gauss_scales.copy()
        if logit_q_inits is not None:
            logit_q_inits = np.asarray(logit_q_inits, dtype=float)
            ws["sv_logit_q_inits"].set_value(logit_q_inits)
            tf["logit_q_inits"] = logit_q_inits.copy()

        n_elements = self._n_elements()
        phys_scales = to_vec(
            self.init_scale,
            n_elements,
            fill=1.0,
            where=f"{self.label}.init_scale",
        )
        raw_init = (
            np.asarray(self.raw_initval, dtype=float).reshape(-1)
            if self.raw_initval is not None
            else None
        )
        for j, i in enumerate(tf["sampled_idx"]):
            if tf["use_logit"][i]:
                # Evaluate dphys/draw at the START (anchor + scale*raw_init):
                # identical to the anchor historically (raw_init 0), but a
                # polished start sits off the anchor.
                lq = tf["logit_q_inits"][i]
                if raw_init is not None and raw_init.size > j:
                    lq = lq + scale_logits[i] * raw_init[j]
                q_init = 1.0 / (1.0 + np.exp(-np.clip(lq, -100.0, 100.0)))
                span = tf["uppers"][i] - tf["lowers"][i]
                phys_scales[i] = (
                    scale_logits[i] * q_init * (1.0 - q_init) * span
                )
            else:
                phys_scales[i] = gauss_scales[i]
        self.init_scale = (
            float(phys_scales[0]) if self.shape == () else phys_scales
        )

    def set_barrier_scales(self, phys_scales):
        """Replace the soft-bound barrier steepness scales in place.

        ``phys_scales`` is a FULL-length per-element vector in internal
        units: the measured 1-sigma response of this parameter to unit raw
        steps (whitening.measure_barrier_scales).  Only elements that have a
        barrier and are not pinned by a user bound_scale update; non-finite
        or non-positive entries are skipped.  Unlike the whitening scales,
        the barrier IS a posterior term -- this replaces the preliminary
        steepness with the data-driven one before sampling starts.
        """
        bs = self._barrier_state
        if bs is None:
            return
        phys_scales = np.asarray(phys_scales, dtype=float).reshape(-1)
        cur = bs["sv"].get_value().copy()
        if phys_scales.size != cur.size:
            raise ValueError(
                f"Parameter '{self.label}': set_barrier_scales got "
                f"{phys_scales.size} scales for {cur.size} elements."
            )
        ok = (
            bs["needs_barrier"]
            & ~bs["pinned"]
            & np.isfinite(phys_scales)
            & (phys_scales > 0)
        )
        cur[ok] = phys_scales[ok]
        bs["sv"].set_value(cur)

    def export_whitening(self):
        """Snapshot the ABSOLUTE whitening/barrier state for persistence.

        Returns None when nothing is sampled and no barrier exists.  The
        absolute logit-space scales (not the multipliers) are stored so a
        reload reproduces the sampled trace's raw coordinates exactly, even
        if the preliminary scales of a rebuilt model were to differ.

        The ANCHOR (``logit_q_inits``) is exported for the same reason and it
        is not optional (review 4.3.1): a raw draw decodes through ``lower +
        span*sigmoid(anchor + scale*raw)``, so the anchor is half of what
        "which physical value did the sampler visit" means.  It used to be
        derivable from the rebuilt model -- ``set_whitening`` left it exactly
        where ``build_pymc`` put it -- and since ``recenter_on_start`` folds
        the polished start into it, it is not.  ``whitening.json`` schema
        version 2 is what carries it.
        """
        out = {}
        if self._whiten_state is not None:
            out["scale_logits"] = (
                self._whiten_state["sv_scale_logits"].get_value().tolist()
            )
            out["gaussian_scales"] = (
                self._whiten_state["sv_gaussian_scales"].get_value().tolist()
            )
            out["logit_q_inits"] = (
                self._whiten_state["sv_logit_q_inits"].get_value().tolist()
            )
        if self._barrier_state is not None:
            out["barrier_scales"] = (
                self._barrier_state["sv"].get_value().tolist()
            )
        return out or None

    def load_whitening(self, state):
        """Apply a persisted export_whitening snapshot to this build.

        Returns False (leaving the build untouched) on any shape mismatch --
        the caller should fall back to a fresh probe.

        ``logit_q_inits`` is restored when the file carries it (schema
        version 2) and left at its build value when it does not: a version-1
        file was written by code whose anchor could not move, so the rebuilt
        model's own anchor IS the one that trace was sampled under.  The
        caller decides which files may omit it -- see
        ``whitening._validate_whitening_state``.
        """
        ws = self._whiten_state
        if "scale_logits" in state:
            if ws is None:
                return False
            sl = np.asarray(state["scale_logits"], dtype=float)
            gs = np.asarray(state["gaussian_scales"], dtype=float)
            lq = (
                np.asarray(state["logit_q_inits"], dtype=float)
                if "logit_q_inits" in state
                else None
            )
            if (
                sl.shape != ws["sv_scale_logits"].get_value().shape
                or gs.shape != ws["sv_gaussian_scales"].get_value().shape
                or (
                    lq is not None
                    and lq.shape != ws["sv_logit_q_inits"].get_value().shape
                )
            ):
                return False
            self._apply_whitening_state(sl, gs, logit_q_inits=lq)
        if "barrier_scales" in state:
            bs = self._barrier_state
            if bs is None:
                return False
            b = np.asarray(state["barrier_scales"], dtype=float)
            if b.shape != bs["sv"].get_value().shape:
                return False
            bs["sv"].set_value(b)
        return True

    def evidence_log_norm_terms(self):
        """The constants that normalize this parameter's prior terms.

        Returns a list of ``(element, kind, value)``: ``value`` (nats) is
        what must be ADDED to the model's raw-space logp so that the prior
        terms this parameter put in it integrate to one.  The model's
        sampled logp is deliberately left unnormalized -- these are
        constants, so the posterior, the start logp and every sampler step
        are untouched -- and ``outputs.evidence`` adds the sum to each
        mode's bridge lnZ instead.  Recomputed on every call, because the
        whitening scale it reads moves after the build (the probe, a
        restored ``_whitening.json``).

        Kinds, per element (s = the CURRENT ``scale_logit``, span = upper -
        lower, ``z`` the standardized bounds):

        - ``uniform`` (every sampled logit element): ``ln s + ln sqrt(2 pi)``.
          Section C leaves the raw density at ``q(1-q)/sqrt(2 pi)``, which
          integrates to ``1/(sqrt(2 pi) s)``; a normalized U(lower, upper)
          pulled back to raw is ``q(1-q) s``.  This is the term that made
          lnZ move run to run with the probe-measured scale.
        - ``truncated_normal`` (a static-centre ``sigma`` on a sampled logit
          element, the xalpha/yalpha pair included):
          ``ln span - ln(sigma sqrt(2 pi)) - ln Z``, Z = Phi(beta) -
          Phi(alpha).  Section A multiplies the uniform's 1/span by an
          UNNORMALIZED exp(-z^2/2); the normalized prior is the truncated
          normal.  For xalpha/yalpha (N(0, 1) inside U(-100, 100), Z = 1)
          the pair is then an exactly normalized 2-D standard normal, whose
          angle marginal is U(0, 2 pi) -- so no extra Jacobian is owed for
          the circular embedding.
        - ``gaussian`` (a sigma on an element with a LINKED bound): section
          A3 already supplies ``ln span - ln Z`` at every step, so only
          ``-ln(sigma sqrt(2 pi))`` is missing.
        - ``gaussian_link`` (a soft ``mu`` link on a sampled logit element
          with static bounds): as ``truncated_normal`` with Z taken as 1.
          Z here depends on the link's centre, so it is not a constant;
          exact when the linked Gaussian lies well inside the bounds.
        - ``gaussian_constraint`` (a sigma, static or linked, on a DERIVED
          or reported element, or a link on an unbounded one): treated as an
          independent measurement, normalized as a Gaussian density,
          ``-ln(sigma sqrt(2 pi))``.  The prior it implies on the sampled
          coordinates has no closed-form normalization; this is the
          convention that makes it a fixed, run-independent constant.

        Terms NOT covered (component potentials, soft barriers, the
        half-bounded linear path) are listed in parameter.md.
        """
        spec = self._evidence_spec
        if not spec:
            return []
        ln_sqrt_2pi = 0.5 * math.log(2.0 * math.pi)
        logit = spec["logit"]
        gauss = spec["gauss"]
        mu_link = spec["mu_link"]
        dyn = spec["dyn"]
        lowers, uppers = spec["lowers"], spec["uppers"]
        sigmas, mus = spec["sigmas"], spec["prior_mus"]
        scale_logits = None
        if np.any(logit):
            ws = self._whiten_state
            if ws is None:
                raise RuntimeError(
                    f"Parameter '{self.label}': logit elements are sampled "
                    f"but no whitening state exists; cannot normalize."
                )
            scale_logits = np.asarray(
                ws["sv_scale_logits"].get_value(), dtype=float
            )
        terms = []
        for i in range(logit.size):
            has_gauss = bool(gauss[i] or mu_link[i])
            if logit[i]:
                s = abs(float(scale_logits[i]))
                terms.append((i, "uniform", math.log(s) + ln_sqrt_2pi))
                if not has_gauss:
                    continue
                sig = float(sigmas[i])
                if dyn[i]:
                    terms.append((i, "gaussian", -math.log(sig) - ln_sqrt_2pi))
                    continue
                lo, up = float(lowers[i]), float(uppers[i])
                if gauss[i]:
                    mu = float(mus[i])
                    kind = "truncated_normal"
                    ln_z = _log_normal_mass_np(
                        (lo - mu) / sig, (up - mu) / sig
                    )
                else:
                    kind = "gaussian_link"
                    ln_z = 0.0
                terms.append(
                    (
                        i,
                        kind,
                        math.log(up - lo) - math.log(sig) - ln_sqrt_2pi - ln_z,
                    )
                )
            elif has_gauss:
                sig = float(sigmas[i])
                terms.append(
                    (i, "gaussian_constraint", -math.log(sig) - ln_sqrt_2pi)
                )
        return terms

    def evidence_log_norm(self):
        """Sum of ``evidence_log_norm_terms`` (nats); 0.0 when there are none."""
        return float(sum(v for _i, _k, v in self.evidence_log_norm_terms()))

    def element_phys_from_raw(self, index, raw):
        """Physical value(s) for element ``index`` from raw coordinate(s).

        Vectorized over whatever shape ``raw`` has -- a whole posterior's
        worth of draws, which is what review 1.8.3's degeneracy fold needs and
        what the per-element loops in ``phys_from_raw`` / ``raw_from_initval``
        cannot give.

        ``index`` is the ELEMENT index (not the position within the sampled
        subset), and the element must be sampled -- a fixed or derived one has
        no raw coordinate at all.
        """
        tf = self._require_raw_transform(index)
        raw = np.asarray(raw, dtype=float)
        if tf["use_logit"][index]:
            lq = (
                tf["logit_q_inits"][index]
                + tf["init_scale_logits"][index] * raw
            )
            q = 1.0 / (
                1.0
                + np.exp(
                    -np.clip(lq, -_LOGIT_SATURATION_LQ, _LOGIT_SATURATION_LQ)
                )
            )
            lower, upper = tf["lowers"][index], tf["uppers"][index]
            return lower + (upper - lower) * q
        return tf["gaussian_mus"][index] + tf["gaussian_scales"][index] * raw

    def element_raw_from_phys(self, index, value):
        """The inverse of :meth:`element_phys_from_raw`, same contract.

        Clips into the transform's own ``q_floor`` rather than raising, and
        that is the right choice HERE and not in ``raw_from_initval``: a SEED
        outside the bounds is a start the user asked for and must be told
        about, while this is applied to values a fold computed from draws that
        were already inside them.
        """
        tf = self._require_raw_transform(index)
        v = np.asarray(value, dtype=float)
        if tf["use_logit"][index]:
            lower, upper = tf["lowers"][index], tf["uppers"][index]
            q = (v - lower) / (upper - lower)
            qf = tf["q_floors"][index]
            q = np.clip(q, qf, 1.0 - qf)
            lq = np.log(q / (1.0 - q))
            return (lq - tf["logit_q_inits"][index]) / max(
                tf["init_scale_logits"][index], 1e-30
            )
        return (v - tf["gaussian_mus"][index]) / max(
            tf["gaussian_scales"][index], 1e-30
        )

    def check_raw_size(self, vec, where):
        """Check a raw-space vector against this Parameter's raw variable.

        The raw-start size invariant (review 2.14.15): a Parameter's
        ``<label>_raw`` variable, its ``raw_initval`` and every raw start a
        caller builds for it hold exactly ``len(_raw_transform
        ["sampled_idx"])`` entries -- one per sampled element -- because
        ``build_pymc`` sets all three in the same call.  A mismatch, a
        ``None`` vector, or a Parameter with no raw transform at all is an
        upstream bookkeeping bug (a polish never written back, a label /
        raw-name mismatch), so this RAISES rather than zeroing, padding or
        skipping: those repairs made every consumer of the start agree on
        the same wrong start, which no equality test can see.

        ``where`` names the call site (and the raw key, the seed, ...) for
        the message.  Returns ``vec`` as a flat float64 array.
        """
        tf = self._raw_transform
        if tf is None:
            raise ValueError(
                f"{where}: Parameter '{self.label}' has no raw transform "
                f"(no sampled element, or build_pymc has not run), so it "
                f"has no raw variable to hold a raw vector"
            )
        n_raw = len(tf["sampled_idx"])
        if vec is None:
            raise ValueError(
                f"{where}: Parameter '{self.label}' raw vector is None; its "
                f"raw variable has {n_raw} entries (one per sampled element)"
            )
        flat = np.asarray(vec, dtype=float).reshape(-1)
        if flat.size != n_raw:
            raise ValueError(
                f"{where}: Parameter '{self.label}' raw vector has "
                f"{flat.size} entries but its raw variable has {n_raw} "
                f"(one per sampled element)"
            )
        return flat

    def _require_raw_transform(self, index):
        tf = getattr(self, "_raw_transform", None)
        if tf is None or index not in set(tf["sampled_idx"]):
            raise ValueError(
                f"[{self.label}] element {index} is not sampled, so it has "
                f"no raw coordinate"
            )
        return tf

    def raw_from_initval(self, initval_internal, exact_logits=None):
        """Map an alternate physical initval (internal units) to the raw
        start for this parameter's sampled elements, using the frozen forward
        transform from build_pymc.

        Used by multi-seed sampling to build one raw start dict per seed while
        keeping the bounds/scale fixed at seed 0.  Returns an array shaped like
        self.raw_initval (one entry per sampled element).

        Raises SeedBoundViolation if a sampled element's value is non-finite,
        or if a logit element's value falls outside its [lower, upper] bound
        -- a clipped start would sit in no basin, so the caller must skip that
        seed loudly rather than silently move it.

        ``exact_logits`` ({element index: lq}) gives the logit coordinate of
        a logit element directly, for a seed an optimizer polished
        (System._exact_logits_for): the raw start is then exactly
        (lq - anchor) / scale, with no q_floor nudge and no loss of digits
        from recovering q out of the physical value.
        """
        tf = getattr(self, "_raw_transform", None)
        if tf is None:
            # No sampled elements (fully fixed/derived) -> empty raw start.
            return np.zeros(0)
        idx = tf["sampled_idx"]
        n_elements = self._n_elements()
        v = to_vec(
            initval_internal,
            n_elements,
            where=f"{self.label} seed initval",
        )
        v = np.asarray(v, dtype=float).reshape(-1)
        raw = np.zeros(len(idx))
        for j, i in enumerate(idx):
            # A non-finite seed value fails BOTH bound comparisons below (every
            # comparison with NaN is False), so it used to sail through the
            # logit branch and land a NaN raw coordinate in a chain start dict
            # with nothing naming the element -- exactly the failure class the
            # stage-6 start checks removed for seed 0 (review 2.2.1).  It is
            # the same situation as an out-of-bounds seed and gets the same
            # treatment: the multi-seed caller skips the whole seed loudly.
            if not np.isfinite(v[i]):
                raise SeedBoundViolation(
                    f"{self.label}[{i}] seed initval is {v[i]} -- a seed must "
                    f"say where it starts"
                )
            if tf["use_logit"][i] and exact_logits and i in exact_logits:
                raw[j] = (exact_logits[i] - tf["logit_q_inits"][i]) / max(
                    tf["init_scale_logits"][i], 1e-30
                )
            elif tf["use_logit"][i]:
                lower, upper = tf["lowers"][i], tf["uppers"][i]
                span = upper - lower
                q = (v[i] - lower) / span
                # Strictly outside [lower, upper] is a real violation. Exactly
                # AT a bound (q==0 or q==1, e.g. an angle default of 0 sitting
                # on its own lower bound) is not -- build_pymc nudges those
                # inward via q_floor for every seed, including seed 0, so
                # rejecting them here would inconsistently single out
                # non-seed-0 starts for a non-problem.
                if q < 0.0 or q > 1.0:
                    raise SeedBoundViolation(
                        f"{self.label}[{i}] seed initval {v[i]:.6g} is outside "
                        f"bounds [{lower:.6g}, {upper:.6g}]"
                    )
                qf = tf["q_floors"][i]
                q = np.clip(q, qf, 1.0 - qf)
                lq = np.log(q / (1.0 - q))
                scale_logit = tf["init_scale_logits"][i]
                raw[j] = (lq - tf["logit_q_inits"][i]) / max(
                    scale_logit, 1e-30
                )
            else:
                raw[j] = (v[i] - tf["gaussian_mus"][i]) / max(
                    tf["gaussian_scales"][i], 1e-30
                )
        return raw

    def logits_from_raw(self, raw_vec):
        """The logit coordinate lq = anchor + scale * raw of each sampled
        logit element, UNCLIPPED, as a full-length element vector (NaN for
        Gaussian and non-sampled elements).  Unlike the physical value, lq
        survives re-centering and re-whitening exactly; see
        System._exact_logits_for.
        """
        tf = self._raw_transform
        raw = np.asarray(raw_vec, dtype=float).reshape(-1)
        out = np.full(self._n_elements(), np.nan)
        for j, i in enumerate(tf["sampled_idx"]):
            if tf["use_logit"][i]:
                out[i] = (
                    tf["logit_q_inits"][i]
                    + tf["init_scale_logits"][i] * raw[j]
                )
        return out

    def phys_from_raw(self, raw_vec):
        """Map raw coordinates to physical values (internal units).

        The inverse of raw_from_initval, using the same frozen forward
        transform from build_pymc (including the +/-30 sigmoid clip), so a
        value produced here maps back through raw_from_initval consistently.

        Takes one entry per SAMPLED element (shaped like self.raw_initval) and
        returns a FULL-length element vector, which is what raw_from_initval
        expects back.  Non-sampled entries are placeholders: raw_from_initval
        only reads the sampled ones.
        """
        tf = getattr(self, "_raw_transform", None)
        if tf is None:
            return np.zeros(0)
        idx = tf["sampled_idx"]
        n_elements = self._n_elements()
        raw = np.asarray(raw_vec, dtype=float).reshape(-1)
        out = np.zeros(n_elements)
        for j, i in enumerate(idx):
            if tf["use_logit"][i]:
                lq = (
                    tf["logit_q_inits"][i]
                    + tf["init_scale_logits"][i] * raw[j]
                )
                q = 1.0 / (
                    1.0
                    + np.exp(
                        -np.clip(
                            lq,
                            -_LOGIT_SATURATION_LQ,
                            _LOGIT_SATURATION_LQ,
                        )
                    )
                )
                out[i] = (
                    tf["lowers"][i] + (tf["uppers"][i] - tf["lowers"][i]) * q
                )
            else:
                out[i] = (
                    tf["gaussian_mus"][i] + tf["gaussian_scales"][i] * raw[j]
                )
        return out

    # ------------------------------------------------------------------
    # Unit conversion.  These three are the ONLY way anything outside this
    # class converts a number between the user unit and the internal one.
    #
    # DIRECTION, because there are two reciprocal factor functions in the
    # codebase and confusing them is silent: `_get_conversion_factors`
    # (here) is the INTERNAL -> USER multiplier, while
    # `ConfigManager.get_conversion_factor` is the USER -> INTERNAL one.
    # So `* factor` means opposite things in parameter.py and config.py --
    # which is exactly how `outputs/ledger.py` came to divide where it had
    # to multiply and report every converted parameter wrong by factor**2
    # (planet.mass in examples/hd80606: 1.45e-06 Mjup for a start of 1.596).
    # Call these methods and the direction is in the name.
    # ------------------------------------------------------------------

    def element_factor(self, index=0):
        """Internal -> user multiplier for element ``index``, as a float.

        The one owner of the "element ``index``, or element 0 when the
        factor vector is shorter" rule.  A scalar ``unit:`` normalizes to a
        one-element list in ``__post_init__``, so the fallback is the
        ordinary case for every vector parameter; a genuinely per-element
        ``unit:`` (config.py's ``elem_units``) is what makes the index
        meaningful.
        """
        f = np.atleast_1d(
            np.asarray(self._get_conversion_factors(), dtype=float)
        )
        return float(f[index] if index < f.size else f[0])

    def _directional_factor(self, val, index):
        """Factor for :meth:`to_internal` / :meth:`from_internal` to apply."""
        if index is not None:
            return self.element_factor(index)
        f = np.asarray(self._get_conversion_factors(), dtype=float)
        n_val = np.size(val)
        # Both sides genuinely vectors and disagreeing is a bug, not a
        # broadcast: it silently mixed elements before ledger.py grew a
        # local guard against it.  Size 1 on either side broadcasts.
        if f.size > 1 and n_val > 1 and f.size != n_val:
            raise ValueError(
                f"[{self.label}] {f.size} unit conversion factors for "
                f"{n_val} values -- cannot convert."
            )
        return f

    def remedy_suffix(self):
        """The component's near-bound sentence, ready to append to a warning.

        Empty when the component declared none, so a caller can always
        concatenate it.  One place, so the start-time and posterior-time
        warnings cannot phrase the same remedy two ways.
        """
        remedy = (self.near_bound_remedy or "").strip()
        return f"  {remedy}" if remedy else ""

    def seed_remedy_suffix(self):
        """The component's seeding sentence, ready to append to a start
        warning; empty when the component declared none (``remedy_suffix``'s
        start-time twin, review 8.6.15)."""
        remedy = (self.seed_remedy or "").strip()
        return f"  {remedy}" if remedy else ""

    def to_internal(self, val=None, index=None):
        """USER units -> INTERNAL units.

        ``index`` converts a single element with that element's own factor;
        ``None`` converts a whole vector (or a scalar) at once.
        """
        target = val if val is not None else self.value
        return target / self._directional_factor(target, index)

    def from_internal(self, val=None, index=None):
        """INTERNAL units -> USER units.

        ``index`` converts a single element with that element's own factor;
        ``None`` converts a whole vector (or a scalar) at once.
        """
        target = val if val is not None else self.value
        # Safety check for unitless parameters
        if self.unit is None or self.internal_unit is None:
            return target
        return target * self._directional_factor(target, index)

    # ---------
    # LaTeX helpers
    # ---------

    def to_latex_def(self, sigfigs: int = 2) -> str:

        def _fixed(val):
            """'\\equiv <value>' at sensible precision; \\nodata if not finite.

            The raw float repr used to reach the table verbatim
            ('\\equiv 2.249201909620218'), and those cells set the whole
            deluxetable's column width.
            """
            try:
                v = float(val)
            except (TypeError, ValueError):
                return r"\nodata"
            if not np.isfinite(v):
                return r"\nodata"
            return PosteriorSummary(v, 0.0, 0.0).latex_value()

        # FIXED PARAMETER PATH
        if self.posterior is None:
            if self.initval is not None:
                physical_inits = self.from_internal(self.initval)
                # Sized from the SHAPE, not from the initval: a vector whose
                # initval is a broadcast scalar (a manifest-options value on a
                # fully pinned vector) used to emit ONE unsuffixed macro while
                # the table body cites a suffixed one per element -- an
                # "Undefined control sequence" at compile, by construction.
                # The \nodata branch below already sized itself this way.
                n = self._n_elements()
                inits = np.broadcast_to(
                    np.atleast_1d(physical_inits), (n,)
                ).copy()

                if len(inits) > 1:
                    lines = []
                    for i, val in enumerate(inits):
                        idx_str = idx_to_words(i)
                        lines.append(
                            rf"\providecommand{{\{self.latex_varname}{idx_str}}}{{\ensuremath{{{_fixed(val)}}}}}"
                            + "\n"
                        )
                    return "".join(lines)
                else:
                    return (
                        rf"\providecommand{{\{self.latex_varname}}}{{\ensuremath{{{_fixed(inits[0])}}}}}"
                        + "\n"
                    )
            # NO VALUE AT ALL (no posterior, no initval -- e.g. a derived
            # parameter decoded from a trace that predates it).  The table
            # body still cites the macro for every element, so the emitter
            # MUST define it or the document dies with 'Undefined control
            # sequence' at the end of the fit (the DC2018_128
            # star.luminosity case).  \nodata is aastex's blank-cell mark.
            n = self._n_elements()
            if n > 1:
                return "".join(
                    rf"\providecommand{{\{self.latex_varname}{idx_to_words(i)}}}{{\nodata}}"
                    + "\n"
                    for i in range(n)
                )
            return (
                rf"\providecommand{{\{self.latex_varname}}}{{\nodata}}" + "\n"
            )

        # SAMPLED PARAMETER PATH
        self.ensure_summary()

        if isinstance(self.summary, list):
            lines = []
            for i, summ in enumerate(self.summary):
                val = summ.latex_value(sigfigs=sigfigs)
                idx_str = idx_to_words(i)
                lines.append(
                    rf"\providecommand{{\{self.latex_varname}{idx_str}}}{{\ensuremath{{{val}}}}}"
                    + "\n"
                )
            return "".join(lines)

        val = self.summary.latex_value(sigfigs=sigfigs)
        return (
            rf"\providecommand{{\{self.latex_varname}}}{{\ensuremath{{{val}}}}}"
            + "\n"
        )

    def to_latex_mode_defs(self, sigfigs: int = 2) -> str:
        """Per-mode \\providecommand defs, suffixed modeone, modetwo, ...

        Macro names extend the unsuffixed ones (``\\<varname><idx><suffix>``)
        so every mode's value can be cited in the same document.  Fixed
        parameters have no per-mode defs (their unsuffixed def applies to
        every mode).
        """
        if self.posterior is None or self.mode_summaries is None:
            return ""
        lines = []
        for k, summary in enumerate(self.mode_summaries):
            suffix = mode_suffix(k)
            if isinstance(summary, list):
                for i, summ in enumerate(summary):
                    val = summ.latex_value(sigfigs=sigfigs)
                    lines.append(
                        rf"\providecommand{{\{self.latex_varname}{idx_to_words(i)}{suffix}}}"
                        rf"{{\ensuremath{{{val}}}}}" + "\n"
                    )
            else:
                val = summary.latex_value(sigfigs=sigfigs)
                lines.append(
                    rf"\providecommand{{\{self.latex_varname}{suffix}}}"
                    rf"{{\ensuremath{{{val}}}}}" + "\n"
                )
        return "".join(lines)

    def get_unit_str(self, index=0):
        u_list = np.atleast_1d(self.unit)
        u_obj = u_list[index] if index < len(u_list) else u_list[0]
        text = (
            u_obj.to_string()
            if u_obj and u_obj.to_string() != "dimensionless"
            else ""
        )
        if self.unit_qualifier is None:
            return text
        q_list = (
            [self.unit_qualifier]
            if isinstance(self.unit_qualifier, str)
            else list(self.unit_qualifier)
        )
        if len(q_list) not in (1, self._n_elements()):
            raise ValueError(
                f"Parameter '{self.label}': unit_qualifier has {len(q_list)} "
                f"entries for {self._n_elements()} elements."
            )
        qual = q_list[index] if len(q_list) > 1 else q_list[0]
        if not qual:
            return text
        return f"{text} ({qual})" if text else f"({qual})"

    # ------------------------------------------------------------------
    # Component-declared prior contributions (see PriorContribution).
    # ------------------------------------------------------------------

    def add_prior_contribution(
        self,
        latex,
        text=None,
        elements=None,
        supersedes_bounds=False,
        support_phrase="normalized on",
    ):
        """Declare that something outside this Parameter adds a prior term.

        Call this next to the ``pm.Potential`` it describes, in the
        component's ``build_likelihood``.  ``latex``/``text`` are the two
        renderings of the term ("$\\propto d^{2}$" / "propto d^2"); ``text``
        defaults to ``latex`` with its ``$`` stripped.  ``elements`` selects
        which elements of a vector the term covers -- ``None`` for all, or an
        index iterable / boolean mask (the FFP mass function applies per
        star).  ``supersedes_bounds`` says the term REPLACES the implicit
        uniform prior over the element's bounds rather than multiplying an
        explicit prior of this Parameter's own; ``support_phrase`` says how
        the table note joins the term to that interval (the default claims
        normalization, which a barrier must not).  See PriorContribution.

        Idempotent: re-declaring an identical contribution (a second
        ``build_model()`` on the same System, as the GUI does) is a no-op,
        so priors cannot accumulate copies of themselves.
        """
        if text is None:
            text = str(latex).replace("$", "")
        contribution = PriorContribution(
            latex=str(latex),
            text=str(text),
            elements=_normalize_prior_elements(elements),
            supersedes_bounds=bool(supersedes_bounds),
            support_phrase=str(support_phrase),
        )
        if contribution in self.prior_contributions:
            return contribution
        self.prior_contributions.append(contribution)
        return contribution

    def prior_contributions_at(self, index=0):
        """The declared contributions that cover element ``index``."""
        return [
            c
            for c in self.prior_contributions
            if c.elements is None or index in c.elements
        ]

    def _prior_scalar(self, val, index):
        """One element of a numeric prior field, in USER units (or None).

        The one reader of a numeric field for the Prior column: both
        ``_support_str`` and ``_own_prior_str`` go through it, where each
        used to carry its own byte-identical copy.
        """
        if val is None:
            return None
        arr = np.atleast_1d(val)
        raw = arr[index] if index < len(arr) else arr[0]
        if hasattr(raw, "eval"):
            try:
                raw = raw.eval()
            except Exception:
                return None
        try:
            f_val = float(raw)
        except (TypeError, ValueError):
            return None
        if np.isnan(f_val):
            return None
        return float(self.from_internal(f_val, index=index))

    def _interval_str(self, index, latex):
        """``[lower, upper]`` for this element, or '' when not both finite.

        Used to keep the support in the rendered prior when a component
        contribution supersedes the bounds-derived uniform: the term says
        something about exactly that interval (the volume prior and the IMF
        branches normalize over it; the SED's grid barrier turns on at its
        edges), and dropping the numbers would make the new text less
        informative than the "Uniform" it replaces.
        """
        lo = self._prior_scalar(self.lower, index)
        hi = self._prior_scalar(self.upper, index)
        if lo is None or hi is None or np.isinf(lo) or np.isinf(hi):
            return ""
        l_s = _fmt_prior_value(lo, latex)
        h_s = _fmt_prior_value(hi, latex)
        return rf"$[{l_s}, {h_s}]$" if latex else f"[{l_s}, {h_s}]"

    def _support_str(self, index, latex):
        """``_interval_str`` prefixed with " on ", or '' when unavailable."""
        interval = self._interval_str(index, latex)
        return f" on {interval}" if interval else ""

    def get_prior_str(self, index=0, latex=True):
        """The Prior column text for one element.

        Composes what this Parameter knows about its own prior (a Gaussian
        ``sigma``, a pin, or the uniform implied by its bounds) with any
        prior contributions a component declared against it
        (``add_prior_contribution``).  Both report paths go through here --
        run.py's startup audit table asks for ``latex=False`` and
        ``to_latex_prior_def`` for ``latex=True`` -- so a component that
        declares its potential is described in both.
        """
        own, kind = self._own_prior_str(index=index, latex=latex)

        contributions = self.prior_contributions_at(index)
        if not contributions:
            return own

        # A pinned element is a delta function; a potential evaluated on it
        # is a constant that cannot move the posterior, so "Fixed" stays the
        # honest and complete statement.
        if kind == "fixed":
            return own

        parts = []
        supersede = any(c.supersedes_bounds for c in contributions)
        if own and not (supersede and kind == "bounds"):
            parts.append(own)
        parts.extend(c.latex if latex else c.text for c in contributions)
        rendered = (r" $\times$ " if latex else " * ").join(parts)
        if supersede and kind == "bounds":
            rendered += self._support_str(index, latex)
        return rendered

    def _own_prior_str(self, index=0, latex=True):
        """This Parameter's own prior text, plus which branch produced it.

        Returns ``(text, kind)`` with ``kind`` in
        ``{"fixed", "gaussian", "bounds", "none"}``.  The body is the
        historical ``get_prior_str``, unchanged apart from reporting the
        branch it took; ``get_prior_str`` returns it verbatim whenever no
        component has declared a contribution.
        """

        # One reader for every Prior-column number, shared with
        # _support_str: this was a byte-identical private copy of
        # _prior_scalar apart from letting a non-float raise instead of
        # reporting no number.
        def _scalar(val):
            return self._prior_scalar(val, index)

        # One formatter for every Prior-column number (shared with
        # _support_str) -- a second private copy is how '-1.00e+05' would
        # creep back into half the branches.
        _fmt = _fmt_prior_value

        # Per element, deliberately: a vector whose instances chose different
        # parameterizations is derived on some elements and sampled on others,
        # so a whole-vector `self.expression is not None` would report one
        # instance's parameterization for all of them.
        derived_here = self.element_is_derived(index)

        sig = _scalar(self.sigma)
        if sig == 0:
            # Unchanged, INCLUDING for a derived element: `sigma: 0` there is a
            # no-op the build already warns about, and examples/ob08092 ships
            # one (star.mass), so "Fixed" is what its table has always said.
            # Correcting that is a reporting change of its own, not a side
            # effect of making the column per element.
            return "Fixed", "fixed"

        lo = _scalar(self.lower)
        hi = _scalar(self.upper)

        # Determine if there are actual constraints to print
        has_prior = sig is not None and sig > 0
        has_bounds = lo is not None or hi is not None

        # Derived parameters with no custom constraint have no prior to display.
        if derived_here and not (has_prior or has_bounds):
            return "", "none"

        mu = _scalar(self.mu)
        if mu is None:
            mu = _scalar(self.initval)

        if not latex:
            strs = []
            if has_prior:
                strs.append(f"N({_fmt(mu, False)}, {_fmt(sig, False)})")
            if strs:
                return " * ".join(strs), "gaussian"

            if has_bounds:
                l_s = (
                    _fmt(lo, False)
                    if (lo is not None and not np.isinf(lo))
                    else ""
                )
                h_s = (
                    _fmt(hi, False)
                    if (hi is not None and not np.isinf(hi))
                    else ""
                )
                if l_s and h_s:
                    return f"U({l_s}, {h_s})", "bounds"
                if l_s:
                    return f"> {l_s}", "bounds"
                if h_s:
                    return f"< {h_s}", "bounds"

            if derived_here:
                return "", "none"

        # --- LaTeX Formatting Block ---
        strs = []
        if has_prior:
            strs.append(rf"$\mathcal{{N}}({_fmt(mu)}, {_fmt(sig)})$")

        if strs:
            return r" $\times$ ".join(strs), "gaussian"

        if has_bounds:
            l_s, h_s = _fmt(lo), _fmt(hi)

            # Safe infinity checks to avoid TypeErrors if lo/hi are None
            lo_is_inf = (lo is None) or np.isinf(lo)
            hi_is_inf = (hi is None) or np.isinf(hi)

            if not lo_is_inf and not hi_is_inf:
                return rf"$\mathcal{{U}}({l_s}, {h_s})$", "bounds"
            if not lo_is_inf:
                return rf"$> {l_s}$", "bounds"
            if not hi_is_inf:
                return rf"$< {h_s}$", "bounds"

        return "", "none"

    def prior_cell_and_notes(self, index=0):
        """``(cell_latex, [note_latex, ...])`` for one Prior-column element.

        The cell carries only what fits a column: the Parameter's OWN prior
        ("Fixed", a Gaussian, the uniform-over-bounds).  Component-declared
        contributions (``add_prior_contribution``) go to TABLE NOTES -- the
        long Galactic-kinematic and IMF texts used to be appended to the
        cell and set the whole table's Prior-column width.  When a
        contribution supersedes the bounds-derived uniform, the note gains
        the support it is normalized over and the cell keeps nothing but
        the note mark (the caller appends it).
        """
        own, kind = self._own_prior_str(index=index, latex=True)
        cite_notes = self._citation_notes(index, kind)
        contributions = self.prior_contributions_at(index)
        # A pinned element is a delta function; a potential evaluated on it
        # is a constant that cannot move the posterior, so "Fixed" stays the
        # honest and complete statement.
        if not contributions or kind == "fixed":
            return own, cite_notes
        supersede = any(c.supersedes_bounds for c in contributions)
        interval = self._interval_str(index, latex=True)
        notes = []
        for c in contributions:
            note = c.latex
            if c.supersedes_bounds and interval:
                # The phrase, not a hard-coded "normalized on", says how
                # this contribution relates to the interval: a normalized
                # density over it, or a barrier at its edges.
                note += f", {c.support_phrase} {interval}"
            notes.append(note)
        notes.extend(cite_notes)
        if supersede and kind == "bounds":
            return "", notes
        return own, notes

    def citation_at(self, index=0):
        """The params-file citations for one element (a tuple)."""
        if isinstance(self.citation, list):
            return self.citation[index]
        return self.citation

    def _citation_notes(self, index, kind):
        """The Prior-column note citing this element's prior, if any.

        Each citation is checked against the shipped references.bib: a
        known key is cited with ``\\citet``; anything else is passed through
        as escaped text (and logged once), for the user to turn into a real
        citation by hand when writing the paper -- an unknown key inside a
        ``\\citet`` would only print "?".  Empty when the element has no
        citation, or no prior of its own to attach it to (``kind ==
        "none"``: a derived element with no constraint).  One note per
        element, so identical citations on several rows share one letter.
        """
        items = self.citation_at(index)
        if not items or kind == "none":
            return []
        known = known_bib_keys()
        keys = [c for c in items if c in known]
        text = [c for c in items if c not in known]
        for c in text:
            if c not in _PASSTHROUGH_LOGGED:
                _PASSTHROUGH_LOGGED.add(c)
                logger.debug(
                    f"Parameter '{self.label}': citation {c!r} is not a references.bib "
                    "key; printed as text in the table note -- replace it "
                    "with a \\citet by hand when writing the paper."
                )
        parts = []
        if keys:
            parts.append(rf"\citet{{{','.join(keys)}}}")
        parts.extend(latex_escape(c) for c in text)
        return ["Prior from " + "; ".join(parts)]

    def to_latex_prior_def(self, mark_for=None) -> str:
        """Generate the \\providecommand(s) for the prior column value.

        The command name is ``\\<latex_varname><idx>prior`` -- the same
        ``<idx>`` word suffix ``to_latex_def`` puts on the value macros -- so
        the table body can reference the prior symbolically rather than
        inlining the string.  A scalar parameter keeps the unsuffixed
        ``\\<latex_varname>prior``.

        ONE COMMAND PER ELEMENT, not per parameter: elements of a vector
        stopped sharing a prior when the manifest's per-element "overrides"
        channel arrived (GP and robust-likelihood hyperparameters are
        full-length vectors with the files that did not opt in pinned via
        ``sigma: 0``).  Reading element 0 and reusing it made such a vector
        report "Fixed" for its genuinely sampled elements -- a false
        statement of the prior in a published table.

        ``mark_for`` is the caller's note registry (text -> tablenote
        letter, outputs/latex.py's ``note_marks``): component-declared
        prior contributions render as shared table notes rather than
        inline cell text.  Without it (a caller with no note machinery)
        the historical inline composition is used.
        """
        n_elements = self._n_elements()
        lines = []
        for i in range(n_elements):
            idx_str = idx_to_words(i) if n_elements > 1 else ""
            if mark_for is None:
                prior_str = self.get_prior_str(index=i, latex=True)
            else:
                prior_str, notes = self.prior_cell_and_notes(index=i)
                for note in notes:
                    prior_str += rf"\tablenotemark{{{mark_for(note)}}}"
            lines.append(
                rf"\providecommand{{\{self.latex_varname}{idx_str}prior}}"
                rf"{{{prior_str}}}" + "\n"
            )
        return "".join(lines)

    def _value_cells(self, idx_str: str, mode_suffixes: Optional[list]) -> str:
        """The Value column(s) of a table row.

        With ``mode_suffixes`` (multimodal table), sampled parameters get one
        cell per mode referencing the suffixed macros; fixed parameters span
        all mode columns with their single unsuffixed macro.
        """
        base = "\\" + self.latex_varname + idx_str
        if not mode_suffixes:
            return base + r"\dotfill"
        if self.posterior is None:
            return rf"\multicolumn{{{len(mode_suffixes)}}}{{c}}{{{base}}}"
        return " & ".join(base + sfx + r"\dotfill" for sfx in mode_suffixes)

    def _require_table_fields(self):
        """Both table emitters need a symbol and a description."""
        if self.latex is None:
            raise ValueError(f"{self.label}: latex symbol not set.")
        if self.description is None:
            raise ValueError(f"{self.label}: description not set.")

    def _table_row(
        self, index, symbol, idx_str, sigfigs, note_mark, mode_suffixes
    ):
        """One deluxetable row: the body both emitters share (review 4.2.1).

        The two differ ONLY in what they put in the symbol column and in
        whether they loop -- ``to_table_line`` subscripts the symbol with the
        instance name because it emits every element under one header, while
        ``to_table_line_at`` emits one element under a header that already
        names the instance.  Everything else -- the unit, the note mark, the
        trusted-LaTeX description, the value cells (or the posterior summary
        when there are no macros), and the per-element prior macro -- was a
        second copy, and the multimodal path had to be threaded through both.
        """
        safe_unit = self.unit_latex.replace("$", "") if self.unit_latex else ""
        unit_text = "" if not safe_unit else rf" (\ensuremath{{{safe_unit}}})"
        mark_text = rf"\tablenotemark{{{note_mark}}}" if note_mark else ""
        # The Description column is trusted LaTeX (same contract as
        # table_note): descriptions may carry math ($\alpha$, subscripts).
        # Authors escape their own literal underscores/percent signs; the
        # audit in tests/test_prose.py::test_descriptions_are_valid_latex
        # catches raw specials in shipped defaults.yaml files.
        desc = self.description

        if self.print_to_table:
            val_txt = self._value_cells(idx_str, mode_suffixes)
        else:
            self.ensure_summary()
            summ = (
                self.summary[index]
                if isinstance(self.summary, list)
                else self.summary
            )
            val_txt = (
                r"\ensuremath{"
                + summ.latex_value(sigfigs=sigfigs)
                + "}"
                + r"\dotfill"
            )

        # Per-element prior macro (see to_latex_prior_def): a vector's
        # elements may carry different priors.
        prior_text = "\\" + self.latex_varname + idx_str + "prior"

        return (
            rf"~~~~${symbol}$" + mark_text + rf"\dotfill & "
            rf"{desc}{unit_text}\dotfill & "
            rf"{val_txt} & "
            rf"{prior_text} \\" + "\n"
        )

    def to_table_line(
        self,
        sigfigs: int = 2,
        note_mark: Optional[str] = None,
        mode_suffixes: Optional[list] = None,
    ) -> str:
        self._require_table_fields()
        n_elements = self._n_elements()

        lines = []
        for i in range(n_elements):
            idx_str = idx_to_words(i) if n_elements > 1 else ""

            if self.element_owners is not None:
                symbol = self._owned_symbol(
                    i, with_owner=len(set(self.element_owners)) > 1
                )
            elif n_elements > 1:
                if self.names and i < len(self.names):
                    clean_name = latex_escape(str(self.names[i]))
                    symbol = self.latex + r"_{\rm " + clean_name + r"}"
                else:
                    symbol = f"{self.latex}_{{{i}}}"
            else:
                symbol = self.latex

            lines.append(
                self._table_row(
                    i, symbol, idx_str, sigfigs, note_mark, mode_suffixes
                )
            )

        return "".join(lines)

    def to_table_line_at(
        self,
        index: int,
        sigfigs: int = 2,
        note_mark: Optional[str] = None,
        mode_suffixes: Optional[list] = None,
    ) -> str:
        """Single table row for element ``index``, without an instance subscript.

        Used when the enclosing section header already identifies the instance.
        """
        self._require_table_fields()
        idx_str = idx_to_words(index) if self._n_elements() > 1 else ""
        symbol = (
            self.latex
            if self.element_owners is None
            else self._owned_symbol(index, with_owner=False)
        )
        return self._table_row(
            index, symbol, idx_str, sigfigs, note_mark, mode_suffixes
        )

    # ---------
    # Posterior samples
    # ---------
    def element_cap_alarm(self, index=0):
        """Is element ``index``'s upper bound a flagged modelling cap?"""
        flag = self.cap_alarm
        if flag is None:
            return False
        flag = np.atleast_1d(flag)
        if flag.size == 0:
            return False
        return bool(flag[index] if flag.size > index else flag[0])

    def cap_saturation(self, index=0, top_frac=0.05):
        """Fraction of element ``index``'s draws in the top ``top_frac`` of
        its ``[lower, upper]`` support -- the pile-at-cap statistic.

        Everything is compared in USER units: ``posterior`` is stored that
        way and the bounds are converted through ``from_internal`` (never a
        hand-written factor).  Returns ``None`` when there is no posterior
        or when the element's support is not a finite interval, so a caller
        can tell "not measurable" from "not piled".
        """
        if self.posterior is None or self.lower is None or self.upper is None:
            return None
        arr = np.asarray(
            getattr(self.posterior, "values", self.posterior), dtype=float
        )
        # az.extract places the sample axis LAST; a scalar parameter's draws
        # arrive 1-D.
        draws = arr[index] if arr.ndim > 1 else arr
        draws = draws[np.isfinite(draws)]
        if draws.size == 0:
            return None
        lo = float(
            self.from_internal(np.atleast_1d(self.lower)[index], index=index)
        )
        hi = float(
            self.from_internal(np.atleast_1d(self.upper)[index], index=index)
        )
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            return None
        threshold = hi - top_frac * (hi - lo)
        return float(np.mean(draws >= threshold))

    @property
    def posterior(self):
        """The draws this Parameter was last given, in USER units.

        Written by ``System.distribute_posterior`` -- once per report, and a
        live System can be reported more than once (``exozippy-modes``, the
        GUI's re-solve, any script that fits and then re-reports).
        """
        return self._posterior

    @posterior.setter
    def posterior(self, value):
        """Take new draws and DROP everything computed from the old ones.

        Review 3.14.7.  ``summary`` and ``mode_summaries`` are caches of a
        specific set of draws, and both are only recomputed when they are
        None (``to_latex_def``, ``build_csv_output``, ``latex._value_cells``).
        ``distribute_posterior`` overwrote ``posterior`` and left them alone,
        so a SECOND report off one live System published the FIRST trace's
        medians -- silently, since a median is a plausible number whichever
        trace it came from.  2.11.3 caught the ``mode_summaries`` half by
        comparing the cached LENGTH against the new mode count; there is no
        length to compare for ``summary``, which is why this is a separate
        item and a different fix.

        Invalidating at the WRITE was chosen over the alternative the item
        offered -- making ``summary`` a cached property keyed on the
        posterior it came from.  Two reasons.  ``summary is None`` is the
        "not computed yet" sentinel three call sites branch on, and a
        property that computes on access is never None, so each of them
        would have to change meaning and each would have to answer for a
        Parameter with NO posterior (a fixed element, or any read before the
        fit -- the normal case, not an edge one).  And keying on the object
        the summary came from only catches an assignment, exactly what the
        setter catches, while missing an in-place mutation of the same
        array; it buys no coverage for the extra machinery.

        The setter also covers writers other than ``distribute_posterior``
        -- the mode CLI, the GUI, tests that inject draws by hand -- which a
        fix inside ``distribute_posterior`` would not.
        """
        self._posterior = value
        self.summary = None
        self.mode_summaries = None
        self._summary_ci = None
        self._mode_summaries_ci = None
        self._recenter_period = None

    # ---------
    # Periodic parameters
    # ---------
    def _validate_periodic(self):
        """Reject a malformed ``periodic:`` declaration at construction."""
        spec = self.periodic
        if spec is None:
            return
        bad = ValueError(
            f"[{self.label}] periodic: must be {{value: <number>, unit: "
            f"<unit>}} or {{param: <sibling parameter name>}}; got {spec!r}."
        )
        if not isinstance(spec, dict):
            raise bad
        keys = set(spec)
        if keys == {"param"}:
            if not isinstance(spec["param"], str) or not spec["param"]:
                raise bad
            return
        if keys == {"value", "unit"}:
            try:
                value = float(spec["value"])
                unit = u.Unit(spec["unit"]) if spec["unit"] else None
            except (TypeError, ValueError) as exc:
                raise bad from exc
            if not value > 0:
                raise bad
            if unit is not None:
                try:
                    u.Quantity(1.0, unit).to(self.internal_unit)
                except u.UnitConversionError as exc:
                    raise ValueError(
                        f"[{self.label}] periodic: unit {spec['unit']!r} is "
                        f"not convertible to the internal unit "
                        f"{self.internal_unit!s}."
                    ) from exc
            return
        raise bad

    def _validate_optimal_epoch(self):
        """Reject a malformed ``optimal_epoch:`` declaration at construction."""
        spec = self.optimal_epoch
        if spec is None:
            return
        if (
            not isinstance(spec, dict)
            or "param" not in spec
            or not set(spec) <= {"param", "epoch_of"}
            or not all(isinstance(v, str) and v for v in spec.values())
        ):
            raise ValueError(
                f"[{self.label}] optimal_epoch: must be {{param: <sibling "
                f"period parameter name>}}, optionally with epoch_of: "
                f"<sibling epoch parameter name>; got {spec!r}."
            )

    def shift_to_optimal_epoch(self, param_lookup):
        """Move the stored posterior to the epoch least correlated with the period.

        An epoch ``T`` of an event repeating with period ``P`` can be quoted
        at any ``T + E P``; its uncertainty and its covariance with ``P``
        depend on which.  EXOFASTv2 reports the conjunction at the integer
        epoch that minimizes ``|corr(T + E P, P)|`` (``derivepars.pro``,
        "find the ideal Tc that minimizes the Tc uncertainty and the
        covariance between Tc and Period": it scans every integer epoch
        across the data span, on the burn-in-trimmed good chains).  That
        scan has a closed form.  With ``c = cov(T, P)``, ``v = var(P)`` and
        ``D = var(T) v - c^2 >= 0``, ``corr(T + E P, P) = u / sqrt(u^2 + D)``
        with ``u = c + E v``, which is monotonic in ``u`` -- so the integer
        minimizing ``|corr|`` is the one nearest ``E* = -c / v``, where the
        covariance vanishes.  Here ``E = round(E*)``, unrestricted: EXOFASTv2
        clips its scan to one epoch beyond the data, which binds only when
        something other than the data (a prior far from it) dominates.

        Called by ``System.distribute_posterior`` after every Parameter has
        its draws -- burn-in-trimmed, invalid draws dropped, the same draws
        EXOFASTv2's scan reads -- and once for the whole posterior, so every
        mode is quoted at the SAME epoch.  Each draw moves by the same
        integer number of its OWN period, so the shift is exact per draw,
        not a shift of the median.  A period with no spread (pinned) leaves
        every epoch equally good and moves nothing.  Records
        ``optimal_epoch_shift``.

        With ``epoch_of: <sibling>`` the integer is not measured here: it is
        the sibling epoch's own ``optimal_epoch_shift``, element by element,
        so the two are quoted at ONE epoch (``orbit.tt0`` moves with
        ``orbit.t0``, and ``tt0 - t0 == tt - tc`` per draw; orbit.md, "What
        is reported").  The sibling must have been shifted first
        (``System.distribute_posterior`` runs these in a second pass); a
        sibling that was not raises, naming it.
        """
        if self.optimal_epoch is None or self.posterior is None:
            return
        prefix = self.label.rsplit(".", 1)[0]
        sib_label = f"{prefix}.{self.optimal_epoch['param']}"
        sibling = param_lookup.get(sib_label)
        if sibling is None or sibling.posterior is None:
            raise ValueError(
                f"[{self.label}] optimal_epoch: sibling period parameter "
                f"'{sib_label}' has no posterior to measure the covariance "
                f"against."
            )
        arr = np.asarray(
            getattr(self.posterior, "values", self.posterior), dtype=float
        )
        per = np.asarray(
            getattr(sibling.posterior, "values", sibling.posterior),
            dtype=float,
        )
        if arr.shape != per.shape:
            raise ValueError(
                f"[{self.label}] optimal_epoch: posterior shape {arr.shape} "
                f"does not match its period '{sib_label}' {per.shape}; the "
                f"two must be draw-aligned."
            )
        if arr.ndim == 0 or arr.shape[-1] < 2:
            return
        flat = arr.reshape(-1, arr.shape[-1]).copy()
        pflat = per.reshape(-1, per.shape[-1])
        shared = self._shared_epoch_shift(param_lookup, flat.shape[0])
        shifts = np.zeros(flat.shape[0], dtype=int)
        for i in range(flat.shape[0]):
            idx = i if arr.ndim > 1 else None
            t_int = np.asarray(self.to_internal(flat[i], index=idx), float)
            p_int = np.asarray(sibling.to_internal(pflat[i], index=idx), float)
            if shared is not None:
                shifts[i] = int(shared[i])
            else:
                ok = np.isfinite(t_int) & np.isfinite(p_int)
                if ok.sum() < 2:
                    continue
                dp = p_int[ok] - p_int[ok].mean()
                v = float(np.mean(dp * dp))
                if not v > 0.0:
                    continue
                c = float(np.mean((t_int[ok] - t_int[ok].mean()) * dp))
                shifts[i] = int(np.round(-c / v))
            if shifts[i] != 0:
                flat[i] = np.asarray(
                    self.from_internal(t_int + shifts[i] * p_int, index=idx),
                    dtype=float,
                )
        self.optimal_epoch_shift = shifts
        if np.any(shifts != 0):
            new = flat.reshape(arr.shape)
            old = self.posterior
            if hasattr(old, "copy") and hasattr(old, "values"):
                self.posterior = old.copy(data=new)
            else:
                self.posterior = new
        logger.debug(
            f"Parameter '{self.label}': reported at the epoch least correlated with "
            f"'{sib_label}': {shifts.tolist()} period(s) from the sampled "
            f"epoch."
        )

    def _shared_epoch_shift(self, param_lookup, n_rows):
        """The ``epoch_of`` sibling's per-element shift, or None without one.

        Raises, naming the sibling, when it is missing, has not been shifted
        yet, or has a different element count: each is a bookkeeping error
        upstream, and quoting this epoch at a different integer than its
        sibling's would silently break the pair's per-draw difference.
        """
        of = (self.optimal_epoch or {}).get("epoch_of")
        if of is None:
            return None
        prefix = self.label.rsplit(".", 1)[0]
        of_label = f"{prefix}.{of}"
        other = param_lookup.get(of_label)
        if other is None or other.optimal_epoch_shift is None:
            raise ValueError(
                f"[{self.label}] optimal_epoch: epoch_of sibling "
                f"'{of_label}' has no optimal_epoch_shift; it must be "
                f"shifted to its optimal epoch first."
            )
        shared = np.asarray(other.optimal_epoch_shift, dtype=int)
        if shared.shape != (n_rows,):
            raise ValueError(
                f"[{self.label}] optimal_epoch: {n_rows} element(s), but its "
                f"epoch_of sibling '{of_label}' recorded shifts "
                f"{shared.tolist()}; the two must be element-aligned."
            )
        return shared

    def periodic_period(self, param_lookup=None):
        """The per-element period in USER units, or None if not periodic.

        A constant is converted through its declared unit to the internal
        unit and then through ``from_internal`` per element, so a user who
        relabels ``omega`` in radians gets 2 pi, not 360.  A sibling's period
        is the median of its user-unit posterior per element (its start
        value when it has no draws), converted the same way through BOTH
        parameters' factors -- never a hand-written factor (the two
        conversion factors in this codebase are reciprocals; CLAUDE.md).

        Returns None, with a warning, when a sibling cannot be found or its
        element count does not match: a missing recentering reports the old
        way, which is a wrong interval only when the draws straddle the cut,
        whereas guessing a period would move every reported epoch.
        """
        spec = self.periodic
        if spec is None:
            return None
        n = self._n_elements()
        if "param" in spec:
            if not param_lookup:
                return None
            prefix = self.label.rsplit(".", 1)[0]
            sibling = param_lookup.get(f"{prefix}.{spec['param']}")
            if sibling is None:
                logger.warning(
                    f"Parameter '{self.label}': periodic sibling "
                    f"'{prefix}.{spec['param']}' not found, so the posterior "
                    "is not recentered and its reported interval may "
                    "straddle the wrap."
                )
                return None
            if sibling.posterior is not None:
                sib = np.asarray(
                    getattr(sibling.posterior, "values", sibling.posterior),
                    dtype=float,
                )
                sib_user = np.nanmedian(sib, axis=-1) if sib.ndim > 0 else sib
                sib_user = np.atleast_1d(sib_user).ravel()
                sib_internal = np.array(
                    [
                        sibling.to_internal(sib_user[i], index=i)
                        for i in range(sib_user.size)
                    ],
                    dtype=float,
                )
            else:
                sib_internal = np.atleast_1d(
                    np.asarray(sibling.initval, dtype=float)
                ).ravel()
            if sib_internal.size == 1 and n > 1:
                sib_internal = np.repeat(sib_internal, n)
            if sib_internal.size != n:
                logger.warning(
                    f"Parameter '{self.label}': periodic sibling "
                    f"'{sibling.label}' has {sib_internal.size} elements for "
                    f"{n}, so the posterior is not recentered and its "
                    "reported interval may straddle the wrap."
                )
                return None
            internal = sib_internal
        else:
            unit = u.Unit(spec["unit"]) if spec["unit"] else None
            value = float(spec["value"])
            if unit is not None:
                value = float(
                    u.Quantity(value, unit).to(self.internal_unit).value
                )
            internal = np.full(n, value, dtype=float)
        return np.array(
            [
                float(self.from_internal(internal[i], index=i))
                for i in range(n)
            ],
            dtype=float,
        )

    def recenter_posterior(self, param_lookup=None):
        """Recenter the stored posterior about its mode, per element.

        Called by ``System.distribute_posterior`` once every Parameter has
        its draws (a sibling period has to exist first).  Replaces
        ``posterior`` with the recentered draws so EVERY consumer -- the
        corner plots, the near-bound diagnostics, a component's own plot --
        sees one contiguous distribution, and records the period so the
        summaries can recenter any subset again.  The stored type is kept
        (an xarray DataArray stays one).  Not periodic, or nothing to
        recenter: no-op.
        """
        if self.posterior is None or self.periodic is None:
            return
        period = self.periodic_period(param_lookup)
        if period is None:
            return
        arr = np.asarray(
            getattr(self.posterior, "values", self.posterior), dtype=float
        )
        if arr.ndim == 0 or arr.shape[-1] < 2:
            self._recenter_period = period
            return
        if arr.ndim > 1 and int(np.prod(arr.shape[:-1])) != period.size:
            logger.warning(
                f"Parameter '{self.label}': {period.size} periods for a "
                f"posterior of shape {arr.shape}, so it is not recentered and "
                f"its reported interval may straddle the wrap."
            )
            return
        new = recenter_periodic(arr, period, label=self.label)
        if not np.array_equal(new, arr, equal_nan=True):
            old = self.posterior
            if hasattr(old, "copy") and hasattr(old, "values"):
                self.posterior = old.copy(data=new)
            else:
                self.posterior = new
        self._recenter_period = period

    # ---------
    # Posterior summary
    # ---------
    @staticmethod
    def _summarize_array(arr: np.ndarray, period=None) -> Any:
        """Median + the reporting credible interval over the LAST axis (samples).

        The width is ``exozippy.reporting.get_credible_interval()`` -- one
        run-level setting shared with the corner plots and the table caption,
        defaulting to the historical 68.27% (1 sigma).  Returns a
        PosteriorSummary, or a list of them for vector parameters.

        ``period`` (per element, in the units of ``arr``) marks a periodic
        parameter: the draws are first shifted by whole periods about their
        mode (``recenter_periodic``), so a distribution the branch cut split
        in two is summarized as the one distribution it is.  Applied HERE and
        not only to the stored posterior because this method also summarizes
        subsets -- one mode's draws -- and a mode can straddle the cut on its
        own while the whole posterior does not.
        """
        q_low, q_high = reporting.quantiles()
        arr = np.asarray(arr, dtype=float)
        if period is not None:
            arr = recenter_periodic(arr, period)

        def get_stat(data):
            if data.size == 0 or not np.isfinite(data).any():
                return PosteriorSummary(
                    median=float("nan"),
                    err_minus=float("nan"),
                    err_plus=float("nan"),
                )
            med = float(np.nanquantile(data, 0.5))
            lo = float(np.nanquantile(data, q_low))
            hi = float(np.nanquantile(data, q_high))
            return PosteriorSummary(
                median=med, err_minus=med - lo, err_plus=hi - med
            )

        if arr.ndim > 1:
            # Flatten any extra vector dimensions, iterate over the first axis,
            # and compute statistics over the LAST axis (the samples)
            n_elem = int(np.prod(arr.shape[:-1]))
            arr_2d = arr.reshape(n_elem, arr.shape[-1])
            summary = [get_stat(arr_2d[i, :]) for i in range(n_elem)]

            # If the "vector" only has 1 element, unwrap it so it formats as a clean scalar
            if len(summary) == 1:
                summary = summary[0]
            return summary
        return get_stat(arr)

    def compute_summary(self) -> Any:
        """Median and the reporting credible interval over the trace, in user units.

        Recomputes unconditionally; callers that want the cache should say
        ``ensure_summary()``.  The width comes from ``exozippy.reporting`` and
        is stamped on the Parameter so a later report at a different width
        recomputes rather than publishing this one.

        It is NOT the ``nsigma`` argument this method used to carry.  That one
        was read by nothing, so ``compute_summary(nsigma=2)`` silently returned
        1 sigma; the width now reaches every consumer or none of them, and the
        stamp closes the staleness the argument never had to answer for.
        """
        # arr from az.extract places the 'sample' dimension LAST.
        # Posterior is stored in user units (from the user-unit trace Deterministic).
        arr = np.asarray(
            getattr(self.posterior, "values", self.posterior), dtype=float
        )
        self.summary = self._summarize_array(arr, period=self._recenter_period)
        self._summary_ci = reporting.get_credible_interval()
        return self.summary

    def summary_is_current(self) -> bool:
        """Is the cached ``summary`` both present and at the active width?"""
        return (
            self.summary is not None
            and self._summary_ci == reporting.get_credible_interval()
        )

    def mode_summaries_are_current(self, n_modes: int) -> bool:
        """Is the cached ``mode_summaries`` usable for a report of ``n_modes``?

        Two questions, and both have to be yes.  The LENGTH is review
        2.11.3's guard: a second report with a different mode count met a
        list sized for the first one, and too many entries silently reported
        the previous run's splits under the new run's labels.  The WIDTH is
        the same question ``summary_is_current`` asks, for the same reason --
        one interval is as plausible as another, so a stale width is invisible
        in the output.
        """
        return (
            self.mode_summaries is not None
            and len(self.mode_summaries) == n_modes
            and self._mode_summaries_ci == reporting.get_credible_interval()
        )

    def ensure_summary(self) -> Any:
        """The summary, computing it if it is missing OR at a stale width.

        THE question every lazy call site asks, so it is asked here once
        rather than rewritten as ``if p.summary is None`` at each of them --
        that spelling is the one that cannot see a width change.  Returns
        None when there are no draws to summarize, which is the normal state
        of a fixed element and of every parameter before the fit.
        """
        if self.posterior is None:
            return self.summary
        if not self.summary_is_current():
            self.compute_summary()
        return self.summary

    def compute_mode_summaries(self, mode_labels, n_modes: int) -> Any:
        """Per-mode posterior summaries.

        ``mode_labels`` is an integer array aligned with the sample (last)
        axis of ``self.posterior``; -1 marks invalid/unassigned draws.  The
        result mirrors ``summary`` (PosteriorSummary or list of them), one
        entry per mode.
        """
        arr = np.asarray(
            getattr(self.posterior, "values", self.posterior), dtype=float
        )
        labels = np.asarray(mode_labels)
        if arr.ndim > 0 and arr.shape[-1] == labels.size:
            self.mode_summaries = [
                self._summarize_array(
                    arr[..., labels == k], period=self._recenter_period
                )
                for k in range(n_modes)
            ]
        elif arr.ndim == 0 or arr.shape[-1] == 1:
            # Constant over the trace -- generate_posterior's fixed branch
            # returns the bare value (ndim 0) or, for a vector, elements x 1
            # -- so it is identical in every mode.
            self.mode_summaries = [self._summarize_array(arr)] * n_modes
        else:
            # distribute_posterior drops the -1 draws from the posterior AND
            # the labels together, so a sampled posterior always carries one
            # draw per label.  Any other count is a stale or foreign
            # posterior; summarizing it pooled under every mode published the
            # all-draws numbers as each mode's (review 2.2.17).
            raise ValueError(
                f"{self.label}: posterior has {arr.shape[-1]} samples but "
                f"{labels.size} mode labels"
            )
        self._mode_summaries_ci = reporting.get_credible_interval()
        return self.mode_summaries
