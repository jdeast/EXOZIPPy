from collections import namedtuple

import astropy.constants as _const
import astropy.units as _u
import numpy as np
import pytensor.tensor as pt
from exoplanet_core.pymc import ops

from ...constants import C_LIGHT_RSUN_PER_DAY, TWOPI
from ...physics_registry import register_physics


def solve_kepler(M, ecc, circular=False):
    """``(sin f, cos f)`` from the mean anomaly -- the ONE Kepler solve.

    `circular=True` skips the Newton iteration entirely and returns
    `(sin M, cos M)`, which for `e = 0` is not an approximation: the
    eccentric and true anomalies both equal the mean anomaly there (review
    6.8.2).  A circular fit is a common one -- `secosw`/`sesinw` pinned at 0,
    as `examples/kelt17` writes it -- and it was paying an exoplanet-core
    Newton solve per epoch, per orbit, for an answer available from one sine
    and one cosine.

    `circular` is a STRUCTURAL claim the caller makes, never a runtime test,
    and both halves matter.  Structural, because the two branches must not
    both be built: a `pt.switch` would evaluate the Newton solve anyway
    (which is the whole cost) and hand `where`'s VJP a branch to multiply by
    zero.  A claim about the PIN and not about the value, because an
    eccentricity that merely starts at zero can move, and a fit whose e is
    free would then be solved as if it were circular for the whole run --
    silently, and with a wrong RV phase.  `Orbit.circular_orbits` is the one
    place that judgement is made.

    The `ecc + pt.zeros_like(M)` broadcast in the eccentric branch is
    load-bearing and pre-existing: exoplanet-core's op wants the two arrays
    the same shape.
    """
    if circular:
        return pt.sin(M), pt.cos(M)
    return ops.kepler(M, ecc + pt.zeros_like(M))


@register_physics
def calc_period(logP):
    return 10**logP


@register_physics
def calc_group_mass(*group_masses):
    """Total mass of a body group: sum of the per-component-type weighted
    sums injected by Orbit.add_parameter (one term per component type)."""
    total = group_masses[0]
    for m in group_masses[1:]:
        total = total + m
    return total


@register_physics
def calc_n(period):
    return TWOPI / period


# Hard ceiling on the eccentricity handed to the forward model.  A Kepler
# solve is meaningless at e >= 1, and calc_K's sqrt(1 - e^2) / calc_tp's
# sqrt(1 - e) are NaN there, so calc_ecc clips.  The soft bound that is
# supposed to keep the sampler out of that region must NOT be applied to the
# clipped node -- see Orbit._add_eccentricity_bound.
MAX_ECC = 0.9999


# Floor on the radicand of sqrt(e) (review 1.8.2).  An exactly circular
# seed -- `secosw: 0, sesinw: 0` in a params file, which is how a user spells
# "start circular" -- makes d(sqrt e)/de infinite, and `de/d(secosw) = 2 secosw`
# is exactly zero there, so pytensor's chain rule multiplies inf by 0 and the
# START GRADIENT is NaN with nothing naming the cause.  The house rule has two
# halves (CLAUDE.md's where-trap invariant): the floor goes on the RADICAND and
# never on the result, and it must be STRICTLY POSITIVE.  Clamping after the
# root multiplies sqrt'(0) = inf by pt.maximum's zero gradient on the clamped
# side, and so does flooring the radicand AT ZERO -- the same NaN both ways
# (reviews 1.8.5 and 1.8.10 are the second half being missed; see
# CHORD_RADICAND_FLOOR and VCVE_DISCRIMINANT_FLOOR).
# 1e-30 leaves sqrt(e) = 1e-15, a quantization far below any eccentricity a fit
# can distinguish, and it is inert for every e above it -- pt.maximum returns
# its argument bit-for-bit, so no non-circular fit moves.
ECC_FLOOR = 1e-30


# Floor on the chord's radicand (review 1.8.5) -- ECC_FLOOR's sibling, and the
# SAME BUG one function over.  1.8.2's comment above states the house rule as
# "floor the radicand, never the result", and the chord code followed that in
# letter while flooring the radicand AT ZERO -- which reintroduces the exact
# product the sentence names, because `pt.maximum(x, 0.0)` on the clamped side
# has gradient zero and `sqrt'(0)` is infinite.  So the rule needs its second
# half, and this constant is it: THE FLOOR MUST BE STRICTLY POSITIVE.
#
# Measured cost of the old 0.0 (2026-08-27, 7.13.1's transit leg): `d cos i /
# d chord` is NaN for every chord past `1 + p`, which is ~46% of the sampled
# support, and one NaN poisons the whole gradient VECTOR -- so the soft bound
# in `Orbit._add_chord_terms`, which exists precisely to push the chain back,
# had no finite total gradient to act through.  Two of four chains sat at the
# denormal minimum step size for 2000 draws without moving; `planet.b` came
# back ESS 8.0 / Rhat 1.43 while `orbit.period` in the same fit had ESS 3414.
# That is the failure's signature: the run completes, most parameters look
# healthy, and only the inclination-dependent ones are destroyed.
#
# WHY 1e-30 AND NOT THE 1e-12 THE REVIEW SUGGESTED.  Any positive floor fixes
# the gradient, but 1e-12 leaves b = 1e-6, which rises ABOVE the independent
# `log(pt.maximum(b, 1e-12))` floor inside `chord_log_jacobian` and moves that
# term by 13.8 nats in the forbidden region -- a silent change to the penalty
# landscape.  1e-30 leaves b = 1e-15, still under that floor, so the Jacobian's
# VALUE is unchanged and only its gradient becomes finite.  Verified inert for
# real geometry: bit-identical to the 0.0 floor at chord = 0, 0.5, 1.0, 1.0759.
CHORD_RADICAND_FLOOR = 1e-30


# Floor on the V_c/V_e discriminant `1 - x^2 cos^2 omega` (review 1.8.10) --
# the third member of the family above, and the 1.8.5 bug one function over
# again.  `_vcve_quadratic` floored it at 0.0, so `d e / d vcve` and
# `d e / d omega` were NaN wherever `vcve > 1/|cos omega|` -- a large part of
# vcve's sampled support [0, 141.4] -- and at the double root itself
# (discriminant exactly 0, e.g. vcve = 1 at omega = 0).  fitvcve is ON by
# default for a transit-only orbit, and both mixture branches share the root,
# so the `vcve_real_root` soft bound had no finite total gradient to act
# through.  1e-30 for the same reason as the chord's: sqrt gives 1e-15, so a
# root moves by at most ~1e-15 / A, which is below every log floor
# `vcve_log_jacobian` applies, and pt.maximum returns any real discriminant
# bit-for-bit.
VCVE_DISCRIMINANT_FLOOR = 1e-30

# Softening of the V_c/V_e fold factor |e + sin omega| (review 1.8.14).  The
# exact uniform-in-e prior has an INFINITE (integrable) density in V_c/V_e on
# the fold, where d(V_c/V_e)/de = 0 -- a coordinate singularity of V_c/V_e
# itself, not a bug -- and prior-only NUTS chains fell into it and stayed:
# with the exact factor and with a 1e-3 softening, 2-3 of 4 numpyro chains
# confined to |d| < 0.05 at a single omega, r_hat 2-3.  The softened factor
# (see vcve_branch_log_jacobian) is MASS-CONSERVING, so the marginals stay
# flat in e and uniform in omega; what it costs is a local wiggle in the
# e-density within a few softenings of e = -sin omega (0 on the fold itself,
# a +9% shoulder at |e + sin omega| ~ 1.5 x this).  2e-2 measured: 3 seeds of
# 4 x (1000 + 2000) prior-only numpyro chains with r_hat <= 1.04, where 1e-2
# gave 1.2 on one seed.
VCVE_FOLD_SOFTENING = 2e-2


#: Field-by-field meaning documented in `state_vector_terms`.
StateVectorTerms = namedtuple(
    "StateVectorTerms",
    "sinf cosf r_over_a sinwf coswf vx_phase vz_phase ecc_factor",
)


def state_vector_terms(t, tp, n, ecc, sinw=None, cosw=None, circular=False):
    """The shared Kepler-to-state kernel (review 4.8.2).

    Every element-to-observable projection in the tree -- `get_true_anomaly`,
    `get_sky_position` / `state_vectors`, `get_radial_velocity`, the transit
    evaluators' (b, Z) geometry, and `ltt.line_of_sight_kinematics` -- is a
    composition of these terms with its own amplitude and orientation
    factors.  One Kepler solve, one set of angle identities, one place an
    N-body backend has to replace (review 8.8.15).

    Inputs are raw broadcastable tensors, already indexed/broadcast by the
    caller (`Orbit.state_vectors` does the `[orbit_map][None, :]` dance; the
    transit evaluators hand in their own retarded-time grids).  `circular`
    is the caller's STRUCTURAL claim, forwarded to `solve_kepler` (review
    6.8.2).  With `sinw`/`cosw` omitted (`get_true_anomaly`'s case) the
    omega-dependent terms are returned as None.

    Returns a `StateVectorTerms` named tuple:

      sinf, cosf   -- sin/cos of the true anomaly
      r_over_a     -- (1 - e^2) / (1 + e cos f), separation in units of a
      sinwf, coswf -- sin/cos(omega + f)
      vx_phase     -- -(sinwf + e sinw):  d/dt[r_over_a * coswf] = k * vx_phase
      vz_phase     --  (coswf + e cosw):  d/dt[r_over_a * sinwf] = k * vz_phase
                      with k = n / sqrt(1 - e^2); so a velocity component is
                      (n * a / ecc_factor) times its phase term.  Named for
                      the axes they feed in the zero-node edge-on frame.
      ecc_factor   -- sqrt(1 - e^2)
    """
    M = (t - tp) * n
    sinf, cosf = solve_kepler(M, ecc, circular=circular)
    r_over_a = (1.0 - pt.sqr(ecc)) / (1.0 + ecc * cosf)
    if sinw is None:
        sinwf = coswf = vx_phase = vz_phase = None
    else:
        coswf = cosw * cosf - sinw * sinf
        sinwf = sinw * cosf + cosw * sinf
        vx_phase = -(sinwf + ecc * sinw)
        vz_phase = coswf + ecc * cosw
    ecc_factor = pt.sqrt(1.0 - pt.sqr(ecc))
    return StateVectorTerms(
        sinf, cosf, r_over_a, sinwf, coswf, vx_phase, vz_phase, ecc_factor
    )


def thiele_innes_xy(r, coswf, sinwf, cosi, bigomega):
    """Sky-plane position (X = North, Y = East) of an orbiting body from the
    in-plane factors -- the Thiele-Innes projection, hoisted out of
    `Orbit.state_vectors` so the microlensing keplerian mode (which needs
    the same projection per epoch, in Einstein units) consumes ONE owner
    rather than a second copy of these two lines.

    `r` is the separation in the caller's amplitude units;
    `coswf`/`sinwf` come from `state_vector_terms`.  PA measured East of
    North: at omega + f = 0 (ascending node) the body sits at
    PA = bigomega.
    """
    cosO = pt.cos(bigomega)
    sinO = pt.sin(bigomega)
    X = r * (cosO * coswf - sinO * sinwf * cosi)
    Y = r * (sinO * coswf + cosO * sinwf * cosi)
    return X, Y


def _sqrt_ecc(ecc):
    """``sqrt(e)`` with the radicand floored -- see ECC_FLOOR."""
    return pt.sqrt(pt.maximum(ecc, ECC_FLOOR))


def _circular_bias(ecc_raw):
    """``1.0`` where the sqrt(e) pair is EXACTLY zero, ``0.0`` elsewhere.

    An ADDITIVE nudge, deliberately, rather than a `pt.switch` selecting
    between an angle and a convention.  A switch is the where-trap's exact
    shape: `arctan2(0, 0)` has a NaN gradient, the switch keeps it as the
    UNSELECTED branch, and `where`'s VJP multiplies that branch by zero.
    Measured, and worth stating precisely: on this PyTensor and the C
    backend the two switch-guarded angles (`calc_omega`, `calc_lam_from_sv`)
    do NOT in fact produce a NaN -- a rewrite gets there first -- so unlike
    `calc_tp` and the linear e vector they were not a live bug.  They are
    written this way anyway, because the guard must not depend on a rewrite
    surviving a backend change, and because biasing the arctan2 ARGUMENTS
    costs nothing: one branch, no unselected one to poison anything, exactly
    inert away from the origin (`x + 0.0` is bit-identical) and at the origin
    it reproduces the convention it replaces.
    """
    return pt.switch(pt.eq(ecc_raw, 0.0), 1.0, 0.0)


def ecc_from_sqrte(secosw, sesinw):
    """Unclipped eccentricity, secosw^2 + sesinw^2.

    This is what a soft bound must see: the clipped calc_ecc below is flat
    above MAX_ECC, and a flat penalty has no gradient for NUTS to follow.
    """
    return pt.sqr(sesinw) + pt.sqr(secosw)


@register_physics
def calc_ecc(secosw, sesinw):
    # Clipped for the FORWARD MODEL only (see MAX_ECC above).  The lower clip
    # never binds -- a sum of squares is already >= 0 -- but is kept so a
    # future parameterization cannot sneak a negative e into the Kepler solve.
    return pt.clip(ecc_from_sqrte(secosw, sesinw), 0.0, MAX_ECC)


@register_physics
def calc_omega(secosw, sesinw):
    """Argument of periastron from the sqrt(e) pair.

    At exactly zero the angle is undefined and the convention is omega = 90
    deg, so the RV phase stays perfectly aligned.  The convention is applied
    by biasing the arctan2 argument rather than by switching on the answer --
    `arctan2(1, 0)` IS pi/2 -- so that `arctan2(0, 0)` never appears as an
    unselected branch for `where`'s VJP to multiply by zero (see
    _circular_bias, review 1.8.2, including the measurement that says this
    one was hardening rather than a live bug).  Every non-circular value is
    bit-identical: the bias is exactly 0.0 there.
    """
    e_raw = pt.sqr(sesinw) + pt.sqr(secosw)
    return pt.arctan2(sesinw + _circular_bias(e_raw), secosw)


# ----------------------------------------------------------------------
# The V_c/V_e eccentricity parameterization (Eastman 2024, PASP,
# arXiv:2309.14410).
#
# V_c/V_e is the ratio of the speed a planet WOULD have on a circular orbit of
# the same period to its actual speed at transit, and the transit duration
# constrains it far better than it constrains (e, omega) separately -- which is
# why a transit-only fit in sqrt(e)cos/sin(omega) recovers eccentricities that
# are, in the paper's measurement over 330 simulated systems, simply wrong.
#
#   V_c/V_e = sqrt(1 - e^2) / (1 + e sin omega)                        (eq 4)
#
# Inverting for e gives a QUADRATIC (eq 5; EXOFASTv2's vcve2e.pro):
#
#   A e^2 + B e + C = 0,  A = 1 + x^2 sin^2 w,  B = 2 x^2 sin w,  C = x^2 - 1
#   B^2 - 4AC = 4 (1 - x^2 cos^2 w)          (so the half-discriminant is neat)
#   e_hi, e_lo = (-B +/- sqrt(B^2 - 4AC)) / (2A),  and e_hi > e_lo since A > 0
#
# Both roots can be physical at once, and the paper picks one with a discrete
# sign parameter S.  That is fine for DE-MC and useless to a gradient sampler:
# S is piecewise constant (no gradient) and the logp jumps across S = 1.  Here
# BOTH roots are built and the likelihood is marginalized over them
# (System._add_vcve_branch_mixture), so nothing discrete enters the sampler.
# The functions below therefore come in pairs, and each is shielded so that
# every (vcve, omega) -- including combinations where NO real root exists --
# yields a finite value with a finite gradient.
# ----------------------------------------------------------------------


def _vcve_quadratic(vcve, omega):
    """``(A, B, sqrt(B^2 - 4AC))`` for the eccentricity quadratic.

    The discriminant is returned WHOLE, not halved: ``B^2 - 4AC`` simplifies to
    ``4 (1 - x^2 cos^2 w)``, so the square root is ``2 sqrt(1 - x^2 cos^2 w)``
    and the roots are ``(-B +/- that) / 2A``.  Dropping the factor of 2 gives
    eccentricities that look plausible and are wrong -- caught here by
    round-tripping the inversion against the forward relation, which is why
    ``tests/test_vcve.py`` does that over a grid rather than trusting the
    algebra.

    THE FORBIDDEN REGION IS THE MIRROR IMAGE (review 1.8.14).  Where no real
    root exists (``d = 1 - x^2 cos^2 w < 0``) the square root is taken of
    ``|d|``, so the two "roots" there are the reflection ``d -> -d`` of the
    real pair: they split apart from ``-B/2A`` exactly as the real ones do,
    instead of coinciding at it.  Bit-identical wherever ``d > 0`` (``|d| ==
    d``).  It exists for the prior, not the likelihood: the ``vcve_real_root``
    soft bound is symmetric about ``d = 0`` (``-log 2`` there), so it removes
    mass from the real side of the fold and leaks the same amount onto the
    forbidden side -- and the leak compensates the deficit, keeping the prior
    uniform in omega, only if the forbidden side carries the mirror of the
    real side's per-branch weights, root-existence weight included.  With
    the roots coinciding instead, the lower branch's forbidden mirror was
    never killed where its real twin went negative, which put a +/-2% omega
    excess/deficit at |omega| < 5 deg (measured).  Both roots are still
    forbidden there; the soft bound is what says so.

    The square root's argument is floored at ``VCVE_DISCRIMINANT_FLOOR`` (the
    HARD shield), so at the double root the value is finite and so is the
    gradient.  Both halves of the house rule apply (calc_theta_E,
    calc_jitter, calc_cosi_from_chord): the floor goes on the RADICAND rather
    than the result, and it is STRICTLY POSITIVE.  ``sqrt'(0)`` is infinite,
    so clamping after the root -- or flooring the radicand at exactly 0.0,
    which is what this line did until review 1.8.10 -- multiplies that
    infinity by ``pt.maximum``'s zero gradient and gives NaN, the exact
    failure the shields exist to prevent.  ``pt.abs``'s own gradient at 0 is
    0, and the floor routes it to a constant there anyway.  The soft shield
    that keeps the sampler out of the region lives in
    ``Orbit._add_vcve_terms``, on the unfloored quantity, where it has a
    gradient to offer.
    """
    x2 = pt.sqr(vcve)
    sinw, cosw = pt.sin(omega), pt.cos(omega)
    a = 1.0 + x2 * pt.sqr(sinw)
    b = 2.0 * x2 * sinw
    root = 2.0 * pt.sqrt(
        pt.maximum(pt.abs(1.0 - x2 * pt.sqr(cosw)), VCVE_DISCRIMINANT_FLOOR)
    )
    return a, b, root


def vcve_discriminant(vcve, omega):
    """``1 - (V_c/V_e)^2 cos^2 omega``: negative where no real e exists.

    Unfloored on purpose -- this is what a soft bound must see, for the same
    reason ``ecc_from_sqrte`` is unclipped: the shielded root above is flat
    across the whole imaginary region and a flat penalty has no gradient for
    NUTS to follow back out.
    """
    return 1.0 - pt.sqr(vcve) * pt.sqr(pt.cos(omega))


@register_physics
def calc_ecc_from_vcve(vcve, omega):
    """The UPPER root of the V_c/V_e quadratic -- the primary branch.

    Upper, not lower, and the reason is worth keeping.  The product of the
    roots is ``C/A = (x^2 - 1)/A``, so for ``x = V_c/V_e < 1`` the two roots
    have OPPOSITE signs and the physical one is always the upper: a "prefer the
    lower eccentricity" primary would sit clipped at zero over that whole
    region, with no gradient and a forward model pinned circular.  (EXOFASTv2
    does prefer the lower root, but only among the roots that are physical --
    vcve2e.pro tests ``eneg ge 0 and eneg lt 1`` first.  A fixed choice cannot
    reproduce that test without a switch, and the switch is what the mixture
    exists to remove.)  Where BOTH roots are physical -- ``x > 1`` with
    ``sin omega < 0`` -- this is the higher-eccentricity solution and the
    mixture carries the other one's likelihood, so the choice decides only
    how the graph is built: the REPORT draws each draw's root from the
    mixture (exozippy/branches.py, JDE 2026-10-01).
    """
    a, b, root = _vcve_quadratic(vcve, omega)
    return pt.clip((-b + root) / (2.0 * a), 0.0, MAX_ECC)


@register_physics
def calc_ecc_from_vcve_lo(vcve, omega):
    """The LOWER root of the V_c/V_e quadratic -- the alternate branch.

    Not reachable through a manifest ``expr_key``: nothing samples it and
    nothing derives from it.  ``Orbit`` builds it directly for the branch
    mixture, and registering it keeps the two roots' code in one place.
    """
    a, b, root = _vcve_quadratic(vcve, omega)
    return pt.clip((-b - root) / (2.0 * a), 0.0, MAX_ECC)


def ecc_from_vcve_unclipped(vcve, omega, upper=True):
    """A V_c/V_e root without the [0, MAX_ECC] clip.

    What ``Orbit._add_eccentricity_bound`` needs (see ``ecc_from_sqrte``, same
    argument): the clipped root is flat past the collision limit, so a barrier
    applied to it has nothing to push against.  The same node feeds the
    root-EXISTENCE bound at the other end (``Orbit._add_vcve_terms``): a
    negative root clips to ``e = 0`` and would otherwise keep its full branch
    weight there (review 1.8.14).  Defaults to the upper root because that is
    the primary branch.  Where no real root exists it is the mirror root (see
    ``_vcve_quadratic``), and the ``vcve_real_root`` soft bound covers that
    region.
    """
    a, b, root = _vcve_quadratic(vcve, omega)
    return (-b + root) / (2.0 * a) if upper else (-b - root) / (2.0 * a)


@register_physics
def calc_omega_from_xy(xomega, yomega):
    """omega from a direction vector, exactly as bigomega and alpha are.

    The paper samples ``L cos omega``/``L sin omega`` inside the unit disk and
    marginalizes over the magnitude ``L``; with the root chosen by
    marginalization rather than by ``|L|`` (which is what EXOFASTv2's fallback
    did), the magnitude carries no information at all, so this is the plain
    direction-vector trick already used for the ascending node and the
    microlensing trajectory angle: a free positive scale absorbed by the
    N(0, 1) priors, leaving a uniform marginal on the angle.
    """
    return pt.arctan2(yomega, xomega)


@register_physics
def calc_vcve(ecc, omega):
    """V_c/V_e from (e, omega) -- eq 4, the forward direction.

    Used to REPORT V_c/V_e on an orbit that samples sqrt(e)cos/sin(omega)
    (REPORTED), and as the relaxation engine's bridge between the two
    parameterizations.  The denominator is floored: it vanishes only in the
    unreachable corner e -> 1 with sin(omega) -> -1, and a reported quantity
    must not be the thing that puts an inf in the trace.
    """
    denom = 1.0 + ecc * pt.sin(omega)
    return pt.sqrt(pt.maximum(1.0 - pt.sqr(ecc), 0.0)) / pt.maximum(
        denom, 1e-12
    )


# ----------------------------------------------------------------------
# V_c/V_e and the angle around its ellipse (the UNFOLDED coordinate)
#
# Squaring eq 4, V_c/V_e (1 + e sin w) = sqrt(1 - e^2), in the plane of
# (x, y) = (e cos w, e sin w) gives, with v = V_c/V_e,
#
#     x^2 (1 + v^2) + (1 + v^2)^2 (y + v^2 / (1 + v^2))^2 = 1
#
# an ELLIPSE centered at (0, -v^2/(1 + v^2)) with semi-axes 1/sqrt(1 + v^2)
# and 1/(1 + v^2), inside the unit disk and touching it only at e = 1,
# omega = -90 deg.  So every level set of V_c/V_e is a closed curve, and the
# angle phi around it,
#
#     x = cos(phi) / sqrt(1 + v^2),   y = (sin(phi) - v^2) / (1 + v^2)
#
# makes (v, phi) ONE smooth bijection onto the open eccentricity disk (minus
# that one corner).  There are no folds, no second root, no forbidden region
# and nothing to marginalize: the two roots of the (v, omega) inversion are
# the two halves of the ellipse, and the folds where they met are ordinary
# points on it.  phi is sampled through direction latents, like every other
# angle with no seam.
#
# The Jacobian is |d(x, y)/d(v, phi)| = v (1 + sin phi)^2 / (1 + v^2)^(5/2),
# nonzero everywhere in the open disk.  A prior uniform in e and in omega is
# 1/e in (x, y), so the prior term in (v, phi) is
#
#     log v + 2 log(1 + sin phi) - (5/2) log(1 + v^2) - log e
#
# (`vcvephi_log_prior`).  Its one singular point is the 1/e of the uniform-e
# prior itself, at the origin -- reached only at v = 1 exactly, a circular
# orbit -- which is integrable in 2-D.
# ----------------------------------------------------------------------


def _vcve_ellipse_xy(vcve, vcvephi):
    """``(e cos omega, e sin omega)`` at the angle ``vcvephi`` around the
    V_c/V_e ellipse (see the block comment above)."""
    v2 = pt.sqr(vcve)
    return (
        pt.cos(vcvephi) / pt.sqrt(1.0 + v2),
        (pt.sin(vcvephi) - v2) / (1.0 + v2),
    )


@register_physics
def calc_vcvephi_from_xy(xvcvephi, yvcvephi):
    """The ellipse angle from its direction latents."""
    return pt.arctan2(yvcvephi, xvcvephi)


def ecc_from_vcvephi_unclipped(vcve, vcvephi):
    """e at (V_c/V_e, phi), unclipped -- what the collision bound reads.

    The radicand is floored at the strictly positive ``ECC_FLOOR`` (house
    rule: floor the radicand, never at zero), so the origin -- a circular
    orbit, reachable only at V_c/V_e = 1 -- has a finite value and gradient.
    """
    x, y = _vcve_ellipse_xy(vcve, vcvephi)
    return pt.sqrt(pt.maximum(pt.sqr(x) + pt.sqr(y), ECC_FLOOR))


@register_physics
def calc_ecc_from_vcvephi(vcve, vcvephi):
    """e at (V_c/V_e, phi), clipped to [0, MAX_ECC] for the forward model."""
    return pt.clip(ecc_from_vcvephi_unclipped(vcve, vcvephi), 0.0, MAX_ECC)


@register_physics
def calc_omega_from_vcvephi(vcve, vcvephi):
    """omega at (V_c/V_e, phi): the polar angle of the ellipse point."""
    x, y = _vcve_ellipse_xy(vcve, vcvephi)
    return pt.arctan2(y, x)


def vcvephi_log_prior(vcve, vcvephi):
    """log of the density in (V_c/V_e, phi) that is uniform in e and omega.

    ``log|d(x, y)/d(v, phi)| - log e`` (block comment above).  ADDED to the
    log posterior: the sampled coordinates are uniform over their bounds,
    and this reweights them to the uniform-(e, omega) prior.  Every log
    argument is floored strictly positive: ``1 + sin phi`` vanishes only at
    the e = 1 corner, which the collision bound keeps the sampler away from,
    and e only at the circular origin.
    """
    v2 = pt.sqr(vcve)
    return (
        pt.log(pt.maximum(vcve, 1e-300))
        + 2.0 * pt.log(pt.maximum(1.0 + pt.sin(vcvephi), 1e-300))
        - 2.5 * pt.log1p(v2)
        - pt.log(ecc_from_vcvephi_unclipped(vcve, vcvephi))
    )


def vcve_log_jacobian(ecc, omega):
    """``log|d(V_c/V_e)/de|`` at fixed omega.  Consumers SUBTRACT this.

    Differentiating eq 4::

        d(V_c/V_e)/de = -(e + sin w) / (sqrt(1 - e^2) (1 + e sin w)^2)

    and the log of its magnitude is the expression below.

    WHICH DIRECTION.  This function returns the derivative itself, because that
    is the quantity a finite difference can check; the prior correction is its
    NEGATIVE, and the distinction is the whole point of the term.  V_c/V_e is
    the SAMPLED coordinate and is uniform over its bounds, so the induced
    density on the derived eccentricity is ``p(e) = p(v) |dv/de| ~ |dv/de|`` --
    which grows without limit as e -> 1, and is exactly the "non-physical prior
    that strongly biases e toward high eccentricities" of the paper's section 3.
    Flattening it means dividing by that factor, i.e. ADDING
    ``log|de/d(V_c/V_e)| = -log|d(V_c/V_e)/de|`` to the log posterior.  Adding
    the derivative instead would DOUBLE the bias rather than remove it, and it
    is not a difference any check of the derivative's magnitude can see -- so
    the direction is pinned by measuring the implied prior on e for flatness
    (tests/test_vcve.py).  EXOFASTv2 applies a Jacobian for this same
    transformation; its sign convention is not restated here because it could
    not be checked from this tree.

    Every argument of a log is floored.  The interesting one is |e + sin w|,
    which vanishes on a real curve through the parameter space (e = -sin w):
    there the map v(e) is stationary -- it is the fold where the two roots of
    the inversion meet -- so a narrow band of V_c/V_e covers a wide range of e
    and the correction genuinely diverges.  On the REAL side of the fold it is
    an integrable divergence (|e + sin w| ~ sqrt(d), d the discriminant), so
    the floor is a cap on a real feature.

    THIS FORM IS NOT WHAT THE MODEL APPLIES (review 1.8.14).  Evaluated on a
    root the inversion SHIELDED -- clipped to e = 0 where it is negative, or
    taken where no real root exists -- this function is not the Jacobian of
    anything, and it put ~98% of the prior's mass on non-physical orbits:
    -log|sin w| on a negative root clipped to zero (divergent at omega = 0,
    180 deg), and -log|d| (NON-integrable) on the forbidden side of the fold,
    where the old shielded roots met at -B/2A with e + sin w = sin w d / A.
    Both were capped only by the 1e-12 floor, ~27 nats deep, and NUTS chains
    froze on them.  `vcve_branch_log_jacobian` is the same quantity per
    branch, written from the discriminant so it is exact where a real root
    exists and integrable where none does.  This one is kept as the
    reference a finite difference checks, and as the (e, omega) statement of
    the formula.  Not registered as physics: it is a prior term, not a
    parameter's value.
    """
    sinw = pt.sin(omega)
    return (
        pt.log(pt.maximum(pt.abs(ecc + sinw), 1e-12))
        - 0.5 * pt.log(pt.maximum(1.0 - pt.sqr(ecc), 1e-12))
        - 2.0 * pt.log(pt.maximum(1.0 + ecc * sinw, 1e-12))
    )


def vcve_branch_log_jacobian(vcve, omega, upper=True):
    """``log|d(V_c/V_e)/de|`` on ONE branch, from (V_c/V_e, omega).  SUBTRACT it.

    The quantity `vcve_log_jacobian` states in (e, omega), evaluated at the
    branch's UNCLIPPED root (``ecc_from_vcve_unclipped``), with the fold factor
    written from the discriminant ``d = 1 - x^2 cos^2 w``.  For a root
    ``e = (-x^2 s +/- sqrt(d)) / A`` (``s = sin w``, ``A = 1 + x^2 s^2``),

        e + s = (s A - x^2 s +/- sqrt(d)) / A = (s d +/- sqrt(d)) / A

    exactly, since ``s A - x^2 s = s (1 - x^2 c^2)``.  Two reasons not to form
    ``e + s`` by subtraction:

    * it cancels catastrophically at the fold, which is where the term is
      large; the discriminant form has no cancellation;
    * where ``d < 0`` it takes the MIRROR roots' value (``sqrt(|d|)``, see
      `_vcve_quadratic`), ``|+/- sqrt(|d|) + s d| / A``, which is integrable
      (``|d|^(-1/2)`` like the real side) where the old coincident roots gave
      ``|s d| / A`` -- a NON-integrable ``-log|d|``, capped only by the 1e-12
      floor (review 1.8.14).

    THE FOLD IS SOFTENED, mass-conservingly.  ``log|u|`` (``u = e + s``) is
    replaced by ``1.5 log(u^2 + eps^2) - log(u^2 + 2 eps^2)``, eps =
    ``VCVE_FOLD_SOFTENING``: the same thing for ``|u| >> eps`` (the error is
    ``eps^2 / 2u^2``) and finite on the fold, where the exact form makes the
    density in V_c/V_e infinite and NUTS chains sink into it (see the
    constant).  Subtracting it multiplies the e-density by
    ``f(u) = |u| (u^2 + 2 eps^2) / (u^2 + eps^2)^(3/2)``, which is 0 at
    ``u = 0``, peaks at +9% near ``|u| = 1.5 eps`` and tends to 1, with
    ``integral (f - 1) du = 0`` exactly -- the 2 is what makes it so -- so the
    dip is paid back within a few eps and the e and omega marginals are not
    biased.  A finite density in V_c/V_e at the fold REQUIRES the e-density
    to vanish there (it is ``|dv/de| ~ |u|`` times it); this is the
    softening that does it without moving mass anywhere else.

    The other two factors are evaluated at the same unclipped root, so on a
    negative root (which clips to e = 0) this is the Jacobian the map actually
    has there, not ``-log|sin w|``; whether such a root counts at all is the
    existence bound's business (``Orbit._add_vcve_terms``), not this one's.
    With ``eps = 0`` it is identical to `vcve_log_jacobian` (to ~1e-15,
    measured; not bit-identical, it is a different expression) wherever a
    real root lies in [0, MAX_ECC]; with the shipped eps it differs from it
    by ``eps^2 / 2u^2`` (2e-4 nats at ``|e + sin w| = 1``).
    """
    x2 = pt.sqr(vcve)
    sinw = pt.sin(omega)
    a = 1.0 + x2 * pt.sqr(sinw)
    disc = vcve_discriminant(vcve, omega)
    rt = pt.sqrt(pt.maximum(pt.abs(disc), VCVE_DISCRIMINANT_FLOOR))
    signed = rt if upper else -rt
    u2 = pt.sqr((signed + sinw * disc) / a)  # (e + sin w)^2, exactly
    eps2 = VCVE_FOLD_SOFTENING**2
    ecc = (-x2 * sinw + signed) / a
    return (
        1.5 * pt.log(u2 + eps2)
        - pt.log(u2 + 2.0 * eps2)
        - 0.5 * pt.log(pt.maximum(1.0 - pt.sqr(ecc), 1e-12))
        - 2.0 * pt.log(pt.maximum(1.0 + ecc * sinw, 1e-12))
    )


@register_physics
def calc_esinw_from_ecc(ecc, omega):
    """e sin(omega) straight from (e, omega).

    Same quantity as `calc_esinw`, which reaches it as sqrt(e) * sesinw and so
    consumes the sqrt(e) pair -- unavailable to a V_c/V_e orbit, which REPORTS
    that pair (see calc_tp_from_ecc for the same argument at length).
    """
    return ecc * pt.sin(omega)


@register_physics
def calc_ecosw_from_ecc(ecc, omega):
    """e cos(omega) straight from (e, omega); see calc_esinw_from_ecc."""
    return ecc * pt.cos(omega)


@register_physics
def calc_secosw_from_ecc(ecc, omega):
    """sqrt(e) cos(omega) -- REPORTED on a V_c/V_e orbit (built late).

    The radicand is floored at ECC_FLOOR, not 0.0 (review 1.8.10): a V_c/V_e
    root clips to EXACTLY zero over a large region, and a user `{mu, sigma}`
    on secosw -- which a late-built element takes -- then put
    ``0 * sqrt'(0) = NaN`` into the logp gradient.
    """
    return _sqrt_ecc(ecc) * pt.cos(omega)


@register_physics
def calc_sesinw_from_ecc(ecc, omega):
    """sqrt(e) sin(omega) -- REPORTED; floored as calc_secosw_from_ecc."""
    return _sqrt_ecc(ecc) * pt.sin(omega)


@register_physics
def calc_bigomega(xbigomega, ybigomega):
    # Longitude of the ascending node from its direction vector; the radius
    # is a free positive scale absorbed by the N(0,1) priors (same geometry
    # sampler trick as the microlensing trajectory angle alpha).
    return pt.arctan2(ybigomega, xbigomega)


@register_physics
def calc_sinw(omega):
    return pt.sin(omega)


@register_physics
def calc_cosw(omega):
    return pt.cos(omega)


@register_physics
def calc_esinw(ecc, sesinw):
    """e sin(omega) as sqrt(e) * sesinw.  Radicand floored -- see ECC_FLOOR."""
    return _sqrt_ecc(ecc) * sesinw


@register_physics
def calc_ecosw(ecc, secosw):
    """e cos(omega) as sqrt(e) * secosw.  Radicand floored -- see ECC_FLOOR."""
    return _sqrt_ecc(ecc) * secosw


@register_physics
def calc_inc(cosi):
    return pt.arccos(cosi)


@register_physics
def calc_sini(inc):
    return pt.sin(inc)


@register_physics
def calc_b(ar, cosi, ecc, esinw):
    # Primary-transit impact parameter, Winn 2010 eq 7: the transit is at
    # true anomaly pi/2 - omega, where r = a(1-e^2)/(1 + esinw).
    return ar * cosi * (1.0 - pt.sqr(ecc)) / (1.0 + esinw)


@register_physics
def calc_tp(ecc, sesinw, secosw, tc, n):
    """Time of periastron from the sqrt(e) pair (the Tc -> Tp inversion).

    `arctan(x/y) -> arctan2(x, y)`, with both arguments multiplied through by
    sqrt(e) so the sampled pair appears directly and the 1/sqrt(e) singularity
    of the naive form cancels.

    Two shields, both for review 1.8.2's exactly-circular seed, and neither
    changes any other start by a single bit:

    * `sqrt(e)` takes the floored radicand (ECC_FLOOR), because
      `d(sqrt e)/de = inf` times `de/d(secosw) = 0` is NaN.
    * both arctan2 arguments vanish together at e = 0 -- the pair IS the two
      arguments -- and `arctan2(0, 0)` has a NaN gradient.  `_circular_bias`
      pushes the x argument to 1 there, giving `E0 = 2 arctan2(0, 1) = 0` and
      so `tp = tc`.  That is the same orbit `calc_tp_from_ecc` describes at
      (e = 0, omega = pi/2), i.e. it agrees with `calc_omega`'s convention for
      the very configuration that made omega undefined.

    `calc_tp_from_ecc` remains the better-behaved form on general grounds (it
    cancels the sqrt(e) factor algebraically rather than flooring it) and is
    what a V_c/V_e orbit uses; this one is kept because the sqrt(e)cos/sin
    path's reported `tp` -- which differs from the other form by a whole
    period on part of the domain -- must not move for every shipped fit.
    """
    E0 = 2.0 * pt.arctan2(
        pt.sqrt(1.0 - ecc) * (_sqrt_ecc(ecc) - sesinw),
        pt.sqrt(1.0 + ecc) * secosw + _circular_bias(ecc),
    )
    M0 = E0 - ecc * pt.sin(E0)
    return tc - M0 / n


@register_physics
def calc_tp_from_ecc(ecc, omega, tc, n):
    """Time of periastron from (e, omega) instead of the sqrt(e) pair.

    Needed because a V_c/V_e orbit does not SAMPLE `secosw`/`sesinw` -- it
    reports them (REPORTED), and such an element is by definition
    consumed by nothing.  `calc_tp` above consumes them, so on a V_c/V_e orbit
    it would read their pre-patch placeholder: a silently wrong periastron.
    This is the same quantity written in the coordinates that orbit does have.

    It is also numerically better behaved, which is why the two are not merged.
    The true anomaly at conjunction is `f = pi/2 - omega`, and

        tan(E/2) = sqrt((1 - e)/(1 + e)) tan(f/2)

    so the sqrt(e) common factor that appears in `calc_tp`'s arctan2 arguments
    cancels identically -- removing both of that form's singularities at e = 0
    (an infinite d(sqrt e)/de, and arctan2(0, 0) when the pair is exactly zero;
    review 1.8.2).  `sin(f/2)` and `cos(f/2)` never vanish together, so this
    form is finite and differentiable everywhere in e and omega.

    The two agree up to a whole period in `tp` (arctan2 puts the doubled angle
    in a different revolution when `sin(f/2) < 0`), which the model is exactly
    invariant to -- every consumer sees `tp` only through `n (t - tp)` modulo
    2 pi.  `calc_tp` is left untouched so the sqrt(e)cos/sin path stays
    bit-identical.
    """
    half_f = 0.5 * (0.5 * np.pi - omega)
    E0 = 2.0 * pt.arctan2(
        pt.sqrt(pt.maximum(1.0 - ecc, 0.0)) * pt.sin(half_f),
        pt.sqrt(1.0 + ecc) * pt.cos(half_f),
    )
    M0 = E0 - ecc * pt.sin(E0)
    return tc - M0 / n


@register_physics
def calc_ts(ecc, omega, tc, period):
    """Time of the SECONDARY eclipse (occultation), review 8.8.7.

    The primary transit is at true anomaly `f_c = pi/2 - omega` and the
    occultation at the opposite conjunction `f_s = -pi/2 - omega`, so the two
    are separated by the difference of their mean anomalies::

        t_s - t_c = (M_s - M_c) P / 2 pi

    which is `P/2` exactly for a circular orbit and departs from it mainly
    with `e cos omega` -- the classical statement that the eclipse PHASE
    measures `e cos omega` (Winn 2010 eq 33; Charbonneau et al. 2005).  That
    is what makes `ts` an INFERENCE path and not just a table row: a user's
    Gaussian on this derived parameter constrains the eccentricity vector
    through exactly this expression, with a gradient.

    Written from the exact anomalies rather than the `(1 + 4 e cos omega/pi)
    P/2` series, because the series is only first order in e and the exact
    form costs the same two arctan2s.
    """
    return ts_from_ecc_omega(ecc, omega, tc, period, xp=pt)


def _ltt_shift_at_conjunction(a, ecc, sinw, sini, factor, sinwf, cosf):
    """Observed (BJD_TDB) minus target-frame time of an orbital EVENT, in
    days: ``-z(t_event) * factor / c``, closed form.

    The transit and RM likelihoods evaluate the orbit at the RETARDED time
    ``t_obs - delay(t_obs)`` (components/ltt.py), so the Kepler solve wants
    TARGET-frame epochs while the user's ``tc`` -- and every published
    mid-transit time -- is an observed BJD_TDB arrival time.  The observed
    event time ``t_obs`` satisfies ``t_obs - delay(t_obs) = t_target``, so
    the retardation condition ``c*delay = -z(t_obs - delay)`` reads
    ``c*delay = -z(t_target)`` EXACTLY -- no Taylor solve, no Kepler solve:
    at a conjunction or at periastron the true anomaly is known, so
    ``r/a = (1 - e^2)/(1 + e cos f)`` and ``z = r sin(omega + f) sin i`` are
    closed-form in the elements, and the shift is the same number whichever
    frame's epoch you evaluate it at.  ``factor`` is the occultation seam
    ``(m_primary - m_companion)/m_total`` (ltt.py's ``factor`` docs; the
    transit likelihood's own ``ltt_factor``), and ``z`` is + toward the
    observer (transit.py's convention), so the primary transit is observed
    EARLY (planet in front) and the eclipse LATE.
    """
    r_over_a = (1.0 - pt.sqr(ecc)) / (1.0 + ecc * cosf)
    z = a * r_over_a * sinwf * sini * factor
    return -z / C_LIGHT_RSUN_PER_DAY


def _ltt_factor(m_primary, m_companion, m_total):
    return (m_primary - m_companion) / m_total


@register_physics
def calc_same(value):
    """Identity: the ``no_bodies`` expression of `tc_target`, `ts` and `tp`
    on an orbit without masses (no ``a``, so no light-travel shift anywhere
    in its model) -- the two frames coincide and the row is still reported."""
    return value


@register_physics
def calc_tc_from_sampled(tc_sampled, period, _tc_epoch):
    """The conjunction at the USER's epoch from the one SAMPLED near the data.

    ``tc_sampled`` is the conjunction ``_tc_epoch`` (an integer per orbit,
    fixed at stage 3) whole periods after the user's seed, chosen so it lies
    at the information-weighted epoch of the data (``Orbit._sampling_epochs``); this
    walks it back, so the period's uncertainty propagates into ``tc`` exactly
    as it does into any conjunction quoted away from the data.  orbit.md, "tc
    is SAMPLED near the data".
    """
    return tc_sampled - _tc_epoch * period


@register_physics
def calc_t0(tc, period, _tc_epoch):
    """The conjunction at the SAMPLED epoch, ``tc + _tc_epoch * period``.

    The node ``orbit.t0`` is built from.  Its REPORTED value is moved after
    sampling to the epoch that minimizes its covariance with the period
    (``Parameter.shift_to_optimal_epoch``, EXOFASTv2's T_0); this is only the
    starting epoch of that search, which is why it is the sampled one.
    """
    return tc + _tc_epoch * period


@register_physics
def calc_tc_target(
    tc, a, ecc, sinw, sini, m_primary, m_companion, m_total, _ltt_mask
):
    """TARGET-frame time of inferior conjunction from the sampled BJD_TDB
    ``tc``: ``tc`` MINUS the observed-minus-target shift at ``f = pi/2 -
    omega`` (``sin(omega + f) = 1``, ``cos f = sin omega``), masked per orbit
    by ``_ltt_mask`` (1 where some consumer retards this orbit, 0 where none
    does -- then ``tc_target == tc`` exactly).  Every Kepler solve in the
    tree takes its epoch from here (through `tp_target`), never from ``tc``.
    See _ltt_shift_at_conjunction; JDE 2026-09-22: the plain names carry
    BJD_TDB, the target frame is ``*_target``.
    """
    factor = _ltt_factor(m_primary, m_companion, m_total)
    shift = _ltt_shift_at_conjunction(a, ecc, sinw, sini, factor, 1.0, sinw)
    return tc - shift * _ltt_mask


@register_physics
def calc_ts_observed(
    ts_target, a, ecc, sinw, sini, m_primary, m_companion, m_total, _ltt_mask
):
    """Observed (BJD_TDB) time of superior conjunction (the eclipse):
    ``ts_target`` plus the shift at ``f = -pi/2 - omega`` (``sin(omega + f)
    = -1``, ``cos f = -sin omega``).  Opposite sign to tc's: the planet is
    behind the star, so the eclipse arrives LATE -- the classical ~2a/c
    secondary-eclipse offset (Loeb 2005).  See calc_tc_target.
    """
    factor = _ltt_factor(m_primary, m_companion, m_total)
    shift = _ltt_shift_at_conjunction(a, ecc, sinw, sini, factor, -1.0, -sinw)
    return ts_target + shift * _ltt_mask


@register_physics
def calc_tp_observed(
    tp_target, a, ecc, sinw, sini, m_primary, m_companion, m_total, _ltt_mask
):
    """Observed (BJD_TDB) time of periastron: ``tp_target`` plus the shift
    at ``f = 0`` (``sin(omega + f) = sin omega``, ``cos f = 1``,
    ``r = a(1-e)``).  This is the light-travel shift AT PERIASTRON (JDE
    2026-09-21: "tp_bjd = observed periastron time"), NOT tc's carried over
    -- the two differ by up to ``2 a sin i factor / c`` on an eccentric
    orbit, so ``tp - tc != tp_target - tc_target`` in general.  See
    calc_tc_target.
    """
    factor = _ltt_factor(m_primary, m_companion, m_total)
    shift = _ltt_shift_at_conjunction(a, ecc, sinw, sini, factor, sinw, 1.0)
    return tp_target + shift * _ltt_mask


def mean_anomaly_at_true_anomaly(ecc, true_anomaly, xp=pt):
    """Mean anomaly at a true anomaly, in radians.

    `tan(E/2) = sqrt((1-e)/(1+e)) tan(f/2)` then `M = E - e sin E`, written
    with arctan2 on the half-angle so nothing divides by a vanishing cosine.
    The same algebra `calc_tp_from_ecc` uses at `f = pi/2 - omega`; a helper
    because `calc_ts` needs it at two different anomalies.

    Backend-agnostic through `xp=` for the reason
    `planet.physics.contact_duration` is: review 8.8.7's seed solver must
    evaluate the same eclipse-timing model the likelihood does, from inside
    the relaxation engine, and a numpy transcription would be a second copy
    free to drift from this one.
    """
    half_f = 0.5 * true_anomaly
    e_anom = 2.0 * xp.arctan2(
        xp.sqrt(xp.maximum(1.0 - ecc, 0.0)) * xp.sin(half_f),
        xp.sqrt(1.0 + ecc) * xp.cos(half_f),
    )
    return e_anom - ecc * xp.sin(e_anom)


def ts_from_ecc_omega(ecc, omega, tc, period, xp=pt):
    """`calc_ts`'s body; see that docstring and mean_anomaly_at_true_anomaly.

    Both anomalies come out in `(-pi, pi]`, so their difference puts
    `t_s - t_c` in `(-P, P)`; the branch below reports the eclipse AFTER
    `tc`, the convention a reader expects and the one EXOFASTv2 uses.  It is
    a `where` whose two branches are `dt` and `dt + P`, both finite and both
    differentiable, so it is not the where-trap (that is about a branch which
    is itself NaN or infinite).  The step it carries is real and sits at
    `t_s = t_c`, reachable only as `e -> 1` at grazing geometry.
    """
    m_c = mean_anomaly_at_true_anomaly(ecc, 0.5 * np.pi - omega, xp=xp)
    m_s = mean_anomaly_at_true_anomaly(ecc, -0.5 * np.pi - omega, xp=xp)
    dt = (m_s - m_c) * period / TWOPI
    return tc + xp.where(dt < 0.0, dt + period, dt)


def mean_anomaly_at_conjunction(ecc, omega):
    """``M`` at primary conjunction, in radians -- pure numpy.

    The numpy twin of the Kepler algebra inside `calc_tp_from_ecc`: the true
    anomaly at conjunction is `f = pi/2 - omega`, so

        tan(E/2) = sqrt((1 - e)/(1 + e)) tan(f/2),   M = E - e sin E

    and `tp = tc - M/n` is exactly that function.  Written in numpy because
    its consumers are the RELAXATION ENGINE and the stage-3 tc window, neither
    of which has a tensor graph -- and written as its own function, rather than
    inline at either call site, so the two cannot drift apart from each other
    or from the pytensor form.  `tests/test_tp_seed.py` pins all three against
    one another.

    Vectorized: every argument may be an array.
    """
    half_f = 0.5 * (0.5 * np.pi - np.asarray(omega, dtype=float))
    ecc = np.asarray(ecc, dtype=float)
    E0 = 2.0 * np.arctan2(
        np.sqrt(np.maximum(1.0 - ecc, 0.0)) * np.sin(half_f),
        np.sqrt(1.0 + ecc) * np.cos(half_f),
    )
    return E0 - ecc * np.sin(E0)


def tc_from_tp(tp, ecc, omega, period):
    """Time of conjunction implied by a time of PERIASTRON (review 8.1.1).

    `calc_tp` and `calc_tp_from_ecc` both compute `tp = tc - M/n`; this is
    that equation read the other way, `tc = tp + M P / 2 pi`.  The inversion
    is CLOSED FORM and needs no Newton iteration, because the conjunction is
    defined by a true anomaly (`f = pi/2 - omega`) rather than by a time: it
    is the mapping `M -> E` that is transcendental, and this direction never
    needs it.  That is also why this is a standalone SOLVER for the engine
    rather than a sympy relation -- see orbit/symbolic_physics.py.

    `omega` is in RADIANS and `tp`/`period` in days, i.e. the internal units
    the engine's `resolved` dict holds.
    """
    m_c = mean_anomaly_at_conjunction(ecc, omega)
    return np.asarray(tp, dtype=float) + m_c * np.asarray(
        period, dtype=float
    ) / (2.0 * np.pi)


# ----------------------------------------------------------------------
# The time of MINIMUM PROJECTED SEPARATION, T_T (EXOFASTv2's `tt`).
#
# A transit is centered on the instant the planet is closest to the star on
# the sky, not on the conjunction: on an inclined eccentric orbit the two
# differ, because the planet's distance changes across the transit.  With
# the true anomaly at conjunction f_c = pi/2 - omega and the minimum at
# f_c + theta, minimizing the projected separation
# r^2 (1 - sin^2 i sin^2(omega + f)) over f gives EXACTLY
#
#     F(theta) = sin(theta) (sin^2 i cos(theta) + e sin omega)
#                + e cos^2 i cos(omega) cos(theta) = 0,
#
# the fixed point Csizmadia (2020, eq 14) writes as tan(theta) =
# -e cos(omega) cos^2 i / (cos(theta) sin^2 i + e sin omega), which is what
# EXOFASTv2's tc2tt.pro iterates.  T_T - T_C is then the mean-anomaly
# difference between f_c + theta and f_c, times P/2pi.  For HD 80606 b
# (e = 0.93, i = 89.24 deg) it is -12.5 min, against a transit that times
# its own center to a few minutes -- which is why sampling T_C forces the
# sampler to move T_C with e, omega and i, and sampling T_T does not.
#
# WHERE THE ROOT EXISTS.  At cos i = 0, theta = 0.  Continued in cos i, the
# root near zero survives until it merges with a maximum of the separation
# (a fold), which happens only for sin omega < 0; beyond it the minimum near
# conjunction is gone, and EXOFASTv2's iteration either fails to converge
# or converges to garbage (it does so on large, grazing companions).  The
# fold never occurs on an orbit that both TRANSITS (b <= 1 + p) and does not
# COLLIDE (a (1 - e) >= R_* (1 + p), the planet's max_ecc): those two bound
#
#     cos i <= C_SAFE = (1 + e sin omega) / (1 + e),
#
# the inclination of an orbit that both grazes and touches, and the root
# continued from cos i = 0 survives to C_SAFE for every e and omega (measured
# on a 190 x 1440 grid in (e, omega) down to e = 1e-4; past it the fold can
# follow within 1% at small e, which is why the cap is C_SAFE itself and not
# a margin above it).  So cos^2 i is capped at C_SAFE^2 before it
# enters F: EXACT on every orbit where a transit time means anything, and a
# well-defined, finite, differentiable continuation on the non-transiting
# and colliding orbits a sampler with a free cos i will still visit.  The
# cap is `pt.minimum`, whose clamped side has a zero, FINITE gradient: there
# is no radicand here, so it is not the sqrt'(0) trap.
#
# THE SOLVE.  Newton from theta = 0.  F'(0) = sin^2 i + e sin omega > 0
# under the cap, and Newton from zero reaches 1e-13 in at most 5 iterations
# everywhere at the cap (measured on the same grid; never on a maximum);
# TT_NEWTON_ITERATIONS leaves room.  Those iterations are DETACHED from the
# gradient, and one final Newton step is attached: at a converged root its
# derivative is exactly the implicit-function one, -F_x/F'(theta), so the
# gradient is exact and costs one step, not the unrolled loop.
# ----------------------------------------------------------------------

TT_NEWTON_ITERATIONS = 12


def _tt_theta(ecc, omega, cosi, xp=pt):
    """True-anomaly offset of minimum projected separation from conjunction.

    See the block comment above for the equation, the cap and the solve.
    Backend-agnostic through ``xp=`` (numpy for seeds and tests); only the
    pytensor form detaches the Newton iterations.
    """
    sinw = xp.sin(omega)
    cosw = xp.cos(omega)
    a_coef = ecc * sinw
    c_safe = (1.0 + a_coef) / (1.0 + ecc)
    c2 = xp.minimum(cosi * cosi, c_safe * c_safe)
    s2 = 1.0 - c2
    b_coef = ecc * c2 * cosw

    def newton(theta):
        sin_t = xp.sin(theta)
        cos_t = xp.cos(theta)
        f = sin_t * (s2 * cos_t + a_coef) + b_coef * cos_t
        df = (
            s2 * (cos_t * cos_t - sin_t * sin_t)
            + a_coef * cos_t
            - b_coef * sin_t
        )
        return theta - f / df

    theta = 0.0 * ecc
    for _ in range(TT_NEWTON_ITERATIONS):
        theta = newton(theta)
    if xp is pt:
        from pytensor.gradient import disconnected_grad

        theta = disconnected_grad(theta)
    return newton(theta)


def tt_minus_tc(ecc, omega, cosi, period, xp=pt):
    """``T_T - T_C`` in days: the mean-anomaly difference between the
    minimum of projected separation and the conjunction, times ``P/2pi``,
    wrapped into ``(-P/2, P/2]``.  ``omega`` in radians.  The offset is
    geometric (target frame); it is applied to the observed ``tc`` as is,
    which neglects the light-travel difference across it, ``zdot * dt / c``
    (under a second for any shipped orbit).
    """
    theta = _tt_theta(ecc, omega, cosi, xp=xp)
    f_c = 0.5 * np.pi - omega
    dm = mean_anomaly_at_true_anomaly(
        ecc, f_c + theta, xp=xp
    ) - mean_anomaly_at_true_anomaly(ecc, f_c, xp=xp)
    dm = xp.arctan2(xp.sin(dm), xp.cos(dm))
    return dm * period / TWOPI


@register_physics
def calc_tc_from_tt(tt, ecc, omega, cosi, period):
    """``tc`` from a SAMPLED time of minimum projected separation (`fittt`).

    ``tc = tt - (T_T - T_C)``; the offset depends on (e, omega, i, P) only,
    so the map is a shift with unit Jacobian and the prior on ``tt`` is the
    prior ``tc`` had.  orbit.md, "Sampling the transit time (`fittt`)".
    """
    return tt - tt_minus_tc(ecc, omega, cosi, period)


@register_physics
def calc_tt(tc, ecc, omega, cosi, period):
    """The time of minimum projected separation, REPORTED where ``tc`` is
    sampled: ``tc + (T_T - T_C)``."""
    return tc + tt_minus_tc(ecc, omega, cosi, period)


# ----------------------------------------------------------------------
# The TRANSIT CHORD parameterization (Eastman 2024, arXiv:2309.14410).
#
# The other half of the pair whose eccentricity half is the V_c/V_e block
# above, and it exists for the same reason: a transit measures a DURATION,
#
#     T ~ (P / pi) (1 / a_R) * chord * (V_c/V_e) / sin i,
#
# so the chord -- the sky-projected path of the planet across the stellar
# disc, `sqrt((1 + p)^2 - b^2)` in units of R_* -- and V_c/V_e are the two
# coordinates the data actually constrain.  Sampling cos i instead spends the
# sampler's effort on a direction the duration only reaches through
# `b = kappa cos i`, whose scale factor kappa is itself a fitted quantity.
#
# The inversion is a square root rather than a quadratic, so unlike the
# eccentricity half there is no second branch and no mixture: chord >= 0 and
# b >= 0 give exactly one geometry, and the sign of cos i is not a root choice
# at all but the i <-> 180 - i convention the orbit already carries (i180).
# What IS shared is the shield discipline -- the radicand is floored inside
# the sqrt, at a STRICTLY POSITIVE floor (CHORD_RADICAND_FLOOR; flooring at
# 0.0 is what made a NaN not merely buildable but guaranteed, review 1.8.5),
# while the UNFLOORED radicand drives the soft bound in
# Orbit._add_chord_terms, because the floored one is flat over the whole
# non-transiting region and a flat penalty has no gradient.
# ----------------------------------------------------------------------


def chord_kappa(ar, ecc, esinw):
    """``b / cos i`` -- the scale factor of Winn 2010 eq 7.

    Written from the same three quantities `calc_b` uses, and deliberately
    not from `calc_b` itself: this is needed where cos i is what we are
    solving FOR, so it cannot be reached through a function that consumes it.
    The denominator is floored: `1 + e sin(omega)` vanishes only at e = 1 with
    omega = -90 deg, which MAX_ECC already excludes, but a NaN there would
    poison the gradient of every orbit sharing the vector.
    """
    return ar * (1.0 - pt.sqr(ecc)) / pt.maximum(1.0 + esinw, 1e-12)


def chord_radicand(chord, p):
    """``(1 + p)^2 - chord^2``, UNFLOORED: negative where no geometry exists.

    `b^2` in disguise.  Kept unfloored for the same reason
    `vcve_discriminant` is: this is what the soft bound must see, since the
    floored version is flat across the entire forbidden region.  A chord
    longer than the stellar diameter plus the planet is not a grazing transit
    or a miss -- it is no transit at all, and the barrier's job is to say so
    with a gradient rather than with a wall.
    """
    return pt.sqr(1.0 + p) - pt.sqr(chord)


@register_physics
def calc_cosi_from_chord(chord, p, ar, ecc, esinw, chord_sign):
    """cos i from the sampled chord (the shielded inverse of `calc_chord`).

    `b = sqrt((1 + p)^2 - chord^2)` and `cos i = b / kappa`.  The radicand is
    floored at `CHORD_RADICAND_FLOOR` -- the HARD shield -- so a chord past
    `1 + p` gives b = 1e-15 (a central transit, to fifteen digits) rather than
    NaN, and the soft bound supplies the restoring force.  Flooring the
    RADICAND and not the result is the house rule (calc_theta_E, calc_jitter,
    _vcve_quadratic -- which floored at 0.0 too until review 1.8.10), and the
    floor must be STRICTLY POSITIVE: `sqrt'(0)` is
    infinite, and `pt.maximum`'s zero gradient on the clamped side turns that
    into `0 * inf = NaN`.  This line floored at 0.0 until 2026-08-27 and did
    exactly that across ~46% of the chord's support -- see
    CHORD_RADICAND_FLOOR for the measured consequence (review 1.8.5).

    `chord_sign` is +1 or -1, injected per orbit by `Orbit.add_parameter`.
    The chord is even in cos i -- a transit at i and at 180 - i are the same
    transit -- so the parameterization cannot recover the sign, and it is not
    trying to: the sign is the orbit's existing `i180:` convention, which is
    what `cosi`'s own `lower` bound encodes when cos i is sampled.  Making it
    a context node rather than a sampled quantity is the point; it is a
    discrete label, and sampling it would be exactly the piecewise-constant
    coordinate the V_c/V_e half went out of its way to avoid.
    """
    b = pt.sqrt(pt.maximum(chord_radicand(chord, p), CHORD_RADICAND_FLOOR))
    return chord_sign * b / pt.maximum(chord_kappa(ar, ecc, esinw), 1e-12)


@register_physics
def calc_chord_from_cosi(cosi, p, ar, ecc, esinw):
    """The chord of the transit an orbit sampling cos i implies.

    The forward direction, used to REPORT the chord on an
    orbit that does not sample it, so both parameterizations produce the same
    table rows and a params file survives flipping `fitchord`.  `|cos i|`
    because the chord is even in it, and the radicand is floored for the same
    reason as above: a non-transiting geometry (b > 1 + p) reports chord ~ 0,
    which is what a reader should see, rather than NaN.  Floored positively
    like its inverse even though this is a reporting path: the two must not
    drift, and a reported Deterministic is one refactor away from a gradient.
    """
    b = chord_kappa(ar, ecc, esinw) * pt.abs(cosi)
    return pt.sqrt(
        pt.maximum(pt.sqr(1.0 + p) - pt.sqr(b), CHORD_RADICAND_FLOOR)
    )


def chord_log_jacobian(chord, p, ar, ecc, esinw):
    """``log|d(chord)/d(cos i)|`` at fixed everything else.  SUBTRACT this.

    Same contract, and the same trap, as `vcve_log_jacobian`: the function
    returns the honest derivative because that is what a finite difference can
    check, and the PRIOR correction is its negative.  The chord is the sampled
    coordinate and is uniform over its bounds, so the density it induces on
    the derived cos i is `p(cos i) = |d(chord)/d(cos i)|`; flattening that back
    to the isotropic uniform-in-cos-i prior -- which is what sampling cos i
    directly gives, and what this parameterization must not silently change --
    means ADDING `log|d(cos i)/d(chord)|`, i.e. subtracting this.

    With `chord^2 = (1 + p)^2 - kappa^2 cos^2 i`,

        d(chord)/d(cos i) = -kappa^2 |cos i| / chord = -kappa b / chord,

    so the log of its magnitude is `log kappa + log b - log chord`.  It
    diverges as chord -> 0 (a grazing transit, where a wide range of cos i maps
    into a vanishing range of chord) and vanishes at b -> 0 (a central
    transit).  Both are floored; the divergence is integrable, exactly as the
    V_c/V_e fold is, so the floor caps a real feature rather than hiding a
    wrong one.
    """
    kappa = chord_kappa(ar, ecc, esinw)
    b = pt.sqrt(pt.maximum(chord_radicand(chord, p), CHORD_RADICAND_FLOOR))
    return (
        pt.log(pt.maximum(kappa, 1e-12))
        + pt.log(pt.maximum(b, 1e-12))
        - pt.log(pt.maximum(chord, 1e-12))
    )


# ---- Rossiter-McLaughlin sqrt(vsini)cos/sin(lambda) reparameterization ----
# Mirror of calc_ecc / calc_omega for the secosw/sesinw pair.
@register_physics
def calc_vsini_from_sv(svcoslam, svsinlam):
    return pt.sqr(svcoslam) + pt.sqr(svsinlam)


@register_physics
def calc_lam_from_sv(svcoslam, svsinlam):
    """Spin-orbit angle from the sqrt(vsini) pair.

    At exactly 0 the angle is undefined and the convention is 0 (aligned) --
    and `svcoslam: 0, svsinlam: 0` is precisely how an aligned start is
    spelled, so this is the same case `calc_omega` has, and it is hardened
    the same way and for the same reason: biasing the x argument to
    `arctan2(0, 1) = 0` keeps the convention with ONE branch, leaving no
    unselected `arctan2(0, 0)` for `where`'s VJP to multiply by zero
    (see _circular_bias, review 1.8.2).
    """
    v_raw = pt.sqr(svcoslam) + pt.sqr(svsinlam)
    return pt.arctan2(svsinlam, svcoslam + _circular_bias(v_raw))


# An acceleration of 1 solRad/d^2 (gammadot's internal unit) divided by G, in
# jupiterMass/AU^2 (mc_over_r2_min's unit): ~16463.  Equivalently, 1 M_J at
# 1 AU pulls a star at 0.489 m/s/day.
_ACCEL_OVER_G = float(
    ((1.0 * _u.solRad / _u.d**2) / _const.G)
    .to(_u.jupiterMass / _u.AU**2)
    .value
)


@register_physics
def calc_mc_over_r2_min(gammadot):
    """LOWER bound on a Taylor orbit's companion mass over its squared
    separation, from the primary's radial acceleration (review 8.8.14).

    A companion of mass M_c at 3-D separation r pulls the primary with
    G M_c / r^2 (M_c << M_primary, else read M_c as the companion's share of
    the pull); the RVs see only its line-of-sight component, so

        M_c / r^2 >= |gammadot| / G.

    A BOUND, reported and never a potential: it is a consequence of the
    fitted slope, and a prior on a consequence double-counts the RVs.
    ``gammadot`` in solRad/d^2; returns jupiterMass/AU^2.
    """
    return pt.abs(gammadot) * _ACCEL_OVER_G


# A sky acceleration of 1 mas/yr^2 at a parallax of 1 mas, in solRad/d^2
# (gammadot's internal unit): 1 AU/yr^2.
_SKY_ACCEL_SOLRAD_D2 = float(
    (1.0 * _u.AU / _u.yr**2).to(_u.solRad / _u.d**2).value
)

# Floor on |A|^2 (solRad/d^2)^2: STRICTLY positive, so the square root never
# meets sqrt'(0) = inf at an all-zero start (CLAUDE.md, the where-trap rule).
_ACCEL_SQ_FLOOR = 1e-300


@register_physics
def calc_accel_total(gammadot, accel_ra, accel_dec, parallax):
    """|A|: the magnitude of a Taylor orbit's primary-group acceleration
    where the RVs AND the absolute astrometry both read it (review 8.8.14).

    gammadot is the line-of-sight component (solRad/d^2); accel_ra /
    accel_dec are the sky components, sampled angular (mas/yr^2), made
    physical by the anchor star's parallax (mas): mas/yr^2 / plx = AU/yr^2.
    One acceleration vector, so the three add in quadrature.  Returns
    solRad/d^2.  For a constant_jerk orbit it is |A| at the orbit's epoch.
    """
    sky = _SKY_ACCEL_SOLRAD_D2 / parallax
    a_sq = gammadot**2 + (accel_ra * sky) ** 2 + (accel_dec * sky) ** 2
    return pt.sqrt(pt.maximum(a_sq, _ACCEL_SQ_FLOOR))


@register_physics
def calc_mc_over_r2(accel_total):
    """M_c / r^2 = |A| / G: the companion mass over its squared 3-D
    separation, an EQUALITY where the whole acceleration vector is measured
    (RVs + absolute astrometry; the RV slope alone gives only
    ``calc_mc_over_r2_min``'s bound).  M_c << M_primary is assumed, as for
    the bound.  ``accel_total`` in solRad/d^2; returns jupiterMass/AU^2.
    Reported, never a potential."""
    return accel_total * _ACCEL_OVER_G
