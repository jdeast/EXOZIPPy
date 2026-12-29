"""The V_c/V_e eccentricity parameterization (Eastman 2024, arXiv:2309.14410).

A transit-only fit in sqrt(e)cos/sin(omega) recovers eccentricities that are
measurably wrong (the paper, over 330 simulated systems); sampling
``V_c/V_e = sqrt(1-e^2)/(1 + e sin omega)`` and the direction of omega recovers
them.  Two things the paper does not address are what most of this file is
about, because they are what a gradient sampler needs:

* the inversion is a QUADRATIC, and the paper selects a root with a discrete
  sign parameter -- piecewise constant, so no gradient, and a logp that jumps.
  Here the likelihood is MARGINALIZED over both roots.
* a combination with no real root is rejected outright there.  Here the
  discriminant is floored (the hard shield, so a NaN is unbuildable) and a soft
  bound supplies the restoring gradient.

The paper's other half -- the transit chord, which pairs with this one and
defaults on with it for a transit-only orbit -- is tests/test_chord.py.

The algebra is checked three ways -- against the forward relation, against the
quadratic itself, and against a finite difference -- because a factor of 2
dropped from the discriminant produced eccentricities that looked entirely
plausible and were wrong.
"""

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

from exozippy.components.orbit import physics
from exozippy.system import System

pytestmark = pytest.mark.slow

MAX_ECC = physics.MAX_ECC


def _f(node):
    return np.atleast_1d(np.asarray(node.eval(), dtype=float))


def vcve_forward(ecc, omega):
    """Paper eq 4, in numpy, as the reference the port must reproduce."""
    return np.sqrt(1.0 - ecc**2) / (1.0 + ecc * np.sin(omega))


# ---------------------------------------------------------------------------
# 1. The algebra
# ---------------------------------------------------------------------------

_GRID = [
    (e, w)
    for e in (0.0, 0.01, 0.1, 0.4, 0.7, 0.93)
    for w in np.linspace(-np.pi, np.pi, 9)
]


@pytest.mark.parametrize("ecc,omega", _GRID)
def test_the_inversion_round_trips_the_forward_relation(ecc, omega):
    """
    Given an (e, omega) pair,
    When V_c/V_e is computed from it and then inverted,
    Then one of the two roots is that eccentricity again.

    This is the test that catches a wrong discriminant: dropping the factor of
    2 in sqrt(B^2 - 4AC) = 2 sqrt(1 - x^2 cos^2 w) gives roots that are real,
    in range, and wrong -- as the first draft of calc_ecc_from_vcve was.
    """
    x = vcve_forward(ecc, omega)
    hi = _f(physics.calc_ecc_from_vcve(pt.as_tensor_variable(x), omega))[0]
    lo = _f(physics.calc_ecc_from_vcve_lo(pt.as_tensor_variable(x), omega))[0]

    assert hi == pytest.approx(ecc, abs=1e-9) or lo == pytest.approx(
        ecc, abs=1e-9
    ), f"neither root {hi}/{lo} recovers e={ecc} at omega={omega}"


@pytest.mark.parametrize("x,omega", [(0.5, 1.2), (0.9, -0.4), (1.15, 4.3)])
def test_both_roots_satisfy_the_quadratic(x, omega):
    """
    Given a V_c/V_e and omega with a real solution,
    When both roots are computed,
    Then each satisfies A e^2 + B e + C = 0 with the paper's coefficients.

    Independent of the round trip above: it checks the roots against the
    equation rather than against the function they were derived from.
    """
    s = np.sin(omega)
    a = 1.0 + x**2 * s**2
    b = 2.0 * x**2 * s
    c = x**2 - 1.0
    for root in (
        _f(physics.calc_ecc_from_vcve(pt.as_tensor_variable(x), omega))[0],
        _f(physics.calc_ecc_from_vcve_lo(pt.as_tensor_variable(x), omega))[0],
    ):
        if not (0.0 < root < MAX_ECC):
            continue  # clipped: it is not a solution and does not claim to be
        assert a * root**2 + b * root + c == pytest.approx(0.0, abs=1e-9)


def test_the_upper_root_is_the_physical_one_below_one():
    """
    Given V_c/V_e < 1, where the quadratic's roots have opposite signs,
    When both are computed,
    Then the UPPER one is the physical solution and the lower one is clipped.

    This is why the primary branch is the upper root: "prefer the lower
    eccentricity" (EXOFASTv2's choice among PHYSICAL roots) would pin the
    forward model at e = 0 across this whole region, with no gradient.
    """
    x, omega = 0.5, np.pi / 2
    hi = _f(physics.calc_ecc_from_vcve(pt.as_tensor_variable(x), omega))[0]
    lo = _f(physics.calc_ecc_from_vcve_lo(pt.as_tensor_variable(x), omega))[0]

    assert hi == pytest.approx(0.6, abs=1e-9)
    assert vcve_forward(hi, omega) == pytest.approx(x, abs=1e-9)
    assert lo == 0.0  # the unphysical -1.0, clipped


def test_the_jacobian_matches_a_finite_difference():
    """
    Given the analytic log|d(V_c/V_e)/de|,
    When it is compared to a numerical derivative of the forward relation,
    Then they agree.

    The Jacobian is what keeps the prior uniform in e rather than biased toward
    high eccentricity, so getting it wrong is a silent prior change -- exactly
    the class of error the codebase's other Jacobian notes warn about.  This
    pins its MAGNITUDE only; the direction it is applied in is a separate
    statement, and a separate test (see below), because no comparison against
    |dv/de| can distinguish removing the bias from doubling it.
    """
    for ecc, omega in ((0.3, 0.7), (0.6, -1.1), (0.05, 2.9)):
        h = 1e-7
        num = (vcve_forward(ecc + h, omega) - vcve_forward(ecc - h, omega)) / (
            2 * h
        )
        ana = np.exp(
            _f(physics.vcve_log_jacobian(pt.as_tensor_variable(ecc), omega))[0]
        )
        assert ana == pytest.approx(abs(num), rel=1e-5)


def test_subtracting_the_jacobian_flattens_the_implied_prior_on_e():
    """
    Given V_c/V_e drawn uniformly, as its logit-transformed bounds imply,
    When the derived eccentricities are weighted by exp(-log|d(V_c/V_e)/de|),
    Then their density is flat in e -- and it is NOT flat unweighted, nor with
      the opposite sign.

    The sign is the term.  Uniform in V_c/V_e induces p(e) ~ |d(V_c/V_e)/de|,
    which is the paper's "strongly biases e toward high eccentricities", so the
    correction is the RECIPROCAL of the derivative.  Adding the derivative
    instead doubles the bias, and the finite-difference test above passes either
    way -- so the direction has to be measured on the density itself, which is
    what this does.  Both wrong answers are asserted against, because "flat"
    alone would also pass for a weight that is accidentally constant.
    """
    omega = 1.0
    sinw, cosw = np.sin(omega), np.cos(omega)
    rng = np.random.default_rng(0)
    # The real-root region at this omega; beyond it the soft bound takes over.
    x = rng.uniform(0.0, 1.0 / abs(cosw), 400_000)
    ecc = _f(physics.calc_ecc_from_vcve(pt.as_tensor_variable(x), omega))
    keep = (ecc > 0.0) & (ecc < 0.9)
    ecc = ecc[keep]
    jac = np.exp(
        _f(physics.vcve_log_jacobian(pt.as_tensor_variable(ecc), omega))
    )

    bins = np.linspace(0.0, 0.9, 10)

    def spread(weights):
        h, _ = np.histogram(ecc, bins=bins, weights=weights)
        h = h / h.sum()
        return h.max() / h.min()

    assert spread(1.0 / jac) < 1.05  # flat to 5%
    assert spread(np.ones_like(ecc)) > 1.2  # unweighted: biased high
    assert spread(jac) > 1.5  # wrong sign: worse than unweighted


# ---------------------------------------------------------------------------
# 2. The shields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x,omega",
    [
        (1.9, 0.0),  # no real root at all: x^2 cos^2 w > 1
        (1.0, 0.0),  # exactly the degenerate double root
        (0.5, np.pi / 2),  # lower root unphysical
        (2.0, -np.pi / 2),  # e -> 1 territory
    ],
)
def test_both_roots_and_the_jacobian_stay_finite(x, omega):
    """
    Given V_c/V_e and omega combinations with no real root, a double root, or a
      root outside [0, 1),
    When the roots and the Jacobian are evaluated,
    Then every value is finite.

    "It must be impossible to draw a NaN likelihood" is the design requirement;
    the paper's answer -- reject -- is a wall with no gradient
    and a NaN in the JAX backward pass.
    """
    xt = pt.as_tensor_variable(x)
    hi = _f(physics.calc_ecc_from_vcve(xt, omega))[0]
    lo = _f(physics.calc_ecc_from_vcve_lo(xt, omega))[0]
    jac_hi = _f(physics.vcve_log_jacobian(pt.as_tensor_variable(hi), omega))[0]

    assert np.isfinite(hi) and 0.0 <= hi <= MAX_ECC
    assert np.isfinite(lo) and 0.0 <= lo <= MAX_ECC
    assert np.isfinite(jac_hi)


def test_the_discriminant_is_reported_unfloored_for_the_soft_bound():
    """
    Given a combination with no real root,
    When the discriminant helper is asked,
    Then it returns the NEGATIVE value, not the floored one.

    Same reason `ecc_from_sqrte` is unclipped: the floored quantity is flat
    across the whole forbidden region, and a flat penalty has no gradient for
    NUTS to follow back out.  The floor belongs inside the sqrt, where it stops
    a NaN; the soft bound needs the honest number.
    """
    value = _f(physics.vcve_discriminant(pt.as_tensor_variable(1.9), 0.0))[0]

    assert value < 0.0
    assert value == pytest.approx(1.0 - 1.9**2)


@pytest.mark.parametrize(
    "x,omega",
    [
        (1.5, 0.0),  # the measured case from review 1.8.10
        (1.9, 0.3),  # forbidden, sin w > 0: both roots clip to zero
        (1.2, -0.5),  # forbidden, sin w < 0: the roots meet at -B/2A > 0
        (1.0, 0.0),  # discriminant EXACTLY 0: the double root
        (0.9, 0.3),  # a real geometry, for contrast
        (1.3, -1.2),  # both roots physical
    ],
)
def test_both_roots_and_the_jacobian_keep_a_finite_gradient(x, omega):
    """
    Given V_c/V_e and omega anywhere in their bounds, including where no real
      root exists and exactly at the double root,
    When the GRADIENT of both roots and of the Jacobian w.r.t. (vcve, omega)
      is taken,
    Then every component is finite.

    Review 1.8.10, the sibling of the value test above -- which passed
    throughout, because the VALUES were finite: flooring the discriminant at
    exactly 0.0 left ``pt.maximum``'s zero gradient on the clamped side
    multiplying ``sqrt'(0) = inf``, so ``d e / d vcve`` and ``d e / d omega``
    were NaN wherever ``vcve > 1/|cos omega|``.  Both mixture branches share
    the root and one NaN poisons the whole gradient vector, so the
    ``vcve_real_root`` soft bound had nothing to push through -- the 1.8.5
    chord bug one function over.
    """
    v, w = pt.dscalar("vcve"), pt.dscalar("omega")
    outs = []
    for root in (physics.calc_ecc_from_vcve, physics.calc_ecc_from_vcve_lo):
        e = root(v, w)
        outs += pytensor.grad(e, [v, w])
        outs += pytensor.grad(physics.vcve_log_jacobian(e, w), [v, w])
    grads = pytensor.function([v, w], outs)(x, omega)

    assert np.all(np.isfinite(grads)), f"gradient at ({x}, {omega}): {grads}"


def test_the_discriminant_floor_is_positive_and_inert_where_roots_exist(
    monkeypatch,
):
    """
    Given the V_c/V_e discriminant's floor,
    When it is compared against zero, and real geometries are evaluated with
      it and with the old 0.0,
    Then it is strictly positive, and it moves no real root or Jacobian.

    Strictly positive is the fix (review 1.8.10); inert is what makes it safe
    -- a real (vcve, omega) must come out bit-for-bit what the 0.0 floor gave,
    so no baseline moves.  Pinned small as well: sqrt(floor) is the most a
    root can move in the forbidden region, and it must stay under the 1e-12
    log floors inside ``vcve_log_jacobian``.
    """
    assert physics.VCVE_DISCRIMINANT_FLOOR > 0.0
    assert physics.VCVE_DISCRIMINANT_FLOOR**0.5 < 1e-12

    grid = [(0.5, 1.2), (0.9, -0.4), (0.99, np.pi / 2), (1.3, -1.2)]

    def evaluate():
        out = []
        for x, omega in grid:
            xt = pt.as_tensor_variable(x)
            for root in (
                physics.calc_ecc_from_vcve,
                physics.calc_ecc_from_vcve_lo,
            ):
                e = root(xt, omega)
                out.append(_f(e)[0])
                out.append(_f(physics.vcve_log_jacobian(e, omega))[0])
        return out

    shipped = evaluate()
    monkeypatch.setattr(physics, "VCVE_DISCRIMINANT_FLOOR", 0.0)
    zero_floor = evaluate()

    assert shipped == zero_floor


@pytest.mark.parametrize(
    "fn", [physics.calc_secosw_from_ecc, physics.calc_sesinw_from_ecc]
)
def test_the_reported_sqrt_e_pair_has_a_finite_gradient_at_a_clipped_root(fn):
    """
    Given a V_c/V_e orbit whose root clips to exactly zero,
    When the REPORTED secosw / sesinw is differentiated w.r.t. (vcve, omega),
    Then the gradient is finite.

    Review 1.8.10's rider: these took ``sqrt(max(e, 0.0))``, and a late-built
    element takes a user ``{mu, sigma}``, so a prior on secosw put
    ``0 * sqrt'(0) = NaN`` into the logp gradient.  They now share
    ``ECC_FLOOR`` with every other ``sqrt(e)``.
    """
    v, w = pt.dscalar("vcve"), pt.dscalar("omega")
    reported = fn(physics.calc_ecc_from_vcve(v, w), w)
    # 1 < V_c/V_e < 1/|cos omega| with sin omega > 0: a real discriminant
    # (0.70) and BOTH roots negative, so the upper one clips to zero.  (The
    # forbidden region no longer clips there: its roots are the mirror pair,
    # review 1.8.14.)
    value, *grads = pytensor.function(
        [v, w], [reported, *pytensor.grad(reported, [v, w])]
    )(1.5, 1.2)

    assert abs(value) < 1e-14  # still a circular orbit to working precision
    assert np.all(np.isfinite(grads)), grads


def test_tp_from_ecc_agrees_with_the_sqrt_e_form_up_to_a_period():
    """
    Given the same orbit expressed both ways,
    When the time of periastron is computed from (e, omega) and from the
      sqrt(e) pair,
    Then they agree modulo one period.

    The (e, omega) form exists because a V_c/V_e orbit REPORTS the sqrt(e) pair
    and so cannot consume it; it must be the same quantity.  The two differ by a
    whole revolution in E0 where sin(f/2) < 0, which every consumer is exactly
    invariant to (tp enters only as n(t - tp) mod 2 pi).
    """
    n = 2 * np.pi / 3.5
    for ecc, omega in ((0.3, 0.7), (0.6, -2.0), (0.02, 1.9)):
        se = np.sqrt(ecc)
        a = _f(
            physics.calc_tp(
                pt.as_tensor_variable(ecc),
                se * np.sin(omega),
                se * np.cos(omega),
                2460000.0,
                n,
            )
        )[0]
        b = _f(
            physics.calc_tp_from_ecc(
                pt.as_tensor_variable(ecc), omega, 2460000.0, n
            )
        )[0]
        period = 2 * np.pi / n
        assert (a - b) % period == pytest.approx(0.0, abs=1e-6) or (
            b - a
        ) % period == pytest.approx(0.0, abs=1e-6)


def test_tp_from_ecc_is_finite_at_exactly_zero_eccentricity():
    """
    Given a circular orbit,
    When the time of periastron is computed both ways,
    Then the (e, omega) form is finite where the sqrt(e) form is not.

    Review 1.8.2: `calc_tp`'s arctan2(sqrt(e) - sesinw, secosw) is arctan2(0, 0)
    at e = 0 and its sqrt(e) has an infinite derivative there.  The mixture made
    that reachable systematically -- an unphysical branch clips to exactly zero
    -- so the V_c/V_e path uses a form with no sqrt(e) at all.
    """
    n = 2 * np.pi / 3.5
    value = _f(
        physics.calc_tp_from_ecc(pt.as_tensor_variable(0.0), 1.9, 2460000.0, n)
    )[0]

    assert np.isfinite(value)


# ---------------------------------------------------------------------------
# 3. The branch mixture
# ---------------------------------------------------------------------------


def test_the_mixture_is_exactly_a_two_branch_marginalization():
    """
    Given a toy model whose two-branch likelihood is computable in closed form,
    When the branch mixture is added,
    Then the model's logp is exactly logaddexp of the two branches' terms.

    The mechanism substitutes the branch node into the RV-level term sum and
    cancels the as-built copy, which is exact but not obviously so -- so it is
    measured against arithmetic rather than argued.
    """
    import scipy.stats as st

    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model() as model:
        x = pm.Normal("x")
        d = pm.Deterministic("d", x * 2.0)
        pm.Normal("y", mu=d, sigma=1.0, observed=np.array([1.0, 2.0]))
        pm.Potential("prior_on_d", -0.5 * pt.sqr(d))
        system.register_branch_alternative("toy", {d: d + 10.0})
        assert system._add_branch_mixtures(model) == 2

    got = float(np.asarray(model.compile_logp()({"x": 0.5})))

    def branch(dv):
        return st.norm.logpdf([1.0, 2.0], dv, 1).sum() - 0.5 * dv**2

    expected = st.norm.logpdf(0.5) + np.logaddexp(
        branch(1.0) + np.log(0.5), branch(11.0) + np.log(0.5)
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_no_declared_branch_leaves_the_model_untouched():
    """
    Given a model with no branch alternatives,
    When the mixture pass runs,
    Then it adds nothing.

    The pass runs on every build, so "no branches" must cost nothing -- this is
    what keeps every sqrt(e)cos/sin fit bit-identical.
    """
    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model() as model:
        pm.Normal("x")
        before = float(np.asarray(model.compile_logp()({"x": 0.25})))
        assert system._add_branch_mixtures(model) == 0

    assert float(np.asarray(model.compile_logp()({"x": 0.25}))) == before
    assert [p.name for p in model.potentials] == []


def test_two_branches_on_one_node_cover_all_four_combinations():
    """
    Given two branches that each replace ONE ELEMENT of the same vector node,
    When the mixture is added,
    Then all 2^2 combinations appear, including the one with both applied.

    This is the two-V_c/V_e-orbit case: two orbits are two elements of one `ecc`
    vector, so both branches name the same node.  Merging their replacements
    into one dict -- the obvious implementation, and the first one here -- keeps
    whichever was declared last, so the both-branches combination silently
    duplicates a single-branch one and the mixture covers 3 of 4.  The offsets
    below are deliberately small: with a far-away branch the logsumexp is
    dominated by one term and a missing combination is invisible to 1e-14.
    """
    import scipy.stats as st

    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model() as model:
        x = pm.Normal("x", shape=2)
        d = pm.Deterministic("d", x * 1.0)
        pm.Normal("y", mu=pt.sum(d), sigma=1.0, observed=np.array([0.0]))
        system.register_branch_alternative(
            "e0", {d: pt.set_subtensor(d[0], d[0] + 0.7)}
        )
        system.register_branch_alternative(
            "e1", {d: pt.set_subtensor(d[1], d[1] - 1.3)}
        )
        assert system._add_branch_mixtures(model) == 4

    got = float(np.asarray(model.compile_logp()({"x": np.array([1.0, 2.0])})))

    def branch(d0, d1):
        return st.norm.logpdf(0.0, d0 + d1, 1.0)

    log_w = 2 * np.log(0.5)
    expected = st.norm.logpdf([1.0, 2.0]).sum() + np.logaddexp.reduce(
        [
            branch(1.0, 2.0) + log_w,
            branch(1.7, 2.0) + log_w,
            branch(1.0, 0.7) + log_w,
            branch(1.7, 0.7) + log_w,
        ]
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_a_branch_that_cannot_compose_with_another_raises():
    """
    Given two branches replacing the same node, the second from scratch,
    When it is declared,
    Then it raises and says a replacement must read the node it replaces.

    Composing branches works by substituting one after the other, which only
    reaches both when each replacement is written relative to its node.  A
    from-scratch replacement would silently win or lose depending on
    declaration order -- the exact bug above, wearing a different hat.
    """
    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model():
        x = pm.Normal("x", shape=2)
        d = pm.Deterministic("d", x * 1.0)
        system.register_branch_alternative("ok", {d: d + 1.0})

        with pytest.raises(ValueError, match="relative to the node"):
            system.register_branch_alternative("bad", {d: pt.zeros(2)})


def test_a_replaced_node_no_term_reads_is_the_identity():
    """
    Given a branch replacing two nodes, one of which no logp term reads,
    When the mixture is added,
    Then it builds, and the logp is the marginalization over the node that
      IS read -- the unread one changes nothing.

    That is a prior-only V_c/V_e orbit (review 2.8.15): it replaces its
    clipped `ecc`, which only a likelihood reads, alongside nodes its own
    prior potentials read.  graph_replace refuses an unused key, so this was
    unbuildable ("Some replacements were not used: {orbit.ecc: ...}").
    """
    import scipy.stats as st

    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model() as model:
        x = pm.Normal("x")
        read = pm.Deterministic("read", x * 2.0)
        unread = pm.Deterministic("unread", x * 3.0)
        pm.Potential("prior_on_read", -0.5 * pt.sqr(read))
        system.register_branch_alternative(
            "toy", {read: read + 1.0, unread: unread - 4.0}
        )
        assert system._add_branch_mixtures(model) == 2

    got = float(np.asarray(model.compile_logp()({"x": 0.5})))
    expected = st.norm.logpdf(0.5) + np.logaddexp(
        -0.5 * 1.0**2 + np.log(0.5), -0.5 * 2.0**2 + np.log(0.5)
    )
    assert got == pytest.approx(expected, rel=1e-12)


def test_a_branch_no_term_reads_at_all_raises():
    """
    Given a branch NONE of whose replaced nodes any logp term reads,
    When the mixture is added,
    Then it raises naming the branch.

    Dropping an unread node is the identity, so a branch with nothing left
    would add combinations identical to their complements -- a silent no-op
    hiding a component that declared its branch against the wrong nodes.
    """
    system = System.__new__(System)
    system._branch_alternatives = []

    with pm.Model() as model:
        x = pm.Normal("x")
        unread = pm.Deterministic("unread", x * 3.0)
        pm.Potential("prior_on_x", -0.5 * pt.sqr(x))
        system.register_branch_alternative("dangling", {unread: unread + 1.0})
        with pytest.raises(ValueError, match="'dangling'.*cannot change"):
            system._add_branch_mixtures(model)


def test_a_replaced_node_from_another_model_raises():
    """
    Given a branch replacing a node built in a DIFFERENT model (a stale node
      from a previous build, 3.14.12) beside one this model reads,
    When the mixture is added,
    Then it raises naming the node, rather than dropping it as unread.

    An unread node of THIS model is legal (the test above); one that does not
    descend from this model's free variables is a bookkeeping bug whose
    substitution would silently reach nothing.
    """
    with pm.Model():
        stale = pm.Deterministic("stale", pm.Normal("old") * 1.0)

    system = System.__new__(System)
    system._branch_alternatives = []
    with pm.Model() as model:
        x = pm.Normal("x")
        read = pm.Deterministic("read", x * 2.0)
        pm.Potential("prior_on_read", -0.5 * pt.sqr(read))
        system.register_branch_alternative(
            "mixed", {read: read + 1.0, stale: stale + 1.0}
        )
        with pytest.raises(ValueError, match="'stale'.*free variable"):
            system._add_branch_mixtures(model)


# ---------------------------------------------------------------------------
# 4. End to end
# ---------------------------------------------------------------------------


def _transit_config(lc, fitvcve, extra_orbit=None):
    orbit = {"name": "b"}
    if fitvcve is not None:
        orbit["fitvcve"] = fitvcve
    orbit.update(extra_orbit or {})
    return {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [orbit],
        "band": [{"name": "TESS", "filter": "TESS"}],
        "transit": [{"name": "inst0", "file": lc, "band": "TESS"}],
    }


_TRANSIT_PARAMS = {
    "star.0.radius": {"initval": 1.61, "sigma": 0.05},
    "star.0.mass": {"initval": 1.204, "sigma": 0.05},
    "star.0.teff": {"initval": 6207, "sigma": 100},
    "star.0.feh": {"initval": -0.116, "sigma": 0.08},
    "orbit.0.period": {"initval": 2.99},
    "orbit.0.tc": {"initval": 2459634.3},
    "orbit.0.cosi": {"initval": 0.05},
    "planet.0.radius": {"initval": 1.7},
    # The start these tests were measured at: e ~ 2e-4 at omega = 45 deg.
    # Under the old engine it came from the sqrt(e) DEFAULTS (vcve carried
    # rank 5 and absorbed them); under the KS rule (review 3.14.22) the
    # sampled vcve's own default seeds instead, so the start is stated here,
    # as a value on the REPORTED sqrt(e) pair that vcve is back-solved from.
    "orbit.0.secosw": {"initval": 0.01},
    "orbit.0.sesinw": {"initval": 0.01},
}


@pytest.fixture(scope="module")
def transit_lc(tmp_path_factory):
    path = tmp_path_factory.mktemp("vcve") / "lc.dat"
    rng = np.random.default_rng(11)
    t = np.linspace(2459634.1, 2459634.5, 150)
    np.savetxt(
        path,
        np.column_stack(
            [t, 1.0 + rng.normal(0.0, 1e-3, t.size), np.full(t.size, 1e-3)]
        ),
    )
    return str(path)


@pytest.fixture(scope="module")
def vcve_transit_fit(transit_lc):
    """One built `fitvcve` transit model, shared by the tests that read it.

    Module-scoped because building it and compiling its logp is the expensive
    part of this file, and the three tests below ask different questions of the
    SAME model -- rebuilding it per test bought nothing and made this file the
    slowest in the suite.  Nothing here mutates the model.
    """
    system = System(
        _transit_config(transit_lc, True), user_params=dict(_TRANSIT_PARAMS)
    )
    system.prepare()
    model = system.build_model()
    return system, model, system.get_raw_start(model)


def test_a_vcve_orbit_samples_the_new_coordinates_and_reports_the_old(
    vcve_transit_fit,
):
    """
    Given a transit fit with fitvcve: true,
    When the model is built,
    Then V_c/V_e and the direction of the ellipse angle vcvephi are sampled,
      ecc/omega are derived from them, the sqrt(e) pair is REPORTED, and the
      logp is finite at the start.

    The gradient is not compiled here: the numpyro leg below samples THIS
    model, which checks the JAX gradient through exactly these graphs.
    """
    system, model, start = vcve_transit_fit

    raw = {v.name for v in model.free_RVs}
    assert {
        "orbit.vcve_raw",
        "orbit.xvcvephi_raw",
        "orbit.yvcvephi_raw",
    } <= raw
    assert not {"orbit.secosw_raw", "orbit.sesinw_raw"} & raw
    assert not {"orbit.xomega_raw", "orbit.yomega_raw"} & raw
    assert system.orbit.secosw.is_reported.tolist() == [True]
    assert system.orbit.sesinw.is_reported.tolist() == [True]
    assert system.orbit.ecc.is_derived.tolist() == [True]

    # One prior term, and none of the old root machinery: the ellipse
    # coordinate covers the plane one-to-one, so there is no second root to
    # marginalize and no region without a root to wall off (review 2.3.40).
    names = {p.name for p in model.potentials}
    assert "orbit.vcve_jacobian" in names
    assert (
        not {
            "orbit.vcve_real_root",
            "orbit.vcve_root_exists",
            "branch_mixture",
        }
        & names
    )
    assert not system._branch_alternatives

    assert np.isfinite(model.compile_logp()(start))


@pytest.fixture(scope="module")
def rv_data(tmp_path_factory):
    """A small RV file.

    The two-orbit tests below deliberately do NOT use the transit light curve:
    the mixture replicates the WHOLE likelihood per root combination, so a
    two-V_c/V_e-orbit model compiles four copies of it, and four copies of a
    transit model (limb darkening, the exoplanet-core ops) cost minutes -- for a
    claim about element ROLES and BRANCH COUNT that no part of the transit
    forward model participates in.  An RV likelihood makes the same statement
    for a fraction of the compile.
    """
    path = tmp_path_factory.mktemp("vcve") / "rv.dat"
    rng = np.random.default_rng(7)
    t = np.linspace(2459600.0, 2459660.0, 40)
    np.savetxt(
        path,
        np.column_stack(
            [t, rng.normal(0.0, 10.0, t.size), np.full(t.size, 10.0)]
        ),
    )
    return str(path)


def _two_orbit_config(rv, fitvcve):
    """Two planets on two orbits of one star, `fitvcve` per orbit."""
    return {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}, {"name": "c"}],
        "orbit": [
            {
                "name": "b",
                "primary": ["A"],
                "companion": ["b"],
                "fitvcve": fitvcve[0],
            },
            {
                "name": "c",
                "primary": ["A"],
                "companion": ["c"],
                "fitvcve": fitvcve[1],
            },
        ],
        "rvinstrument": [{"name": "inst0", "file": rv}],
    }


_TWO_ORBIT_PARAMS = {
    "star.0.radius": {"initval": 1.61, "sigma": 0.05},
    "star.0.mass": {"initval": 1.204, "sigma": 0.05},
    "star.0.teff": {"initval": 6207, "sigma": 100},
    "star.0.feh": {"initval": -0.116, "sigma": 0.08},
    "orbit.0.period": {"initval": 2.99},
    "orbit.0.tc": {"initval": 2459634.3},
    "orbit.0.cosi": {"initval": 0.05},
    "orbit.1.period": {"initval": 7.5},
    "orbit.1.tc": {"initval": 2459634.4},
    "orbit.1.cosi": {"initval": 0.03},
    "planet.0.radius": {"initval": 1.7},
    "planet.1.radius": {"initval": 1.1},
}


@pytest.mark.parametrize(
    "modes,evaluate", [([True, False], True), ([True, True], False)]
)
def test_each_vcve_orbit_follows_its_own_switch(rv_data, modes, evaluate):
    """
    Given a two-orbit system with one or both orbits in V_c/V_e mode,
    When the model is built,
    Then each orbit's element roles follow its own switch, no branch is
      declared, and the mixed model's logp and gradient are finite at the
      start.

    The mixed case is the per-element-roles claim in its real setting: one
    orbit samples the sqrt(e) pair while the other reports it, from one
    manifest and one vector.  That one is evaluated; the both-vcve case only
    has to build.
    """
    system = System(
        _two_orbit_config(rv_data, modes),
        user_params=dict(_TWO_ORBIT_PARAMS),
    )
    system.prepare()
    model = system.build_model()

    assert system.orbit.secosw.is_reported.tolist() == modes
    assert system.orbit.ecc.is_derived.tolist() == [True, True]
    assert system.orbit.vcve.is_sampled.tolist() == modes
    assert system.orbit.xvcvephi.is_sampled.tolist() == modes
    assert not system._branch_alternatives
    assert "branch_mixture" not in {p.name for p in model.potentials}

    if evaluate:
        start = system.get_raw_start(model)
        assert np.isfinite(model.compile_logp()(start))
        assert np.all(np.isfinite(model.compile_dlogp()(start)))


def test_the_reported_pair_matches_the_derived_eccentricity(vcve_transit_fit):
    """
    Given a V_c/V_e orbit,
    When the reported sqrt(e)cos/sin pair is evaluated at the start,
    Then it equals sqrt(e) cos/sin(omega) of the derived (e, omega).

    The point of reporting them: the two parameterizations produce the same
    table rows, so a reader can compare fits and a params file can be carried
    across the switch.
    """
    system, model, start = vcve_transit_fit

    fn = model.compile_fn(
        model.replace_rvs_by_values(
            [
                system.orbit.ecc.value,
                system.orbit.omega.value,
                system.orbit.secosw.value,
                system.orbit.sesinw.value,
            ]
        ),
        inputs=model.value_vars,
        point_fn=True,
        on_unused_input="ignore",
    )
    ecc, omega, secosw, sesinw = (
        float(np.atleast_1d(v)[0]) for v in fn(start)
    )

    assert secosw == pytest.approx(np.sqrt(ecc) * np.cos(omega), abs=1e-9)
    assert sesinw == pytest.approx(np.sqrt(ecc) * np.sin(omega), abs=1e-9)


def _ellipse_from_e_omega(ecc, omega):
    """(V_c/V_e, phi) of an (e, omega), in numpy: the reference for the port.

    The V_c/V_e level set through (x, y) = e (cos w, sin w) is the ellipse
    x = cos(phi) / sqrt(1 + v^2), y = (sin(phi) - v^2) / (1 + v^2).
    """
    v = vcve_forward(ecc, omega)
    x, y = ecc * np.cos(omega), ecc * np.sin(omega)
    phi = np.arctan2(y * (1.0 + v**2) + v**2, x * np.sqrt(1.0 + v**2))
    return v, phi


def test_the_jacobian_potential_is_the_ellipse_prior(vcve_transit_fit):
    """
    Given a built V_c/V_e model,
    When the prior potential and the derived (e, omega) are evaluated at the
      start,
    Then (e, omega) are the ellipse map of the sampled (V_c/V_e, phi), and the
      potential is log v + 2 log(1 + sin phi) - 2.5 log(1 + v^2) - log e,
      written here in numpy independently of physics.py.

    The flatness test below pins that this density is the right one; this pins
    the CALL SITE against it, since a stray sign there would leave the physics
    correct and the fit's prior squared.
    """
    system, model, start = vcve_transit_fit

    (potential,) = [
        p for p in model.potentials if p.name == "orbit.vcve_jacobian"
    ]
    orb = system.orbit
    fn = model.compile_fn(
        model.replace_rvs_by_values(
            [
                potential,
                orb.vcve.value,
                orb.vcvephi.value,
                orb.ecc.value,
                orb.omega.value,
            ]
        ),
        inputs=model.value_vars,
        point_fn=True,
        on_unused_input="ignore",
    )
    term, v, phi, ecc, omega = (float(np.atleast_1d(z)[0]) for z in fn(start))

    x = np.cos(phi) / np.sqrt(1.0 + v**2)
    y = (np.sin(phi) - v**2) / (1.0 + v**2)
    assert ecc == pytest.approx(np.hypot(x, y), rel=1e-10)
    assert omega == pytest.approx(np.arctan2(y, x), abs=1e-10)
    expected = (
        np.log(v)
        + 2.0 * np.log(1.0 + np.sin(phi))
        - 2.5 * np.log1p(v**2)
        - np.log(ecc)
    )
    assert term == pytest.approx(expected, abs=1e-10)


def _compiled_vcve_prior(system, model):
    """The model's own V_c/V_e prior terms as f(v[], phi[]).

    The two potentials that shape the implied prior on (e, omega) -- the
    ellipse Jacobian and the collision bound -- read from the BUILT model
    with the sampled (V_c/V_e, phi) replaced by inputs and everything else
    held at the raw start.  Returns per point (lp, e, omega).
    """
    from pytensor.graph.replace import graph_replace, vectorize_graph

    terms = {"orbit.vcve_jacobian", "orbit.e_collision_bound"}
    pots = [p for p in model.potentials if p.name in terms]
    assert {p.name for p in pots} == terms
    orb = system.orbit
    lp = pt.add(*[pt.sum(p) for p in pots])
    v_in, w_in = pt.dvector("v_in"), pt.dvector("phi_in")
    outs = graph_replace(
        [lp, orb.ecc.value[0], orb.omega.value[0]],
        {orb.vcve.value: v_in, orb.vcvephi.value: w_in},
    )
    outs = model.replace_rvs_by_values(outs)
    start = system.get_raw_start(model)
    outs = graph_replace(
        outs,
        {
            v: pt.constant(np.asarray(start[v.name], dtype=v.dtype))
            for v in model.value_vars
        },
        strict=False,
    )
    vb, wb = pt.dmatrix("vb"), pt.dmatrix("wb")
    fn = pytensor.function(
        [vb, wb],
        vectorize_graph(outs, {v_in: vb, w_in: wb}),
        on_unused_input="ignore",
    )

    def f(v, phi):
        v = np.asarray(v, dtype=float).reshape(-1, 1)
        phi = np.asarray(phi, dtype=float).reshape(-1, 1)
        return [np.asarray(o, dtype=float).ravel() for o in fn(v, phi)]

    return f


def _assert_flat_in_e_and_omega(f):
    """The implied density in (e, omega) is constant, pointwise.

    V_c/V_e and phi are sampled uniformly, so the density the model implies
    on (e, omega) is exp(lp) |d(v, phi)/d(e, omega)|.  The Jacobian is taken
    by central finite differences of the numpy map above -- independent of
    the closed form the model uses -- over a grid of e up to 0.5 (below
    every collision bound here) and omega all the way round, including the
    fold directions omega ~ -90 deg that froze NUTS in the old coordinate.
    Pointwise flatness is stronger than the histogram test it replaces: no
    bin can hide a spike, and there is no second root or rootless region
    whose mass has to be accounted for.
    """
    e = np.linspace(0.02, 0.5, 25)
    w = np.linspace(-np.pi, np.pi, 72, endpoint=False) + 0.01
    E, W = (z.ravel() for z in np.meshgrid(e, w))
    h = 1e-6
    dv_de, dphi_de = (
        (a - b) / (2 * h)
        for a, b in zip(
            _ellipse_from_e_omega(E + h, W), _ellipse_from_e_omega(E - h, W)
        )
    )
    dv_dw, dphi_dw = (
        (a - b) / (2 * h)
        for a, b in zip(
            _ellipse_from_e_omega(E, W + h), _ellipse_from_e_omega(E, W - h)
        )
    )
    log_jac = np.log(np.abs(dv_de * dphi_dw - dv_dw * dphi_de))

    v, phi = _ellipse_from_e_omega(E, W)
    lp, e_model, w_model = f(v, phi)
    np.testing.assert_allclose(e_model, E, rtol=1e-8)
    np.testing.assert_allclose(
        np.angle(np.exp(1j * (w_model - W))), 0.0, atol=1e-8
    )
    log_density = lp + log_jac
    assert np.ptp(log_density) < 1e-4, np.ptp(log_density)


def test_the_implied_prior_is_flat_in_e_and_omega(vcve_transit_fit):
    """
    Given a built V_c/V_e model,
    When its compiled prior terms (the ellipse Jacobian and the collision
      bound) are mapped back to (e, omega),
    Then the implied prior is flat in e and uniform in omega -- the
      reparameterization's whole purpose (Eastman 2024).
    """
    system, model, _start = vcve_transit_fit
    _assert_flat_in_e_and_omega(_compiled_vcve_prior(system, model))


@pytest.fixture(scope="module")
def vcve_prior_only_fit():
    """A V_c/V_e orbit with NO data: star, planet, orbit, nothing observed."""
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "fitvcve": True, "fitchord": False}],
    }
    params = {
        "star.A.logmass": {"initval": 0.0, "sigma": 0},
        "star.A.radius": {"initval": 1.0, "sigma": 0},
        "orbit.b.logP": {"initval": 0.5},
    }
    system = System(config, user_params=params)
    system.prepare()
    model = system.build_model()
    return system, model


def test_a_prior_only_vcve_orbit_implies_the_flat_prior(vcve_prior_only_fit):
    """
    Given a fitvcve orbit with no data,
    When the model is built and its prior terms are mapped back to (e, omega),
    Then it builds, its logp is finite at the start, and the implied prior is
      flat in e and uniform in omega -- the same prior the data-bearing model
      carries.

    Review 2.8.15: the old root mixture made a prior-only orbit unbuildable,
    and sampling one is how an implied prior is checked.
    """
    system, model = vcve_prior_only_fit
    start = system.get_raw_start(model)
    assert np.isfinite(model.compile_logp()(start))
    _assert_flat_in_e_and_omega(_compiled_vcve_prior(system, model))


@pytest.mark.parametrize(
    "x,omega",
    [(0.5, 1.2), (0.9, -0.4), (0.99, np.pi / 2), (1.3, -1.2), (1.05, -0.3)],
)
def test_the_branch_jacobian_is_the_e_form_wherever_a_root_exists(
    x, omega, monkeypatch
):
    """
    Given a geometry where a branch has a real root in [0, MAX_ECC),
    When the discriminant-form Jacobian is compared to the (e, omega) form at
      that root,
    Then they agree to working precision with the fold softening off, and to
      its stated eps^2 / 2u^2 with it on.

    The model applies `vcve_branch_log_jacobian` (review 1.8.14); the
    finite-difference and flatness tests above pin `vcve_log_jacobian`.  This
    is the bridge: the rewrite changes nothing where the old form was right,
    and the softening is as small as it claims away from the fold.
    """
    xt = pt.as_tensor_variable(x)
    eps = physics.VCVE_FOLD_SOFTENING
    for upper, root in (
        (True, physics.calc_ecc_from_vcve),
        (False, physics.calc_ecc_from_vcve_lo),
    ):
        e = _f(root(xt, omega))[0]
        if not 0.0 < e < MAX_ECC:
            continue
        u = e + np.sin(omega)
        old = _f(physics.vcve_log_jacobian(pt.as_tensor_variable(e), omega))
        soft = _f(physics.vcve_branch_log_jacobian(xt, omega, upper=upper))
        assert soft[0] == pytest.approx(old[0], abs=0.6 * eps**2 / u**2)
        monkeypatch.setattr(physics, "VCVE_FOLD_SOFTENING", 0.0)
        exact = _f(physics.vcve_branch_log_jacobian(xt, omega, upper=upper))
        monkeypatch.setattr(physics, "VCVE_FOLD_SOFTENING", eps)
        assert exact[0] == pytest.approx(old[0], abs=1e-12)


def test_the_fold_softening_conserves_mass():
    """
    Given the fold softening's factor on the e-density,
      f(u) = |u| (u^2 + 2 eps^2) / (u^2 + eps^2)^(3/2),  u = e + sin omega,
    When it is integrated against the exact density (f = 1),
    Then it removes no mass: the dip at the fold is paid back by the shoulder
      within a few eps, so the e and omega marginals stay unbiased.

    The integral is done on the closed form; that the function really uses it
    is pinned on the fold itself, where the form is log(eps) - log 2 plus the
    two smooth factors.
    """
    eps = physics.VCVE_FOLD_SOFTENING
    u = np.linspace(-200 * eps, 200 * eps, 400_001)
    u = u[u != 0.0]
    # The expression the function uses in place of log|u|.
    log_fold = 1.5 * np.log(u**2 + eps**2) - np.log(u**2 + 2 * eps**2)
    f = np.abs(u) / np.exp(log_fold)
    du = u[1] - u[0]
    deficit = np.sum(1.0 - f) * du
    # The +/-200 eps window truncates a 1 - f ~ eps^2 / 2u^2 tail worth
    # eps / 200; a plain sqrt(u^2 + eps^2) would lose 2 eps.
    assert abs(deficit) < 1e-2 * eps
    assert f.max() < 1.1
    # ...and the function really uses that expression: on the fold it equals
    # log(eps) - log 2 plus the two smooth factors.
    w = -0.3
    x_fold = 1.0 / np.cos(w)
    jac = _f(
        physics.vcve_branch_log_jacobian(pt.as_tensor_variable(x_fold), w)
    )
    e = -np.sin(w)
    smooth = -0.5 * np.log(1 - e**2) - 2 * np.log(1 + e * np.sin(w))
    assert jac[0] == pytest.approx(
        np.log(eps) - np.log(2.0) + smooth, abs=1e-6
    )


@pytest.mark.parametrize(
    "x,omega",
    [
        (1.0 / np.cos(-0.3) * (1 + 1e-9), -0.3),  # just past the fold
        (1.0 / np.cos(-0.3), -0.3),  # on it
        (1.9, 0.3),  # forbidden, sin w > 0
        (1.5, 1e-10),  # forbidden, omega ~ 0
        (0.99, 1e-10),  # negative lower root, omega ~ 0
        (1.0, 0.0),  # the double root
    ],
)
def test_the_branch_jacobian_is_finite_with_a_finite_gradient(x, omega):
    """
    Given geometries on, near and past the fold, and negative roots at
      omega ~ 0 -- the two places review 1.8.14's spikes lived,
    When both branches' Jacobians are evaluated and differentiated,
    Then values and gradients are finite, and no value reaches the 1e-12 log
      floor's ~27-nat cap that the old form hit there.
    """
    v, w = pt.dscalar("vcve"), pt.dscalar("omega")
    outs = []
    for upper in (True, False):
        jac = physics.vcve_branch_log_jacobian(v, w, upper=upper)
        outs += [jac, *pytensor.grad(jac, [v, w])]
    vals = pytensor.function([v, w], outs)(x, omega)

    assert np.all(np.isfinite(vals)), vals
    # -jac is the reward; the old form reached +27.6 at these points.
    if not (x == 1.0 / np.cos(-0.3) or (x, omega) == (1.0, 0.0)):
        assert min(vals[0], vals[3]) > -20.0, vals


def test_the_mirror_continuation_is_bit_identical_where_roots_exist(
    monkeypatch,
):
    """
    Given real geometries,
    When the roots are computed with sqrt(|d|) (the mirror continuation,
      review 1.8.14) and with the plain floored sqrt(d),
    Then they are bit-identical -- the change is confined to d < 0.
    """
    grid = [(0.5, 1.2), (0.9, -0.4), (0.99, np.pi / 2), (1.3, -1.2)]

    def evaluate():
        return [
            _f(root(pt.as_tensor_variable(x), w))[0]
            for x, w in grid
            for root in (
                physics.calc_ecc_from_vcve,
                physics.calc_ecc_from_vcve_lo,
            )
        ]

    shipped = evaluate()
    monkeypatch.setattr(physics.pt, "abs", lambda z: z)
    plain = evaluate()

    assert shipped == plain


def test_an_ecc_omega_seed_reaches_vcve(transit_lc):
    """
    Given a params file that seeds ecc and omega on a V_c/V_e orbit,
    When the relaxation engine resolves the start,
    Then V_c/V_e starts at the value that (e, omega) implies.

    This is what makes one params file drive either parameterization -- the
    reason the symbolic bridge (both directions) exists at all.
    """
    params = dict(_TRANSIT_PARAMS)
    params["orbit.0.ecc"] = {"initval": 0.3}
    params["orbit.0.omega"] = {"initval": 40.0}
    system = System(_transit_config(transit_lc, True), user_params=params)
    system.prepare()

    # Read the engine's resolved start directly: Parameters are materialized in
    # stage 6 (build_model), and this is a statement about stage 4.
    resolved = system.config_manager.resolve("orbit", "vcve", shape=(1,))
    expected = vcve_forward(0.3, np.radians(40.0))
    assert float(np.atleast_1d(resolved["initval"])[0]) == pytest.approx(
        expected, rel=1e-6
    )
    # ...and the ellipse angle at the value that puts (e, omega) on it.
    _v, phi = _ellipse_from_e_omega(0.3, np.radians(40.0))
    resolved = system.config_manager.resolve("orbit", "vcvephi", shape=(1,))
    got = np.radians(float(np.atleast_1d(resolved["initval"])[0]))
    assert np.angle(np.exp(1j * (got - phi))) == pytest.approx(0.0, abs=1e-6)


def test_a_vcve_transit_fit_samples_under_numpyro(vcve_transit_fit):
    """
    Given a fitvcve transit fit,
    When a short chain is sampled with nuts_sampler="numpyro",
    Then every draw is finite.

    The standing house rule: the ellipse map and its prior are built from
    floored logs and a floored sqrt, each a place a JAX backward pass could
    produce a NaN that a C-backend gradient check would not show.
    """
    _system, model, _start = vcve_transit_fit

    with model:
        idata = pm.sample(
            draws=25,
            tune=25,
            chains=1,
            cores=1,
            nuts_sampler="numpyro",
            progressbar=False,
            random_seed=0,
        )

    for var in idata.posterior.data_vars:
        assert np.all(np.isfinite(idata.posterior[var].values)), (
            f"non-finite draws for {var}"
        )


def test_either_half_can_be_turned_on_alone(transit_lc):
    """
    Given an orbit asking for one half of the method and not the other,
    When each is built,
    Then each samples its own coordinate and leaves the other conventional.

    The two halves default ON TOGETHER for a transit-only orbit, because the
    pair is what the paper validated -- but they are independent
    reparameterizations with independent Jacobians, and this pins that either
    can be chosen alone.  (The chord half used to raise here; it is
    tests/test_chord.py's subject now.)
    """
    ecc_only = System(
        _transit_config(transit_lc, True, {"fitchord": False}),
        user_params=dict(_TRANSIT_PARAMS),
    )
    ecc_only.prepare()
    assert ecc_only.orbit.ecc_modes == ["vcve"]
    assert ecc_only.orbit.inc_modes == ["cosi"]

    geom_only = System(
        _transit_config(transit_lc, False, {"fitchord": True}),
        user_params=dict(_TRANSIT_PARAMS),
    )
    geom_only.prepare()
    assert geom_only.orbit.ecc_modes == ["hk"]
    assert geom_only.orbit.inc_modes == ["chord"]


@pytest.mark.parametrize("flag", ["fitthermal", "fitreflect"])
def test_a_fitted_occultation_turns_the_transit_only_default_off(
    transit_lc, flag
):
    """
    Given a transit-only orbit whose band fits the planet's emission (so the
    light curve models the secondary eclipse),
    When the parameterization defaults are resolved,
    Then it samples sqrt(e)cos/sin omega and cos i, exactly as an RV curve
      would make it -- one default rule, two triggers (JDE 2026-10-01) --
      while an explicit `fitvcve: true` is still honored.

    The occultation's timing measures e cos omega directly, which makes
    V_c/V_e the wrong coordinate (examples/gj1214 forced onto it mixed
    slowly, r_hat 1.3 on omega).
    """
    default = _transit_config(transit_lc, None)
    default["band"][0][flag] = True
    system = System(default, user_params=dict(_TRANSIT_PARAMS))
    system.prepare()
    assert system.orbit.ecc_modes == ["hk"]
    assert system.orbit.inc_modes == ["cosi"]

    plain = System(
        _transit_config(transit_lc, None), user_params=dict(_TRANSIT_PARAMS)
    )
    plain.prepare()
    assert plain.orbit.ecc_modes == ["vcve"]  # the default's own case

    forced = _transit_config(transit_lc, True)
    forced["band"][0][flag] = True
    system = System(forced, user_params=dict(_TRANSIT_PARAMS))
    system.prepare()
    assert system.orbit.ecc_modes == ["vcve"]


def _vcve_warnings(caplog, config):
    import logging

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        System(config, user_params=dict(_TRANSIT_PARAMS)).prepare()
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "samples V_c/V_e" in r.getMessage()
    ]


def test_vcve_warns_where_an_occultation_or_rvs_measure_e_omega(
    transit_lc, rv_data, caplog
):
    """
    Given an orbit sampling V_c/V_e,
    When the fit also contains a dataset that measures (e, omega) directly --
      a light curve whose band fits the occultation, or an RV curve --
    Then ONE warning names the orbit and that dataset and recommends
      'fitvcve: false'; a transit-only fit (the default's own case) gets none.

    JDE 2026-10-01 (review 1.8.14): examples/gj1214 forced to fitvcve mixed
    slowly (r_hat 1.3 on omega) because its JWST eclipse pins e cos omega,
    and the transit-only default cannot know a priori that the light curve
    covers the occultation.
    """
    # The default's own case: transit-only, nothing else measures e.
    assert _vcve_warnings(caplog, _transit_config(transit_lc, None)) == []

    # A fitted occultation is the second trigger of the SAME default rule as
    # RVs: the default stays on sqrt(e) coordinates, so nothing to warn.
    occultation = _transit_config(transit_lc, None)
    occultation["band"][0]["fitthermal"] = True
    assert _vcve_warnings(caplog, occultation) == []

    # An explicit fitvcve: true there is honored, and warned about.
    occultation = _transit_config(transit_lc, True)
    occultation["band"][0]["fitthermal"] = True
    (msg,) = _vcve_warnings(caplog, occultation)
    assert "[orbit b]" in msg and "transit 'inst0'" in msg
    assert "fitvcve: false" in msg

    with_rv = _transit_config(transit_lc, True)
    with_rv["rvinstrument"] = [{"name": "harps", "file": rv_data}]
    (msg,) = _vcve_warnings(caplog, with_rv)
    assert "rvinstrument 'harps'" in msg

    # ...and nothing when the orbit is not on V_c/V_e.
    with_rv_hk = _transit_config(transit_lc, False)
    with_rv_hk["rvinstrument"] = [{"name": "harps", "file": rv_data}]
    assert _vcve_warnings(caplog, with_rv_hk) == []
