"""The V_c/V_e eccentricity parameterization (Eastman 2024, arXiv:2309.14410).

A transit-only fit in sqrt(e)cos/sin(omega) recovers eccentricities that are
measurably wrong (the paper, over 330 simulated systems); sampling
``V_c/V_e = sqrt(1-e^2)/(1 + e sin omega)`` recovers them.  The paper pairs it
with omega, which makes the inversion a quadratic with two roots meeting at
folds; NUTS cannot step across the density spike there (review 2.3.40).  Here
the partner is the angle phi around the V_c/V_e ELLIPSE in the
(e cos omega, e sin omega) plane, a smooth one-to-one map onto the disk, and
most of this file checks that map and the prior it carries.

The paper's other half -- the transit chord, which pairs with this one and
defaults on with it for a transit-only orbit -- is tests/test_chord.py.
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


def ellipse_xy(v, phi):
    """The V_c/V_e ellipse in numpy, as the reference the port must match."""
    return (
        np.cos(phi) / np.sqrt(1.0 + v**2),
        (np.sin(phi) - v**2) / (1.0 + v**2),
    )


_GRID = [
    (e, w)
    for e in (0.01, 0.1, 0.4, 0.7, 0.93)
    for w in np.linspace(-np.pi, np.pi, 9)
]


@pytest.mark.parametrize("ecc,omega", _GRID)
def test_the_ellipse_round_trips_eq_4(ecc, omega):
    """
    Given an (e, omega) and the V_c/V_e it implies by eq 4,
    When the ellipse angle that puts (e, omega) on that level set is found and
      mapped back through the shipped functions,
    Then (e, omega) come back -- so the ellipse IS the V_c/V_e level set and
      the map is its inverse, over every omega including the old folds.
    """
    v = vcve_forward(ecc, omega)
    x, y = ecc * np.cos(omega), ecc * np.sin(omega)
    phi = np.arctan2(y * (1.0 + v**2) + v**2, x * np.sqrt(1.0 + v**2))
    vt, pht = pt.as_tensor_variable(v), pt.as_tensor_variable(phi)

    e_back = _f(physics.calc_ecc_from_vcvephi(vt, pht))[0]
    w_back = _f(physics.calc_omega_from_vcvephi(vt, pht))[0]
    assert e_back == pytest.approx(ecc, rel=1e-10)
    assert np.angle(np.exp(1j * (w_back - omega))) == pytest.approx(
        0.0, abs=1e-10
    )


def test_every_point_of_the_ellipse_has_its_v_c_v_e():
    """
    Given random (V_c/V_e, phi),
    When eq 4 is evaluated at the (e, omega) the ellipse gives,
    Then it returns the same V_c/V_e: every point of the coordinate is a
      physical orbit with that V_c/V_e -- no rootless region exists.
    """
    rng = np.random.default_rng(1)
    v = rng.uniform(0.05, 5.0, 200)
    phi = rng.uniform(-np.pi, np.pi, 200)
    vt, pht = pt.as_tensor_variable(v), pt.as_tensor_variable(phi)
    ecc = _f(physics.ecc_from_vcvephi_unclipped(vt, pht))
    omega = _f(physics.calc_omega_from_vcvephi(vt, pht))
    # Not vacuous: most points are checked.  A large V_c/V_e's whole ellipse
    # hugs e = 1 (at v = 5 every point has e > 0.92), so the e < 0.999 cut
    # drops a sizable minority there.
    keep = ecc < 0.999
    assert keep.mean() > 0.75
    assert np.all(ecc < 1.0 + 1e-12)
    np.testing.assert_allclose(
        vcve_forward(ecc[keep], omega[keep]), v[keep], rtol=1e-9
    )


def test_the_prior_is_the_jacobian_by_finite_difference():
    """
    Given the closed-form prior term,
    When it is compared with log|d(x, y)/d(v, phi)| - log e taken by finite
      differences of the numpy ellipse,
    Then they agree -- the term is the change of variables to a prior
      uniform in e and omega (1/e in the (x, y) plane).
    """
    rng = np.random.default_rng(2)
    v = rng.uniform(0.1, 4.0, 100)
    phi = rng.uniform(-np.pi / 2 + 0.2, 3 * np.pi / 2 - 0.2, 100)
    h = 1e-6
    xv = [
        (a - b) / (2 * h)
        for a, b in zip(ellipse_xy(v + h, phi), ellipse_xy(v - h, phi))
    ]
    xp = [
        (a - b) / (2 * h)
        for a, b in zip(ellipse_xy(v, phi + h), ellipse_xy(v, phi - h))
    ]
    jac = np.abs(xv[0] * xp[1] - xv[1] * xp[0])
    e = np.hypot(*ellipse_xy(v, phi))
    expected = np.log(jac) - np.log(e)
    got = _f(
        physics.vcvephi_log_prior(
            pt.as_tensor_variable(v), pt.as_tensor_variable(phi)
        )
    )
    np.testing.assert_allclose(got, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. The shields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "v,phi",
    [
        (1.0, np.pi / 2),  # the circular orbit: e = 0 exactly
        (1.0 + 1e-9, np.pi / 2),  # next to it
        (3.0, -np.pi / 2),  # the e = 1 corner (1 + sin phi = 0)
        (0.0, 0.3),  # V_c/V_e at its lower bound
        (141.5, 1.0),  # ...and at its upper bound
        (1.7, 2.9),  # an ordinary point
    ],
)
def test_e_omega_and_the_prior_are_finite_with_finite_gradients(v, phi):
    """
    Given the coordinate's edges -- the circular origin, the e = 1 corner and
      V_c/V_e's bounds,
    When e, omega and the prior term are evaluated and differentiated,
    Then every value and gradient is finite (the floors are strictly positive;
      CLAUDE.md, the where-trap invariant).
    """
    vv, pp = pt.dscalar("v"), pt.dscalar("phi")
    outs = []
    for node in (
        physics.calc_ecc_from_vcvephi(vv, pp),
        physics.calc_omega_from_vcvephi(vv, pp),
        physics.vcvephi_log_prior(vv, pp),
    ):
        outs += [node, *pytensor.grad(node, [vv, pp])]
    vals = pytensor.function([vv, pp], outs)(v, phi)
    assert np.all(np.isfinite(vals)), vals


@pytest.mark.parametrize(
    "fn", [physics.calc_secosw_from_ecc, physics.calc_sesinw_from_ecc]
)
def test_the_reported_sqrt_e_pair_has_a_finite_gradient_at_the_origin(fn):
    """
    Given a V_c/V_e orbit exactly at the circular point (e = 0),
    When the REPORTED secosw / sesinw is differentiated w.r.t. (vcve, phi),
    Then the gradient is finite.

    Review 1.8.10's rider: these took ``sqrt(max(e, 0.0))``, and a late-built
    element takes a user ``{mu, sigma}``, so a prior on secosw put
    ``0 * sqrt'(0) = NaN`` into the logp gradient.  They now share
    ``ECC_FLOOR`` with every other ``sqrt(e)``.
    """
    v, p = pt.dscalar("vcve"), pt.dscalar("phi")
    reported = fn(
        physics.calc_ecc_from_vcvephi(v, p),
        physics.calc_omega_from_vcvephi(v, p),
    )
    value, *grads = pytensor.function(
        [v, p], [reported, *pytensor.grad(reported, [v, p])]
    )(1.0, np.pi / 2)

    # e here is zero only to rounding (~1e-15), and sqrt(e) turns that into
    # ~3e-8: small, not exact.
    assert abs(value) < 1e-7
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
