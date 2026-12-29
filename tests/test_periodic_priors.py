"""A prior or a two-sided bound on a periodic quantity is taken modulo its
period.

A derived angle comes out of arctan2 in (-180, 180] deg and a derived epoch
(tp, ts) lands in one particular cycle, but a user states the value they have:
omega = 200 deg, or a secondary eclipse observed 7 orbits after ``tc``.  The
difference used to be taken as is, so ``omega: {mu: 200, sigma: 10}`` charged
-648 nats at omega = 200 deg (-160 deg out of arctan2) and pulled the
posterior to the cut.  EXOFASTv2 reduces both (exofast_chi2v2.pro).
"""

import numpy as np
import pytest

OMEGA_DEG = 200.0
ECC = 0.3
PERIOD = 5.0


@pytest.fixture(scope="module")
def rv_file(tmp_path_factory):
    rng = np.random.default_rng(1)
    t = np.sort(2458000.0 + rng.uniform(0.0, 30.0, 20))
    path = tmp_path_factory.mktemp("periodic_priors") / "h.rv"
    np.savetxt(
        path,
        np.column_stack([t, 100.0 * np.sin(t), np.ones(t.size)]),
        fmt="%.6f",
    )
    return str(path)


def _evaluate(rv_file, extra):
    """(omega, ts, tp) and {potential name: value} at the start point."""
    from exozippy.system import System

    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
        "rvinstrument": [{"name": "h", "file": rv_file}],
    }
    w = np.radians(OMEGA_DEG)
    params = {
        "star.A.mass": {"initval": 1.0, "sigma": 0.05},
        "orbit.b.period": {"initval": PERIOD},
        "orbit.b.tc": {"initval": 2458002.0},
        "orbit.b.secosw": {"initval": np.sqrt(ECC) * np.cos(w)},
        "orbit.b.sesinw": {"initval": np.sqrt(ECC) * np.sin(w)},
        "planet.b.mass": {"initval": 1.0},
        **extra,
    }
    system = System(config, params)
    system.prepare()
    model = system.build_model()
    orbit = system.orbit
    pots = [
        p
        for p in model.potentials
        if p.name.split(".", 1)[-1].startswith("orbit.")
    ]
    nodes = [orbit.omega.value, orbit.ts.value, orbit.tp.value, *pots]
    fn = model.compile_fn(
        model.replace_rvs_by_values(nodes),
        inputs=model.value_vars,
        on_unused_input="ignore",
        point_fn=True,
    )
    vals = fn(system.get_raw_start(model))
    values = [float(np.ravel(v)[0]) for v in vals[:3]]
    return values, {p.name: float(v) for p, v in zip(pots, vals[3:])}


@pytest.fixture(scope="module")
def epochs(rv_file):
    (_, ts, tp), _ = _evaluate(rv_file, {})
    return {"ts": ts, "tp": tp}


@pytest.mark.parametrize("mu, expected", [(200.0, 0.0), (-155.0, -0.125)])
def test_an_angle_prior_center_names_every_equivalent_angle(
    rv_file, mu, expected
):
    """
    Given omega = 200 deg, which arctan2 returns as -160,
    When omega carries a Gaussian prior of width 10 deg,
    Then the penalty is that of the shortest way round.
    """
    (omega, _, _), pots = _evaluate(
        rv_file, {"orbit.b.omega": {"mu": mu, "sigma": 10.0}}
    )

    assert np.degrees(omega) == pytest.approx(OMEGA_DEG - 360.0)
    assert pots["gaussian_prior.orbit.omega"] == pytest.approx(
        expected, abs=1e-9
    )


def test_a_two_sided_angle_bound_holds_across_the_cut(rv_file):
    """
    Given omega = 200 deg,
    When omega is bounded to [150, 250] deg, then to [20, 90] deg,
    Then the first bound costs nothing and the second is violated.
    """
    names = ("low_bound.orbit.omega", "up_bound.orbit.omega")
    _, inside = _evaluate(
        rv_file, {"orbit.b.omega": {"lower": 150.0, "upper": 250.0}}
    )
    _, outside = _evaluate(
        rv_file, {"orbit.b.omega": {"lower": 20.0, "upper": 90.0}}
    )

    assert sum(inside[n] for n in names) == pytest.approx(0.0, abs=1e-6)
    assert sum(outside[n] for n in names) < -100.0


@pytest.mark.parametrize("name, cycles", [("ts", 7), ("tp", -3)])
def test_an_epoch_prior_may_name_any_cycle(rv_file, epochs, name, cycles):
    """
    Given a prior on the eclipse (periastron) time from another cycle, one
      sigma late,
    When the model is evaluated,
    Then the penalty is -0.5, as for the same prior in the model's cycle.
    """
    sigma = 0.01
    mu = epochs[name] + cycles * PERIOD + sigma
    _, pots = _evaluate(
        rv_file, {f"orbit.b.{name}": {"mu": mu, "sigma": sigma}}
    )

    assert pots[f"gaussian_prior.orbit.{name}"] == pytest.approx(
        -0.5, rel=1e-3
    )


def test_a_soft_link_on_an_angle_wraps_across_the_cut(rv_file):
    """
    Given two orbits with omega_b = 170 deg and omega_c = -10 deg (180 deg
      apart), and a soft link `orbit.c.omega: {mu: orbit.b.omega + 180,
      sigma: 10}`,
    When the model is evaluated,
    Then the link penalty is zero: omega_b + 180 = 350 deg is -10 deg.
    """
    from exozippy.system import System

    # Arrange
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}, {"name": "c"}],
        "orbit": [
            {"name": "b", "primary": ["A"], "companion": ["b"]},
            {"name": "c", "primary": ["A"], "companion": ["c"]},
        ],
        "rvinstrument": [{"name": "h", "file": rv_file}],
    }
    wb = np.radians(170.0)
    wc = np.radians(-10.0)
    params = {
        "star.A.mass": {"initval": 1.0, "sigma": 0.05},
        "orbit.b.period": {"initval": PERIOD},
        "orbit.b.tc": {"initval": 2458002.0},
        "orbit.b.secosw": {"initval": np.sqrt(ECC) * np.cos(wb)},
        "orbit.b.sesinw": {"initval": np.sqrt(ECC) * np.sin(wb)},
        "orbit.c.period": {"initval": 12.0},
        "orbit.c.tc": {"initval": 2458005.0},
        "orbit.c.secosw": {"initval": np.sqrt(ECC) * np.cos(wc)},
        "orbit.c.sesinw": {"initval": np.sqrt(ECC) * np.sin(wc)},
        "orbit.c.omega": {"mu": "orbit.b.omega + 180", "sigma": 10.0},
        "planet.b.mass": {"initval": 1.0},
        "planet.c.mass": {"initval": 1.0},
    }

    # Act
    system = System(config, params)
    system.prepare()
    model = system.build_model()
    pot = next(
        p for p in model.potentials if p.name == "link_mu.orbit.omega.1"
    )
    fn = model.compile_fn(
        model.replace_rvs_by_values([pot]),
        inputs=model.value_vars,
        on_unused_input="ignore",
        point_fn=True,
    )
    (penalty,) = fn(system.get_raw_start(model))

    # Assert
    assert float(penalty) == pytest.approx(0.0, abs=1e-9)
