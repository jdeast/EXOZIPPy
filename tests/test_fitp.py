"""The radius-ratio coordinate: sample p = R_P/R_*, derive R_P (#624).

In a transit + SED + isochrone fit the transit measures p and the SED
measures R_*, so in the R_P coordinate R_P and R_* are correlated at
r ~ 0.999 and NUTS is forced into tiny steps.  `fitp` samples p instead.
The prior must not move: the radius coordinate reaches "uniform in
(p, R_*)" through the -log R_* Jacobian (tests/test_radius_prior.py), the
ratio coordinate through its own logit, with no term.  Both are checked here
as PROPERTIES, carried from the raw coordinates through the model's own
transform, as tests/test_radius_prior.py and tests/test_fitmsini.py do.

See src/exozippy/components/star/star.md, "Planet radius coordinate".
"""

from pathlib import Path

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from scipy.optimize import brentq

from exozippy.components.planet import physics
from exozippy.constants import RJUP_TO_REARTH, RSUN_TO_REARTH
from exozippy.system import System
from exozippy.yamlio import load_system_config

RJUP_IN_RSUN = RJUP_TO_REARTH / RSUN_TO_REARTH
HAT3 = Path(__file__).resolve().parent.parent / "examples" / "hat3"


def _values(model, nodes):
    return model.replace_rvs_by_values(list(nodes))


def _build(fitp, radius_entry=None, p_entry=None, build=True):
    """No data; everything pinned but the planet's radius coordinate and
    the star radius.  A user constraint on the radius or on p is the
    reader that keeps the radius a parameter (review 2.8.17)."""
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b", "fitlogq": False}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
    }
    if fitp is not None:
        config["planet"][0]["fitp"] = fitp
    params = {
        "star.A.logmass": {"initval": 0.0, "sigma": 0.0},
        "star.A.radius": {"initval": 1.0},
        "orbit.b.logP": {"initval": 0.5, "sigma": 0.0},
        "orbit.b.tc": {"initval": 2455000.0, "sigma": 0.0},
        "orbit.b.secosw": {"initval": 0.0, "sigma": 0.0},
        "orbit.b.sesinw": {"initval": 0.0, "sigma": 0.0},
        "orbit.b.cosi": {"initval": 0.0, "sigma": 0.0},
        "planet.b.mass": {"initval": 1.0, "sigma": 0.0},
    }
    if radius_entry is not None:
        params["planet.b.radius"] = radius_entry
    if p_entry is not None:
        params["planet.b.p"] = p_entry
    system = System(config, params)
    system.prepare()
    if not build:
        return system, None
    return system, system.build_model()


def _hat3_transit(monkeypatch, edit=None):
    """examples/hat3's transit-only config, prepared (no model built)."""
    monkeypatch.chdir(HAT3)
    config = load_system_config("hat3_transitonly.yaml")
    if edit is not None:
        edit(config)
    system = System(config)
    system.prepare()
    return system


# ------------------------------------------------------------- the default


def test_a_transit_fit_samples_p_by_default(monkeypatch):
    """
    Given a transit fit (examples/hat3 transit-only) with no `fitp:` key,
    When it is prepared,
    Then the planet samples p and derives its radius.
    """
    system = _hat3_transit(monkeypatch)
    assert system.planet.radius_parameterizations == ["ratio"]


def test_fitp_false_keeps_the_radius_coordinate(monkeypatch):
    """
    Given the same transit fit with `fitp: false` on the planet,
    When it is prepared,
    Then the planet samples R_P, as before #624.
    """

    def edit(config):
        config["planet"][0]["fitp"] = False

    system = _hat3_transit(monkeypatch, edit)
    assert system.planet.radius_parameterizations == ["radius"]


def test_a_radius_pin_keeps_the_radius_coordinate(monkeypatch):
    """
    Given a transit fit whose params pin planet.radius (sigma: 0),
    When it is prepared,
    Then the default stays on R_P: in the p coordinate the radius is
      derived, where a pin cannot hold.
    """
    system = _build(None, {"initval": 1.0, "sigma": 0.0}, build=False)[0]
    assert system.planet.radius_parameterizations == ["radius"]


def test_no_transit_keeps_the_radius_coordinate():
    """
    Given a system with no transit, RM or Doppler-tomography data and a
      user prior on R_P (the only reader),
    When it is prepared,
    Then the planet samples R_P: no data set measures p.
    """
    system = _build(None, {"mu": 1.0, "sigma": 0.1}, build=False)[0]
    assert system.planet.radius_parameterizations == ["radius"]


@pytest.mark.parametrize(
    "radius_entry, p_entry, needle",
    [
        ({"initval": 1.0, "sigma": 0.0}, None, "pinned (sigma: 0)"),
        (None, None, "nothing in this topology reads"),
    ],
    ids=["pinned", "unread"],
)
def test_an_explicit_fitp_that_cannot_hold_raises(
    radius_entry, p_entry, needle
):
    """
    Given `fitp: true` on a planet whose radius is pinned, or whose radius
      nothing reads,
    When it is prepared,
    Then it RAISES naming the planet and the reason.
    """
    with pytest.raises(ValueError) as exc:
        _build(True, radius_entry, p_entry, build=False)
    assert "planet.b" in str(exc.value)
    assert needle in str(exc.value)


def test_fitp_must_be_a_boolean():
    """A non-boolean `fitp:` raises at the planet's construction."""
    with pytest.raises(ValueError, match="'fitp:' must be true or false"):
        _build("yes", {"mu": 1.0, "sigma": 0.1}, build=False)


# ------------------------------------------------------ the prior is kept


def test_the_ratio_coordinate_adds_no_jacobian_and_reports_both():
    """
    Given `fitp: true` and a sampled p,
    When the model is built,
    Then p is the free coordinate, there is no radius Jacobian, and the
      derived radius is a node in the model (so the trace reports R_P as
      well as p).
    """
    _, model = _build(True, p_entry={"lower": 0.0, "upper": 1.0})
    free = {v.name for v in model.free_RVs}
    assert free == {"planet.p_raw", "star.radius_raw"}
    assert "planet.radius_jacobian" not in {p.name for p in model.potentials}
    assert "planet.radius" in model.named_vars
    assert "planet.p" in model.named_vars


def _density_in_p_rstar(system, model):
    """f(raw...) -> (log density in (p, R_*), p, R_*)."""
    vv = {v.name: v for v in model.value_vars}
    sraw = vv["star.radius_raw"]
    xraw = vv.get("planet.p_raw", vv.get("planet.radius_raw"))
    p, rstar = _values(
        model, [system.planet.p.value[0], system.star.radius.value[0]]
    )

    def d(y, x):
        return pytensor.grad(y, x, disconnected_inputs="ignore")[0]

    det = d(p, xraw) * d(rstar, sraw) - d(p, sraw) * d(rstar, xraw)
    out = [model.logp() - pt.log(pt.abs(det)), p, rstar]
    return pytensor.function([xraw, sraw], out, on_unused_input="ignore")


def test_the_ratio_prior_is_flat_in_p_and_rstar():
    """
    Given no likelihood, `fitp: true`, p bounded by the user,
    When the density is carried from the raw coordinates to (p, R_*),
    Then it is constant -- the same prior the radius coordinate reaches
      with its Jacobian (tests/test_radius_prior.py), with no term at all.
    """
    system, model = _build(True, p_entry={"lower": 0.0, "upper": 1.0})
    f = _density_in_p_rstar(system, model)
    dens, rstars = [], []
    for x in np.linspace(-3.0, 3.0, 7):
        for s in np.linspace(-15.0, 15.0, 7):
            lp, p, rstar = f(np.array([x]), np.array([s]))
            assert 0.0 < p < 1.0
            dens.append(lp)
            rstars.append(rstar)
    assert np.max(rstars) / np.min(rstars) > 1.5
    assert np.ptp(dens) < 1e-6, np.ptp(dens)


def test_the_base_prior_is_the_one_the_ratio_coordinate_assumes():
    """
    The ratio coordinate adds no term because its logit is uniform in p,
    which is the base prior `radius_base_prior_logp` chooses (-log R_*
    relative to uniform in R_P).  If the base prior changes, the ratio
    coordinate needs a term too; this test is the tripwire.
    """
    r = np.array([0.1, 0.8, 1.0, 3.0, 50.0])
    got = physics.radius_base_prior_logp(pt.as_tensor_variable(r)).eval()
    np.testing.assert_allclose(got, -np.log(r), rtol=1e-14)


def test_a_prior_on_rp_means_the_same_in_both_coordinates():
    """
    Given a Gaussian prior on R_P (mu 1 RJup, sigma 0.1),
    When the no-likelihood density in (p, R_*) is computed in the radius
      coordinate and in the ratio coordinate,
    Then the two differ by a constant only: the Gaussian is a prior on the
      derived R_P in one and on the sampled R_P in the other, and the base
      prior is uniform in (p, R_*) in both.
    """
    prior = {"mu": 1.0, "sigma": 0.1}
    sys_r, mod_r = _build(False, dict(prior))
    sys_p, mod_p = _build(True, dict(prior))
    assert sys_r.planet.radius_parameterizations == ["radius"]
    assert sys_p.planet.radius_parameterizations == ["ratio"]
    f_r = _density_in_p_rstar(sys_r, mod_r)
    f_p = _density_in_p_rstar(sys_p, mod_p)

    def density_at(f, p_target, s):
        """The density at physical p, with the star raw coordinate s (the
        star is parameterized identically in both models).  p is monotone
        in the planet raw coordinate, so a bracketing root find suffices."""
        x = brentq(
            lambda x: float(f(np.array([x]), np.array([s]))[1]) - p_target,
            -30.0,
            30.0,
            xtol=1e-13,
        )
        return float(f(np.array([x]), np.array([s]))[0])

    diffs, rstars, dens = [], [], []
    for s in np.linspace(-15.0, 15.0, 5):
        rstar = float(f_p(np.array([0.0]), np.array([s]))[2])
        same = float(f_r(np.array([0.0]), np.array([s]))[2])
        assert same == pytest.approx(rstar, rel=1e-12)
        rstars.append(rstar)
        # R_P from 0.8 to 1.2 RJup (internal solRad), i.e. across the prior.
        for rp_rj in np.linspace(0.8, 1.2, 5):
            p_target = rp_rj * RJUP_IN_RSUN / rstar
            lp_p = density_at(f_p, p_target, s)
            diffs.append(lp_p - density_at(f_r, p_target, s))
            dens.append(lp_p)
    assert np.max(rstars) / np.min(rstars) > 1.5
    # Not vacuous: the Gaussian moves the density by nats across the grid.
    assert np.ptp(dens) > 1.0
    # A constant: the soft barriers on the derived R_P (its defaults.yaml
    # [1e-6, 100] RJup) are the only difference, and they are flat to far
    # below this inside the support.
    assert np.ptp(diffs) < 1e-6, np.ptp(diffs)
