"""
Tests for `star_constrains_rho: false` (a per-SOURCE flag, carried on
each `source:` entry post-split: severing rho = theta_star/theta_E).

The finite-source effect is a direct measurement of rho and always acts;
the flag toggles whether the stellar model (SED, evolutionary models,
relations, or priors) ALSO constrains it through the identity.  Set false,
rho becomes the light curve's own parameter -- sampled as log_rho
(mirroring log_s/s) -- and the stellar prediction is reported separately
as rho_pred, so the pull between the two is a published number instead of
a silently resolved tension.  Default true: rho stays the derived identity
and neither log_rho nor rho_pred exists.

Vocabulary matches the planet component's beam_constrains_mass and the
instrument's sed_constrains_blend (X_constrains_Y = the tie is on).
"""

from pathlib import Path

import numpy as np
import pytensor
import pytest
import yaml

from exozippy.manifest import interpret_manifest_entry
from exozippy.system import System

_KMT_DIR = Path(__file__).parent.parent / "examples" / "KMT-2019-BLG-1806"


_WORKDIR = None


def _kmt_workdir():
    """A private copy of the example dir for THIS test module.

    Six xdist workers otherwise read and write (fitresults
    cache, whitening state) one shared examples/KMT-2019-BLG-1806
    concurrently -- the ezsuite-15362719 interference cluster.
    """
    global _WORKDIR
    if _WORKDIR is None:
        import shutil
        import tempfile

        _WORKDIR = Path(tempfile.mkdtemp(prefix="kmt_test_")) / "KMT"
        shutil.copytree(_KMT_DIR, _WORKDIR)
    return _WORKDIR


def _load_kmt(sever=False, extra_params=None, build=False):
    import os

    if not _KMT_DIR.is_dir():
        pytest.skip("KMT-2019-BLG-1806 example not present")

    cwd = os.getcwd()
    os.chdir(_kmt_workdir())
    try:
        with open("KMT-2019-BLG-1806.yaml") as f:
            config = yaml.safe_load(f)
        with open(config["parameter_file"]) as f:
            user_params = yaml.safe_load(f)
        for k in ("run", "prefix", "parameter_file", "sampler"):
            config.pop(k, None)
        if sever:
            config["source"][0]["star_constrains_rho"] = False
        if extra_params:
            user_params.update(extra_params)
        system = System(config, user_params=user_params)
        system.prepare()
        model = system.build_model() if build else None
    finally:
        os.chdir(cwd)
    return system, model


@pytest.fixture(scope="module")
def kmt_severed():
    """Given the KMT example with star_constrains_rho: false and an
    explicit user rho start, when the system is prepared and built,
    provide (system, model, initial point)."""
    system, model = _load_kmt(
        sever=True,
        extra_params={"source.Source.rho": {"initval": 0.005}},
        build=True,
    )
    return system, model, model.initial_point()


def _eval(model, node, point):
    (node,) = model.replace_rvs_by_values([node])
    f = pytensor.function(model.value_vars, node, on_unused_input="ignore")
    return f(*[point[v.name] for v in model.value_vars])


def test_default_off_no_new_parameters():
    """
    Given the shipped KMT config (star_constrains_rho absent, so true),
    When the system is prepared,
    Then rho stays the derived identity and neither log_rho nor rho_pred
    is declared.
    """
    system, _ = _load_kmt()
    manifest = system.source.manifest
    assert "log_rho" not in manifest
    assert "rho_pred" not in manifest
    # mode_manifest writes the bare expr_key string for a
    # no-options entry, so read it through the interpreter rather than
    # assuming the dict spelling.
    assert interpret_manifest_entry(manifest["rho"]).expr_key == "default"


def test_severed_samples_log_rho(kmt_severed):
    """
    Given star_constrains_rho: false,
    When the model is built,
    Then log_rho is sampled, rho = 10**log_rho, and the user's rho initval
    back-solved to the log_rho start through the relaxation engine.
    """
    system, model, point = kmt_severed
    assert "source.log_rho_raw" in [v.name for v in model.value_vars]

    # Derived Parameters do not emit named Deterministics; evaluate the
    # Parameter value nodes (graphs over the model's RVs) directly.
    log_rho = np.atleast_1d(_eval(model, system.source.log_rho.value, point))
    rho = np.atleast_1d(_eval(model, system.source.rho.value, point))
    assert np.allclose(rho, 10.0**log_rho, rtol=1e-12)
    # The engine's rho <-> log_rho relation turned the user rho start into
    # the sampled coordinate's start.
    assert np.isclose(log_rho[0], np.log10(0.005), atol=1e-6)


def test_rho_pred_reports_the_chain(kmt_severed):
    """
    Given star_constrains_rho: false,
    When the model is built,
    Then rho_pred carries the stellar chain's theta_star/theta_E -- the
    quantity rho used to BE -- computed from the same star radius/distance
    and theta_E, and it is decoupled from the sampled rho.
    """
    system, model, point = kmt_severed
    rho_pred = float(
        np.atleast_1d(_eval(model, system.source.rho_pred.value, point))[0]
    )
    theta_e = float(
        np.atleast_1d(_eval(model, system.mulensevent.theta_E.value, point))[0]
    )
    radius = np.atleast_1d(_eval(model, system.star.radius.value, point))
    distance = np.atleast_1d(_eval(model, system.star.distance.value, point))
    src = int(system.source.star_map[0])
    RSUN_TO_AU = 0.0046505
    theta_star_mas = radius[src] * RSUN_TO_AU / distance[src] * 1000.0
    assert np.isclose(rho_pred, theta_star_mas / theta_e, rtol=1e-3)

    rho = float(np.atleast_1d(_eval(model, system.source.rho.value, point))[0])
    assert np.isclose(rho, 0.005, rtol=1e-6)
    # At the START they coincide by design: the relaxation engine knows both
    # relations, so the user rho seeded the stellar chain consistently.
    # Decoupling means moving the sampled coordinate moves rho and NOT
    # rho_pred -- the severed identity in one perturbation.
    point2 = dict(point)
    point2["source.log_rho_raw"] = point["source.log_rho_raw"] + 3.0
    rho2 = float(
        np.atleast_1d(_eval(model, system.source.rho.value, point2))[0]
    )
    rho_pred2 = float(
        np.atleast_1d(_eval(model, system.source.rho_pred.value, point2))[0]
    )
    assert not np.isclose(rho2, rho, rtol=1e-3)
    assert np.isclose(rho_pred2, rho_pred, rtol=1e-12)


def test_rho_pred_matches_an_astropy_theta_star_over_an_independent_theta_e(
    kmt_severed,
):
    """
    Given star_constrains_rho: false on the KMT example (a star + planet
      lens),
    When rho_pred is evaluated at the start,
    Then it equals theta_star / theta_E with BOTH factors recomputed in the
      test from the model's physical inputs alone: theta_star = R_* / D_S
      through astropy units (R_sun -> pc -> mas), and theta_E =
      sqrt(4 G M_tot pi_rel / (c^2 AU)) from astropy constants, with M_tot
      the host star mass plus the planet's mass (the TOTAL lens mass, C4.2,
      the planet's read in its user unit and converted by astropy) and
      pi_rel = 1 AU / D_L - 1 AU / D_S.  Tolerance is float precision.

    The margin test above compares to the model's own theta_E and a
    hard-coded R_sun/AU constant at rtol 1e-3, so a theta_E bug cancels
    and a 0.1% constant slip passes.  Here no number is shared with the
    production chain except the leaf inputs (masses, radius, distances).
    """
    import astropy.constants as const
    import astropy.units as u

    system, model, point = kmt_severed
    src = int(system.source.star_map[0])
    host = int(system.mulensevent.primary_lens_map[0])
    assert src != host

    def star_val(name):
        return np.atleast_1d(
            _eval(model, getattr(system.star, name).value, point)
        )

    radius = star_val("radius")[src] * u.R_sun
    d_s = star_val("distance")[src] * u.pc
    d_l = star_val("distance")[host] * u.pc
    m_host = star_val("mass")[host] * u.M_sun
    planet_mass = system.planet.mass
    m_planet_user = planet_mass.from_internal(
        np.atleast_1d(_eval(model, planet_mass.value, point))
    )
    # The user unit is the parameter's own (jupiterMass); astropy, not a
    # hand-written factor, takes it to solar masses.
    assert planet_mass.unit[0] == u.M_jup
    m_planet = float(np.atleast_1d(m_planet_user)[0]) * planet_mass.unit[0]
    m_tot = m_host + m_planet

    theta_star = (radius / d_s).to(
        u.mas, equivalencies=u.dimensionless_angles()
    )
    pi_rel = (const.au / d_l - const.au / d_s).to(
        u.mas, equivalencies=u.dimensionless_angles()
    )
    theta_e = np.sqrt(
        (4.0 * const.G * m_tot / (const.c**2 * const.au)).to(
            u.mas, equivalencies=u.dimensionless_angles()
        )
        * pi_rel
    ).to(u.mas)
    expected = float((theta_star / theta_e).decompose())

    rho_pred = float(
        np.atleast_1d(_eval(model, system.source.rho_pred.value, point))[0]
    )
    assert np.isclose(rho_pred, expected, rtol=1e-12, atol=0.0), (
        rho_pred,
        expected,
    )
    # Non-vacuity: the planet's share of the lens mass is above the
    # tolerance, so a theta_E built from the host mass alone would fail.
    assert float(m_planet / m_tot) > 1e-9


@pytest.mark.slow
def test_soft_tie_composes_with_link_machinery():
    """
    Given star_constrains_rho: false plus a params-file mu link from rho to
    rho_pred,
    When the model is built,
    Then rho is still sampled (log_rho), the link adds a Gaussian potential
    on rho - rho_pred, and the start logp is finite -- the severed pair plus
    the existing link machinery IS the soft (dual-constraint) tie, no new
    code.  The initval stays NUMERIC: an initval link would replace the rho
    seed.
    """
    system, model = _load_kmt(
        sever=True,
        extra_params={
            "source.Source.rho": {
                "initval": 1.1022118088011409e-08,
                "mu": "source.Source.rho_pred",
                "sigma": 0.002,
            }
        },
        build=True,
    )
    pot_names = [p.name for p in model.potentials]
    assert "link_mu.source.rho.0" in pot_names
    assert "source.log_rho_raw" in [v.name for v in model.value_vars]
    point = model.initial_point()
    assert np.isfinite(float(model.compile_logp()(point)))
