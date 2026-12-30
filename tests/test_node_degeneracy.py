"""The ascending-node degeneracy: no truncation, one fold (review 1.8.3).

With astrometry and no RVs, `(bigomega, omega_*, tc)` and
`(bigomega + 180, omega_* + 180, tc')` are a reflection through the sky plane
-- identical astrometry of every kind, and only radial information says which
node is ascending.  The component used to bound `ybigomega >= 0` to select one
label, which TRUNCATES a posterior that hugs the boundary: measured on
`examples/HIP1349`, `Omega = 176.5 +/- 2.7` against DMSA's `172.6 +/- 3.4`,
with zero origin-crossings in 16k draws.

The bound is unnecessary because the two modes are ANTIPODAL in the sampled
direction vector, joined through the origin with no likelihood barrier -- the
same geometry the microlensing trajectory angle has.  So the sampler gets both
half-planes and the labels are collapsed afterwards, ONCE, where the draws are
decoded, so the convergence check, the mode reporter, the seed ledger and the
tables cannot disagree about how many solutions a chain found.
"""

import numpy as np
import pytest

from exozippy.components.orbit import physics
from exozippy.system import System

_TRUTH = dict(
    mstar=1.0,
    mcomp=0.3,
    period=400.0,
    ecc=0.35,
    omega=np.radians(70.0),
    bigomega=np.radians(150.0),
    inc=np.radians(65.0),
    tc=2455100.0,
    plx=10.0,
)


def _write_rel(path, seed=11):
    """A relative-astrometry (sep, PA) dataset -- differential, no radial info."""
    rng = np.random.default_rng(seed)
    t = np.linspace(2455000.0, 2455000.0 + 2.0 * _TRUTH["period"], 24)
    # The true track is irrelevant to what these tests assert (both are
    # statements about the model, not about recovering the truth), so a
    # smooth arc with realistic errors is enough to make the likelihood
    # depend on every element of the orbit.
    phase = 2 * np.pi * (t - _TRUTH["tc"]) / _TRUTH["period"]
    sep = 20.0 + 5.0 * np.cos(phase) + rng.normal(0, 0.2, t.size)
    pa = np.degrees(np.arctan2(np.sin(phase), 0.6 * np.cos(phase))) % 360.0
    pa = pa + rng.normal(0, 0.5, t.size)
    np.savetxt(
        path,
        np.column_stack(
            [t, sep, np.full(t.size, 0.2), pa, np.full(t.size, 0.5)]
        ),
    )
    return str(path)


def _write_rv(path, seed=5):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(2455000.0, 2455400.0, 30))
    np.savetxt(
        path,
        np.column_stack(
            [t, 50.0 * np.sin(2 * np.pi * t / 31.0), np.full(t.size, 5.0)]
        ),
    )
    return str(path)


def _params(**extra):
    T = _TRUTH
    params = {
        "star.A.mass": {"initval": T["mstar"], "sigma": 0.05},
        "star.A.radius": {"initval": 1.0, "sigma": 0.1},
        "star.A.distance": {"initval": 1000.0 / T["plx"]},
        "planet.BH.mass": {"initval": T["mcomp"] * 1047.5655},
        "planet.BH.radius": {"initval": 1.0, "sigma": 0},
        "orbit.BH.period": {"initval": T["period"]},
        "orbit.BH.tc": {"initval": T["tc"]},
        "orbit.BH.secosw": {"initval": np.sqrt(T["ecc"]) * np.cos(T["omega"])},
        "orbit.BH.sesinw": {"initval": np.sqrt(T["ecc"]) * np.sin(T["omega"])},
        "orbit.BH.bigomega": {"initval": np.degrees(T["bigomega"])},
        "orbit.BH.cosi": {"initval": np.cos(T["inc"])},
    }
    params.update(extra)
    return params


@pytest.fixture(scope="module")
def astrometry_only(tmp_path_factory):
    """A rel-astrometry system with NO radial data: the degenerate case."""
    d = tmp_path_factory.mktemp("node")
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "BH"}],
        "orbit": [{"name": "BH"}],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(d / "sim.rel.astrom"),
                "mode": "rel",
            }
        ],
    }
    system = System(config, _params())
    system.prepare()
    model = system.build_model()
    return system, model


# ---------------------------------------------------------------------------
# 1. The predicate, per orbit
# ---------------------------------------------------------------------------


def test_an_astrometry_only_orbit_is_node_degenerate(astrometry_only):
    """
    Given an orbit measured by relative astrometry and nothing else,
    When the orbit registers its parameters,
    Then it is flagged node-degenerate.
    """
    system, _ = astrometry_only
    assert list(system.orbit.node_degenerate) == [True]


def test_an_rv_constrained_orbit_is_not_degenerate(tmp_path):
    """
    Given the same astrometry PLUS radial velocities of the same star,
    When the orbit registers its parameters,
    Then it is NOT degenerate -- an RV says which node is ascending, so
      there is nothing to fold and nothing to truncate.
    """
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "BH"}],
        "orbit": [{"name": "BH"}],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(tmp_path / "sim.rel.astrom"),
                "mode": "rel",
            }
        ],
        "rvinstrument": [
            {"name": "inst", "file": _write_rv(tmp_path / "rv.dat")}
        ],
    }
    system = System(config, _params())
    system.prepare()
    assert list(system.orbit.node_degenerate) == [False]


def test_the_predicate_is_per_orbit_not_per_system(tmp_path):
    """
    Given a MIXED system -- one orbit measured by astrometry alone, another
      by RVs,
    When the orbits register their parameters,
    Then only the astrometry-only one is degenerate.  The old test was
      system-wide ("any astrometry and no rvinstrument anywhere"), so an
      RV-constrained orbit in a mixed system was truncated for nothing.
    """
    config = {
        "star": [{"name": "A", "mist": False}, {"name": "B", "mist": False}],
        "planet": [{"name": "BH"}, {"name": "c"}],
        "orbit": [
            {"name": "BH", "primary": ["A"], "companion": ["BH"]},
            {"name": "c", "primary": ["B"], "companion": ["c"]},
        ],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(tmp_path / "sim.rel.astrom"),
                "mode": "rel",
                "orbit": "BH",
            }
        ],
        "rvinstrument": [
            {
                "name": "inst",
                "file": _write_rv(tmp_path / "rv.dat"),
                "star_ndx": 1,
            }
        ],
    }
    params = _params()
    params["orbit.c.period"] = {"initval": 31.0}
    params["orbit.c.tc"] = {"initval": 2455010.0}
    params["planet.c.radius"] = {"initval": 1.0}
    params["star.B.mass"] = {"initval": 1.0, "sigma": 0.05}
    params["star.B.radius"] = {"initval": 1.0, "sigma": 0.1}

    system = System(config, params)
    system.prepare()
    assert list(system.orbit.node_degenerate) == [True, False]


# ---------------------------------------------------------------------------
# 2. The truncation is gone
# ---------------------------------------------------------------------------


def test_ybigomega_carries_no_lower_bound(astrometry_only):
    """
    Given a node-degenerate orbit,
    When ybigomega is built,
    Then its support is the defaults.yaml one, symmetric about zero.  The
      `lower: 0` half-plane truncation is what biased a boundary-hugging
      posterior, and the antipodal modes are joined through the origin with
      no likelihood barrier, so nothing needs it.
    """
    system, _ = astrometry_only
    lower = np.atleast_1d(system.orbit.ybigomega.lower)
    assert (lower < 0).all()


# ---------------------------------------------------------------------------
# 3. The degeneracy is exact, and the fold is its inverse
# ---------------------------------------------------------------------------


def _element_raw(param, point, i):
    tf = param._raw_transform
    slot = list(tf["sampled_idx"]).index(i)
    return point[f"{param.label}_raw"][slot]


def _set_element_raw(param, point, i, value):
    tf = param._raw_transform
    slot = list(tf["sampled_idx"]).index(i)
    point[f"{param.label}_raw"] = np.array(point[f"{param.label}_raw"])
    point[f"{param.label}_raw"][slot] = value


def _antipodal_point(system, point):
    """The partner label of `point`, built from the physics and not the fold.

    Applies the reflection by hand -- sign flips on the direction vector and
    the sqrt(e) pair, and `tc` moved to the other conjunction -- so that
    comparing logp is a statement about the MODEL, and comparing the fold's
    output to this is a statement about the fold.
    """
    orbit = system.orbit
    out = {k: np.array(v) for k, v in point.items()}
    # The SAMPLED conjunction (orbit.md, "tc is SAMPLED near the data"):
    # `tc` here, whose seed lies inside its data's span, and `tc_sampled`
    # on an orbit seeded outside it (tests/test_tc_epoch.py).
    tc_param = getattr(orbit, orbit._sampled_tc_name(0))
    phys = {
        name: getattr(orbit, name).element_phys_from_raw(
            0, _element_raw(getattr(orbit, name), point, 0)
        )
        for name in (
            "xbigomega",
            "ybigomega",
            "secosw",
            "sesinw",
            "logP",
        )
    }
    phys["tc"] = tc_param.element_phys_from_raw(
        0, _element_raw(tc_param, point, 0)
    )
    ecc = phys["secosw"] ** 2 + phys["sesinw"] ** 2
    omega = np.arctan2(phys["sesinw"], phys["secosw"])
    period = 10.0 ** phys["logP"]
    delta = (
        (
            physics.mean_anomaly_at_conjunction(ecc, omega + np.pi)
            - physics.mean_anomaly_at_conjunction(ecc, omega)
        )
        * period
        / (2.0 * np.pi)
    )
    tf = tc_param._raw_transform
    lo, up = float(tf["lowers"][0]), float(tf["uppers"][0])
    tc_new = lo + np.mod(phys["tc"] + delta - lo, up - lo)

    for name in ("xbigomega", "ybigomega", "secosw", "sesinw"):
        param = getattr(orbit, name)
        _set_element_raw(
            param, out, 0, param.element_raw_from_phys(0, -phys[name])
        )
    _set_element_raw(
        tc_param, out, 0, tc_param.element_raw_from_phys(0, tc_new)
    )
    return out


def test_the_two_labels_have_the_same_likelihood(astrometry_only):
    """
    Given a point and its antipodal partner, built from the reflection
      itself and not from the fold,
    When the OBSERVATION likelihood is evaluated at both,
    Then it is the same to within numerical noise.  That is the claim the
      whole item rests on: the degeneracy is exact, so there is no
      likelihood barrier between the two labels and no reason for a hard
      bound to exclude one of them.
    """
    system, model = astrometry_only
    point = model.initial_point()
    partner = _antipodal_point(system, point)
    obs_logp = model.compile_logp(vars=model.observed_RVs, sum=True)

    assert float(obs_logp(partner)) == pytest.approx(
        float(obs_logp(point)), rel=1e-8, abs=1e-6
    )


def test_the_prior_terms_cancel_for_the_reflected_coordinates(
    astrometry_only,
):
    """
    Given the same pair,
    When the PRIOR of each reflected coordinate is compared,
    Then the sign-flipped ones agree exactly: the logit reparameterization
      makes each uniform over its own bounds, `xbigomega`/`ybigomega`'s
      Gaussian is centred on ZERO, and `secosw`/`sesinw`'s bounds are
      symmetric, so `v -> -v` is a symmetry of every term.

    `tc` is deliberately NOT in this list, and the reason is worth pinning
    rather than discovering: the partner's tc is half a period away, at a
    different q in its window, so its raw-space prior -- the logit Jacobian
    log q(1-q), its raw density being flat -- differs by ~1 nat even though
    the physical density (uniform) is identical.  That is an artifact of the
    sampled coordinate.  (Before review 1.2.9 the excursion, ~1e5 raw units,
    also tripped the raw-cancellation clip's wall, ~1e10 nats.)
    """
    system, model = astrometry_only
    point = model.initial_point()
    partner = _antipodal_point(system, point)

    for name in system.orbit._FOLD_FLIP:
        param = getattr(system.orbit, name)
        terms = [
            v
            for v in model.basic_RVs + model.potentials
            if v.name
            in (f"{param.label}_raw", f"logit_uniform_prior.{param.label}")
        ]
        assert terms, f"no prior terms found for {param.label}"
        fn = model.compile_logp(vars=terms, sum=True)
        assert float(fn(partner)) == pytest.approx(
            float(fn(point)), rel=1e-9, abs=1e-6
        ), name


def test_the_fold_maps_the_partner_back(astrometry_only):
    """
    Given a posterior holding one draw in each half-plane,
    When the fold runs,
    Then every draw ends up in the canonical half-plane and the folded
      partner reproduces the original draw's raw coordinates.
    """
    # Arrange
    import xarray as xr

    system, model = astrometry_only
    point = model.initial_point()
    partner = _antipodal_point(system, point)
    tc_name = system.orbit._sampled_tc_name(0)
    names = [
        f"{system.orbit.prefix}.{n}_raw"
        for n in (
            "xbigomega",
            "ybigomega",
            "secosw",
            "sesinw",
            tc_name,
            "logP",
        )
    ]
    posterior = xr.Dataset(
        {
            name: (
                ("chain", "draw", f"{name}_dim_0"),
                np.stack([[point[name], partner[name]]]),
            )
            for name in names
        }
    )

    # Act
    moved = system.orbit.fold_node_degeneracy(posterior)

    # Assert -- both draws end up on the SAME label.  Which of the two the
    # fold lands on is not asserted: the half-plane it folds onto is the
    # draws' own axial mean, so the answer is a property of the sample, and
    # the claim that matters is that a diagnostic can no longer see two.
    assert moved
    for name in names:
        got = posterior[name].values[0]
        np.testing.assert_allclose(got[0], got[1], atol=1e-7)


def test_the_fold_is_a_no_op_where_nothing_is_degenerate(tmp_path):
    """
    Given a system whose orbit an RV constrains,
    When the fold runs,
    Then it reports that nothing moved: there is no degeneracy to collapse,
      and folding a coordinate the data DO identify would throw away a real
      distinction.
    """
    import xarray as xr

    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "BH"}],
        "orbit": [{"name": "BH"}],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(tmp_path / "sim.rel.astrom"),
                "mode": "rel",
            }
        ],
        "rvinstrument": [
            {"name": "inst", "file": _write_rv(tmp_path / "rv.dat")}
        ],
    }
    system = System(config, _params())
    system.prepare()
    assert not system.orbit.fold_node_degeneracy(xr.Dataset())


def test_a_user_tc_box_on_a_node_degenerate_orbit_raises(tmp_path):
    """
    Given an astrometry-only (node-degenerate) orbit whose tc the user
      bounds,
    When the system is prepared,
    Then it raises naming the orbit: the fold wraps a flipped tc by one
      window width, which is one period only for the component's own window
      (a user tc box has been honored since review 1.8.17; it used to be
      silently replaced).
    """
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "BH"}],
        "orbit": [{"name": "BH"}],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(tmp_path / "sim.rel.astrom"),
                "mode": "rel",
            }
        ],
    }
    params = _params()
    params["orbit.BH.tc"] = {"initval": _TRUTH["tc"], "lower": 2455050.0}
    system = System(config, params)
    with pytest.raises(ValueError, match=r"BH: a lower/upper on tc"):
        system.prepare()


# ---------------------------------------------------------------------------
# 4. The wrap-up's fold on a trace as the wrap-up actually receives it
#    (review 1.3.11)
# ---------------------------------------------------------------------------


def _two_label_trace(system, model, path):
    """A saved-and-reloaded trace holding one draw in each label.

    Built the way a fit's trace is: every free RV's raw draws, every
    Deterministic recomputed from them, the posterior put in USER units
    (``run._finish_saved_trace``'s conversion), written to netCDF and read
    back through ``run._load_trace``, the reader the wrap-up uses.
    """
    import arviz as az
    import pymc as pm

    from exozippy import run

    point = model.initial_point()
    partner = _antipodal_point(system, point)
    raws = {
        v.name: np.stack([[np.asarray(point[v.name]), partner[v.name]]])
        for v in model.value_vars
    }
    idata = az.from_dict({"posterior": raws})
    derived = pm.compute_deterministics(
        idata.posterior.to_dataset(),
        model=model,
        merge_dataset=False,
        progressbar=False,
    )
    for name in derived.data_vars:
        idata.posterior[name] = derived[name]
    run._convert_posterior_to_user_units(idata, system.get_parameter_lookup())
    idata.to_netcdf(str(path))
    return run._load_trace(str(path))


def _make_read_only(idata):
    """Freeze every posterior buffer, as a JAX sampler's arrive.

    numpyro and blackjax hand back ``jax.device_get`` arrays, which numpy
    marks read-only; on an astrometry-only fit with either sampler the fold
    used to die on its first write ("assignment destination is read-only").
    """
    for name in idata.posterior.data_vars:
        idata.posterior[name].values.flags.writeable = False


@pytest.mark.parametrize("read_only", [False, True], ids=["reloaded", "jax"])
def test_the_wrapup_fold_folds_a_reloaded_read_only_trace(
    astrometry_only, tmp_path, read_only
):
    """
    Given an astrometry-only orbit's trace with one draw in each label,
      saved and reloaded the way the wrap-up reads it, and (for the JAX
      samplers) with read-only buffers,
    When the wrap-up's fold runs (``run.fold_degeneracies``),
    Then both draws land on ONE label in the raw coordinates AND in every
      regenerated Deterministic the tables, CSV, plots and mode pass read --
      `bigomega`, `omega` and `tc`, in the user's units.  It used to crash on
      the read-only write, log the crash and leave both labels in every
      report (review 1.3.11).
    """
    from exozippy import run

    # Arrange
    system, model = astrometry_only
    idata = _two_label_trace(system, model, tmp_path / "trace.nc")
    before = idata.posterior["orbit.bigomega"].values[0, :, 0].copy()
    assert abs(abs(before[0] - before[1]) - 180.0) < 1e-6  # the two labels
    if read_only:
        _make_read_only(idata)

    # Act
    run.fold_degeneracies(system, model, idata)

    # Assert
    post = idata.posterior
    tc_name = system.orbit._sampled_tc_name(0)
    for name in (
        "xbigomega",
        "ybigomega",
        "secosw",
        "sesinw",
        tc_name,
    ):
        got = post[f"orbit.{name}_raw"].values[0, :, 0]
        np.testing.assert_allclose(got[0], got[1], atol=1e-7, err_msg=name)
    for name in ("bigomega", "omega", "tc"):
        got = post[f"orbit.{name}"].values[0, :, 0]
        np.testing.assert_allclose(got[0], got[1], atol=1e-6, err_msg=name)
    # Still in the user's units (degrees, BJD), and on the label the draws
    # chose -- one of the two they started on.
    assert np.isclose(post["orbit.bigomega"].values[0, 0, 0], before).any()


def test_a_failed_fold_raises(astrometry_only, tmp_path, monkeypatch):
    """
    Given a component whose fold fails,
    When the wrap-up's fold runs,
    Then the failure propagates.  A logged-and-swallowed fold reports both
      labels' draws in every table and plot as if they were a measurement
      (review 1.3.11; CLAUDE.md, "No fallbacks for internal invariants");
      the wrap-up runs after the trace is saved, so raising costs a
      `recompute_trace: false` rerun and nothing else.
    """
    from exozippy import run

    system, model = astrometry_only
    idata = _two_label_trace(system, model, tmp_path / "trace.nc")

    def broken(posterior, verbose=True):
        raise RuntimeError("fold exploded")

    monkeypatch.setattr(system.orbit, "fold_node_degeneracy", broken)
    with pytest.raises(RuntimeError, match="fold exploded"):
        run.fold_degeneracies(system, model, idata)


def test_a_transit_identifies_the_node(tmp_path):
    """
    Given the same astrometry PLUS a transit light curve, and no RVs,
    When the orbit registers its parameters,
    Then it is NOT degenerate: the transit model blocks light only while the
      planet is in front of the star (Z > 0), so the sky-plane reflection,
      which puts it behind the star at the observed transit, does not fit
      the light curve.  EXOFASTv2 counts RVs or transits alike (Eastman et
      al. 2019, Section 6).
    """
    t = np.linspace(_TRUTH["tc"] - 0.3, _TRUTH["tc"] + 0.3, 60)
    lc = tmp_path / "lc.dat"
    np.savetxt(
        lc, np.column_stack([t, np.ones(t.size), np.full(t.size, 1e-3)])
    )
    config = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "BH"}],
        "orbit": [{"name": "BH"}],
        "band": [{"name": "TESS", "filter": "TESS"}],
        "transit": [{"name": "lc", "file": str(lc), "band": "TESS"}],
        "astrometryinstrument": [
            {
                "name": "Rel",
                "file": _write_rel(tmp_path / "sim.rel.astrom"),
                "mode": "rel",
            }
        ],
    }
    system = System(config, _params())
    system.prepare()
    assert list(system.orbit.node_degenerate) == [False]
