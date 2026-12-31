"""Per-epoch transit offsets: TTV, TIV and TdeltaV (review 8.5.1).

  - The epoch bookkeeping: labels, the planet-block flags, the complement
    basis and when it applies (every observed epoch) or not (a subset).
  - (a) An injected set of TTVs is reproduced at the start and recovered at
    the MAP from a synthetic multi-epoch light curve.
  - (b) With every observed epoch carrying a TTV, tc and P are the
    least-squares linear ephemeris of the transit times.
  - (c) Two planets with overlapping transits carry independent TTVs.
  - (d) A TIV is additive in cos i, a TdeltaV additive in depth, and the
    gradient is finite on the C and JAX backends with the radius-ratio
    radicand floored.
  - (e) A stale epoch key warns, naming the key and the current labels.
  - (f) All offsets off leaves the model untouched.
  - The restart file writes the per-epoch offsets under their epoch labels,
    and the whitening probe measures the sampled coefficients.

The rulings, and why: components/planet/ttv.md.
"""

import json
import logging

import arviz as az
import numpy as np
import pymc as pm
import pytensor
import pytest
import xarray as xr
import yaml

from exozippy.components.planet import epochs
from exozippy.mkparam import write_param_file
from exozippy.system import System
from exozippy.trace_meta import OWNERS_ATTR, RESTART_AS_ATTR, SUFFIXES_ATTR
from exozippy.whitening import probe_scales

_TC = 2459781.8
_PERIOD = 1.58040453
_EPOCHS = (0, 1, 2, 5, 7)
_HALF_WINDOW = 0.08  # d either side of each transit (T14 ~ 0.036 d)
_N_PER = 200
_ERR = 2e-4
_RADIUS = 0.2427  # jupiterRad; with star.radius 0.215 -> p ~0.116

# A second planet whose epoch 3 lands on planet b's epoch 5, 0.01 d later:
# the two transits overlap.
_PERIOD_C = 2.3
_TC_C = _TC + 5 * _PERIOD - 3 * _PERIOD_C + 0.01
_EPOCHS_C = (0, 1, 2, 3, 4)


def _times(tc, period, epoch_list):
    return np.concatenate(
        [
            np.linspace(
                tc + e * period - _HALF_WINDOW,
                tc + e * period + _HALF_WINDOW,
                _N_PER,
            )
            for e in epoch_list
        ]
    )


def _write(path, t, flux=None):
    flux = np.ones_like(t) if flux is None else flux
    np.savetxt(path, np.column_stack([t, flux, np.full_like(t, _ERR)]))
    return str(path)


def _orbit_pins(j, period, tc):
    return {
        f"orbit.{j}.logP": {"initval": float(np.log10(period)), "sigma": 0.0},
        f"orbit.{j}.tc": {"initval": tc, "sigma": 0.0},
        f"orbit.{j}.cosi": {"initval": 0.02, "sigma": 0.0},
        f"orbit.{j}.secosw": {"initval": 0.0, "sigma": 0.0},
        f"orbit.{j}.sesinw": {"initval": 0.0, "sigma": 0.0},
    }


def _params(extra=None, two_planets=False):
    # Everything but the offsets, the radius ratio and the baseline is
    # pinned, as in test_transit_fitramp, so the offsets have no degenerate
    # partner in the test.
    p = {
        "star.0.radius": {"initval": 0.215, "sigma": 0.0},
        "star.0.logmass": {"initval": float(np.log10(0.178)), "sigma": 0.0},
        "band.TESS.q1": {"initval": 0.25, "sigma": 0.0},
        "band.TESS.q2": {"initval": 0.3, "sigma": 0.0},
        "transit.0.jitter_variance": {"initval": 0.0, "sigma": 0.0},
        "planet.0.radius": {"initval": _RADIUS},
        **_orbit_pins(0, _PERIOD, _TC),
    }
    if two_planets:
        p.update(_orbit_pins(1, _PERIOD_C, _TC_C))
        p["planet.1.radius"] = {"initval": 0.8 * _RADIUS}
    p.update(extra or {})
    return p


def _config(path, flags=None, flags_c=None):
    planets = [{"name": "b", **(flags or {})}]
    orbits = [{"name": "b"}]
    if flags_c is not None:
        planets.append({"name": "c", **flags_c})
        orbits = [
            {"name": n, "primary": ["A"], "companion": [n]} for n in "bc"
        ]
    return {
        "star": [{"name": "A", "mist": False}],
        "planet": planets,
        "orbit": orbits,
        "band": [{"name": "TESS", "filter": "TESS", "ld_law": "quadratic"}],
        "transit": [{"name": "f", "file": path, "band": "TESS"}],
    }


def _build(config, params):
    system = System(config, user_params=params)
    system.prepare()
    model = system.build_model()
    raw = system.get_raw_start(model)
    with model:
        internal = system.get_internal_point(model, raw)
    return system, model, raw, internal


def _raw(model, point):
    return {v.name: point[v.name] for v in model.value_vars}


def _at_raw(model, node, raw_point):
    """``node`` evaluated at a raw point (RVs replaced by values)."""
    (node,) = model.replace_rvs_by_values([node])
    fn = model.compile_fn(
        node, inputs=model.value_vars, on_unused_input="ignore"
    )
    return np.asarray(fn(_raw(model, raw_point)))


def _values(system, point, **replace):
    """The plot parameters at ``point``, with some replaced by label
    (internal units): ``{"planet.ttv_coeff": [...], "orbit.cosi": [...]}``.
    """
    tr = system.transit
    values = list(tr._point_to_plot_params(point, system))
    labels = [p.label for p in system.plot_params]
    for label, val in replace.items():
        values[labels.index(label)] = np.atleast_1d(
            np.asarray(val, dtype=float)
        )
    return values


def _window(t, tc, period, epoch):
    return np.abs(t - (tc + epoch * period)) < 0.5 * period


# ---------------------------------------------------------------------------
# Bookkeeping: labels, flags, the basis
# ---------------------------------------------------------------------------


def test_epoch_labels_are_letters_and_digits():
    """
    Given epochs 12, 0 and -3,
    When they are labelled,
    Then the labels are 12, 0 and m3 (no '-', which a link expression would
    read as a minus).
    """
    assert [epochs.epoch_label(e) for e in (12, 0, -3)] == ["12", "0", "m3"]


@pytest.mark.parametrize(
    "entry, match",
    [
        ({"ttv": 1}, "ttv must be true or false"),
        ({"ttv_epochs": [1, 2]}, "ttv_epochs is set but ttv is not true"),
        ({"tiv": True, "tiv_epochs": []}, "non-empty list"),
        ({"tdeltav": True, "tdeltav_epochs": [1.5]}, "must be integers"),
        ({"ttv": True, "ttv_epochs": [1, 1]}, "repeats an epoch"),
    ],
)
def test_malformed_planet_flags_raise(entry, match):
    """
    Given a planet block with a non-boolean flag, an epoch list without its
    flag, an empty list, a non-integer epoch or a repeated epoch,
    When the flags are parsed,
    Then each raises naming the planet and the key.
    """
    with pytest.raises(ValueError, match=match):
        epochs.parse_flags(entry, "planet.b")


@pytest.mark.parametrize("n_constraints", [1, 2])
def test_complement_basis_is_orthonormal_and_removes_the_constraints(
    n_constraints,
):
    """
    Given the observed epochs (0, 1, 2, 5, 7) and one or two constraints,
    When the complement basis is built,
    Then it is orthonormal, every column has zero mean and (two
    constraints) zero slope in epoch, and a second build is bit-identical.
    """
    e = np.array(_EPOCHS, dtype=float)
    basis = epochs.complement_basis(_EPOCHS, n_constraints)
    assert basis.shape == (5, 5 - n_constraints)
    np.testing.assert_allclose(
        basis.T @ basis, np.eye(5 - n_constraints), atol=1e-14
    )
    np.testing.assert_allclose(basis.sum(axis=0), 0.0, atol=1e-14)
    if n_constraints == 2:
        np.testing.assert_allclose(e @ basis, 0.0, atol=1e-13)
    assert np.array_equal(
        basis, epochs.complement_basis(_EPOCHS, n_constraints)
    )


@pytest.mark.parametrize(
    "kind, observed", [("ttv", [0, 4]), ("tiv", [3]), ("tdeltav", [3])]
)
def test_too_few_epochs_to_project_raises(kind, observed):
    """
    Given a TTV on only 2 observed transits (or a TIV/TdeltaV on 1), every
    one of them carrying the offset,
    When the epoch set is built,
    Then it raises, saying how many transits the projection needs.
    """
    need = epochs.N_CONSTRAINTS[kind] + 1
    with pytest.raises(ValueError, match=f"at least {need} observed transits"):
        epochs.build_epoch_set(kind, None, observed, "planet.b")


def test_a_subset_of_epochs_is_not_projected():
    """
    Given a TTV on epochs 1 and 5 of the observed (0, 1, 2, 5, 7), plus a
    listed epoch 9 with no data,
    When the epoch set is built,
    Then nothing is projected (the identity basis: the other epochs anchor
    the ephemeris) and epoch 9 is returned as missing.
    """
    es, missing = epochs.build_epoch_set("ttv", [1, 5, 9], list(_EPOCHS), "p")
    assert es.epochs == [1, 5]
    assert not es.projected
    assert np.array_equal(es.basis, np.eye(2))
    assert missing == [9]


# ---------------------------------------------------------------------------
# (a) Injected TTVs: reproduced at the start, recovered at the MAP
# ---------------------------------------------------------------------------


def _injected_ttvs():
    """A TTV set satisfying the constraints (zero mean and slope), a few
    minutes in amplitude."""
    basis = epochs.complement_basis(_EPOCHS, 2)
    return basis @ np.array([0.003, -0.002, 0.0025])


def _ttv_keys(values):
    return {
        f"planet.b.ttv_{epochs.epoch_label(e)}": {"initval": float(v)}
        for e, v in zip(_EPOCHS, values)
    }


@pytest.fixture(scope="module")
def injected(tmp_path_factory):
    """A light curve with EXOZIPPy's own transit at injected TTVs plus
    noise.  Returns (path, injected ttvs)."""
    d = tmp_path_factory.mktemp("ttv")
    t = _times(_TC, _PERIOD, _EPOCHS)
    flat = _write(d / "flat.dat", t)
    truth = _injected_ttvs()
    system, model, raw, _ = _build(
        _config(flat, {"ttv": True}),
        _params({**_ttv_keys(truth), "planet.0.radius": {"initval": _RADIUS}}),
    )
    flux = _at_raw(model, system.transit._model_flux_node, raw)
    flux = flux + np.random.default_rng(85).normal(0.0, _ERR, t.size)
    return _write(d / "ttv.dat", t, flux), truth


def test_user_starts_on_the_epochs_are_reproduced_at_the_start(injected):
    """
    Given per-epoch TTV starts that satisfy the constraints,
    When the system is built,
    Then the model's own per-epoch ttv tensor at the start equals them
    (the projection onto the coefficients loses nothing).
    """
    path, truth = injected
    system, model, raw, _ = _build(
        _config(path, {"ttv": True}), _params(_ttv_keys(truth))
    )
    np.testing.assert_allclose(
        _at_raw(model, system.planet.ttv.value, raw), truth, atol=1e-12
    )


def test_injected_ttvs_are_recovered_at_the_map(injected):
    """
    Given a 5-transit light curve with injected TTVs of a few minutes and
    0.2 ppt noise, and a fit started at no TTVs,
    When the MAP is found,
    Then every epoch's TTV is recovered to within 30 s (a few times the
    timing precision of a 1.3% deep transit at this noise).
    """
    path, truth = injected
    system, model, raw, _ = _build(_config(path, {"ttv": True}), _params())
    np.testing.assert_allclose(
        _at_raw(model, system.planet.ttv.value, raw), 0.0, atol=1e-15
    )
    with model:
        best = pm.find_MAP(
            initvals=raw,
            progressbar=False,
            return_inferencedata=False,
            jitter=False,
        )
    got = _at_raw(model, system.planet.ttv.value, best)
    np.testing.assert_allclose(got, truth, atol=30.0 / 86400.0)


# ---------------------------------------------------------------------------
# (b) The projection: tc and P are the least-squares linear ephemeris
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ttv_system(injected):
    path, _ = injected
    return _build(_config(path, {"ttv": True}), _params())


def test_projection_makes_tc_and_p_the_least_squares_ephemeris(ttv_system):
    """
    Given every observed epoch carrying a TTV,
    When the model's per-epoch ttv is evaluated at random coefficients,
    Then a straight-line fit to the transit times tc + E P + ttv_E returns
    exactly tc and P: the TTVs have zero mean and zero slope in epoch.
    """
    system = ttv_system[0]
    coeff = system.planet.ttv_coeff.value
    fn = pytensor.function([coeff], system.planet.ttv.value)
    e = np.array(_EPOCHS, dtype=float)
    rng = np.random.default_rng(0)
    for _ in range(5):
        ttv = fn(rng.uniform(-0.01, 0.01, 3))
        assert abs(ttv.sum()) < 1e-15
        assert abs(e @ ttv) < 1e-14
        # The fit is done relative to tc, so the BJD's float spacing
        # (~5e-10 d) does not enter.
        slope, intercept = np.polyfit(e, e * _PERIOD + ttv, 1)
        assert slope == pytest.approx(_PERIOD, abs=1e-13)
        assert intercept == pytest.approx(0.0, abs=1e-13)


def test_ttv_is_a_time_shift_inside_each_epoch(ttv_system):
    """
    Given TTVs d_E on every epoch,
    When planet b's term is evaluated at the observations,
    Then inside epoch E's window it equals the no-TTV term evaluated at
    t - d_E.
    """
    system, _, _, point = ttv_system
    tr = system.transit
    basis = system.planet.epoch_offsets["ttv"].block_basis()
    coeff = np.array([0.004, -0.003, 0.002])
    d = basis @ coeff
    _, terms = tr._eval_lc_data(
        _values(system, point, **{"planet.ttv_coeff": coeff})
    )
    zero = _values(system, point, **{"planet.ttv_coeff": np.zeros(3)})
    t = tr.time
    for e, shift in zip(_EPOCHS, d):
        rows = _window(t, _TC, _PERIOD, e)
        _, shifted = tr._lc_at_times(zero, 0, t[rows] - shift)
        np.testing.assert_allclose(terms[rows, 0], shifted[:, 0], atol=1e-12)


def test_the_ttv_coefficients_are_bounded_by_half_a_period(ttv_system):
    """
    Given planet b's TTV coefficients,
    When their bounds are read,
    Then they are +/- P/2 (the epoch window), as in EXOFASTv2.
    """
    p = ttv_system[0].planet.ttv_coeff
    np.testing.assert_allclose(p.upper, 0.5 * _PERIOD, rtol=1e-6)
    np.testing.assert_allclose(p.lower, -0.5 * _PERIOD, rtol=1e-6)


def test_the_whitening_probe_measures_the_coefficients(ttv_system):
    """
    Given the TTV coefficients (logit-uniform: two finite bounds),
    When the startup probe runs on the start,
    Then each gets a finite scale measured from the curvature (not the
    flat fallback), far below the +/- P/2 span.
    """
    _, model, raw, _ = ttv_system
    diag = {}
    _, scales = probe_scales(
        _raw(model, raw), model.compile_logp(), diagnostics=diag
    )
    key = "planet.ttv_coeff_raw"
    assert np.all(np.isfinite(scales[key])) and np.all(scales[key] > 0)
    assert not any(k.startswith(key) for k in diag.get("flat", []))
    assert not any(k.startswith(key) for k in diag.get("linear_fallback", []))


# ---------------------------------------------------------------------------
# (c) Two planets with overlapping transits, independent TTVs
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def two_planets(tmp_path_factory):
    d = tmp_path_factory.mktemp("ttv2")
    t = np.unique(
        np.concatenate(
            [
                _times(_TC, _PERIOD, _EPOCHS),
                _times(_TC_C, _PERIOD_C, _EPOCHS_C),
            ]
        )
    )
    path = _write(d / "lc.dat", t)
    return _build(
        _config(path, {"ttv": True}, {"ttv": True}),
        _params(two_planets=True),
    )


def test_overlapping_transits_carry_independent_ttvs(two_planets):
    """
    Given planets b and c, c's epoch 3 overlapping b's epoch 5, each with a
    TTV on every observed epoch,
    When only b's TTVs are set (and then only c's),
    Then each planet's term in the overlap window is its own no-TTV term
    shifted by its OWN epoch's TTV, and the other planet's term is
    unchanged bit for bit.
    """
    system, _, _, point = two_planets
    tr = system.transit
    eo = system.planet.epoch_offsets["ttv"]
    assert eo.sets[0].epochs == list(_EPOCHS)
    assert eo.sets[1].epochs == list(_EPOCHS_C)
    labels = [system.planet.ttv.get_display_label(i) for i in range(10)]
    assert "planet.b.ttv_5" in labels and "planet.c.ttv_3" in labels

    basis = eo.block_basis()
    n_b = eo.sets[0].basis.shape[1]
    t = tr.time
    overlap = _window(t, _TC, _PERIOD, 5) & _window(t, _TC_C, _PERIOD_C, 3)
    assert overlap.sum() > 0
    zero_coeff = np.zeros(basis.shape[1])
    zero = _values(system, point, **{"planet.ttv_coeff": zero_coeff})
    _, terms0 = tr._eval_lc_data(zero)
    for planet, row in ((0, _EPOCHS.index(5)), (1, 5 + _EPOCHS_C.index(3))):
        coeff = zero_coeff.copy()
        if planet == 0:
            coeff[:n_b] = [0.004, -0.003, 0.002]
        else:
            coeff[n_b:] = [0.003, 0.002, -0.004]
        d = basis @ coeff
        _, terms = tr._eval_lc_data(
            _values(system, point, **{"planet.ttv_coeff": coeff})
        )
        other = 1 - planet
        assert np.array_equal(terms[:, other], terms0[:, other])
        _, shifted = tr._lc_at_times(zero, 0, t[overlap] - d[row])
        np.testing.assert_allclose(
            terms[overlap, planet], shifted[:, planet], atol=1e-12
        )
        assert (
            np.max(np.abs(terms[overlap, planet] - terms0[overlap, planet]))
            > 1e-4
        )


# ---------------------------------------------------------------------------
# (d) TIV in cos i, TdeltaV in depth; finite gradients at the floor
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiv_tdv(injected):
    path, _ = injected
    return _build(
        _config(path, {"tiv": True, "tdeltav": True}),
        _params(),
    )


def test_tiv_is_additive_in_cosi(tiv_tdv):
    """
    Given TIVs d_E on every epoch,
    When planet b's term is evaluated at the observations,
    Then inside epoch E's window it equals the no-TIV term with the orbit's
    cos i raised by d_E -- to the light-travel time at conjunction: the
    reference moves the ORBIT's inclination, which re-converts tc to tp
    through a sin i / c (a ~ 0.015 AU, so ~8 ms for these offsets, 3e-7 in
    flux), while a TIV leaves tc defined at the planet-level inclination.
    """
    system, _, _, point = tiv_tdv
    tr = system.transit
    basis = system.planet.epoch_offsets["tiv"].block_basis()
    coeff = np.array([0.03, -0.02, 0.01, 0.02])
    d = basis @ coeff
    cosi = tr._point_value(point, system.orbit.cosi, 0)
    _, terms = tr._eval_lc_data(
        _values(system, point, **{"planet.tiv_coeff": coeff})
    )
    for e, dc in zip(_EPOCHS, d):
        rows = _window(tr.time, _TC, _PERIOD, e)
        _, ref = tr._eval_lc_data(
            _values(
                system,
                point,
                **{"planet.tiv_coeff": np.zeros(4), "orbit.cosi": cosi + dc},
            )
        )
        np.testing.assert_allclose(terms[rows, 0], ref[rows, 0], atol=1e-6)


def test_tdeltav_is_additive_in_depth(tiv_tdv):
    """
    Given TdeltaVs d_E on every epoch,
    When planet b's term is evaluated at the observations,
    Then inside epoch E's window it equals the no-TdeltaV term with the
    radius ratio sqrt(p^2 + d_E): the DEPTH moves by d_E.
    """
    system, _, _, point = tiv_tdv
    tr = system.transit
    basis = system.planet.epoch_offsets["tdeltav"].block_basis()
    coeff = np.array([0.002, -0.001, 0.0015, 0.001])
    d = basis @ coeff
    p = tr._point_value(point, system.planet.p, 0)
    _, terms = tr._eval_lc_data(
        _values(system, point, **{"planet.tdeltav_coeff": coeff})
    )
    for e, dd in zip(_EPOCHS, d):
        rows = _window(tr.time, _TC, _PERIOD, e)
        _, ref = tr._eval_lc_data(
            _values(
                system,
                point,
                **{
                    "planet.tdeltav_coeff": np.zeros(4),
                    "planet.p": np.sqrt(p**2 + dd),
                },
            )
        )
        np.testing.assert_allclose(terms[rows, 0], ref[rows, 0], atol=1e-12)


@pytest.fixture(scope="module")
def floored(injected):
    """Starts that put epoch 0's depth below zero (p^2 + tdeltav_0 < 0) and
    its cos i above 1 (cos i + tiv_0 > 1)."""
    path, _ = injected
    return _build(
        _config(path, {"tiv": True, "tdeltav": True}),
        _params(
            {
                "planet.b.tdeltav_0": {"initval": -0.05},
                "planet.b.tiv_0": {"initval": 1.3},
            }
        ),
    )


def test_the_start_is_past_both_floors(floored):
    """
    Given the floored starts,
    When the model's own tensors are read,
    Then epoch 0's radius-ratio radicand is negative and its cos i exceeds
    1, so the gradient tests below exercise the floors.
    """
    system, model, raw, _ = floored
    p = _at_raw(model, system.planet.p.value, raw)[0]
    tdv = _at_raw(model, system.planet.tdeltav.value, raw)[0]
    cosi = _at_raw(model, system.orbit.cosi.value, raw)[0]
    tiv = _at_raw(model, system.planet.tiv.value, raw)[0]
    assert p**2 + tdv < 0
    assert cosi + tiv > 1


def test_gradient_is_finite_at_the_floors_on_the_c_backend(floored):
    """
    Given epoch 0 past the depth and cos i floors,
    When logp and its gradient are compiled with the default backend,
    Then both are finite, and the offsets' gradient is nonzero (the soft
    barriers point back).
    """
    _, model, raw, _ = floored
    point = _raw(model, raw)
    assert np.isfinite(model.compile_logp()(point))
    grad = model.compile_dlogp()(point)
    assert np.all(np.isfinite(grad))
    assert np.any(grad != 0)


def test_gradient_is_finite_at_the_floors_on_jax(floored):
    """
    Given the same point,
    When logp's gradient is compiled for JAX,
    Then every element is finite and equals the C backend's to round-off:
    the where-trap (0 * inf on an unselected branch) cannot hide behind a
    finite C gradient.
    """
    pytest.importorskip("jax")
    _, model, raw, _ = floored
    point = _raw(model, raw)
    grad_c = model.compile_dlogp()(point)
    grad_jax = np.asarray(model.compile_dlogp(mode="JAX")(point))
    assert np.all(np.isfinite(grad_jax))
    np.testing.assert_allclose(grad_jax, grad_c, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# (e) A stale epoch key warns
# ---------------------------------------------------------------------------


def test_a_stale_epoch_key_warns_and_is_dropped(injected, caplog):
    """
    Given a params entry on epoch -9, which has no data (a key left over
    from an older tc), next to a valid one on epoch 2,
    When the system is built,
    Then ONE warning names the stale key and the current labels, the key
    is not reported again as matching no parameter, and the valid start is
    applied.
    """
    path, _ = injected
    with caplog.at_level(logging.WARNING, logger="exozippy"):
        system, model, raw, _ = _build(
            _config(path, {"ttv": True}),
            _params(
                {
                    "planet.b.ttv_m9": {"initval": 0.003},
                    "planet.b.ttv_2": {"initval": 0.003},
                }
            ),
        )
    stale = [
        r.getMessage() for r in caplog.records if "ttv_m9" in r.getMessage()
    ]
    assert len(stale) == 1  # not reported again as matching no parameter
    assert "planet.b: ttv_0, ttv_1, ttv_2, ttv_5, ttv_7" in stale[0]
    ttv = _at_raw(model, system.planet.ttv.value, raw)
    assert ttv[_EPOCHS.index(2)] != 0.0


def test_a_pin_on_an_epoch_raises(injected):
    """
    Given sigma: 0 on one epoch's TTV,
    When the system is prepared,
    Then it raises, pointing at leaving the epoch out of ttv_epochs.
    """
    path, _ = injected
    system = System(
        _config(path, {"ttv": True}),
        user_params=_params(
            {"planet.b.ttv_2": {"initval": 0.0, "sigma": 0.0}}
        ),
    )
    with pytest.raises(ValueError, match="leave it out of ttv_epochs"):
        system.prepare()


# ---------------------------------------------------------------------------
# (f) All offsets off: the model is untouched
# ---------------------------------------------------------------------------


def test_offsets_off_explicitly_is_the_default_model(injected):
    """
    Given the same light curve with no flags and with ttv/tiv/tdeltav all
    explicitly false,
    When both are built,
    Then they have the same sampled variables, no epoch-offset parameter,
    and a bit-identical start logp.
    """
    path, _ = injected
    off = {"ttv": False, "tiv": False, "tdeltav": False}
    _, m0, r0, _ = _build(_config(path), _params())
    s1, m1, r1, _ = _build(_config(path, off), _params())
    assert [v.name for v in m0.value_vars] == [v.name for v in m1.value_vars]
    assert not any("ttv" in v.name or "tiv" in v.name for v in m1.value_vars)
    assert s1.planet.epoch_offsets == {}
    lp0 = m0.compile_logp()(_raw(m0, r0))
    lp1 = m1.compile_logp()(_raw(m1, r1))
    assert repr(float(lp0)) == repr(float(lp1))


# ---------------------------------------------------------------------------
# The restart file
# ---------------------------------------------------------------------------


def test_restart_file_writes_each_epoch_under_its_label(tmp_path):
    """
    Given a trace with 3 sampled TTV coefficients, the 5 derived per-epoch
    TTVs, and the owner, label and restart_as stamps a fit writes,
    When mkparam writes the restart file,
    Then each epoch is written as planet.b.ttv_<epoch label> with its own
    derived value, and no coefficient key is written.
    """
    ttv = np.array([1e-3, -2e-3, 5e-4, 0.0, 5e-4])
    labels = ["m1", "0", "2", "5", "7"]
    post = xr.Dataset(
        {
            "planet.ttv_coeff": xr.DataArray(
                np.zeros((1, 1, 3)), dims=["chain", "draw", "c"]
            ),
            "planet.ttv_coeff_raw": xr.DataArray(
                np.zeros((1, 1, 3)), dims=["chain", "draw", "c"]
            ),
            "planet.ttv": xr.DataArray(
                ttv[None, None, :], dims=["chain", "draw", "e"]
            ),
        }
    )
    stats = xr.Dataset(
        {"lp": xr.DataArray(np.array([[-1.0]]), dims=["chain", "draw"])}
    )
    idata = az.from_dict({"posterior": post, "sample_stats": stats})
    idata.attrs[OWNERS_ATTR] = json.dumps(
        {"planet.ttv": ["b"] * 5, "planet.ttv_coeff": ["b"] * 3}
    )
    idata.attrs[SUFFIXES_ATTR] = json.dumps({"planet.ttv": labels})
    idata.attrs[RESTART_AS_ATTR] = json.dumps(
        {"planet.ttv_coeff": "planet.ttv"}
    )
    trace = tmp_path / "trace.nc"
    idata.to_netcdf(str(trace))
    config = {"prefix": "fitresults/x", "planet": [{"name": "b", "ttv": True}]}

    out = write_param_file(config, base_dir=tmp_path, trace_path=trace)
    written = yaml.safe_load(out.read_text())

    keys = {k: v for k, v in written.items() if "ttv" in k}
    assert set(keys) == {f"planet.b.ttv_{lab}" for lab in labels}
    for lab, v in zip(labels, ttv):
        assert keys[f"planet.b.ttv_{lab}"]["initval"] == pytest.approx(v)


# ---------------------------------------------------------------------------
# The per-epoch table
# ---------------------------------------------------------------------------


def test_the_epochs_table_lists_each_offset_and_transit_time(
    ttv_system, tmp_path
):
    """
    Given user-unit posteriors on planet b's TTVs, tc and P (draws last,
    the layout System.distribute_posterior writes),
    When the planet writes its reports,
    Then <prefix>_epochs.csv has one ttv row and one transit_time row per
    epoch, the transit time being tc + E P + TTV per draw, and
    <prefix>_epochs.tex is a deluxetable with one line per epoch.
    """
    import csv

    system = ttv_system[0]
    rng = np.random.default_rng(3)
    n = 400
    ttv = _injected_ttvs()[:, None] + rng.normal(0.0, 1e-4, (5, n))
    tc = _TC + rng.normal(0.0, 1e-4, n)
    per = _PERIOD + rng.normal(0.0, 1e-6, n)
    old = [
        (p, p.posterior)
        for p in (system.planet.ttv, system.orbit.tc, system.orbit.period)
    ]
    try:
        system.planet.ttv.posterior = ttv
        system.orbit.tc.posterior = tc
        system.orbit.period.posterior = per
        system.planet.write_reports(system, tmp_path / "fit")
    finally:
        for p, post in old:
            p.posterior = post

    with open(tmp_path / "fit_epochs.csv") as f:
        rows = list(csv.DictReader(f))
    by = {(r["epoch"], r["quantity"]): r for r in rows}
    assert len(rows) == 10
    for i, e in enumerate(_EPOCHS):
        assert by[(str(e), "ttv")]["label"] == epochs.epoch_label(e)
        assert float(by[(str(e), "ttv")]["median"]) == pytest.approx(
            np.median(ttv[i]), abs=1e-12
        )
        assert float(by[(str(e), "transit_time")]["median"]) == pytest.approx(
            np.median(tc + e * per + ttv[i]), abs=1e-9
        )
    tex = (tmp_path / "fit_epochs.tex").read_text()
    assert tex.startswith(r"\begin{deluxetable}")
    assert sum(line.startswith("b & ") for line in tex.splitlines()) == 5
