"""Tests for the PTDE (Parallel Tempering + Differential Evolution) sampler."""

import logging
import multiprocessing as mp
import threading
import time
import tracemalloc

import arviz as az
import numpy as np
import pymc as pm
import pytest
import xarray as xr
from scipy.stats import kstest

from conftest import requires_fork
from exozippy.components.parameter import Parameter
from exozippy.samplers._common import (
    resolve_start_population,
    start_spread_ratios,
    warn_if_starts_underdispersed,
)
from exozippy.samplers.ladder import _geometric_ladder
from exozippy.samplers.ptde import (
    _PROBE_FLAT_SCALE,
    _active_rungs,
    _make_starts,
    _probe_scales,
    _probe_step_1d,
    _shutdown_pool,
    _worker_init,
    ptde_sample,
)
from exozippy.samplers.ptde_async import ptde_async_sample
from exozippy.system import System


def _hang_forever(_):
    """Stands in for a logp call that enters an unbreakable loop for some
    pathological proposal (module-level so fork workers inherit it)."""
    while True:
        time.sleep(0.01)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MinimalSystem:
    """Minimal system stub for ptde_sample: supplies raw_start from model."""

    active_components = {}

    def get_raw_start(self, model):
        return model.initial_point()


def _simple_model():
    """2-D standard normal — fast, gradient-free friendly, known mean/std."""
    with pm.Model() as model:
        pm.Normal("x", mu=0.0, sigma=1.0)
        pm.Normal("y", mu=3.0, sigma=0.5)
    return model


# ---------------------------------------------------------------------------
# _geometric_ladder
# ---------------------------------------------------------------------------


def test_geometric_ladder_single_temp_returns_one():
    """
    Given n_temps=1,
    When _geometric_ladder is called,
    Then it returns [1.0] regardless of T_max.
    """
    result = _geometric_ladder(1, T_max=200.0)
    assert list(result) == [1.0]


def test_geometric_ladder_first_is_one_last_is_T_max():
    """
    Given n_temps=8, T_max=200,
    When _geometric_ladder is called,
    Then the ladder starts at T=1 (target) and ends at T=T_max (hottest).
    """
    temps = _geometric_ladder(8, T_max=200.0)
    assert len(temps) == 8
    assert np.isclose(temps[0], 1.0)
    assert np.isclose(temps[-1], 200.0)


def test_geometric_ladder_is_monotonically_increasing():
    """
    Given any valid n_temps and T_max > 1,
    When _geometric_ladder is called,
    Then every rung is strictly hotter than the previous.
    """
    temps = _geometric_ladder(5, T_max=50.0)
    assert all(temps[i] < temps[i + 1] for i in range(len(temps) - 1))


# ---------------------------------------------------------------------------
# cores formula
# ---------------------------------------------------------------------------


def test_default_cores_is_within_physical_bounds():
    """
    Given no user-specified cores,
    When the default formula max(1, min(int(phys*0.75), phys-1)) is applied,
    Then the result is at least 1 and strictly less than the physical count.
    """
    phys = mp.cpu_count()
    cores = max(1, min(int(phys * 0.75), phys - 1))
    assert cores >= 1
    assert cores < phys or phys == 1


# ---------------------------------------------------------------------------
# n_chains default
# ---------------------------------------------------------------------------


def test_n_chains_defaults_to_twice_n_params():
    """
    Given a 2-parameter model and no explicit n_chains,
    When ptde_sample runs,
    Then the returned posterior has 2*2=4 chains.
    """
    model = _simple_model()
    system = _MinimalSystem()
    idata = ptde_sample(
        model,
        system,
        draws=20,
        tune=20,
        n_temps=2,
        T_max=2.0,
        cores=1,
        seed=42,
        log_interval=100,
    )
    # 2 params → n_chains = 4; 2 temps × 4 chains = 8 total chains in the run,
    # but only T=1 chains are stored in posterior → 4 chains
    assert idata.posterior.sizes["chain"] == 4


# ---------------------------------------------------------------------------
# End-to-end: InferenceData structure
# ---------------------------------------------------------------------------


def test_ptde_returns_inferencedata_with_expected_structure():
    """
    Given a simple 2-D normal model,
    When ptde_sample runs with minimal settings,
    Then the result is an InferenceData with posterior vars x and y,
      sample_stats contains lp, and dims are (chain, draw).
    """
    model = _simple_model()
    system = _MinimalSystem()
    idata = ptde_sample(
        model,
        system,
        draws=30,
        tune=20,
        n_temps=2,
        T_max=2.0,
        n_chains=4,
        cores=1,
        seed=0,
        log_interval=100,
    )

    assert isinstance(idata, xr.DataTree)
    assert hasattr(idata, "posterior")
    post = idata.posterior
    assert "x" in post.data_vars
    assert "y" in post.data_vars
    assert "chain" in post.dims
    assert "draw" in post.dims
    assert post.sizes["draw"] == 30
    assert "lp" in idata.sample_stats.data_vars


# ---------------------------------------------------------------------------
# _active_rungs (rung thinning)
# ---------------------------------------------------------------------------


def test_active_rungs_no_thinning_returns_all_rungs_every_step():
    """
    Given thin_factor=1 (default, disabled),
    When _active_rungs is called at any step,
    Then every rung is active, regardless of thin_start.
    """
    for step in range(5):
        assert _active_rungs(
            step, n_temps=8, thin_start=4, thin_factor=1
        ) == list(range(8))


def test_active_rungs_cold_rungs_always_active():
    """
    Given thinning enabled (factor=2, start=4),
    When _active_rungs is called at any step,
    Then rungs below thin_start (0-3) are always in the result.
    """
    for step in range(6):
        active = _active_rungs(step, n_temps=8, thin_start=4, thin_factor=2)
        assert set(range(4)).issubset(active)


def test_active_rungs_hot_rungs_thinned_on_alternate_steps():
    """
    Given thinning enabled (factor=2, start=4, n_temps=8),
    When _active_rungs is called across steps 0 and 1,
    Then hot rungs (4-7) are active on step 0 (all 8 rungs) and absent on
      step 1 (only rungs 0-3).
    """
    assert _active_rungs(0, n_temps=8, thin_start=4, thin_factor=2) == list(
        range(8)
    )
    assert _active_rungs(1, n_temps=8, thin_start=4, thin_factor=2) == [
        0,
        1,
        2,
        3,
    ]
    assert _active_rungs(2, n_temps=8, thin_start=4, thin_factor=2) == list(
        range(8)
    )


def test_active_rungs_no_thinning_before_thin_after():
    """
    Given thinning (factor=4, start=4, n_temps=8) with thin_after=6,
    When _active_rungs is called before and after step 6,
    Then every rung moves on every step before it, and the factor-4 pattern
      holds from it on (a thinned rung lags the rung below it during burn-in,
      which collapses the swap between them).
    """
    for step in range(6):
        assert _active_rungs(
            step, n_temps=8, thin_start=4, thin_factor=4, thin_after=6
        ) == list(range(8))
    assert _active_rungs(
        6, n_temps=8, thin_start=4, thin_factor=4, thin_after=6
    ) == [0, 1, 2, 3]
    assert _active_rungs(
        8, n_temps=8, thin_start=4, thin_factor=4, thin_after=6
    ) == list(range(8))


def test_ptde_rejects_a_negative_rung_thin_after():
    """
    Given rung_thin_after=-1,
    When ptde_sample starts,
    Then it raises, naming the key.
    """
    with pytest.raises(ValueError, match="rung_thin_after"):
        ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=5,
            tune=5,
            n_temps=2,
            n_chains=4,
            cores=1,
            seed=1,
            rung_thin_factor=2,
            rung_thin_after=-1,
        )


def test_ptde_progress_line_reports_per_rung_lp(caplog):
    """
    Given a 3-rung PTDE run,
    When a progress line is logged,
    Then it carries one median lp per rung, so a rung lagging its
      neighbors is a one-line read.
    """
    with caplog.at_level(1, logger="exozippy.samplers.ptde"):
        ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=10,
            tune=10,
            n_temps=3,
            T_max=4.0,
            n_chains=4,
            cores=1,
            seed=1,
            log_interval=5,
        )
    lines = [
        r.message
        for r in caplog.records
        if r.message.startswith("PTDE ") and "lp=[" in r.message
    ]
    assert lines
    lp_field = lines[-1].split("lp=[", 1)[1].split("]", 1)[0]
    assert len(lp_field.split(",")) == 3


def test_ptde_rung_thinning_runs_end_to_end():
    """
    Given a simple 2-temp model with rung_thin_factor=2,
    When ptde_sample runs,
    Then it completes and returns the expected InferenceData structure
      (rung thinning must not break basic sampling).
    """
    model = _simple_model()
    system = _MinimalSystem()
    idata = ptde_sample(
        model,
        system,
        draws=30,
        tune=20,
        n_temps=4,
        T_max=8.0,
        n_chains=4,
        cores=1,
        seed=1,
        log_interval=100,
        rung_thin_factor=2,
        rung_thin_start=2,
        rung_thin_after=5,
    )
    assert idata.posterior.sizes["draw"] == 30
    assert idata.posterior.sizes["chain"] == 4


def test_ptde_collect_rung_timing_runs_end_to_end(
    caplog, tmp_path, monkeypatch
):
    """
    Given collect_rung_timing=True on a multi-temp model,
    When ptde_sample runs,
    Then it completes normally and logs a per-rung timing summary line
      for every rung.
    """
    # The sampler writes <label>_rung_times.npz into the cwd (by design,
    # beside the run's own outputs); keep it out of the checkout.
    monkeypatch.chdir(tmp_path)
    model = _simple_model()
    system = _MinimalSystem()
    with caplog.at_level("INFO", logger="exozippy.samplers.ptde"):
        idata = ptde_sample(
            model,
            system,
            draws=20,
            tune=20,
            n_temps=3,
            T_max=8.0,
            n_chains=4,
            cores=1,
            seed=3,
            log_interval=100,
            collect_rung_timing=True,
        )
    assert list(tmp_path.glob("*_rung_times.npz"))
    assert idata.posterior.sizes["draw"] == 20
    messages = "\n".join(r.message for r in caplog.records)
    assert "PTDE per-rung logp timing" in messages
    for k in range(3):
        assert f"rung {k}" in messages


def test_ptde_warns_once_when_t1_lp_exceeds_plausibility_ceiling(caplog):
    """
    Given a plausibility ceiling set far below any lp this model can
    legitimately reach,
    When ptde_sample runs and a T=1 chain's accepted lp exceeds it,
    Then a single loud warning is logged (not one per step) naming the
    offending chain and lp -- this is the early-detection guard for the
    DC2018_128-style runaway (examples/DC2018_128), where a buggy unbounded
    logp term let a T=1 chain's lp climb to 1e15..1e39 unnoticed until
    post-hoc mode identification discarded the run.
    """
    model = _simple_model()
    system = _MinimalSystem()
    with caplog.at_level("WARNING", logger="exozippy.samplers.ptde"):
        ptde_sample(
            model,
            system,
            draws=20,
            tune=20,
            n_temps=2,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=1,
            log_interval=100,
            lp_plausibility_ceiling=0.1,
        )
    warnings = [
        r.message
        for r in caplog.records
        if "plausibility ceiling" in r.message
    ]
    assert len(warnings) == 1, (
        f"expected exactly one plausibility-ceiling warning, got "
        f"{len(warnings)}: {warnings}"
    )
    assert "T=1 chain" in warnings[0]


def test_ptde_posterior_mean_near_true_values():
    """
    Given a 2-D normal model with known mean (x=0, y=3),
    When ptde_sample runs with enough draws,
    Then the posterior mean of each variable is within 1 sigma of the truth.
    """
    model = _simple_model()
    system = _MinimalSystem()
    idata = ptde_sample(
        model,
        system,
        draws=200,
        tune=100,
        n_temps=2,
        T_max=4.0,
        n_chains=6,
        cores=1,
        seed=7,
        log_interval=500,
    )
    x_mean = float(idata.posterior["x"].values.mean())
    y_mean = float(idata.posterior["y"].values.mean())
    assert abs(x_mean) < 1.0, f"x posterior mean {x_mean:.2f} too far from 0"
    assert abs(y_mean - 3.0) < 0.5, (
        f"y posterior mean {y_mean:.2f} too far from 3"
    )


# ---------------------------------------------------------------------------
# _probe_scales: step search
# ---------------------------------------------------------------------------


def test_probe_scale_recovers_gaussian_sigma():
    """
    Given an exactly Gaussian logp with known per-element sigma,
    When _probe_scales probes it,
    Then each scale is that element's sigma -- for a Gaussian the step costing
      0.5 nats IS 1 sigma, so the correct answer is known in closed form.
    """
    # ARRANGE
    sigmas = np.array([0.25, 1.0, 4.0])
    start = {"x": np.zeros(3)}

    def logp_fn(p):
        return float(-0.5 * np.sum((p["x"] / sigmas) ** 2))

    # ACT
    _, scales = _probe_scales(start, logp_fn)

    # ASSERT
    np.testing.assert_allclose(scales["x"], sigmas, rtol=0.05)


def test_probe_step_1d_lands_on_the_target_drop():
    """
    Given a logp probed from a start OFFSET from its mode,
    When _probe_step_1d searches one direction,
    Then the returned step is where logp has fallen ~0.5 nats below the START
      in that direction -- including when the direction starts out UPHILL and
      the search must grow through the turnover to find the far side.
    """

    # ARRANGE: mode at 3.0, start at 0.0.  +x climbs to the mode then falls;
    # -x falls immediately.
    def logp(x):
        return -0.5 * (x - 3.0) ** 2

    map_lp = logp(0.0)

    def eval_delta(step):
        return map_lp - logp(step)

    # 0.5 nats below logp(0) is (x-3)^2 = 10, i.e. x = 3 +/- sqrt(10)
    for sign, expected in (
        (1.0, 3.0 + np.sqrt(10.0)),
        (-1.0, np.sqrt(10.0) - 3.0),
    ):
        # ACT
        step = _probe_step_1d(eval_delta, sign)

        # ASSERT
        assert step == pytest.approx(expected, rel=0.05)
        assert eval_delta(sign * step) == pytest.approx(0.5, abs=0.05)


def test_probe_scale_measures_curvature_when_start_is_off_mode():
    """
    Given a Gaussian logp probed from a start offset from its mode,
    When _probe_scales probes it,
    Then the scale is the curvature width sigma, NOT the one-sided 0.5-nat
      drop distance (0.5/gradient) an off-mode start contaminates.

    The symmetric second difference cancels the gradient term identically,
    so the probe returns sigma from any start.  The old nearer-contour rule
    returned sqrt(10)-3 ~ 0.16 here (and ~1e-3 sigma on ob140939's start
    5900 nats below the posterior, whose mass matrix then re-widened the
    raw posterior into the raw-cancellation clip's wall at |raw| = 1e4,
    since removed by review 1.2.9).
    """
    # ARRANGE: mode at 3.0, unit width, start 3 sigma away at 0.0
    start = {"x": np.zeros(1)}

    def logp_fn(p):
        return float(-0.5 * (p["x"][0] - 3.0) ** 2)

    # ACT
    _, scales = _probe_scales(start, logp_fn)
    s = float(scales["x"][0])

    # ASSERT: the local (and global) Gaussian width is 1.0 regardless of the
    # 3-sigma displacement.
    assert s == pytest.approx(1.0, rel=0.05)


def test_probe_scale_linear_logp_is_not_extrapolated_quadratically():
    """
    Given a logp that is exactly LINEAR in one element,
    When _probe_scales probes it,
    Then the scale is the true 0.5-nat step (target/gradient), not the
      quadratic extrapolation from the smallest probe.
    """
    # ARRANGE: logp = -g*x  =>  drop of 0.5 nats at exactly x = 0.5/g
    g = 0.32
    start = {"x": np.zeros(1)}

    def logp_fn(p):
        return float(-g * p["x"][0])

    # ACT
    _, scales = _probe_scales(start, logp_fn)

    # ASSERT: true step is 0.5/0.32 = 1.5625.  Only one direction (+x) falls;
    # -x rises forever and is reported flat, so the scale is that one direction.
    assert scales["x"][0] == pytest.approx(0.5 / g, rel=0.05)


def test_probe_scale_flat_direction_falls_back():
    """
    Given an element logp does not depend on at all,
    When _probe_scales probes it,
    Then it falls back to _PROBE_FLAT_SCALE instead of hanging or returning 0.
    """
    # ARRANGE
    start = {"x": np.zeros(2)}

    def logp_fn(p):
        return float(-0.5 * p["x"][0] ** 2)  # x[1] unused

    # ACT
    _, scales = _probe_scales(start, logp_fn)

    # ASSERT
    assert scales["x"][0] == pytest.approx(1.0, rel=0.05)  # constrained
    assert scales["x"][1] == _PROBE_FLAT_SCALE  # flat


def test_probe_scale_respects_hard_prior_wall():
    """
    Given a hard prior wall (logp = -inf) close to the start on one side,
    When _probe_scales probes it,
    Then the returned scale stays inside the wall rather than proposing across
      it, which would make every jittered start non-finite.
    """
    # ARRANGE: wall at x = -0.5, gentle Gaussian otherwise
    start = {"x": np.zeros(1)}

    def logp_fn(p):
        x = p["x"][0]
        if x <= -0.5:
            return -np.inf
        return float(-0.5 * (x / 3.0) ** 2)

    # ACT
    _, scales = _probe_scales(start, logp_fn)

    # ASSERT: the wall-side search cannot exceed 0.5; averaged with the open
    # side the scale must stay finite and positive.
    s = float(scales["x"][0])
    assert 0.0 < s < 3.0
    assert np.isfinite(logp_fn({"x": np.array([-0.5 + 1e-9])}))


# ---------------------------------------------------------------------------
# Chain seeding: physical-space truncated jitter
# ---------------------------------------------------------------------------


class _ParamSystem:
    """Exposes the real System.jitter_raw_start against a bare Parameter."""

    def __init__(self, par):
        self._par = par

    def get_all_parameters(self):
        return [self._par]

    jitter_raw_start = System.jitter_raw_start


def _flat_param():
    """A parameter whose logp is flat in PHYSICAL space out to both bounds."""
    with pm.Model() as model:
        par = Parameter(
            label="p", initval=0.5, init_scale=0.05, lower=0.0, upper=1.0
        )
        par.build_pymc()
    return par, model


def _narrow_param():
    """A parameter tightly constrained relative to its prior volume."""
    with pm.Model() as model:
        par = Parameter(
            label="p",
            initval=0.5,
            init_scale=0.05,
            mu=0.5,
            sigma=0.02,
            lower=0.0,
            upper=1.0,
        )
        par.build_pymc()
    return par, model


def _seed_physical(par, model, n, factor=3.0, seed=0):
    logp_fn = model.compile_logp()
    center = {"p_raw": np.zeros(1)}
    _, scales = _probe_scales(center, logp_fn)
    sysobj = _ParamSystem(par)
    rng = np.random.default_rng(seed)
    raws = [
        sysobj.jitter_raw_start(center, scales, factor, rng)["p_raw"][0]
        for _ in range(n)
    ]
    return np.array([par.phys_from_raw(np.array([r]))[0] for r in raws])


def test_phys_from_raw_roundtrips_through_raw_from_initval():
    """
    Given a raw coordinate,
    When it is mapped to physical and back,
    Then the original raw value is recovered -- phys_from_raw must be the exact
      inverse of raw_from_initval, since seeding maps raw -> physical, draws,
      and maps the draw back.
    """
    # ARRANGE
    par, _ = _flat_param()

    for raw in (-2.5, -0.3, 0.0, 0.7, 3.1):
        # ACT
        phys = par.phys_from_raw(np.array([raw]))
        back = par.raw_from_initval(phys)

        # ASSERT
        assert back[0] == pytest.approx(raw, abs=1e-9)


def test_seeding_is_uniform_for_a_flat_parameter():
    """
    Given a parameter whose logp is flat out to its bounds,
    When chains are seeded,
    Then the physical starts are ~uniform rather than piled at the bounds.

    Jittering in RAW space saturates the logit transform: `lower +
    span*sigmoid(lq)` folds both tails onto the bounds once the jitter's width
    in lq approaches ~3, which for a flat parameter it always does (factor*1.41,
    independent of init_scale).  That started 31.5% of chains within 1% of a
    bound where uniform wants 2.0%.
    """
    # ARRANGE / ACT
    v = _seed_physical(*_flat_param(), n=4000)

    # ASSERT: no pileup -- at or under uniform's own 2% / 0.2%
    assert ((v < 0.01) | (v > 0.99)).mean() < 0.03
    assert ((v < 0.001) | (v > 0.999)).mean() < 0.005
    # ASSERT: actually uniform, not merely un-piled (uniform sd = 1/sqrt(12))
    assert v.std() == pytest.approx(1.0 / np.sqrt(12.0), rel=0.10)
    assert kstest(v, "uniform").statistic < 0.05


def test_seeding_preserves_overdispersion_when_curvature_exists():
    """
    Given a parameter tightly constrained relative to its prior volume,
    When chains are seeded,
    Then they keep EXOFASTv2's factor-x over-dispersion.

    The flat-case fix must not cost over-dispersion where the parameter does
    not feel its bounds: truncation simply never bites there.
    """
    # ARRANGE / ACT: sigma=0.02 on a span of 1, factor=3 -> target sd 0.06
    v = _seed_physical(*_narrow_param(), n=4000, factor=3.0)

    # ASSERT
    assert v.std() == pytest.approx(3.0 * 0.02, rel=0.15)
    assert ((v < 0.01) | (v > 0.99)).mean() == 0.0


def test_make_starts_falls_back_when_system_has_no_jitter():
    """
    Given a system stub that does not implement jitter_raw_start,
    When _make_starts runs,
    Then it still produces finite starts via the historical raw-space jitter.
    """
    # ARRANGE
    model = _simple_model()
    logp_fn = model.compile_logp()
    raw_start = model.initial_point()
    rng = np.random.default_rng(0)

    # ACT: system=None is the no-jitter path
    starts, _ = _make_starts(6, raw_start, logp_fn, rng, system=None)

    # ASSERT
    assert len(starts) == 6
    assert all(np.isfinite(float(logp_fn(s))) for s in starts)


# ---------------------------------------------------------------------------
# eval_timeout, actually FIRING (review 7.4.2).  It was only ever tested in
# the "no timeout fires" regime, so the sentinel handling, describe_proposal
# and the pool recycle had no coverage at all.
# ---------------------------------------------------------------------------


def _slower_than(seconds):
    """A logp every call of which outlasts the timeout under test."""

    def _logp(point):
        time.sleep(seconds)
        return -0.5 * float(np.asarray(point["x"])) ** 2

    return _logp


@requires_fork
@pytest.mark.parametrize("collect_rung_timing", [False, True])
def test_sync_eval_timeout_rejects_the_proposal_and_recycles(
    caplog, collect_rung_timing, tmp_path, monkeypatch
):
    """
    Given a logp slower than eval_timeout on EVERY call,
    When ptde_sample runs,
    Then each proposal is timed out and rejected, the offending parameters
      are logged in both physical and raw space, the worker pool is
      recycled, the count reaches the wrap-up line, and the run still
      returns a well-formed trace.

    Parameterized over collect_rung_timing because the timeout SENTINEL
    changes shape with it -- (-inf, elapsed) instead of a bare -inf -- and
    the unpack that reads it had no coverage either.  Every proposal being
    rejected also means the stored draw is the start state, which is what
    makes the whole thing deterministic.

    This exercises the shutdown path too: the last workers are still asleep
    when the run ends, and they ignore SIGTERM (_worker_init), so a
    close()+join() at wrap-up would hang here (review 2.4.1).
    """
    # collect_rung_timing writes <label>_rung_times.npz into the cwd.
    monkeypatch.chdir(tmp_path)
    # ARRANGE
    if mp.cpu_count() < 2:
        pytest.skip("eval_timeout has no effect with a single core")
    with pm.Model() as model:
        pm.Normal("x", mu=0.0, sigma=1.0)
    model.compile_logp = lambda *a, **k: _slower_than(1.0)

    # ACT
    with caplog.at_level(logging.DEBUG, logger="exozippy.samplers.ptde"):
        idata = ptde_sample(
            model,
            _MinimalSystem(),
            draws=1,
            tune=1,
            n_temps=1,
            n_chains=4,
            cores=2,
            initvals=[{"x": np.array(0.1 * j)} for j in range(4)],
            seed=8,
            log_interval=10**6,
            eval_timeout=0.2,
            collect_rung_timing=collect_rung_timing,
            min_ess=None,
            max_rhat=None,
        )

    # ASSERT
    assert "logp call exceeded eval_timeout" in caplog.text
    assert "physical params" in caplog.text and "raw params" in caplog.text
    assert "recycling worker pool" in caplog.text
    assert "eval_timeouts=" in caplog.text
    assert idata.posterior.sizes["draw"] == 1
    # every proposal was rejected, so the draw is the start state
    assert np.allclose(
        sorted(np.ravel(idata.posterior["x"].values)),
        [0.0, 0.1, 0.2, 0.3],
    )


# ---------------------------------------------------------------------------
# Sync early-stop paths (review 7.4.1): every one of these was uncovered,
# while the async sampler's maxtime path was not.
# ---------------------------------------------------------------------------


def test_sync_stops_early_when_the_convergence_criterion_is_met(caplog):
    """
    Given loose min_ess/max_rhat thresholds and far more draws than needed,
    When ptde_sample reaches its first geometric convergence check,
    Then it stops there, says so, and returns the draws it has -- the
      min_ess/max_rhat branch and _check_convergence with it, neither of
      which any test had ever invoked.
    """
    # ARRANGE / ACT
    with caplog.at_level(logging.INFO, logger="exozippy.samplers.ptde"):
        idata = ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=5000,
            tune=10,
            n_temps=2,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=2,
            log_interval=10**6,
            min_ess=1.0,
            max_rhat=100.0,
        )

    # ASSERT: the first check sits at 100 draws (see
    # _convergence_check_schedule), so it stops there, not at 5000
    assert idata.posterior.sizes["draw"] == 100
    assert "convergence criterion met" in caplog.text
    assert "PTDE convergence @ 100 draws" in caplog.text
    assert "early stop" in caplog.text


def test_sync_stops_on_maxtime_and_keeps_the_draws_it_has(caplog):
    """
    Given a wall-clock budget that expires during the DRAW phase,
    When ptde_sample runs,
    Then it stops, logs the limit, and returns the draws collected so far.
    """
    # ARRANGE / ACT
    with caplog.at_level(logging.INFO, logger="exozippy.samplers.ptde"):
        idata = ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=10**6,
            tune=1,
            n_temps=2,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=6,
            log_interval=10**6,
            maxtime=0.5,
            min_ess=None,
            max_rhat=None,
        )

    # ASSERT
    assert 1 <= idata.posterior.sizes["draw"] < 10**6
    assert "wall-clock limit" in caplog.text
    assert "early stop" in caplog.text


def test_sync_maxtime_during_tune_aborts_rather_than_saving_nothing(caplog):
    """
    Given a budget so small it expires during TUNE, before any draw exists,
    When ptde_sample runs,
    Then it raises KeyboardInterrupt -- there is nothing to save, and
      returning an empty InferenceData would look like a completed fit.

    The finish forecast is switched off here: by default it would shorten
    this tune once the measured rate showed it cannot fit, which is the
    point of it (tests/test_tune_forecast.py) and not this path.
    """
    with caplog.at_level(logging.WARNING, logger="exozippy.samplers.ptde"):
        with pytest.raises(KeyboardInterrupt):
            ptde_sample(
                _simple_model(),
                _MinimalSystem(),
                draws=10,
                tune=10**6,
                n_temps=2,
                T_max=2.0,
                n_chains=4,
                cores=1,
                seed=6,
                log_interval=10**6,
                maxtime=0.3,
                min_ess=None,
                max_rhat=None,
                tune_forecast="off",
            )
    assert "no draws to save" in caplog.text


def test_sync_raises_when_the_run_collects_no_draws_at_all():
    """
    Given draws=0,
    When ptde_sample finishes its tune steps,
    Then it raises RuntimeError rather than handing back an empty trace.
    """
    with pytest.raises(RuntimeError, match="no draws were collected"):
        ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=0,
            tune=2,
            n_temps=2,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=1,
            log_interval=10**6,
            min_ess=None,
            max_rhat=None,
        )


# ---------------------------------------------------------------------------
# Chunked draw storage (review 6.4.5)
# ---------------------------------------------------------------------------


def test_draw_storage_grows_in_chunks_and_preserves_what_was_written():
    """
    Given draw buffers smaller than the draws about to be taken,
    When they are grown,
    Then the dict is mutated IN PLACE (the GUI callback and the convergence
      check both hold it by reference), every value already written
      survives, and the new capacity is a whole chunk.
    """
    # ARRANGE
    from exozippy.samplers._common import grow_draw_storage

    stored_raw = {"x": np.zeros((3, 4)), "y": np.zeros((3, 4, 2))}
    stored_lp = np.zeros((3, 4))
    same_dict = stored_raw
    stored_raw["x"][:, :4] = 7.0
    stored_lp[:, :4] = -1.5

    # ACT
    stored_lp = grow_draw_storage(stored_raw, stored_lp, needed=5, chunk=6)

    # ASSERT
    assert stored_raw is same_dict
    assert stored_raw["x"].shape == (3, 10)
    assert stored_raw["y"].shape == (3, 10, 2)
    assert stored_lp.shape == (3, 10)
    assert (stored_raw["x"][:, :4] == 7.0).all()
    assert (stored_lp[:, :4] == -1.5).all()
    # already big enough -> untouched, same object
    before = stored_lp
    assert grow_draw_storage(stored_raw, stored_lp, needed=10) is before


def test_hot_draw_storage_grows_on_the_draw_axis_and_pads_with_nan():
    """
    Given thinned hot-rung buffers, which carry a leading rung axis,
    When they are grown,
    Then the DRAW axis (axis 2) is the one that grows, what was written
      survives, and the unwritten lp tail is NaN -- not a zero that would
      read as a real log-density.

    grow_draw_storage's sibling, for review 6.4.6's hot group.  The default
    chunk is divided by the rung count so one growth step costs the same
    memory here as it does at T=1.
    """
    # ARRANGE
    from exozippy.samplers._common import (
        DRAW_CHUNK,
        grow_hot_draw_storage,
        hot_draw_chunk,
    )

    stored_raw = {"x": np.zeros((2, 3, 4)), "y": np.zeros((2, 3, 4, 5))}
    stored_lp = np.full((2, 3, 4), np.nan)
    same_dict = stored_raw
    stored_raw["x"][...] = 7.0
    stored_lp[...] = -1.5

    # ACT
    stored_lp = grow_hot_draw_storage(stored_raw, stored_lp, 5, chunk=6)

    # ASSERT
    assert stored_raw is same_dict
    assert stored_raw["x"].shape == (2, 3, 10)
    assert stored_raw["y"].shape == (2, 3, 10, 5)
    assert stored_lp.shape == (2, 3, 10)
    assert (stored_raw["x"][:, :, :4] == 7.0).all()
    assert (stored_lp[:, :, :4] == -1.5).all()
    assert np.isnan(stored_lp[:, :, 4:]).all()
    # already big enough -> untouched, same object
    before = stored_lp
    assert grow_hot_draw_storage(stored_raw, stored_lp, 10) is before
    # the per-step cost is normalized by the rung count
    assert hot_draw_chunk(8) == DRAW_CHUNK // 8
    assert hot_draw_chunk(0) == DRAW_CHUNK


def _early_stop_kwargs(sampler):
    """The common early-stop invocation for both PTDE samplers.

    The hot-rung buffers are switched off in BOTH arms so the measurement is
    of the T=1 group -- store_hot_chains used to be a ptde_async-only key and
    needed a special case here; it is now shared
    (samplers._common.HotChainRecorder), so both arms take the same kwargs.
    """
    kwargs = dict(
        draws=10**6,
        tune=2,
        n_temps=2,
        T_max=2.0,
        n_chains=4,
        cores=1,
        seed=4,
        log_interval=10**6,
        maxtime=0.5,
        min_ess=None,
        max_rhat=None,
    )
    kwargs["store_hot_chains"] = False
    return kwargs


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_an_early_stop_does_not_allocate_the_draws_it_never_takes(sampler):
    """
    Given a huge configured draw count and a run that stops almost at once,
    When sampling finishes,
    Then the buffers hold one chunk, not the configured count.

    At draws=252600 on a 27-parameter model the old full preallocation was
    ~1.6 GB of resident memory for draws the run never took.  Here the same
    shape is 4 chains x 1e6 draws x 2 variables = 96 MB, measured with
    tracemalloc (which counts numpy's own allocations).

    ONE RULE, BOTH SAMPLERS -- that is what the parametrization is for.
    Review 6.4.5 fixed this in ptde.py and closed; ptde_async, which is the
    production default, kept preallocating for another review cycle (6.4.6)
    because nothing failed when only one of the two was fixed.  A storage or
    memory fix to one PTDE sampler is not done until this test covers both.
    """
    # ARRANGE / ACT
    from exozippy.samplers._common import DRAW_CHUNK

    tracemalloc.start()
    try:
        idata = sampler(
            _simple_model(), _MinimalSystem(), **_early_stop_kwargs(sampler)
        )
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()

    # ASSERT
    assert 1 <= idata.posterior.sizes["draw"] <= DRAW_CHUNK
    assert peak_mb < 40.0, (
        f"peak {peak_mb:.0f} MB -- the full 96 MB draw buffer was allocated "
        f"for a run that took {idata.posterior.sizes['draw']} draws"
    )


def _thin_kwargs(**over):
    """A short, fully-run (no early stop) invocation for the nthin tests."""
    kwargs = dict(
        draws=25,
        tune=5,
        n_temps=2,
        T_max=2.0,
        n_chains=4,
        cores=1,
        seed=11,
        log_interval=10**6,
        min_ess=None,
        max_rhat=None,
        store_hot_chains=False,
    )
    kwargs.update(over)
    return kwargs


def _spy_on_draw_storage(monkeypatch):
    """Record every T=1 growth request: the draws `needed` and the capacity
    the buffers have afterwards.  Both loops call the helper through the
    _common module, so patching the attribute intercepts both."""
    from exozippy.samplers import _common

    seen = {"needed": [], "capacity": []}
    real = _common.grow_draw_storage

    def spy(stored_raw, stored_lp, needed, *a, **k):
        out = real(stored_raw, stored_lp, needed, *a, **k)
        seen["needed"].append(int(needed))
        seen["capacity"].append(int(out.shape[1]))
        return out

    monkeypatch.setattr(_common, "grow_draw_storage", spy)
    return seen


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_both_samplers_store_only_every_nthin_th_draw(sampler, monkeypatch):
    """
    Given nthin=4 and draws=25,
    When either PTDE sampler runs to completion,
    Then the T=1 buffers never hold more than ceil(25/4) = 7 draws per
      chain, and the trace carries draws 0, 4, ..., 24 under their TRUE
      draw numbers, marked as thinned in memory.

    Review 6.4.7: nthin used to act only at the save, so the buffers held
    every draw -- ~190 kB/draw on a 40-parameter fit, and four nthin=10,
    draws=100000 NRES fits were killed at 19-24 GB.  A storage fix to one
    PTDE sampler is not done until this covers both (samplers.md, 6.4.6).
    """
    # ARRANGE
    from exozippy.samplers._common import NTHIN_IN_MEMORY_ATTR

    seen = _spy_on_draw_storage(monkeypatch)

    # ACT
    idata = sampler(_simple_model(), _MinimalSystem(), **_thin_kwargs(nthin=4))

    # ASSERT
    assert max(seen["needed"]) == 7
    assert max(seen["capacity"]) == 7
    assert idata.posterior.sizes["draw"] == 7
    np.testing.assert_array_equal(
        idata.posterior["draw"].values, np.arange(0, 25, 4)
    )
    np.testing.assert_array_equal(
        idata.sample_stats["draw"].values, np.arange(0, 25, 4)
    )
    assert idata.posterior.attrs[NTHIN_IN_MEMORY_ATTR] == 4


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_in_memory_thinning_keeps_the_draws_save_thinning_kept(sampler):
    """
    Given the same seed, run once with nthin=1 and once with nthin=3,
    When the nthin=1 trace is thinned the way run.py's save used to thin it,
    Then the two traces are identical: same values, same lp, same draw
      numbers.  Thinning in memory changes what is HELD, not what is kept
      -- the proposal path does not read the buffers, so it is bit-identical.

    ptde_async is deterministic at cores=1 (results arrive in submission
    order); with a pool it is not, which is why this pins cores=1.
    """
    # ARRANGE / ACT
    full = sampler(_simple_model(), _MinimalSystem(), **_thin_kwargs(nthin=1))
    thin = sampler(_simple_model(), _MinimalSystem(), **_thin_kwargs(nthin=3))
    expected = full.sel(draw=slice(None, None, 3))

    # ASSERT
    for var in ("x", "y"):
        np.testing.assert_array_equal(
            thin.posterior[var].values, expected.posterior[var].values
        )
    np.testing.assert_array_equal(
        thin.sample_stats["lp"].values, expected.sample_stats["lp"].values
    )
    np.testing.assert_array_equal(
        thin.posterior["draw"].values, expected.posterior["draw"].values
    )


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_convergence_checks_count_stored_draws(sampler, monkeypatch):
    """
    Given nthin=2 and draws=250 (125 stored per chain) and a convergence
      target that is never met,
    When either sampler runs,
    Then the early-stop test runs on the thinned buffers at the schedule's
      STORED counts (100, 111, 123 -- three checks, not the nine a raw count
      would trigger), every draw it is handed has been written, and the GUI
      progress payload reports the same stored count its snapshot slices.
    """
    # ARRANGE
    from exozippy.samplers import _common

    checks, states = [], []
    real = _common._check_convergence

    def spy(stored_raw, n_draws, min_ess, max_rhat, stored_lp=None):
        checks.append(n_draws)
        # every stored slot the check reads has been written (a standard
        # normal's lp is never exactly the zero the buffer is padded with)
        assert np.all(stored_lp[:, :n_draws] != 0.0)
        return real(stored_raw, n_draws, min_ess, max_rhat, stored_lp)

    monkeypatch.setattr(_common, "_check_convergence", spy)

    # ACT
    idata = sampler(
        _simple_model(),
        _MinimalSystem(),
        **_thin_kwargs(
            draws=250,
            nthin=2,
            min_ess=10**9,
            max_rhat=1.01,
            progress_callback=states.append,
        ),
    )

    # ASSERT
    assert idata.posterior.sizes["draw"] == 125
    assert len(checks) == 3
    for n, at in zip(checks, (100, 111, 123)):
        assert at <= n <= 125
    if sampler is ptde_sample:
        assert checks == [100, 111, 123]
    assert [s["n_draws"] for s in states] == checks


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
@pytest.mark.parametrize("bad", [0, -2, 2.5, True, "3"])
def test_both_samplers_reject_a_bad_nthin(sampler, bad):
    """
    Given an nthin that is not an integer >= 1,
    When either sampler is called,
    Then it raises before sampling (one validator, both samplers).
    """
    with pytest.raises((TypeError, ValueError), match="nthin must"):
        sampler(_simple_model(), _MinimalSystem(), **_thin_kwargs(nthin=bad))


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_an_early_stop_does_not_allocate_the_hot_draws_it_never_takes(sampler):
    """
    Given store_hot_chains on and a huge configured draw count,
    When the run stops almost at once,
    Then the (rung, chain, draw) hot buffers are chunked too.

    The hot group is the bigger of the two: (n_temps - 1) x n_chains x
    (draws // hot_thin).  Here 7 rungs x 4 chains x 5e5 draws x 2 variables
    is ~224 MB that a 0.5 s run has no use for.

    BOTH SAMPLERS, for the reason spelled out in the T=1 twin above: this was
    ptde_async-only while the key was, and a storage fix to one PTDE sampler
    is not done until the parity test covers both.
    """
    # ARRANGE / ACT
    tracemalloc.start()
    try:
        idata = sampler(
            _simple_model(),
            _MinimalSystem(),
            draws=10**6,
            tune=2,
            n_temps=8,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=4,
            log_interval=10**6,
            maxtime=0.5,
            min_ess=None,
            max_rhat=None,
            store_hot_chains=2,
        )
        peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
    finally:
        tracemalloc.stop()

    # ASSERT
    assert idata.posterior.sizes["draw"] >= 1
    assert peak_mb < 60.0, (
        f"peak {peak_mb:.0f} MB -- the full hot buffer was allocated for a "
        f"run that took {idata.posterior.sizes['draw']} draws"
    )


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
def test_both_samplers_store_the_hot_rungs_they_were_asked_for(sampler):
    """
    Given store_hot_chains set explicitly,
    When either PTDE sampler runs,
    Then a posterior_hot group is written, shaped (rungs x chains, draws),
    carrying a per-chain temperature coordinate and finite untempered lp.

    THIS IS THE ASYMMETRY ITSELF, not a guard against re-introducing it.
    store_hot_chains was honored by ptde_async and IGNORED WITH A WARNING by
    ptde, so a `method: ptde` fit silently had no suppressed-mode detector --
    outputs.ledger.discover_hot_modes had nothing to read.  Nothing about
    retaining a thinned copy of the hot rungs depends on whether proposals
    are dispatched synchronously, which is why the recorder now lives in
    _common and both loops call it; the only thing that differs is which
    counter thins (per-chain iterations for async, the draw index for sync).
    """
    # ARRANGE / ACT
    n_temps, n_chains = 3, 4
    idata = sampler(
        _simple_model(),
        _MinimalSystem(),
        draws=40,
        tune=5,
        n_temps=n_temps,
        T_max=4.0,
        n_chains=n_chains,
        cores=1,
        seed=11,
        log_interval=10**6,
        min_ess=None,
        max_rhat=None,
        store_hot_chains=2,
    )

    # ASSERT
    assert hasattr(idata, "posterior_hot"), (
        f"{sampler.__name__} wrote no posterior_hot group; store_hot_chains "
        f"is shared and must be honored by both samplers"
    )
    hot = idata.posterior_hot
    assert hot.sizes["chain"] == (n_temps - 1) * n_chains
    assert hot.sizes["draw"] >= 1
    # the hot rungs, and only the hot rungs, carry their own temperature
    temps = np.asarray(hot["temperature"])
    assert temps.shape == ((n_temps - 1) * n_chains,)
    assert (temps > 1.0).all(), temps
    # UNtempered lp: comparable to T=1 rather than divided by temperature
    assert np.isfinite(np.asarray(hot["lp"])).all()


@pytest.mark.parametrize(
    "sampler",
    [ptde_sample, ptde_async_sample],
    ids=["ptde", "ptde_async"],
)
@pytest.mark.parametrize(
    "bad",
    [{"swap_schedule": "alternating"}, {"de_mode_hop": 1.5}],
    ids=["swap_schedule", "de_mode_hop"],
)
def test_both_samplers_reject_the_same_bad_shared_knob(sampler, bad):
    """
    Given a knob run.py forwards to both PTDE samplers, set out of range,
    When either sampler is called,
    Then both raise, with the sampler named.

    The useful question about a shared knob is not "is it validated" but
    "is it validated by exactly ONE of them" (reviews 1.4.3, 2.4.16).
    swap_schedule was checked in both -- two copies of one `if` -- while
    de_mode_hop was checked only in ptde_async, so the same config raised
    under one method and was accepted as a probability above 1 under the
    other.  Both now call _common.validate_shared_ptde_args.
    """
    # ARRANGE / ACT / ASSERT
    with pytest.raises(ValueError) as exc:
        sampler(
            _simple_model(),
            _MinimalSystem(),
            draws=2,
            tune=1,
            n_temps=2,
            T_max=2.0,
            n_chains=4,
            cores=1,
            seed=3,
            min_ess=None,
            max_rhat=None,
            **bad,
        )
    assert list(bad)[0] in str(exc.value)


def test_partners_change_the_difference_vector_but_not_the_base_or_the_stream():
    """
    Given a packed population and a separate partner archive,
    When propose() is called with partners=,
    Then the base is still pop[i], the difference comes from the archive,
    And passing partners=pop reproduces the no-partners call BIT FOR BIT.

    This is the mechanical half of review 2.4.20.  ptde_async draws DE
    partners from whatever states are visible, and visibility is weighted by
    evaluation speed, which correlates with position -- so the kernel
    depends on the proposing chain's own cost and the plain Metropolis ratio
    does not correct for it.  The fix hands propose() a snapshot archive.
    Two properties make it safe, and both are asserted here: the BASE must
    stay current (proposing from a stale base would be a different bug --
    the acceptance test compares against the CURRENT lp), and the rng draw
    sequence must not move, since tests elsewhere in this file pin the
    proposal path as bit-identical.
    """
    # ARRANGE -- same construction the bit-identical test below uses
    from exozippy.samplers._common import RawLayout

    rng = np.random.default_rng(7)
    states = [_mixed_state(rng) for _ in range(6)]
    layout = RawLayout(states[0], list(states[0]))
    pop = layout.pack_many(states)
    archive = pop + 100.0  # unmistakably different states
    i, gamma = 2, 0.5

    # ACT / ASSERT -- partners=pop is exactly the old behaviour
    a = layout.propose(np.random.default_rng(11), pop, i, gamma, jitter=0.0)
    b = layout.propose(
        np.random.default_rng(11), pop, i, gamma, jitter=0.0, partners=pop
    )
    assert np.array_equal(a, b), "partners=pop must be the identity case"

    # the archive supplies the DIFFERENCE, the base stays pop[i]
    c = layout.propose(
        np.random.default_rng(11), pop, i, gamma, jitter=0.0, partners=archive
    )
    # archive = pop + const, so every difference vector is IDENTICAL to the
    # live one -- the constant cancels -- which pins that only the
    # difference is taken from the archive and the base is untouched.
    assert np.allclose(c, a), (
        "a constant-offset archive must give the same proposal: the offset "
        "cancels in the difference and the base is pop[i], not archive[i]"
    )

    # and a genuinely different archive moves the proposal, but not the base
    archive2 = pop[::-1].copy()
    d = layout.propose(
        np.random.default_rng(11), pop, i, gamma, jitter=0.0, partners=archive2
    )
    assert not np.allclose(d, a), "a reordered archive must change the step"
    # and the base is STILL pop[i]: with gamma -> 0 the archive cannot
    # matter at all, whatever it holds.
    z = layout.propose(
        np.random.default_rng(11), pop, i, 0.0, jitter=0.0, partners=archive2
    )
    assert np.allclose(z, pop[i]), "at gamma=0 the proposal must be the base"


# ---------------------------------------------------------------------------
# Packed populations (review 6.4.2)
# ---------------------------------------------------------------------------


def _mixed_state(rng):
    """A raw state with the shapes a real model mixes: 0-d, 1-d and 2-d."""
    return {
        "a": rng.standard_normal(()),
        "b": rng.standard_normal(3),
        "c": rng.standard_normal((2, 2)),
        "d": rng.standard_normal(1),
    }


def test_packed_proposal_is_bit_identical_to_the_dict_one():
    """
    Given the same population and the same seed,
    When a DE proposal is built from packed rows and from the dicts,
    Then the two agree BIT FOR BIT, element by element.

    This is the whole licence for the packing: the partner draw stays per
    member (a batched one would consume the bit stream in a different
    order), one standard_normal(total) is the same SEQUENCE as one draw per
    key in key order, and the arithmetic is elementwise so concatenating
    the operands changes no rounding.  If any of those three ever stops
    holding, every PTDE run silently moves.
    """
    # ARRANGE
    from exozippy.samplers._common import RawLayout, de_proposal

    rng = np.random.default_rng(0)
    pop = [_mixed_state(rng) for _ in range(9)]
    keys = list(pop[0])
    layout = RawLayout(pop[0], keys)
    packed = layout.pack_many(pop)
    gamma = 0.37

    # ACT / ASSERT: same seed on both sides, several members, jitter on and off
    for jitter in (1e-4, 0.0):
        for i in (0, 4, 8):
            a = de_proposal(
                np.random.default_rng(5), pop, i, gamma, keys, jitter=jitter
            )
            b = layout.propose(
                np.random.default_rng(5), packed, i, gamma, jitter=jitter
            )
            flat = np.concatenate([np.ravel(a[k]) for k in keys])
            assert np.array_equal(flat, b), (jitter, i)


def test_raw_layout_round_trips_shapes_and_does_not_alias():
    """
    Given a state with mixed shapes,
    When it is packed and unpacked,
    Then every value comes back with its own shape, and the unpacked dict
      shares no memory with the vector it came from -- a worker's payload
      must not change under it when the next proposal is built.
    """
    # ARRANGE
    from exozippy.samplers._common import RawLayout

    state = _mixed_state(np.random.default_rng(1))
    layout = RawLayout(state)

    # ACT
    vec = layout.pack(state)
    back = layout.unpack(vec)
    vec[:] = 0.0

    # ASSERT
    assert layout.total == 9
    for k, v in state.items():
        assert back[k].shape == np.shape(v)
        assert np.array_equal(back[k], np.asarray(v))


# ---------------------------------------------------------------------------
# The positional logp call (review 6.4.3)
# ---------------------------------------------------------------------------


def test_positional_logp_matches_the_dict_wrapper_bit_for_bit():
    """
    Given a model with a scalar, a vector and a TRANSFORMED variable,
    When the same points are evaluated through pymc's dict wrapper and
      through the positional wrapper the samplers install,
    Then the two agree exactly -- including for the numpy SCALARS a DE
      proposal produces for a 0-d parameter.

    Those scalars are the whole reason the wrapper coerces: trust_input
    turns the input filter off, and a np.float64 where a 0-d array is
    expected raises inside the numba backend rather than being converted.
    """
    # ARRANGE
    from exozippy.samplers._common import PositionalLogp

    with pm.Model() as model:
        pm.Normal("x", mu=0.0, sigma=1.0)
        pm.Normal("y", mu=3.0, sigma=0.5, shape=3)
        pm.HalfNormal("s", sigma=2.0)  # sampled as s_log__
        pm.Normal("obs", mu=0.0, sigma=1.0, observed=np.zeros(5))
    dict_fn = model.compile_logp()
    fast = PositionalLogp(model.compile_logp())
    assert fast.spec is not None, "introspection failed; the test is inert"
    rng = np.random.default_rng(0)
    point = model.initial_point()

    # ACT / ASSERT
    for _ in range(20):
        prop = {
            k: np.asarray(v, dtype=float) + rng.standard_normal(np.shape(v))
            for k, v in point.items()
        }
        # a 0-d entry comes out of that arithmetic as a numpy scalar
        assert not isinstance(prop["x"], np.ndarray)
        assert float(dict_fn(prop)) == float(fast(prop))


def test_positional_logp_falls_back_for_a_plain_callable():
    """
    Given a logp that is not a pymc PointFunc (a stub, or a future pymc that
      renames the attributes),
    When it is wrapped,
    Then the wrapper passes calls straight through.

    This is an optimization; losing it must never mean losing the fit.
    """
    from exozippy.samplers._common import PositionalLogp

    fast = PositionalLogp(lambda point: -0.5 * float(point["x"]) ** 2)

    assert fast.spec is None
    assert fast({"x": 2.0}) == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# Start over-dispersion diagnostic (review 2.4.5)
# ---------------------------------------------------------------------------


def test_underdispersed_starts_are_reported_and_wide_ones_are_not(caplog):
    """
    Given two start populations -- one scattered wide of the measured
      posterior scale, one drawn from well inside it (what seeding from a
      previous run's posterior draws produces),
    When the dispersion of each is measured,
    Then only the tight one warns, and the warning quotes the spread in
      scale units.

    Rhat's between-chain term is only evidence of non-convergence if the
    chains started further apart than the posterior is wide, and both
    convergence.good_chain_mask and the min_ess/max_rhat early stop inherit
    that assumption.
    """
    # ARRANGE
    rng = np.random.default_rng(0)
    scales = {"x": np.array(1.0), "y": np.ones(3)}
    wide = [
        {
            "x": np.array(3.0 * rng.standard_normal()),
            "y": 3.0 * rng.standard_normal(3),
        }
        for _ in range(8)
    ]
    tight = [
        {
            "x": np.array(0.1 * rng.standard_normal()),
            "y": 0.1 * rng.standard_normal(3),
        }
        for _ in range(8)
    ]
    log = logging.getLogger("exozippy.test.dispersion")

    # ACT
    with caplog.at_level(logging.WARNING, logger=log.name):
        wide_ratio = warn_if_starts_underdispersed(wide, scales, "T", log)
    assert "UNDER-DISPERSED" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=log.name):
        tight_ratio = warn_if_starts_underdispersed(tight, scales, "T", log)

    # ASSERT
    assert wide_ratio > 2.0
    assert tight_ratio < 0.2
    assert "UNDER-DISPERSED" in caplog.text
    assert "0.10x the measured posterior scale" in caplog.text
    # a single start has no between-chain spread to measure, and a flat
    # probe direction has no posterior width to be dispersed against
    assert np.isnan(warn_if_starts_underdispersed(tight[:1], scales, "T", log))
    flat = {"x": np.array(0.0), "y": np.array([np.inf, np.nan, 1.0])}
    assert np.isfinite(warn_if_starts_underdispersed(wide, flat, "T", log))


def test_the_default_jittered_start_population_is_over_dispersed():
    """
    Given the ordinary single-seed start population _make_starts builds,
    When its spread is measured against the probe scales,
    Then it is comfortably over-dispersed -- so the 2.4.5 diagnostic above
      is silent on the normal path and only speaks about seeded restarts.
    """
    # ARRANGE
    model = _simple_model()
    logp_fn = model.compile_logp()
    raw_start = model.initial_point()
    scales = {
        k: np.ones_like(np.asarray(v, dtype=float))
        for k, v in raw_start.items()
    }

    # ACT
    starts, _ = _make_starts(
        8,
        raw_start,
        logp_fn,
        np.random.default_rng(3),
        system=None,
        raw_scales=scales,
    )
    ratios = start_spread_ratios(starts, scales)

    # ASSERT: scatter is min(sqrt(500/D), 3) = 3 scale units here
    flat = np.concatenate([np.ravel(v) for v in ratios.values()])
    assert np.median(flat) > 1.5


# ---------------------------------------------------------------------------
# Chain initialization: the retry loop's give-up, and the initvals bypass
# (review 7.4.3, 2.4.4)
# ---------------------------------------------------------------------------


def test_chain_init_raises_when_no_finite_start_can_be_found():
    """
    Given a model whose whole start region evaluates to lp = -inf,
    When _make_starts exhausts its retry budget,
    Then it raises a RuntimeError naming the chain and pointing at
      initval/bounds -- rather than returning a population of -inf starts
      that every later diagnostic would have to explain.
    """
    # ARRANGE
    model = _simple_model()
    raw_start = model.initial_point()
    rng = np.random.default_rng(0)

    def _all_minus_inf(_point):
        return -np.inf

    # raw_scales short-circuits the probe, which would otherwise spend its
    # own budget on the same flat -inf surface.
    scales = {
        k: np.ones_like(np.asarray(v, dtype=float))
        for k, v in raw_start.items()
    }

    # ACT / ASSERT
    with pytest.raises(RuntimeError, match="initialization failed"):
        _make_starts(
            2, raw_start, _all_minus_inf, rng, system=None, raw_scales=scales
        )


def test_explicit_initvals_are_used_verbatim_and_length_checked():
    """
    Given an explicit initvals list,
    When the start population is resolved,
    Then those dicts are the population, in order -- and a list whose length
      does not match n_chains RAISES.

    The list is consumed positionally (start j becomes chain j), so a wrong
    length mispairs chains with starts, or hands the sampler fewer members
    than it will index.  The check used to be a bare `assert`, which
    `python -O` compiles out entirely (review 2.4.4).
    """
    # ARRANGE
    model = _simple_model()
    raw_start = model.initial_point()
    initvals = [
        {k: np.asarray(v, dtype=float) + j for k, v in raw_start.items()}
        for j in range(3)
    ]

    # ACT
    starts, seed_index = resolve_start_population(
        model,
        _MinimalSystem(),
        3,
        model.compile_logp(),
        np.random.default_rng(0),
        raw_start,
        initvals=initvals,
    )

    # ASSERT
    assert starts is initvals
    assert seed_index == [0, 0, 0]
    with pytest.raises(ValueError, match="4 chains per rung"):
        resolve_start_population(
            model,
            _MinimalSystem(),
            4,
            model.compile_logp(),
            np.random.default_rng(0),
            raw_start,
            initvals=initvals,
        )


@requires_fork
def test_shutdown_pool_kills_workers_that_ignore_sigterm():
    """
    Given a fork Pool whose workers ignore SIGTERM (as _worker_init sets up)
      and a worker wedged in an unbreakable logp loop,
    When the pool is recycled via _shutdown_pool,
    Then it returns promptly by escalating to SIGKILL rather than blocking
      forever in join() -- the "recycling worker pool" hang.

    Regression: pool.terminate() reaps workers by sending SIGTERM, which these
    workers ignore, so the plain terminate()/join() the recycle path used hung
    on the very worker a timeout was trying to clear.
    """
    # ARRANGE: pool with a genuinely stuck, SIGTERM-ignoring worker
    pool = mp.get_context("fork").Pool(2, initializer=_worker_init)
    pool.apply_async(_hang_forever, (1,))
    time.sleep(0.5)  # let the worker enter the loop

    # ACT: run in a watchdog thread so a regression FAILS instead of hanging
    #      the whole suite; grace is 1.0s so allow generous headroom.
    done = threading.Event()

    def _run():
        _shutdown_pool(pool)
        done.set()

    t = threading.Thread(target=_run, daemon=True)
    t0 = time.time()
    t.start()
    finished = done.wait(timeout=15.0)
    elapsed = time.time() - t0

    # ASSERT
    assert finished, (
        "_shutdown_pool did not return -- the recycle hang regressed"
    )
    assert elapsed < 10.0, f"_shutdown_pool took {elapsed:.1f}s, expected ~1s"

    # a fresh pool is usable after the recycle
    pool2 = mp.get_context("fork").Pool(2, initializer=_worker_init)
    try:
        assert pool2.apply_async(abs, (-3,)).get(timeout=10) == 3
    finally:
        _shutdown_pool(pool2)


# ---------------------------------------------------------------------------
# n_temps: "auto" resolution and ladder-health reporting
# ---------------------------------------------------------------------------


def test_resolve_n_temps_auto_scales_with_dimension():
    """
    Given the "auto" n_temps mode,
    When resolved for targets of increasing dimension,
    Then the ladder size follows max(8, ceil(sqrt(D/2)*ln(T_max))) -- the
      adjacent-rung energy-overlap rule -- and an explicit integer passes
      through untouched.
    """
    from exozippy.samplers.ladder import resolve_n_temps

    assert resolve_n_temps("auto", 5, 200.0) == 9
    assert resolve_n_temps("auto", 27, 200.0) == 20
    # tiny problems keep the EXOFASTv2-parity floor of 8
    assert resolve_n_temps("auto", 2, 200.0) == 8
    # explicit values (int or numeric string) are honored verbatim
    assert resolve_n_temps(8, 27, 200.0) == 8
    assert resolve_n_temps(12, 5, 200.0) == 12
    with pytest.raises(ValueError, match="auto"):
        resolve_n_temps("automagic", 27, 200.0)


def test_ladder_health_report_warns_only_when_communication_limited(caplog):
    """
    Given end-of-run swap statistics,
    When the ladder health report runs,
    Then Lambda equals the summed adjacent-pair rejection rates, a healthy
      ladder logs no warning, a choked one warns with the ~2*Lambda+1
      recommendation, and degenerate inputs (no swaps) return None.
    """
    import logging

    from exozippy.samplers.ladder import ladder_health_report

    temps = _geometric_ladder(8, 200.0)

    with caplog.at_level(logging.WARNING, logger="exozippy.samplers.ptde"):
        lam = ladder_health_report(temps, np.full(7, 90.0), np.full(7, 100.0))
        assert np.isclose(lam, 0.7)
        assert not caplog.records

        lam = ladder_health_report(temps, np.full(7, 20.0), np.full(7, 100.0))
        assert np.isclose(lam, 5.6)
        assert any(
            "communication-limited" in r.message for r in caplog.records
        )
        # The warning must NAME the recommended rung count,
        # ceil(2*Lambda)+1 = 13.  Asserted on the number rather than on a
        # surrounding phrase: the remediation text has been reworded twice
        # (once when `n_temps: auto` was measured unable to satisfy this
        # criterion, once when round trips were measured not to buy mode
        # mixing), and a test pinned to wording fails on a message that is
        # more correct.
        assert any(
            "13" in r.message and "n_temps" in r.message
            for r in caplog.records
        )

    assert ladder_health_report(temps, np.zeros(7), np.zeros(7)) is None
    assert (
        ladder_health_report(np.array([1.0]), np.zeros(1), np.zeros(1)) is None
    )


def test_ladder_health_warning_separates_transport_from_mode_mixing(caplog):
    """
    Given a communication-limited ladder,
    When the health report warns,
    Then it says round trips are TEMPERATURE transport and does not promise
      they will fix mode mixing, and it names what does carry between-mode
      traffic.

    Why: the rung count is the remedy for the criterion and NOT for the
    thing a reader usually wants it for.  Measured on a 27-D Gaussian at a
    fixed ladder, the cold chains' far-mode fraction is 0.27-0.35 at a
    24-nat barrier and 0.05-0.09 at a 78-nat one at every T_max from 16 to
    8500, while an 8-nat barrier equilibrates even at zero round trips.
    The earlier version of this warning recommended a rung count two
    sentences before explaining why that count would not work, and the
    DC2018 sweep sat exactly there.
    """
    import logging

    from exozippy.samplers.ladder import ladder_health_report

    temps = _geometric_ladder(8, 200.0)
    with caplog.at_level(logging.WARNING, logger="exozippy.samplers.ptde"):
        ladder_health_report(temps, np.full(7, 20.0), np.full(7, 100.0))

    msg = [r.message for r in caplog.records]
    assert len(msg) == 1
    assert "TEMPERATURE" in msg[0]
    assert "DO NOT EXPECT ROUND TRIPS TO FIX MODE MIXING" in msg[0]
    assert "store_hot_chains" in msg[0]
    # and the trade it must not let a reader make silently
    assert "10*T_max" in msg[0]


def test_the_wrap_up_barrier_measures_the_draw_phase_only(monkeypatch):
    """
    Given a run with BOTH adaptations off, so nothing inside the log-window
      branch ever reset the counters,
    When the wrap-up ladder health report runs,
    Then the swap counters it is handed cover exactly the draw phase.

    The comment claimed "window resets stop when tuning ends", but the only
    resets lived inside the adapt branch at log_every boundaries: with both
    adaptations off the report measured tune+draws, and with either on it
    measured whatever fell after the last boundary.  Either way it was not
    the FINAL ladder's barrier, which is the only thing the report's
    n_temps recommendation is about (review 3.4.2).  The random schedule
    proposes exactly one swap per adjacent pair per step, so the expected
    count is the draw count itself.
    """
    # ARRANGE
    seen = {}

    def _spy(temperatures, n_swap_accept, n_swap_propose):
        seen["propose"] = np.array(n_swap_propose, dtype=float)
        seen["accept"] = np.array(n_swap_accept, dtype=float)

    # PATCH WHERE IT IS CALLED FROM, which is now the shared wrap-up
    # (_common.finish_ptde_run) rather than each sampler's own epilogue.  The
    # claim under test is unchanged -- which swap counters reach the report --
    # but the lookup goes through the ladder module, so that is what a spy
    # has to replace.
    monkeypatch.setattr("exozippy.samplers.ladder.ladder_health_report", _spy)

    # ACT
    ptde_sample(
        _simple_model(),
        _MinimalSystem(),
        draws=17,
        tune=23,
        n_temps=2,
        T_max=4.0,
        n_chains=4,
        cores=1,
        seed=3,
        log_interval=5,
        swap_schedule="random",
        swap_interval=1,
        adapt_gamma=False,
        adapt_ladder=False,
        min_ess=None,
        max_rhat=None,
    )

    # ASSERT
    assert seen["propose"].tolist() == [17.0]
    assert seen["accept"][0] <= 17.0


# ---------------------------------------------------------------------------
# Seed polish and exact-start overdispersion cap
# ---------------------------------------------------------------------------


def _quad_logp_factory(center):
    def logp(point):
        return -0.5 * float(
            sum(np.sum((v - center[k]) ** 2) for k, v in point.items())
        )

    return logp


def test_polish_seed_starts_climbs_to_basin_optimum():
    """
    Given a seed displaced ~5 sigma from its basin's optimum (a rough
      solution estimate, like an unpolished external fit),
    When polish_seed_starts runs a T=1 DE polish,
    Then the returned start's logp improves by nearly the full deficit and
      the reported per-seed dlp matches.
    """
    from exozippy.samplers.ptde import polish_seed_starts

    rng = np.random.default_rng(3)
    center = {"a": np.array([5.0, -3.0]), "b": np.array([2.0])}
    logp = _quad_logp_factory(center)
    seed = {"a": np.zeros(2), "b": np.zeros(1)}  # lp = -19
    scales = {k: np.ones_like(v) for k, v in seed.items()}

    polished, dlps = polish_seed_starts([seed], logp, rng, scales, n_steps=200)

    assert logp(polished[0]) > -0.5  # from -19 to (near) 0
    assert dlps[0] > 18.0


def test_make_starts_caps_exact_seed_chains():
    """
    Given a params.2-style seed set nearly as large as the chain count,
    When _make_starts builds the chain starts,
    Then at most half the chains start exactly at a seed (the rest are
      jittered), so a restart keeps overdispersed exploration power instead
      of freezing the population at the previous run's posterior draws.
    """
    rng = np.random.default_rng(5)
    logp = _quad_logp_factory({"a": np.zeros(2)})
    K, n_chains = 10, 12
    seeds = [{"a": np.array([float(k), float(-k)])} for k in range(K)]
    scales = {"a": np.ones(2)}

    starts, chain_seed_index = _make_starts(
        n_chains, seeds, logp, rng, raw_scales=scales
    )

    assert len(starts) == n_chains
    n_exact = sum(
        any(np.array_equal(st["a"], sd["a"]) for sd in seeds) for st in starts
    )
    assert n_exact <= n_chains // 2
    # every seed still contributes a chain (round-robin unchanged)
    assert set(chain_seed_index) == set(range(K))


# ---------------------------------------------------------------------------
# review 2.9.3: a pair with ZERO swap proposals carries no measurement and
# must not be scored as fully rejecting.
# ---------------------------------------------------------------------------


def test_unmeasured_swap_pair_does_not_inflate_the_barrier():
    """
    Given a 5-rung ladder in which every MEASURED adjacent pair rejects at
      the same rate, and the other pairs were never proposed (the DEO
      schedule alternates even/odd pairs and the counters reset every
      adaptation window, so this is routine),
    When the barrier-equalizing ladder update runs,
    Then the ladder is unchanged -- a uniform barrier is already
      equal-share, so the only honest update is none.

    Regression (review 2.9.3, #104): the old
    `1 - accept/max(propose, 1)` read a never-proposed pair as 0/1 = fully
    REJECTING, r = 1, the largest barrier a link can carry, so an
    unmeasured link stole ladder resolution from the links that had
    actually been measured.
    """
    # ARRANGE: pairs 0 and 2 measured at 20% rejection; pairs 1 and 3 never
    # proposed.
    from exozippy.samplers.ladder import _update_ladder_barrier

    temps = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    accept = np.array([8.0, 0.0, 8.0, 0.0])
    propose = np.array([10.0, 0.0, 10.0, 0.0])

    # ACT
    new_T = _update_ladder_barrier(temps, accept, propose)

    # ASSERT
    np.testing.assert_allclose(new_T, temps, rtol=1e-9)


def test_unmeasured_pair_is_interpolated_from_its_measured_neighbours():
    """
    Given a ladder whose measured pairs have very different rejection rates
      and an unmeasured pair between them,
    When the ladder update runs,
    Then the result matches what the same ladder would give if the gap had
      been measured at the interpolated rate -- the gap inherits the local
      barrier PROFILE rather than a global constant, and the total barrier
      stays honest.
    """
    # ARRANGE
    from exozippy.samplers.ladder import _update_ladder_barrier

    temps = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    # measured: pair0 r=0.1, pair2 r=0.5 -> pair1 should read r=0.3, and
    # pair3 (past the last measurement) clamps to 0.5.
    accept = np.array([9.0, 0.0, 5.0, 0.0])
    propose = np.array([10.0, 0.0, 10.0, 0.0])
    equivalent_accept = np.array([9.0, 7.0, 5.0, 5.0])
    equivalent_propose = np.full(4, 10.0)

    # ACT
    got = _update_ladder_barrier(temps, accept, propose)
    want = _update_ladder_barrier(temps, equivalent_accept, equivalent_propose)

    # ASSERT
    np.testing.assert_allclose(got, want, rtol=1e-9)
    # and it is NOT what scoring the gaps as fully-rejecting would give
    old_style = _update_ladder_barrier(temps, accept, np.maximum(propose, 1.0))
    assert not np.allclose(got, old_style)


def test_ladder_update_is_a_noop_when_nothing_was_proposed():
    """
    Given an adaptation window in which no swap at all was proposed,
    When the ladder update runs,
    Then the ladder is returned unchanged rather than re-spaced against
      four fabricated full-rejection links.
    """
    from exozippy.samplers.ladder import _update_ladder_barrier

    temps = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    zeros = np.zeros(4)

    np.testing.assert_allclose(
        _update_ladder_barrier(temps, zeros, zeros), temps
    )


# ---------------------------------------------------------------------------
# Windowed gamma adaptation vs the mode-hop counters (review 1.4.3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hop_p", [0.2, 0.5])
def test_windowed_gamma_adaptation_measures_hops_on_its_own_window(
    monkeypatch, hop_p
):
    """
    Given de_mode_hop > 0, adapt_gamma on, and a tune phase spanning several
      log_interval windows,
    When the adapter computes the non-hop T=1 acceptance rate
      (n_accept - n_hop_accept) / (n_propose - n_hop_propose),
    Then every rate it measures is a RATE -- strictly positive and at most
      1.0 -- because the hop counters it subtracts are reset with the window
      they are subtracted from.

    The windowed tune-phase reset used to zero n_accept/n_propose and the
    swap counters but NOT the two hop counters, so from the second window on
    a CUMULATIVE hop count was taken off a WINDOWED one.  The denominator
    shrinks toward (and past) zero, pushing the measured rate above 1.0 and
    gamma AWAY from target_accept; once the numerator goes negative the
    `ar_T1 > 0` guard skips the adaptation for the rest of tune without
    logging anything, so a run enters its draw phase on a garbage frozen
    gamma.  Only de_mode_hop > 0 reaches it, which is why the default 0.0
    hid it.  ptde_async was never affected: it keeps separate window
    counters for the adapter and lets the hop counters run cumulatively for
    its wrap-up report.

    Two hop probabilities, because how far the unfixed code gets before the
    subtraction stops the adaptation depends on p: measured here it adapts
    in 2 of the 10 tune windows at p=0.2 and in 1 at p=0.5, against 8 and 10
    with the fix.  A rate ABOVE 1.0 -- 1.222 in the review's probe, taking
    gamma 0.872 -> 2.155 -- is the same subtraction seen from the other
    side, when the denominator is still positive as it collapses.  The two
    assertions pin one arm each; which one a given seed shows is not
    something to depend on.
    """
    # ARRANGE: record every rate the tune-phase adapter hands to next_gamma.
    from exozippy.samplers._common import next_gamma as _real_next_gamma

    seen = []

    def _spy(gamma, ar, target_accept, **kwargs):
        seen.append(float(ar))
        return _real_next_gamma(gamma, ar, target_accept, **kwargs)

    monkeypatch.setattr("exozippy.samplers.ptde.next_gamma", _spy)

    # ACT: 10 adaptation windows during tune, hops at probability hop_p.
    ptde_sample(
        _simple_model(),
        _MinimalSystem(),
        draws=10,
        tune=60,
        n_temps=2,
        T_max=4.0,
        n_chains=4,
        cores=1,
        seed=7,
        log_interval=6,
        de_mode_hop=hop_p,
        adapt_gamma=True,
        adapt_ladder=False,
        min_ess=None,
        max_rhat=None,
    )

    # ASSERT: the adaptation ran in most windows (it is skipped only by a
    # window that accepted no non-hop proposal at all), and every rate it
    # saw is a rate.
    assert len(seen) >= 5, (
        "the gamma adaptation barely ran -- a negative numerator silently "
        f"skipping it is exactly the failure under test: {seen}"
    )
    assert all(0.0 < ar <= 1.0 for ar in seen), (
        f"a non-hop acceptance RATE cannot exceed 1.0: {seen}"
    )


def test_sync_reports_its_mode_hop_acceptance_at_wrap_up(caplog):
    """
    Given a synchronous run with de_mode_hop > 0,
    When it finishes,
    Then the wrap-up logs the gamma=1 hop acceptance, as ptde_async has since
      the feature shipped.

    Both call one helper (_common.log_mode_hop_summary) so the two samplers
    cannot drift apart again; sync's counts span the draw phase, because its
    counters are zeroed at the tune -> draw boundary.
    """
    with caplog.at_level(logging.DEBUG, logger="exozippy.samplers.ptde"):
        ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=20,
            tune=20,
            n_temps=2,
            T_max=4.0,
            n_chains=4,
            cores=1,
            seed=8,
            log_interval=1000,
            de_mode_hop=0.3,
            min_ess=None,
            max_rhat=None,
        )

    hops = [r.message for r in caplog.records if "DE mode hops" in r.message]
    assert len(hops) == 1, f"expected one hop summary, got {hops}"
    assert hops[0].startswith("PTDE DE mode hops (gamma=1, p=0.3):")
    assert "accepted" in hops[0]


def test_mode_hop_summary_is_silent_when_hops_are_off(caplog):
    """
    Given de_mode_hop at its default of 0.0,
    When a run finishes,
    Then nothing is reported about hops -- a line reading 0/0 in every
      existing fit's log would be noise.
    """
    with caplog.at_level(logging.INFO, logger="exozippy.samplers.ptde"):
        ptde_sample(
            _simple_model(),
            _MinimalSystem(),
            draws=10,
            tune=10,
            n_temps=2,
            T_max=4.0,
            n_chains=4,
            cores=1,
            seed=9,
            log_interval=1000,
            min_ess=None,
            max_rhat=None,
        )

    assert not [r for r in caplog.records if "DE mode hops" in r.message]


def test_adaptation_window_does_not_shrink_when_draws_grow():
    """
    Given the same tune length and a growing draw phase,
    When the tune-phase adaptation cadence is computed,
    Then the number of windows does not fall -- asking for more draws must
      not buy less step-size tuning.

    The cadence used to BE log_every = (tune + draws)//20, and since the
    adaptation only fires during tune the window count was
    20 * tune/(tune+draws).  A DC2018 production run (tune 5000, draws
    50000) got exactly ONE: one sqrt-damped correction, gamma 0.2695 ->
    0.1046, then 50,000 draws at 4.7% acceptance against a 20% target.
    The 27-D transport bench (tune 385, draws 1158) got five, reached 21%,
    and looked healthy -- which is how it survived.
    """
    from exozippy.samplers.ptde import adaptation_window

    # ARRANGE / ACT -- fixed tune, ten and a hundred times the draws
    tune = 5000
    counts = []
    for draws in (5000, 50000, 500000):
        log_every = max(1, (tune + draws) // 20)
        counts.append(tune // adaptation_window(tune, log_every))

    # ASSERT
    assert counts[0] >= 20
    assert min(counts) >= 20, f"window count collapsed with draws: {counts}"
    # and the production shape specifically, which used to get one
    assert tune // adaptation_window(5000, 2750) == 20


def test_adaptation_window_never_adapts_less_often_or_on_noise():
    """
    Given short runs, where the old cadence was already frequent,
    When the window is computed,
    Then it is never LONGER than the old one (no run loses tuning) and
      never shorter than MIN_ADAPT_WINDOW unless the old one already was.

    The floor is not cosmetic: the first version of this fix used
    tune//20 outright, giving a 15-step window on a 300-step tune, and the
    ladder adaptation -- which reads the same window's swap rates -- began
    re-spacing on noise.  test_ptde_deo's DEO arm went from hundreds of
    round trips to zero.
    """
    from exozippy.samplers.ptde import MIN_ADAPT_WINDOW, adaptation_window

    for tune, draws in ((300, 400), (20, 20), (385, 1158), (200, 200)):
        log_every = max(1, (tune + draws) // 20)
        w = adaptation_window(tune, log_every)
        assert w <= log_every, (tune, draws, w, log_every)
        assert w >= min(MIN_ADAPT_WINDOW, log_every), (tune, draws, w)

    # tune = 0 (a pure draw run) has no tune phase to adapt in
    assert adaptation_window(0, 137) == 137


def test_gamma_adapts_on_a_tune_window_not_a_run_length_window(caplog):
    """
    Given two runs with the SAME tune length and very different draw counts,
    When each tunes gamma,
    Then both get the same number of adaptation windows.

    Why: the cadence used to be `log_every = (tune + draws) // 20`, and the
    adaptation only fires during tune, so the number of windows was
    20 * tune/(tune+draws) -- asking for more draws bought LESS step-size
    tuning.  A DC2018 production run (tune 5000, draws 50000) got exactly
    ONE window: it applied a single sqrt-damped correction, 0.2695 ->
    0.1046, then sampled 50,000 draws at 4.7% acceptance against a 20%
    target.  The 27-D bench at tune 385 / draws 1158 got five, reached 21%,
    and looked healthy -- so every short test hid it.
    """
    import logging

    def _count_gamma_updates(tune, draws):
        model = _simple_model()
        with caplog.at_level(logging.DEBUG, logger="exozippy.samplers.ptde"):
            caplog.clear()
            ptde_sample(
                model,
                _MinimalSystem(),
                draws=draws,
                tune=tune,
                n_temps=2,
                T_max=2.0,
                cores=1,
                seed=42,
            )
        return sum("PTDE gamma:" in r.getMessage() for r in caplog.records)

    # ARRANGE / ACT -- same tune, 10x the draws.  tune=1000 puts both arms
    # above MIN_ADAPT_WINDOW, so the cadence is the tune-based one in both
    # and the comparison is about the bug rather than about the floor.
    short = _count_gamma_updates(tune=1000, draws=1000)
    long_ = _count_gamma_updates(tune=1000, draws=10000)

    # ASSERT: the long run must not be starved of tuning
    assert short > 1, "the short run should get several adaptation windows"
    assert long_ >= short - 1, (
        f"a longer draw phase starved the tuning: {short} windows at "
        f"draws=1000 against {long_} at draws=10000"
    )
