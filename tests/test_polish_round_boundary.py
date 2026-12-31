"""The seed polish's round boundary is a reparameterization.

Between two polish rounds polish_rounds adopts the polished points
(System.apply_polished_starts), re-centers the whitening anchor, re-whitens
(whitening.measure_and_whiten) and re-derives every seed (get_raw_starts).
None of that may move a seed: round r+1 starts each seed at the lp where
round r left it.  The one legitimate exception is the soft-bound barrier
steepness, which the probe re-measures -- and that only matters when a
polished seed lies OUTSIDE a soft bound.

The failure this pins: a 43-parameter binary-lens fit whose flux-format
light curve had a baseline flux ~3700 in its own units, against the
f_source/f_blend upper bounds of 1000 that defaults.yaml carried at the time.
Round 1 ended its seeds at lp up to +31109; round 2 started EVERY seed near
-280000, all of it in the two up_bound potentials, and nothing said why.
The bounds are gone (review 1.6.18), but the boundary now raises when a seed
fails to round-trip and warns, naming the bound, when a barrier moves.
"""

import copy
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pymc as pm
import pytest
import yaml

from exozippy.components.parameter import Parameter
from exozippy.polish import polish_rounds
from exozippy.system import System


class _RoundsSystem:
    """A System reduced to what polish_rounds touches, with the REAL System
    methods bound to it (so the bookkeeping under test is production code)."""

    get_raw_start = System.get_raw_start
    get_raw_starts = System.get_raw_starts
    apply_polished_starts = System.apply_polished_starts
    recenter_whitening_anchor = System.recenter_whitening_anchor
    _seed_initvals_for = System._seed_initvals_for
    _exact_logits_for = System._exact_logits_for

    def __init__(self, params):
        self._params = params
        self._polished_seed_logits = {}

        class _CM:
            seed_resolved = None

        self.config_manager = _CM()

    def get_all_parameters(self):
        return self._params


def _model(upper=None):
    """x sampled on [0, 10] from 2.0, a narrow likelihood peak at 3.7, and
    optionally a derived d = x with a soft upper bound below the peak (its
    preliminary barrier is one unit wide, so the polish can cross it)."""
    p_x = Parameter(
        label="toy.x", initval=2.0, lower=0.0, upper=10.0, init_scale=1.0
    )
    params = [p_x]
    holder = {}
    with pm.Model() as model:
        holder["x"] = p_x.build_pymc()
        if upper is not None:
            p_d = Parameter(
                label="toy.d",
                lower=-100.0,
                upper=upper,
                expression=lambda: holder["x"],
            )
            p_d.build_pymc()
            params.append(p_d)
        pm.Potential("like", -0.5 * ((holder["x"] - 3.7) / 0.01) ** 2)
    return model, params


def test_round_boundary_preserves_every_seeds_lp():
    """
    Given a model with no soft bound and re-whitening on,
    When polish_rounds crosses a round boundary,
    Then the next round starts at exactly the lp the last round reported.
    """
    # ARRANGE
    model, params = _model()
    system = _RoundsSystem(params)

    # ACT
    summary = polish_rounds(system, model, cores=1, rewhiten=True)

    # ASSERT
    assert len(summary["rounds"]) >= 2
    assert len(summary["boundary_dlps"]) == len(summary["rounds"]) - 1
    for dlps in summary["boundary_dlps"]:
        assert abs(dlps[0]) < 1e-6


def test_a_seed_that_does_not_round_trip_raises():
    """
    Given an apply_polished_starts that drops the polished point (the
      defect a parameter not carried across would be),
    When polish_rounds crosses into round 2,
    Then it raises, naming the seed -- it does not polish on from the
      wrong point.
    """

    # ARRANGE
    class _Dropping(_RoundsSystem):
        def apply_polished_starts(self, polished_raws, seed_indices):
            pass

    model, params = _model()

    # ACT + ASSERT
    with pytest.raises(RuntimeError, match="seed 0 did not round-trip"):
        polish_rounds(_Dropping(params), model, cores=1, rewhiten=True)


def _two_seed_system():
    """The toy model with a second seed (x = 5.0) from the engine."""
    model, params = _model()
    system = _RoundsSystem(params)
    system.config_manager.seed_resolved = [{}, {"toy.0.x": 5.0}]
    return model, params, system


def test_a_polished_seed_inside_q_floor_round_trips_exactly():
    """
    Given a second seed polished to lq = -20 on x in [0, 10] (q ~ 2e-9,
      inside the q_floor of 1e-7 that nudges an engine start off a wall),
    When apply_polished_starts adopts it and get_raw_starts re-derives it,
    Then it comes back at the same raw point and the same lp.  Before the
      fix it came back at q_floor, ~3.9 nats higher in the logit Jacobian
      (KMT-2019-BLG-0253 failed its round-4 boundary this way).
    """
    # ARRANGE
    model, params, system = _two_seed_system()
    starts, idx = system.get_raw_starts(model)
    assert idx == [0, 1]
    tf = params[0]._raw_transform
    assert tf["q_floors"][0] > np.exp(-20.0)
    polished = copy.deepcopy(starts)
    polished[1]["toy.x_raw"] = np.array(
        [(-20.0 - tf["logit_q_inits"][0]) / tf["init_scale_logits"][0]]
    )
    logp = model.compile_logp(jacobian=True)

    # ACT
    system.apply_polished_starts(polished, idx)
    rederived, _ = system.get_raw_starts(model)

    # ASSERT
    np.testing.assert_allclose(
        rederived[1]["toy.x_raw"], polished[1]["toy.x_raw"], rtol=1e-12
    )
    assert abs(float(logp(rederived[1])) - float(logp(polished[1]))) < 1e-8


def test_a_rewritten_polished_seed_raises():
    """
    Given a polished second seed whose seed_resolved value something other
      than apply_polished_starts has since rewritten,
    When get_raw_starts re-derives it,
    Then it raises naming the seed and the parameter, rather than starting
      from either value.
    """
    # ARRANGE
    model, _params, system = _two_seed_system()
    starts, idx = system.get_raw_starts(model)
    system.apply_polished_starts(copy.deepcopy(starts), idx)
    system.config_manager.seed_resolved[1]["toy.0.x"] = 6.0

    # ACT + ASSERT
    with pytest.raises(RuntimeError, match=r"seed 1 toy\.x\[0\]"):
        system.get_raw_starts(model)


def test_a_barrier_moved_by_rewhitening_is_warned_by_name(caplog):
    """
    Given a derived d = x whose soft upper bound (3.0) sits below the
      likelihood peak (3.7), with a preliminary barrier soft enough for
      round 1 to cross it,
    When the boundary re-whitens and the barrier becomes one measured sigma
      (~0.01) wide,
    Then the lp drop is reported as a boundary change, entirely in the
      barrier term, and a WARNING names up_bound.toy.d.
    """
    # ARRANGE
    model, params = _model(upper=3.0)
    system = _RoundsSystem(params)

    # ACT
    with caplog.at_level(logging.WARNING, logger="exozippy.polish"):
        summary = polish_rounds(system, model, cores=1, rewhiten=True)

    # ASSERT
    assert summary["boundary_dlps"][0][0] < -1000.0
    assert "re-whitening before round 2 moved the seeds' lp" in caplog.text
    assert "up_bound.toy.d" in caplog.text


_OB_DIR = Path(__file__).parent.parent / "examples" / "ob140939"


@pytest.mark.slow
def test_flux_format_microlensing_seeds_round_trip(tmp_path):
    """
    Given examples/ob140939 (both light curves `data_format: flux`, four
      seeds) with every seed moved off its start,
    When the seeds are adopted, the anchor re-centered, the model
      re-whitened and the seeds re-derived -- polish_rounds' boundary --
    Then every seed's lp is unchanged, and no soft-bound barrier moved.
    """
    from exozippy.polish import _bound_terms_fn, _boundary_state
    from exozippy.whitening import measure_and_whiten

    # ARRANGE
    if not _OB_DIR.is_dir():
        pytest.skip("examples/ob140939 not present")
    work = tmp_path / "ob140939"
    shutil.copytree(_OB_DIR, work)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        with open("ob140939.yaml") as f:
            config = yaml.safe_load(f)
        with open(config["parameter_file"]) as f:
            user_params = yaml.safe_load(f)
        for k in ("run", "prefix", "parameter_file", "sampler"):
            config.pop(k, None)
        system = System(copy.deepcopy(config), user_params=user_params)
        system.prepare()
        model = system.build_model()
    finally:
        os.chdir(cwd)
    logp_fn = model.compile_logp()
    names, bound_fn = _bound_terms_fn(model)
    rng = np.random.default_rng(3)
    with model:
        starts, idx = system.get_raw_starts(model)
        assert len(idx) > 1
        moved = [
            {k: v + rng.normal(0.0, 0.3, np.shape(v)) for k, v in s.items()}
            for s in starts
        ]
        before = _boundary_state(moved, logp_fn, bound_fn)

        # ACT
        system.apply_polished_starts(moved, idx)
        system.recenter_whitening_anchor(model)
        measure_and_whiten(
            system,
            model,
            system.get_raw_start(model),
            logp_fn,
            start_diagnostics=False,
        )
        rederived, idx2 = system.get_raw_starts(model)
        after = _boundary_state(rederived, logp_fn, bound_fn)

    # ASSERT
    assert list(idx2) == list(idx)
    for (lp0, b0), (lp1, b1) in zip(before, after):
        assert np.isfinite(lp0)
        assert lp1 == pytest.approx(lp0, abs=0.01)
        np.testing.assert_allclose(b1, b0, atol=0.01)
