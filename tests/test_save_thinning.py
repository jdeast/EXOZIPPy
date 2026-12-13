"""run._save_sampled_trace thins each trace exactly once (review 6.4.7).

The PTDE samplers keep only every nthin-th T=1 draw in memory and mark the
trace they return (``posterior.attrs[NTHIN_IN_MEMORY_ATTR]``).  The save is
shared by every sampler, so it must not thin a marked trace's posterior and
sample_stats a second time -- and must still thin every unmarked trace (NUTS,
numpyro, blackjax, nutpie, demc), and a marked trace's hot-rung group, which
the samplers leave to the save exactly as before.
"""

import ast
import inspect
from pathlib import Path

import arviz as az
import numpy as np
import xarray as xr

from exozippy import run as run_module
from exozippy.samplers._common import (
    IN_MEMORY_THINNED_GROUPS,
    NTHIN_IN_MEMORY_ATTR,
)


def _trace(n_draws, draw=None):
    rng = np.random.default_rng(0)
    coords = None if draw is None else {"draw": draw}
    return az.from_dict(
        {
            "posterior": {"a": rng.normal(size=(2, n_draws))},
            "sample_stats": {"lp": rng.normal(size=(2, n_draws))},
        },
        coords=coords,
    )


def _save_and_load(idata, tmp_path, nthin):
    path = tmp_path / "trace.nc"
    run_module._save_sampled_trace(idata, path, nthin=nthin, seed=1, stamp={})
    return az.from_netcdf(path)


def test_an_unmarked_trace_is_still_thinned_at_the_save(tmp_path):
    """
    Given a 10-draw trace from a sampler that does not thin in memory
      (the NUTS-family and demc paths: no marker),
    When it is saved with nthin=3,
    Then the file holds draws 0, 3, 6, 9 in both groups, nthin recorded.
    """
    # ARRANGE
    idata = _trace(10)
    a = idata.posterior["a"].values.copy()

    # ACT
    saved = _save_and_load(idata, tmp_path, nthin=3)

    # ASSERT
    np.testing.assert_array_equal(saved.posterior["draw"].values, [0, 3, 6, 9])
    np.testing.assert_array_equal(saved.posterior["a"].values, a[:, ::3])
    assert saved.sample_stats.sizes["draw"] == 4
    assert saved.posterior.attrs["nthin"] == 3


def test_a_trace_thinned_in_memory_is_not_thinned_again(tmp_path):
    """
    Given a PTDE trace already thinned in memory by 3 (4 stored draws under
      their true numbers 0, 3, 6, 9) plus a hot-rung group of 7 draws,
    When it is saved with nthin=3,
    Then posterior and sample_stats are written as returned, while the hot
      group is thinned by the save as it always was.
    """
    # ARRANGE
    idata = _trace(4, draw=np.arange(4) * 3)
    idata.posterior.attrs[NTHIN_IN_MEMORY_ATTR] = 3
    idata["posterior_hot"] = xr.Dataset(
        {"a": (("chain", "draw"), np.ones((3, 7)))},
        coords={"draw": np.arange(7)},
    )
    a = idata.posterior["a"].values.copy()

    # ACT
    saved = _save_and_load(idata, tmp_path, nthin=3)

    # ASSERT
    assert set(IN_MEMORY_THINNED_GROUPS) == {"posterior", "sample_stats"}
    np.testing.assert_array_equal(saved.posterior["draw"].values, [0, 3, 6, 9])
    np.testing.assert_array_equal(saved.posterior["a"].values, a)
    assert saved.sample_stats.sizes["draw"] == 4
    assert saved["posterior_hot"].sizes["draw"] == 3
    assert saved.posterior.attrs["nthin"] == 3


def test_run_fit_hands_nthin_to_both_ptde_samplers():
    """
    Given _run_fit's source,
    When its ptde_sample and ptde_async_sample calls are read,
    Then each passes nthin=nthin -- the same value the save is told, which
      is what makes the in-memory marker and the save agree.
    """
    tree = ast.parse(Path(inspect.getfile(run_module)).read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None)
        in ("ptde_sample", "ptde_async_sample")
    ]
    assert {c.func.id for c in calls} == {"ptde_sample", "ptde_async_sample"}
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "nthin" in kw, f"{call.func.id} is not given nthin"
        assert getattr(kw["nthin"], "id", None) == "nthin"
