"""The `sampler: {nuts: {...}}` block reaches every HMC backend (#623).

`sample_jax_nuts` used to be called with no `nuts_kwargs`, so `dense_mass`
and `max_tree_depth` could not be set from a config at all.  These tests pin
the validation (an unknown key RAISES), the per-backend translation, and --
the part a unit test of the translation cannot see -- that each backend
actually ACCEPTS what it is handed, on a two-parameter correlated toy model.
"""

import ast
from pathlib import Path

import numpy as np
import pymc as pm
import pytest

from exozippy.run import (
    KNOWN_SAMPLER_KEYS,
    METHOD_ONLY_SAMPLER_KEYS,
    warn_method_only_sampler_keys,
)
from exozippy.samplers import nuts_options

RUN_PY = Path(__file__).resolve().parent.parent / "src/exozippy/run.py"


def _correlated_model():
    """A 2-d Gaussian with r = 0.99: a diagonal metric cannot whiten it."""
    cov = np.array([[1.0, 0.99], [0.99, 1.0]])
    with pm.Model() as model:
        pm.MvNormal("x", mu=np.zeros(2), cov=cov)
    return model


# ---------------------------------------------------------------- validation


def test_an_absent_block_is_an_empty_option_set():
    """
    Given no `nuts:` block,
    When it is validated,
    Then nothing is set and every backend keeps its own defaults.
    """
    assert nuts_options.validate_nuts_options(None) == {}
    assert nuts_options.numpyro_kwargs({}) == {}
    assert nuts_options.blackjax_kwargs({}) == {}
    assert nuts_options.nutpie_kwargs({}) == {}


def test_a_valid_block_is_returned_as_given():
    """
    Given both options set to legal values,
    When the block is validated,
    Then they come back unchanged.
    """
    opts = nuts_options.validate_nuts_options(
        {"dense_mass": True, "max_tree_depth": 12}
    )
    assert opts == {"dense_mass": True, "max_tree_depth": 12}


@pytest.mark.parametrize(
    "raw, needle",
    [
        ({"dense_mas": True}, "unknown key(s) 'dense_mas'"),
        ({"max_treedepth": 12}, "unknown key(s) 'max_treedepth'"),
        ({"dense_mass": "yes"}, "dense_mass must be true or false"),
        ({"dense_mass": [["a", "b"]]}, "no site names"),
        ({"max_tree_depth": 0}, "integer >= 1"),
        ({"max_tree_depth": 10.5}, "integer >= 1"),
        ({"max_tree_depth": True}, "integer >= 1"),
        ([("dense_mass", True)], "must be a mapping"),
    ],
)
def test_a_malformed_block_raises_naming_the_problem(raw, needle):
    """
    Given a misspelled key, a mis-typed value, or a non-mapping block,
    When the block is validated,
    Then it RAISES with a message naming the key -- a typo in a tuning knob
    must not run a whole fit on the default.
    """
    with pytest.raises(ValueError) as exc:
        nuts_options.validate_nuts_options(raw)
    assert needle in str(exc.value)


# --------------------------------------------------------------- translation


def test_each_backend_gets_its_own_spelling():
    """
    Given dense_mass and max_tree_depth,
    When they are translated,
    Then each backend gets the keyword its own API names.
    """
    opts = {"dense_mass": True, "max_tree_depth": 7}
    assert nuts_options.numpyro_kwargs(opts) == {
        "dense_mass": True,
        "max_tree_depth": 7,
    }
    assert nuts_options.blackjax_kwargs(opts) == {
        "is_mass_matrix_diagonal": False,
        "max_num_doublings": 7,
    }
    assert nuts_options.nutpie_kwargs(opts) == {
        "adaptation": "low_rank",
        "maxdepth": 7,
    }


def test_pymc_dense_metric_is_a_full_adapt_potential_on_the_start():
    """
    Given dense_mass on the plain PyMC path,
    When the step kwargs are built,
    Then the potential is a full-adapt one sized to the model, and a shallow
    max_tree_depth also caps the early-tuning depth.
    """
    from pymc.step_methods.hmc.quadpotential import QuadPotentialFullAdapt

    model = _correlated_model()
    kw = nuts_options.pymc_nuts_step_kwargs(
        {"dense_mass": True, "max_tree_depth": 5}, model
    )
    assert isinstance(kw["potential"], QuadPotentialFullAdapt)
    assert kw["max_treedepth"] == 5
    assert kw["early_max_treedepth"] == 5


# ------------------------------------------------------------- run.py wiring


def test_nuts_is_a_known_key_consumed_by_every_hmc_method():
    """
    Given the sampler vocabulary,
    When `nuts` is looked up,
    Then it is known, and only the gradient-free methods are told it is
    ignored.
    """
    assert "nuts" in KNOWN_SAMPLER_KEYS
    assert set(METHOD_ONLY_SAMPLER_KEYS["nuts"]) == {
        "nuts",
        "numpyro",
        "blackjax",
        "nutpie",
    }
    cfg = {"nuts": {"dense_mass": True}}
    assert warn_method_only_sampler_keys(cfg, "numpyro") == []
    assert warn_method_only_sampler_keys(cfg, "ptde") == [("nuts", "ptde")]


def _call_keywords(func_name):
    """Keyword names at every ``func_name(...)`` call in run.py."""
    tree = ast.parse(RUN_PY.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = (
                f.attr
                if isinstance(f, ast.Attribute)
                else (f.id if isinstance(f, ast.Name) else None)
            )
            if name == func_name:
                out.append({k.arg for k in node.keywords})
    return out


def test_run_py_forwards_the_options_to_every_hmc_call_site():
    """
    Given run.py's sampler dispatch,
    When its HMC call sites are inspected,
    Then sample_jax_nuts gets nuts_kwargs, the nutpie pm.sample gets nuts=,
    and the PyMC NUTS step is built with the translated step kwargs -- the
    #623 defect was a call site that passed nothing.
    """
    assert all(
        "nuts_kwargs" in kws for kws in _call_keywords("sample_jax_nuts")
    )
    nutpie_calls = [
        kws for kws in _call_keywords("sample") if "nuts_sampler" in kws
    ]
    assert nutpie_calls and all("nuts" in kws for kws in nutpie_calls)
    src = RUN_PY.read_text(encoding="utf-8")
    assert "nuts_options.pymc_nuts_step_kwargs(nuts_opts, model)" in src


# ------------------------------------------- the backends accept the spelling


def test_numpyro_accepts_dense_mass_and_tree_depth():
    """
    Given the translated options,
    When numpyro samples the correlated toy model with them,
    Then it runs and the tree depth never exceeds the cap.
    """
    from pymc.sampling.jax import sample_jax_nuts

    opts = {"dense_mass": True, "max_tree_depth": 4}
    with _correlated_model():
        idata = sample_jax_nuts(
            draws=50,
            tune=300,
            chains=1,
            nuts_sampler="numpyro",
            random_seed=1,
            progressbar=False,
            nuts_kwargs=nuts_options.numpyro_kwargs(opts),
        )
    assert int(idata.sample_stats["tree_depth"].max()) <= 4


def test_blackjax_accepts_dense_mass_and_tree_depth():
    """
    Given the translated options,
    When blackjax samples the correlated toy model with them,
    Then it runs and the tree depth never exceeds the cap.
    """
    from pymc.sampling.jax import sample_jax_nuts

    from exozippy.compat import patch_blackjax_progress_bar

    patch_blackjax_progress_bar()
    opts = {"dense_mass": True, "max_tree_depth": 4}
    with _correlated_model():
        idata = sample_jax_nuts(
            draws=50,
            tune=300,
            chains=1,
            nuts_sampler="blackjax",
            chain_method="vectorized",
            random_seed=1,
            progressbar=False,
            nuts_kwargs=nuts_options.blackjax_kwargs(opts),
        )
    assert int(idata.sample_stats["tree_depth"].max()) <= 4


def test_pymc_nuts_accepts_dense_mass_and_tree_depth():
    """
    Given the translated options,
    When PyMC's own NUTS samples the correlated toy model with them,
    Then it runs, the depth cap holds, and the dense metric learned the
    correlation (its covariance has a large off-diagonal term).
    """
    opts = {"dense_mass": True, "max_tree_depth": 4}
    with _correlated_model() as model:
        step = pm.NUTS(**nuts_options.pymc_nuts_step_kwargs(opts, model))
        idata = pm.sample(
            draws=50,
            tune=300,
            chains=1,
            cores=1,
            step=step,
            random_seed=1,
            progressbar=False,
            compute_convergence_checks=False,
        )
    assert int(idata.sample_stats["tree_depth"].max()) <= 4
    cov = step.potential._cov
    corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    assert corr > 0.8


@pytest.mark.slow
def test_nutpie_accepts_low_rank_and_tree_depth():
    """
    Given the translated options,
    When nutpie samples the correlated toy model through pm.sample(nuts=),
    Then it runs, the depth cap holds (nutpie names the stat `depth`), and
    the low-rank adaptation is the one that ran (only it records
    `num_eigenvalues`).  Slow: nutpie compiles the model.
    """
    pytest.importorskip("nutpie")
    opts = {"dense_mass": True, "max_tree_depth": 4}
    with _correlated_model():
        idata = pm.sample(
            draws=50,
            tune=300,
            chains=1,
            nuts_sampler="nutpie",
            random_seed=1,
            progressbar=False,
            nuts=nuts_options.nutpie_kwargs(opts),
        )
    assert int(idata.sample_stats["depth"].max()) <= 4
    assert "num_eigenvalues" in idata.sample_stats
