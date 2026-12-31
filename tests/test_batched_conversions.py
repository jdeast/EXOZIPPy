"""compile_conversions' batched function gives EVERY output a sample axis.

vectorize_graph batches only the outputs that depend on a batched input, so a
deterministic no free RV reaches (a pinned planet mass) came back without the
axis, and PTDE's ensemble start plot indexed it per chain and crashed with
`IndexError: index 1 is out of bounds for axis 0 with size 1`.
"""

import numpy as np
import pymc as pm

from exozippy.samplers._common import compile_conversions


def test_a_constant_deterministic_gets_the_sample_axis():
    """
    Given a model with one free RV, a deterministic of it, and a deterministic
      that depends on no free RV,
    When the batched conversion runs on 5 samples,
    Then every output has 5 rows, and the constant one repeats its value.
    """
    with pm.Model() as model:
        x = pm.Normal("x", 0.0, 1.0, shape=2)
        pm.Deterministic("twice", 2.0 * x)
        pm.Deterministic("pinned", pm.math.constant(np.array([4.1641])))
    _, batched, raw_names, out_names = compile_conversions(model)
    draws = np.arange(10.0).reshape(5, 2)
    out = dict(zip(out_names, batched(draws)))
    assert out["twice"].shape == (5, 2)
    np.testing.assert_allclose(out["twice"], 2.0 * draws)
    assert out["pinned"].shape == (5, 1)
    np.testing.assert_allclose(out["pinned"], 4.1641)
