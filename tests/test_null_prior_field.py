"""`sigma: null` in a params file is "no prior and no pin"."""

import numpy as np

from exozippy.config import ConfigManager
from exozippy.system import System


def test_a_null_sigma_on_an_unconstrained_parameter_is_no_prior():
    """
    Given `sigma: null` on a parameter nothing gives a sigma to,
    When it is resolved,
    Then it resolves as without the entry instead of raising TypeError.
    """
    # Arrange
    config = {"star": [{"name": "A"}]}
    params = {"star.A.radius": {"initval": 1.2, "sigma": None, "mu": None}}

    # Act
    out = ConfigManager(params, config).resolve("star", "radius", element=0)

    # Assert
    assert out["sigma"] is None or np.isnan(out["sigma"]).all()
    assert float(np.ravel(out["initval"])[0]) == 1.2


def test_a_null_sigma_frees_the_jitter_pinned_on_a_short_file(tmp_path):
    """
    Given four relative-astrometry epochs, whose jitter is pinned at 0,
    When the params file says `jitter_variance: {sigma: null}`, the remedy
      the log message names,
    Then the jitter is sampled.
    """
    # Arrange
    t = 2458000.0 + np.arange(4) * 400.0
    one = np.ones(4)
    path = tmp_path / "rel.dat"
    np.savetxt(
        path, np.c_[t, 100 * one, 0.5 * one, 30 + 0.01 * (t - t[0]), one]
    )
    config = {
        "star": [{"name": "A", "mist": False}, {"name": "B", "mist": False}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["B"]}],
        "astrometryinstrument": [
            {"name": "I", "file": str(path), "mode": "rel", "orbit": "b"}
        ],
    }
    base = {
        "orbit.b.period": {"initval": 5000.0},
        "orbit.b.tc": {"initval": 2458100.0},
    }
    freed = {"astrometryinstrument.I.jitter_variance": {"sigma": None}}

    # Act
    sampled = []
    for params in (base, {**base, **freed}):
        system = System(config, params)
        system.prepare()
        system.build_model()
        jitter = system.astrometryinstrument.jitter_variance
        sampled.append(bool(jitter.element_is_sampled(0)))

    # Assert
    assert sampled == [False, True]


def test_bounds_free_the_pinned_errscale(tmp_path):
    """
    Given an SED with fewer rows than free parameters, whose errscale is
      pinned with the advice to give it "a prior or bounds",
    When the params file gives bounds,
    Then errscale is sampled inside them and the draft prose does not claim
      it was fixed at 1.
    """
    from exozippy.outputs.prose import get_collector

    # Arrange
    sed = tmp_path / "e.sed.yaml"
    sed.write_text(
        "model: NextGen\nfilters:\n"
        "  - {name: 2MASS/2MASS.J, mag: 8.0, err: 0.02}\n"
    )
    config = {
        "star": [{"name": "A", "mist": False}],
        "sed": {"file": str(sed)},
    }

    # Act
    sampled = []
    prose_pinned = []
    for params in ({}, {"sed.errscale": {"lower": 0.5, "upper": 5.0}}):
        system = System(config, params)
        system.prepare()
        system.build_model()
        sampled.append(bool(system.sed.errscale.element_is_sampled(0)))
        prose_pinned.append(
            "sed.errscale_pinned"
            in {e.key for e in get_collector(system).sentences()}
        )

    # Assert
    assert sampled == [False, True]
    assert prose_pinned == [True, False]
    assert float(np.ravel(system.sed.errscale.upper)[0]) == 5.0
