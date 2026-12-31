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


def _star_radius(params, names=("A", "B")):
    """Resolve star.radius over two stars, star A pinned by a component."""
    config = {"star": [{"name": n} for n in names]}
    cm = ConfigManager(params, config)
    cm.add_override("star.A.radius", sigma=0.0, initval=1.0)
    return cm.resolve("star", "radius", shape=(2,), names=list(names))


def test_bounds_naming_the_element_lift_a_component_pin():
    """
    Given a component pin (sigma 0) on star A's radius,
    When the params file gives star A bounds,
    Then the pin is lifted and the bounds apply.
    """
    # Act
    out = _star_radius({"star.A.radius": {"lower": 0.5, "upper": 2.0}})

    # Assert
    assert np.isnan(out["sigma"][0])
    assert out["lower"][0] == 0.5 and out["upper"][0] == 2.0


def test_a_broadcast_bound_does_not_lift_a_component_pin():
    """
    Given a component pin on star A's radius only,
    When the params file bounds every star's radius with the 2-part form,
    Then A stays pinned -- the everyday "keep every star in range" must not
      wake an element its component pinned -- and B takes the bounds.
    """
    # Act
    out = _star_radius({"star.radius": {"lower": 0.5, "upper": 2.0}})

    # Assert
    assert out["sigma"][0] == 0.0
    assert out["lower"][1] == 0.5


def test_a_null_on_a_start_or_bound_warns(caplog):
    """
    Given `initval: null` or `lower: null`,
    When the ConfigManager reads the params file,
    Then it warns that the null states nothing, instead of silently
      skipping it.
    """
    # Act
    with caplog.at_level("WARNING", logger="exozippy.config"):
        ConfigManager(
            {"star.A.radius": {"initval": None, "lower": None}},
            {"star": [{"name": "A"}]},
        )

    # Assert
    text = caplog.text
    assert "'initval: null' states nothing" in text
    assert "'lower: null' states nothing" in text


def test_bounds_free_the_jitter_pinned_on_a_short_file(tmp_path):
    """
    Given four relative-astrometry epochs, whose jitter is pinned at 0,
    When the params file bounds that file's jitter -- the remedy the log
      message now names --
    Then the jitter is sampled, as with `sigma: null`.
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
    params = {
        "orbit.b.period": {"initval": 5000.0},
        "orbit.b.tc": {"initval": 2458100.0},
        "astrometryinstrument.I.jitter_variance": {"lower": 0.0, "upper": 1.0},
    }

    # Act
    system = System(config, params)
    system.prepare()
    system.build_model()

    # Assert
    jitter = system.astrometryinstrument.jitter_variance
    assert jitter.element_is_sampled(0)
