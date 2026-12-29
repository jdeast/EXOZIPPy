"""What the microlensing seeding reads from the params file: the start as the
user stated it (initval or mu, in their unit), the event's own line of sight,
and a t_E as short as the event's."""

import numpy as np
import pytest

from exozippy.components.mulensing import peakfind
from exozippy.components.mulensing.mulensinstrument import MulensInstrument
from exozippy.system import System

T0 = 2459000.0


def _paczynski_flux(t, t_0, u_0, t_E, f_s=0.8, f_b=0.2):
    u2 = ((t - t_0) / t_E) ** 2 + u_0**2
    return f_s * (u2 + 2.0) / np.sqrt(u2 * (u2 + 4.0)) + f_b


def _event(tmp_path, params, *, t=None, stars=("L", "S"), extra=None, **inst):
    t = np.arange(T0 - 50.0, T0 + 250.0, 0.5) if t is None else t
    path = tmp_path / "lc.dat"
    flux = _paczynski_flux(t, T0, 0.3, 20.0)
    np.savetxt(path, np.c_[t, flux, np.full(t.size, 0.01)], fmt="%.8f")
    config = {
        "star": [{"name": "L", "mist": False}, {"name": "S", "mist": False}],
        "lens": [{"body": "star.L"}],
        "source": [{"body": "star.S"}],
        "mulensevent": [{}],
        "mulensinstrument": [
            {"name": "I", "file": str(path), "data_format": "flux", **inst}
        ],
        **(extra or {}),
    }
    radec = {
        f"star.{s}.{p}": {"initval": v, "sigma": 0}
        for s in stars
        for p, v in (("ra", 268.0), ("dec", -29.0))
    }
    geometry = {
        "source.S.t_0": {"initval": T0},
        "source.S.u_0": {"initval": 0.3},
        "mulensevent.t_E": {"initval": 20.0},
    }
    return System(config, {**radec, **geometry, **params})


@pytest.mark.parametrize("t_E", [0.8, 0.3, 0.1])
def test_the_peak_finder_fits_an_event_shorter_than_a_day(t_E):
    """
    Given a free-floating-planet event at a 12 min cadence,
    When the peak finder runs with the instrument's magnification,
    Then it finds its t_E, which a 1 d floor kept at ~0.9 d.
    """
    # Arrange
    t = np.arange(0.0, 72.0, 12.0 / 1440.0) + T0
    t_0 = T0 + 30.123
    rng = np.random.default_rng(0)
    flux = _paczynski_flux(t, t_0, 0.3, t_E) + rng.normal(0, 0.01, t.size)
    curves = [(t, flux, np.full(t.size, 1e4))]

    def mag_fn(t, t_0, u_0, t_E):
        zero = np.zeros_like(t)
        return MulensInstrument._pspl_magnification(
            t, zero, zero, t_0, u_0, t_E, 0.0, 0.0
        )

    # Act
    seed = peakfind.find_pspl_seed(curves, mag_fn=mag_fn)

    # Assert
    assert seed["t_E"] == pytest.approx(t_E, rel=0.05)
    assert seed["u_0"] == pytest.approx(0.3, rel=0.1)


def test_a_t_0_prior_center_anchors_the_parallax_frame(tmp_path):
    """
    Given a t_0 stated as a prior (mu and sigma, no initval),
    When the event is prepared,
    Then t0_par is that start, not the median data time 100 d later.
    """
    # Arrange
    system = _event(tmp_path, {"source.S.t_0": {"mu": T0 + 0.1, "sigma": 0.1}})

    # Act
    system.prepare()

    # Assert
    assert system.mulensevent.t0_par[0] == pytest.approx(T0 + 0.1, abs=1e-9)


def test_hjd_photometry_needs_only_the_sources_position(tmp_path):
    """
    Given HJD_UTC photometry and ra/dec stated for the source alone (star 1),
    When the event is prepared,
    Then the times are converted along the source's line of sight, exactly as
      with both positions stated.
    """
    # Arrange / Act
    times = []
    for stars in (("S",), ("L", "S")):
        system = _event(
            tmp_path, {}, stars=stars, time_frame="hjd", time_scale="utc"
        )
        system.prepare()
        times.append(np.asarray(system.mulensinstrument.time))

    # Assert
    np.testing.assert_array_equal(times[0], times[1])


def test_the_source_flux_seed_reads_the_distances_unit_and_prior(tmp_path):
    """
    Given a source distance stated as 7000 pc, as 7 kpc and as a prior center,
    When the source star is seeded from its flux through the zeropoint,
    Then all three give one start; 7 kpc was read as 7 pc and gave none.
    """
    # Arrange
    sed = tmp_path / "e.sed.yaml"
    sed.write_text("model: NextGen\nfilters: []\n")
    extra = {
        "sed": {"file": str(sed)},
        "band": [
            {"name": "I", "filter": "Generic/Cousins.I", "ld_law": "linear"}
        ],
    }
    spellings = (
        {"initval": 7000.0},
        {"initval": 7.0, "unit": "kpc"},
        {"mu": 7000.0, "sigma": 500.0},
    )

    # Act
    logmass = []
    for distance in spellings:
        system = _event(
            tmp_path,
            {
                "star.S.distance": distance,
                "mulensinstrument.I.zeropoint": {"mu": 21.0, "sigma": 0.05},
            },
            extra=extra,
            band="I",
        )
        system.prepare()
        logmass.append(system.config_manager.hints["star.1.logmass"])

    # Assert
    assert logmass[0] != pytest.approx(-0.5, abs=1e-3)
    assert logmass[1] == pytest.approx(logmass[0], abs=1e-6)
    assert logmass[2] == pytest.approx(logmass[0], abs=1e-6)
