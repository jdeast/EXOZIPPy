"""RM Gaussian width: hirano_beta matches Hirano+2011 Eq. 20 by hand,
and an rm: file without `resolution:` is rejected."""

import numpy as np
import pytest

from exozippy.components import rm


def test_hirano_beta_by_hand():
    R, teff, xi = 115000.0, 5800.0, 1000.0
    beta_ip = 299792458.0 / (
        R * 2.0 * np.sqrt(np.log(2.0))
    )  # FWHM -> 1/e half-width (Hirano Eq. 14)
    beta_th = np.sqrt(2.0 * 1.380649e-23 * teff / (55.845 * 1.66053906660e-27))
    assert rm.hirano_beta(R, teff, xi) == pytest.approx(
        np.sqrt(beta_ip**2 + beta_th**2 + xi**2), rel=1e-12
    )
    # Hirano+2011 Sect. 3 quotes beta_IP = 1.9 km/s at R ~ 90000: the 1/e convention gives 2.0
    assert rm.hirano_beta(90000.0, 0.0, 0.0) == pytest.approx(
        2000.49, abs=0.05
    )


def test_rm_without_resolution_rejected(tmp_path):
    from exozippy.system import System

    rv = tmp_path / "rm.rv"
    np.savetxt(
        rv, np.column_stack([[2459000.0, 2459000.1], [0.0, 0.0], [10.0, 10.0]])
    )
    cfg = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
        "band": [{"name": "TESS", "filter": "TESS", "ld_law": "quadratic"}],
        "rvinstrument": [
            {"name": "TRES", "file": str(rv), "rm": "b", "rm_band": "TESS"}
        ],
    }
    with pytest.raises(ValueError, match="resolution"):
        System(cfg)


def _rm_only_system(tmp_path, resolution):
    """RM-only system: no SED/relation, untied band, no teff prior -- so only
    the RM kernel's thermal term reads star.teff."""
    from exozippy.system import System

    rv = tmp_path / "rm.rv"
    np.savetxt(
        rv, np.column_stack([[2459000.0, 2459000.1], [0.0, 0.0], [10.0, 10.0]])
    )
    cfg = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
        "band": [
            {
                "name": "TESS",
                "filter": "TESS",
                "ld_law": "quadratic",
                "star_constrains_ld": False,
            }
        ],
        "rvinstrument": [
            {
                "name": "TRES",
                "file": str(rv),
                "rm": "b",
                "rm_band": "TESS",
                "resolution": resolution,
            }
        ],
    }
    params = {
        "star.0.radius": {"initval": 1.0, "sigma": 0.05},
        "star.0.mass": {"initval": 1.0, "sigma": 0.05},
        "orbit.0.period": {"initval": 3.0},
        "orbit.0.tc": {"initval": 2459000.0},
        "planet.0.radius": {"initval": 1.0},
    }
    system = System(cfg, user_params=params)
    system.prepare()
    return system


def test_rm_reads_teff_so_teff_stays_active(tmp_path):
    system = _rm_only_system(tmp_path, 44000)
    read = {
        (c.label, c.param, c.star)
        for c in system.star.structure_consumers(system)
    }
    assert ("rm(thermal broadening)", "teff", 0) in read
    model = system.build_model()
    assert any("teff" in v.name for v in model.free_RVs)


def test_string_resolution_is_normalised(tmp_path):
    system = _rm_only_system(tmp_path, "44000")
    assert system.rvinstrument.rm_resolution == [44000.0]
    system.build_model()  # compute_rm_rv compares resolution > 0: must not raise


@pytest.mark.parametrize("bad", [float("inf"), True, 44, "abc", -1000])
def test_bad_resolution_rejected_by_name(tmp_path, bad):
    with pytest.raises(ValueError, match="resolution"):
        _rm_only_system(tmp_path, bad)


def test_retired_vbeta_param_rejected():
    from exozippy.config import _reject_retired_vbeta

    with pytest.raises(ValueError, match="vbeta was removed"):
        _reject_retired_vbeta({"star.A.vbeta": {"initval": 4000}})
    with pytest.raises(ValueError, match="vbeta was removed"):
        _reject_retired_vbeta({"star.A.vmicro": {"initval": "star.A.vbeta"}})
    _reject_retired_vbeta({"star.A.vmicro": {"initval": 1000}})  # fine


def test_rm_only_teff_warns_degeneracy(tmp_path, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        _rm_only_system(tmp_path, 44000)
    assert any(
        "not separately identifiable" in r.message for r in caplog.records
    )
