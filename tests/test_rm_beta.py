"""RM Gaussian width: hirano_beta matches Hirano+2011 Eq. 20 by hand,
and an rm: file without `resolution:` is rejected."""

import numpy as np
import pytest

from exozippy.components import rm


def test_hirano_beta_by_hand():
    R, teff, xi = 115000.0, 5800.0, 1000.0
    beta_ip = 299792458.0 / (R * 2.0 * np.sqrt(np.log(2.0)))   # FWHM -> 1/e half-width (Hirano Eq. 14)
    beta_th = np.sqrt(2.0 * 1.380649e-23 * teff / (55.845 * 1.66053906660e-27))
    assert rm.hirano_beta(R, teff, xi) == pytest.approx(np.sqrt(beta_ip**2 + beta_th**2 + xi**2), rel=1e-12)
    # Hirano+2011 Sect. 3 quotes beta_IP = 1.9 km/s at R ~ 90000: the 1/e convention gives 2.0
    assert rm.hirano_beta(90000.0, 0.0, 0.0) == pytest.approx(2000.49, abs=0.05)


def test_rm_without_resolution_rejected(tmp_path):
    from exozippy.system import System

    rv = tmp_path / "rm.rv"
    np.savetxt(rv, np.column_stack([[2459000.0, 2459000.1], [0.0, 0.0], [10.0, 10.0]]))
    cfg = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
        "band": [{"name": "TESS", "filter": "TESS", "ld_law": "quadratic"}],
        "rvinstrument": [{"name": "TRES", "file": str(rv), "rm": "b", "rm_band": "TESS"}],
    }
    with pytest.raises(ValueError, match="resolution"):
        System(cfg)
