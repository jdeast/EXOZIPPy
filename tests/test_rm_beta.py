"""RM Gaussian width (components/rm.py:hirano_beta) and its configuration:
the Hirano+2011 Eq. 20 width, the per-file `resolution:` gate, the retired
star.vbeta, and teff as a reader of the RM kernel."""

import logging

import numpy as np
import pytest

from exozippy.components import rm


def test_hirano_beta_by_hand():
    """
    Given a resolving power, teff and microturbulence xi,
    When hirano_beta builds the Gaussian width,
    Then it equals sqrt(beta_IP^2 + beta_th^2 + xi^2) with beta_IP the 1/e
    half-width c/(R 2 sqrt(ln 2)), and at R = 90000 alone it gives the
    ~2.0 km/s that matches Hirano+2011's quoted 1.9 km/s.
    """
    R, teff, xi = 115000.0, 5800.0, 1000.0
    beta_ip = 299792458.0 / (R * 2.0 * np.sqrt(np.log(2.0)))
    beta_th = np.sqrt(2.0 * 1.380649e-23 * teff / (55.845 * 1.66053906660e-27))

    assert rm.hirano_beta(R, teff, xi) == pytest.approx(
        np.sqrt(beta_ip**2 + beta_th**2 + xi**2), rel=1e-9
    )
    assert rm.hirano_beta(90000.0, 0.0, 0.0) == pytest.approx(
        2000.49, abs=0.05
    )


def _write_rv(tmp_path):
    rv = tmp_path / "rm.rv"
    np.savetxt(
        rv, np.column_stack([[2459000.0, 2459000.1], [0.0, 0.0], [10.0, 10.0]])
    )
    return str(rv)


def test_rm_without_resolution_rejected(tmp_path):
    """
    Given an rvinstrument file with `rm:` and no `resolution:`,
    When the system is constructed,
    Then it raises naming `resolution:` and quoting the vbeta migration.
    """
    from exozippy.system import System

    cfg = {
        "star": [{"name": "A", "mist": False}],
        "planet": [{"name": "b"}],
        "orbit": [{"name": "b", "primary": ["A"], "companion": ["b"]}],
        "band": [{"name": "TESS", "filter": "TESS", "ld_law": "quadratic"}],
        "rvinstrument": [
            {"name": "TRES", "file": _write_rv(tmp_path), "rm": "b"}
        ],
    }

    with pytest.raises(ValueError, match="vbeta was removed"):
        System(cfg)


def _rm_only_system(tmp_path, resolution, extra=None):
    """RM-only system: no SED/relation, untied band, no teff prior -- so only
    the RM kernel's thermal term reads star.teff."""
    from exozippy.system import System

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
                "file": _write_rv(tmp_path),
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
        **(extra or {}),
    }
    system = System(cfg, user_params=params)
    system.prepare()
    return system


def test_rm_reads_teff_so_teff_stays_active(tmp_path):
    """
    Given an RM-only system whose teff nothing else reads,
    When the model is built,
    Then the RM kernel is listed as a teff consumer and teff is sampled
    rather than held at its bookkeeping pin.
    """
    system = _rm_only_system(tmp_path, 44000)

    read = {
        (c.label, c.param, c.star)
        for c in system.star.structure_consumers(system)
    }
    model = system.build_model()

    assert (rm.RM_TEFF_CONSUMER_LABEL, "teff", 0) in read
    assert any("teff" in v.name for v in model.free_RVs)


@pytest.mark.parametrize(
    "bad", ["44000", float("inf"), True, 44, "abc", -1000]
)
def test_bad_resolution_rejected_by_name(tmp_path, bad):
    """
    Given a `resolution:` that is a string (even a numeric one), a bool,
    non-finite, or outside 1e2..1e7,
    When the system is constructed,
    Then it raises naming `resolution:` (strings are never parsed).
    """
    with pytest.raises(ValueError, match="resolution"):
        _rm_only_system(tmp_path, bad)


def test_retired_vbeta_param_rejected():
    """
    Given params that set star.vbeta, or link a field to it,
    When the params are checked,
    Then they raise with the migration, while a vbeta mention in free text
    such as a citation is allowed.
    """
    from exozippy.config import _reject_retired_vbeta

    with pytest.raises(ValueError, match="vbeta was removed"):
        _reject_retired_vbeta({"star.A.vbeta": {"initval": 4000}})
    with pytest.raises(ValueError, match="vbeta was removed"):
        _reject_retired_vbeta({"star.A.vmicro": {"initval": "star.A.vbeta"}})

    _reject_retired_vbeta({"star.A.vmicro": {"initval": 1000}})
    _reject_retired_vbeta(
        {"star.A.vmicro": {"initval": 1000, "citation": "old vbeta fit"}}
    )


def test_rm_only_teff_warns_weak_when_vmicro_pinned(tmp_path, caplog):
    """
    Given an RM-only system whose teff nothing else reads, vmicro at its
    pinned default,
    When the system is prepared,
    Then the warning says teff is constrained only by the weak thermal width,
    not that it is degenerate with vmicro.
    """
    with caplog.at_level(logging.WARNING):
        _rm_only_system(tmp_path, 44000)

    msgs = [r.message for r in caplog.records]
    assert any("only by the thermal width" in m for m in msgs)
    assert not any("not separately identifiable" in m for m in msgs)


def test_rm_only_teff_warns_degeneracy_when_vmicro_free(tmp_path, caplog):
    """
    Given an RM-only system whose teff nothing else reads, and vmicro freed
    with a nonzero sigma,
    When the system is prepared,
    Then the warning names the teff-vmicro degeneracy.
    """
    with caplog.at_level(logging.WARNING):
        _rm_only_system(
            tmp_path,
            44000,
            extra={"star.0.vmicro": {"initval": 1000, "sigma": 500}},
        )

    assert any(
        "not separately identifiable" in r.message for r in caplog.records
    )
