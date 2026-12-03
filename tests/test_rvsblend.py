"""The Gaia RVS blend shift (utilities/rvsblend.py): kappa, the predicted
amplitude and phase, the least-squares fit, and the transit_id ->
scan-angle match against a real Gaia epoch-astrometry VOTable."""

import math
from pathlib import Path

import numpy as np
import pytest

from exozippy.utilities import rvsblend as rb

EPOCH_AST = (
    Path(__file__).parent.parent
    / "examples"
    / "HD114762"
    / "Gaia3937211745905473024.DR4prerelease.epoch_astrometry.xml"
)


def test_kappa_is_the_rvs_dispersion_over_the_al_pixel():
    """(0.0245 nm / 860 nm) c / 58.9 mas = 0.145 km/s per mas."""
    assert rb.RVS_KAPPA_KMS_PER_MAS == pytest.approx(0.1450, abs=5e-4)


def test_a_029_arcsec_pair_084_mag_fainter_predicts_about_13_km_s():
    """
    Given a neighbour 291 mas away and 0.84 mag fainter in G,
    When the amplitude is predicted,
    Then it is kappa f rho ~ 13.3 km/s (f = 0.316) -- the estimate that a
      fit of real epoch residuals matched to ~15% (15.3 km/s).
    """
    assert rb.flux_fraction(0.84) == pytest.approx(0.3157, abs=1e-3)
    assert rb.predicted_amplitude(291.0, 0.84) == pytest.approx(13.3, abs=0.1)
    # equal stars: half the flux each
    assert rb.flux_fraction(0.0) == pytest.approx(0.5)


def test_the_shift_peaks_when_scanning_along_the_pair():
    """cos(psi - PA): scanning along the pair (psi = PA) pulls by +A,
    across it (psi = PA +/- 90) by nothing, the other way (PA + 180) by
    -A; plus the flux-weighted velocity mix f dv at every angle."""
    amp = rb.RVS_KAPPA_KMS_PER_MAS * 0.3 * 300.0
    psi = np.array([40.0, 130.0, 220.0, 310.0])
    d = rb.blend_shift(psi, 300.0, 40.0, 0.3)
    assert d == pytest.approx([amp, 0.0, -amp, 0.0], abs=1e-9)
    d = rb.blend_shift(psi, 300.0, 40.0, 0.3, dv_kms=10.0)
    assert d == pytest.approx(np.array([amp, 0.0, -amp, 0.0]) + 3.0, abs=1e-9)


def test_the_fit_recovers_an_injected_amplitude_phase_and_offset():
    rng = np.random.default_rng(3)
    psi = rng.uniform(0, 360, 60)
    err = np.full(psi.size, 0.5)
    y = rb.blend_shift(psi, 291.0, 190.6, 0.3157) - 4.0
    y = y + rng.normal(0, 0.5, psi.size)

    f = rb.fit_blend_term(psi, y, err)

    assert f["amplitude"] == pytest.approx(13.3, abs=0.3)
    assert f["pa_deg"] == pytest.approx(190.6, abs=2.0)
    assert f["offset"] == pytest.approx(-4.0, abs=0.3)
    assert f["n"] == 60 and f["amplitude_err"] < 0.3
    with pytest.raises(ValueError, match=">= 3 epochs"):
        rb.fit_blend_term([1.0, 2.0], [0.0, 0.0], [1.0, 1.0])


def test_separation_and_position_angle_are_east_of_north():
    sep, pa = rb.separation_pa(10.0, 20.0, 10.0, 20.0 + 1.0 / 3600)
    assert sep == pytest.approx(1000.0, rel=1e-6) and pa == pytest.approx(0.0)
    dra = 1.0 / 3600 / math.cos(math.radians(20.0))
    sep, pa = rb.separation_pa(10.0, 20.0, 10.0 + dra, 20.0)
    assert sep == pytest.approx(1000.0, rel=1e-4)
    assert pa == pytest.approx(90.0, abs=1e-3)


def test_the_circular_median_survives_the_0_360_seam():
    assert rb.circular_median_deg([359.0, 1.0, 0.5]) == pytest.approx(0.5)
    assert math.isnan(rb.circular_median_deg([np.nan]))


def test_scan_angles_match_rv_epochs_by_transit_id():
    """
    Given a real Gaia epoch-astrometry VOTable (per-CCD scan_pos_angle in
      deg, keyed by transit_id),
    When the scan angles are taken per transit and matched to RV epochs,
    Then each transit's angle is its CCDs' median, and an RV transit the
      astrometry lacks gets nan.
    """
    from astropy.io.votable import parse_single_table

    t = parse_single_table(str(EPOCH_AST)).to_table()
    psi = rb.scan_angles_by_transit(EPOCH_AST.read_bytes())

    tid0 = int(t["transit_id"][0])
    ccd = np.ma.filled(np.ma.asarray(t["scan_pos_angle"][0], float), np.nan)
    assert psi[tid0] == pytest.approx(rb.circular_median_deg(ccd))
    assert len(psi) == len(set(int(x) for x in t["transit_id"]))
    assert all(0.0 <= v < 360.0 for v in psi.values() if np.isfinite(v))
    got = rb.epoch_scan_angles([tid0, 12345], psi)
    assert got[0] == psi[tid0] and math.isnan(got[1])
    # the same from a path
    again = rb.scan_angles_by_transit(EPOCH_AST)
    assert list(again) == list(psi)
    np.testing.assert_array_equal(list(again.values()), list(psi.values()))
