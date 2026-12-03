"""The radial-velocity shift a close neighbour adds to Gaia RVS epoch RVs.

Gaia's Radial Velocity Spectrometer disperses the spectrum ALONG SCAN
(AL).  A second source inside the RVS window, at separation ``rho`` and
position angle ``PA`` (east of north) from the target, adds its spectrum
displaced along the dispersion direction by its AL offset ``rho cos(psi -
PA)``, where ``psi`` is the scan position angle of that field-of-view
transit.  The cross-correlation then measures a velocity pulled toward the
displaced spectrum, by approximately

    dRV(psi) = kappa * f * rho * cos(psi - PA)  +  f * (v_comp - v_target)

with ``f`` the neighbour's fractional flux in the RVS band and

    kappa = (RVS dispersion per AL pixel / lambda) * c / (AL pixel scale)
          = (0.0245 nm / 860 nm) * c / 58.9 mas  ~  0.145 km/s per mas.

Inputs to kappa: the RVS dispersion, 0.0245 nm per pixel over 845-872 nm
(Cropper et al. 2018, A&A 616, A5, the RVS instrument paper); the AL pixel
scale, 58.9 mas (10 um pixels; Gaia Collaboration, Prusti et al. 2016, A&A
595, A1); lambda the window's centre, ~860 nm.  The formula is an ESTIMATE:
it treats the blend as a flux-weighted shift of one line profile, ignoring
the window's truncation, the neighbour's own template mismatch and the
across-scan offset.  On a 0.29-arcsec pair with a 0.84-mag G contrast it
predicted ~13 km/s, and a least-squares fit of the epoch residuals gave
15.3 km/s with the phase cos(psi - PA) predicts -- right to ~15%.

The scan angle of an RV epoch is not in the RVS product: the epoch RVs
(EPOCH_PARAMETERS_RVS_SINGLE) and the epoch astrometry (EPOCH_ASTROMETRY)
share ``transit_id``, and the astrometry carries ``scan_pos_angle`` [deg]
per CCD; ``scan_angles_by_transit`` takes its (circular) median per
transit and ``epoch_scan_angles`` matches it to the RV rows.

``f`` is taken from the G-band contrast (``flux_fraction``): the RVS band
is redder than G, so for a pair of different colours this is approximate
too.

The fitted, in-model version of this term is jdeast/EXOZIPPy#640.
"""

import io
import math

import numpy as np

C_KMS = 299792.458
RVS_DISPERSION_NM_PER_PIX = 0.0245  # Cropper et al. 2018
RVS_LAMBDA_NM = 860.0  # centre of the 845-872 nm window
GAIA_AL_PIXEL_MAS = 58.9  # Gaia Collaboration, Prusti et al. 2016
#: km/s of RV per mas of along-scan offset, for the whole flux (f = 1).
RVS_KAPPA_KMS_PER_MAS = (
    RVS_DISPERSION_NM_PER_PIX / RVS_LAMBDA_NM * C_KMS / GAIA_AL_PIXEL_MAS
)


def flux_fraction(delta_mag):
    """The neighbour's fraction of the pair's flux, from its magnitude
    minus the target's (``delta_mag`` > 0: the neighbour is fainter)."""
    ratio = 10.0 ** (-0.4 * np.asarray(delta_mag, dtype=float))
    return ratio / (1.0 + ratio)


def predicted_amplitude(sep_mas, delta_mag, kappa=RVS_KAPPA_KMS_PER_MAS):
    """kappa * f * rho [km/s]: the semi-amplitude of the scan-angle term
    for a neighbour ``sep_mas`` away and ``delta_mag`` fainter."""
    return kappa * flux_fraction(delta_mag) * np.asarray(sep_mas, float)


def blend_shift(
    psi_deg,
    sep_mas,
    pa_deg,
    frac,
    dv_kms=0.0,
    kappa=RVS_KAPPA_KMS_PER_MAS,
):
    """The predicted RV shift [km/s] of each epoch, at scan position angles
    ``psi_deg`` [deg], for a neighbour at ``sep_mas`` and position angle
    ``pa_deg`` (east of north, from the target) carrying the fraction
    ``frac`` of the flux; ``dv_kms`` is its velocity minus the target's
    (the flux-weighted velocity mix, f * dv)."""
    psi = np.radians(np.asarray(psi_deg, dtype=float))
    pa = math.radians(float(pa_deg))
    return kappa * frac * float(sep_mas) * np.cos(psi - pa) + frac * float(
        dv_kms
    )


def fit_blend_term(psi_deg, resid_kms, err_kms):
    """Weighted least squares of ``resid = c + A cos(psi - PA)``: the
    residuals of the epoch RVs (after the orbit) against the scan angle.

    Returns ``{"amplitude", "amplitude_err", "pa_deg", "pa_err_deg",
    "offset", "offset_err", "chi2", "n"}`` (km/s, deg).  ``A`` >= 0; ``PA``
    in [0, 360).  Needs at least 3 finite epochs."""
    psi = np.radians(np.asarray(psi_deg, dtype=float))
    y = np.asarray(resid_kms, dtype=float)
    e = np.asarray(err_kms, dtype=float)
    ok = np.isfinite(psi) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    if ok.sum() < 3:
        raise ValueError(
            f"fit_blend_term needs >= 3 epochs with a scan angle; got "
            f"{int(ok.sum())}."
        )
    psi, y, e = psi[ok], y[ok], e[ok]
    X = np.column_stack([np.ones_like(psi), np.cos(psi), np.sin(psi)])
    w = 1.0 / e
    coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None]))
    c, a, b = coef
    amp = math.hypot(a, b)
    pa = math.atan2(b, a)
    # d(amp) = (a da + b db)/amp; d(pa) = (a db - b da)/amp^2
    if amp > 0:
        ja = np.array([0.0, a / amp, b / amp])
        jp = np.array([0.0, -b / amp**2, a / amp**2])
        amp_err = math.sqrt(ja @ cov @ ja)
        pa_err = math.degrees(math.sqrt(jp @ cov @ jp))
    else:
        amp_err = pa_err = float("nan")
    chi2 = float(np.sum(((y - X @ coef) / e) ** 2))
    return {
        "amplitude": amp,
        "amplitude_err": amp_err,
        "pa_deg": math.degrees(pa) % 360.0,
        "pa_err_deg": pa_err,
        "offset": float(c),
        "offset_err": math.sqrt(cov[0, 0]),
        "chi2": chi2,
        "n": int(ok.sum()),
    }


def separation_pa(ra0, dec0, ra1, dec1):
    """``(separation [mas], position angle [deg, east of north])`` of
    (ra1, dec1) seen from (ra0, dec0), all in degrees."""
    r0, d0, r1, d1 = (math.radians(v) for v in (ra0, dec0, ra1, dec1))
    dra = r1 - r0
    # haversine: acos loses ~1e-5 relative at milliarcseconds
    h = (
        math.sin((d1 - d0) / 2) ** 2
        + math.cos(d0) * math.cos(d1) * math.sin(dra / 2) ** 2
    )
    sep = 2.0 * math.asin(min(1.0, math.sqrt(h)))
    pa = math.atan2(
        math.sin(dra) * math.cos(d1),
        math.cos(d0) * math.sin(d1)
        - math.sin(d0) * math.cos(d1) * math.cos(dra),
    )
    return math.degrees(sep) * 3.6e6, math.degrees(pa) % 360.0


def circular_median_deg(angles):
    """The median of angles [deg] unwrapped about the first finite one
    (the CCDs of one transit share a scan angle to well under a degree,
    so this only guards the 0/360 seam)."""
    a = np.asarray(angles, dtype=float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    ref = a[0]
    d = (a - ref + 180.0) % 360.0 - 180.0
    return float((ref + np.median(d)) % 360.0)


def scan_angles_by_transit(epoch_astrometry, source_id=None):
    """``{transit_id: psi [deg]}`` from a DR4 EPOCH_ASTROMETRY VOTable
    (bytes, a path, or an astropy Table): the median of each transit's
    per-CCD ``scan_pos_angle``."""
    if isinstance(epoch_astrometry, (bytes, bytearray)):
        from astropy.io.votable import parse_single_table

        t = parse_single_table(io.BytesIO(epoch_astrometry)).to_table()
    elif isinstance(epoch_astrometry, (str,)) or hasattr(
        epoch_astrometry, "__fspath__"
    ):
        from astropy.io.votable import parse_single_table

        t = parse_single_table(str(epoch_astrometry)).to_table()
    else:
        t = epoch_astrometry
    for col in ("transit_id", "scan_pos_angle"):
        if col not in t.colnames:
            raise ValueError(f"EPOCH_ASTROMETRY: no {col!r} column.")
    unit = t["scan_pos_angle"].unit
    if unit is not None and str(unit) != "deg":
        raise ValueError(f"EPOCH_ASTROMETRY: scan_pos_angle is in {unit}.")
    if source_id is not None and "source_id" in t.colnames:
        t = t[np.asarray(t["source_id"], dtype=np.int64) == int(source_id)]
    out = {}
    for r in t:
        v = np.ma.filled(
            np.ma.asarray(np.atleast_1d(r["scan_pos_angle"]), dtype=float),
            np.nan,
        )
        out[int(r["transit_id"])] = circular_median_deg(v)
    return out


def epoch_scan_angles(transit_ids, psi_by_transit):
    """The scan angle [deg] of each RV epoch (nan where the epoch
    astrometry has no such transit)."""
    return np.array(
        [psi_by_transit.get(int(t), np.nan) for t in transit_ids], dtype=float
    )
