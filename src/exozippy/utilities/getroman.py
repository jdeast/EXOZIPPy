"""exozippy-getroman: Roman WFI broadband photometry of one position, written
as rows of an EXOZIPPy SED file.

    exozippy-getroman --ra 267.88258 --dec -29.56547 \\
        --sed KMT-2019-BLG-0253.sed.yaml --phot-type Source,Lens

What it does, in order:

1. **Footprint.**  One cone search of the MAST Roman mission archive (no
   login; the archive is public since the 2026-12-08 commissioning release)
   lists every WFI product touching the position.  Nothing else happens
   when there is none, so a caller (exozippy-prepplanet) can always run it.
2. **Catalogs.**  For every Level-3 skycell coadd that covers the position,
   its pipeline (romancal) Level-4 source catalog ``*_cat.parquet`` is
   downloaded once into the cache directory (~5 MB each) and kept.
3. **Match.**  In each catalog the source nearest the position -- moved
   by the proper motion, when one is given, to that coadd's mean epoch --
   is the match if it lies within ``--match-radius``.  Every catalog's
   PSF fluxes are first tied to its encircled-energy-corrected 0.8"
   aperture on isolated stars (aperture_correction: the commissioning PSF
   fits lose 0.13-0.43 mag).  Its PSF flux (nJy)
   is read with the catalog's flags, the ``is_extended`` flag, and every
   other catalog source within ``--crowd-radius``.
4. **Combine.**  Per filter, the clean matches (all flags 0, not extended,
   no catalog neighbor inside the crowding radius) are averaged with
   inverse-variance weights in FLUX; the statistical error is inflated by
   sqrt(reduced chi2) when the visits scatter more than their errors.  The
   AB magnitude is ``2.5 log10(3631 Jy / f)``.  The SED error is
   ``hypot(stat, --floor)``: the floor stands for the calibration of the
   commissioning prompt products, which STScI has not declared final.
5. **SED rows.**  One row per filter, ``name: "Roman/WFI.<filter>"``,
   ``magsys: AB`` (Roman photometry is AB; sed.md), with ``photType`` when
   ``--phot-type`` names the stars inside the PSF.  A filter whose matches
   are all flagged, extended or crowded is still written, COMMENTED OUT,
   with the reasons -- the same "list it, do not use it" rule mkticsed
   follows.  The rows go in a block delimited by ``# >>> exozippy-getroman``
   / ``# <<< exozippy-getroman`` at the end of the ``filters:`` list, which
   every run regenerates; nothing outside it is touched.

**The position must be the source's.**  The match is purely positional, so
a coordinate that is not the source's lands on another star without any
sign of trouble.  A microlensing alert coordinate is often the
survey-catalog star nearest the event, not the source.  For
OGLE-2017-BLG-1434, the OGLE alert coordinate is 0.51" from the source
(Udalski et al. 2018), so the nearest Roman star is a different star.  Pass
the source position from difference imaging or high-resolution imaging.
The ambiguity check catches only two stars inside the match radius.

**What the catalog cannot tell you.**  These are the pipeline's prompt
products: STScI says the source detection was not tuned for flight data.
In a crowded field (the Galactic bulge) the catalog is far from complete,
so a neighbor closer than the PSF (~0.1-0.2 arcsec) is part of the PSF flux
and is never in the catalog to flag.  "No catalog neighbor" is necessary,
not sufficient: for a microlensing target, check the Roman star against
the high-resolution (HST/Keck) identification before trusting a lens flux
at the 0.1-mag level.  Our own PSF photometry on the Level-2 images is the
step that removes this limit.

**The GBTDS Commissioning Catalog comes first.**  Where the star is in The
Roman GBTDS Commissioning Catalog (Terry et al. 2026; gbtds_catalog.py), its
rows replace the MAST rows (``--source auto``, the default): it is the
catalog the microlensing community will use, improve and understand, and its
PSF photometry needs no aperture correction.  The MAST catalogs are still
read first: the star they match gives the position (an alert coordinate a
few tenths of an arcsec off is fine) and the magnitude the lookup searches
near.  ``--source mast`` / ``--source gbtds`` use only one.

Every network step degrades to "could not get X (why)" in the summary, as
in exozippy-prepplanet, rather than raising.
"""

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAST_SEARCH_URL = "https://mast.stsci.edu/search/roman/api/v0.1/search"
# A generic client name: no user details go to the archive.
USER_AGENT = "exozippy-getroman"
# AB: 3631 Jy is magnitude 0; the catalogs carry nJy.
AB_ZEROPOINT_NJY = 3631.0e9
# The catalog columns read.  A catalog missing one raises naming it.
CATALOG_COLUMNS = (
    "ra",
    "dec",
    "psf_flux",
    "psf_flux_err",
    "psf_flags",
    "warning_flags",
    "image_flags",
    "is_extended",
    "psf_gof",
    "fwhm",
    "aper08_flux",
    "nn_distance",
)
# The aperture the PSF photometry is tied to (aperture_correction): the
# catalog's 0.8" circle, index 3 of its aperture_radii / ee_fractions.
APCOR_APERTURE_INDEX = 3
APCOR_APERTURE_ARCSEC = 0.8
# Isolated (no catalog neighbor within this, arcsec), unflagged point
# sources with at least APCOR_MIN_SNR set the aperture correction.
APCOR_ISOLATION = 1.5
APCOR_MIN_SNR = 50.0
FLAG_COLUMNS = ("psf_flags", "warning_flags", "image_flags")
BLOCK_BEGIN = (
    "# >>> exozippy-getroman: regenerated on every run; edit outside this "
    "block >>>"
)
BLOCK_END = "# <<< exozippy-getroman <<<"
# arcsec: a microlensing alert position is good to ~0.1-0.3" (KMT-2019-
# BLG-0253's is 0.15" from its Roman star, which the WCS ties to Gaia DR3
# to ~0.02"), so the radius is wider than a WFI pixel (0.11"); a second
# source inside it makes the match ambiguous rather than silently nearest.
DEFAULT_MATCH_RADIUS = 0.25
DEFAULT_CROWD_RADIUS = 0.4  # arcsec, ~ 2-3 PSF FWHM
# mag: the absolute calibration of the commissioning prompt products, not
# declared final by STScI.  After the aperture correction, isolated stars
# on KMT-2019-BLG-0253's skycells match VVV DR2 (AB) to F158-H -0.01/-0.04,
# F129-J -0.16/+0.02, F213-Ks +0.09/+0.15/+0.22 (each with 0.12-0.25 mag
# scatter from VVV's seeing-limited blends and the band differences), so
# the zero points are good to ~0.1 mag, not better.
DEFAULT_FLOOR = 0.10
# Image-quality gate (check_catalogs).  Each catalog's PSF magnitudes of
# the bright point sources it shares with the filter's best-seeing catalog
# must scatter by less than this (robust sd, mag).  Measured on the
# KMT-2019-BLG-0253 skycells: good visits 0.04-0.09, the unfocused
# 2026-09-15 visit 0.24-0.47 (and 0.9-1.8 mag faint).
MAX_RELATIVE_SCATTER = 0.15
QA_MATCH = 0.08  # arcsec, star-to-star between two coadds
QA_MIN_SNR = 50.0
QA_MIN_STARS = 20
# Per-star repeatability (mag) for a filter with one catalog, where it
# cannot be measured: the KMT-2019-BLG-0253 median, 0.05 / sqrt(2).
DEFAULT_REPEATABILITY = 0.035
FILTER_RE = re.compile(r"^F\d{3}$")


# ----------------------------------------------------------------------
# Archive
# ----------------------------------------------------------------------
def _post_json(url, payload, timeout=120):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def search(ra, dec, radius_arcsec=0.5, page=2000, tries=3):
    """Every Roman WFI archive row whose footprint holds (ra, dec), as a
    list of dicts (the archive's columns).  A timed-out or failed request
    is retried ``tries`` times in all, 10 s apart (the archive was slow on
    release day), then raises."""
    rows, offset = [], 0
    while True:
        res = _retry(
            tries,
            lambda: _post_json(
                MAST_SEARCH_URL,
                {
                    "target": [f"{ra} {dec}"],
                    "radius": radius_arcsec,
                    "radius_units": "arcseconds",
                    "limit": page,
                    "offset": offset,
                    "select_cols": [
                        "fileSetName",
                        "optical_element",
                        "dataset_category",
                        "productLevel",
                        "program",
                        "exposure_start_time",
                    ],
                },
            ),
        )
        rows += res["results"]
        offset += page
        if offset >= res["totalResults"] or not res["results"]:
            return rows


def _retry(tries, fn):
    for k in range(tries):
        try:
            return fn()
        except (urllib.error.URLError, TimeoutError, OSError):
            if k == tries - 1:
                raise
            time.sleep(10)


def coverage(rows):
    """{filter: number of archive rows} -- what ``search`` found, for the
    summary and the prepplanet footprint check."""
    out = {}
    for r in rows:
        f = r["optical_element"]
        out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items()))


def skycell_catalogs(rows):
    """The skycell products with a Level-4 catalog, as sorted
    [(fileSetName, filter)], imaging filters only (no grism/prism)."""
    out = set()
    for r in rows:
        if r["dataset_category"] != "skycell":
            continue
        if "4" not in str(r["productLevel"]):
            continue
        f = r["optical_element"]
        if FILTER_RE.match(str(f)):
            out.add((r["fileSetName"], f))
    return sorted(out)


def fetch_catalog(fileset, cache_dir):
    """Path of ``<fileset>_cat.parquet`` in ``cache_dir``, downloading it
    once.  astroquery's MastMissions follows the archive's signed S3
    redirect, which a hand-built request does not."""
    cache_dir = Path(cache_dir)
    dest = cache_dir / f"{fileset}_cat.parquet"
    if dest.exists():
        return dest
    from astroquery.mast import MastMissions

    cache_dir.mkdir(parents=True, exist_ok=True)
    m = MastMissions(mission="roman")
    prods = m.get_product_list(fileset)
    want = prods[[str(f) == dest.name for f in prods["filename"]]]
    if len(want) != 1:
        raise FileNotFoundError(
            f"{fileset}: the archive lists {len(want)} products named "
            f"{dest.name}"
        )
    tmp = cache_dir / "_download"
    m.download_products(want, download_dir=str(tmp), flat=True)
    got = list(tmp.rglob(dest.name))
    if len(got) != 1:
        raise FileNotFoundError(f"{fileset}: download left no {dest.name}")
    got[0].replace(dest)
    time.sleep(0.5)  # be gentle with the archive between downloads
    return dest


# ----------------------------------------------------------------------
# One catalog
# ----------------------------------------------------------------------
@dataclass
class Match:
    """One catalog's measurement of the target (or why there is none)."""

    fileset: str
    filter: str
    mjd: float
    sep: float = math.nan  # arcsec
    flux: float = math.nan  # nJy
    flux_err: float = math.nan
    psf_gof: float = math.nan
    neighbors: list = field(default_factory=list)  # [(sep arcsec, flux nJy)]
    problems: list = field(default_factory=list)
    # Why the whole catalog is unusable (check_catalogs), or "": a rejected
    # catalog never feeds a row, even a commented-out one.
    rejected: str = ""
    extended: bool = False
    apcor: float = math.nan  # mag added to the pipeline PSF flux (brighter)
    # The matched catalog source's own position (deg), which the GBTDS
    # lookup searches at: the requested position may be an alert coordinate
    # a few tenths of an arcsec off.
    star_ra: float = math.nan
    star_dec: float = math.nan

    @property
    def matched(self):
        return math.isfinite(self.sep)

    @property
    def clean(self):
        return self.matched and not self.problems


def read_catalog(path):
    """(table dict of numpy columns, {"filter", "mjd", "ee08", "romancal"})
    of one
    ``*_cat.parquet``.  The filter and the coadd's mean epoch are read from
    the file's own metadata, so a renamed file cannot lie about them."""
    import pyarrow.parquet as pq
    from astropy.time import Time

    t = pq.read_table(path)
    meta = {k.decode(): v.decode() for k, v in t.schema.metadata.items()}
    where = f"Roman catalog {path}"
    for key in (
        "roman.meta.instrument.optical_element",
        "roman.meta.coadd_info.time_mean",
        "source_catalog.ee_fractions",
        "source_catalog.aperture_radii.circle_arcsec",
    ):
        if key not in meta:
            raise KeyError(f"{where} has no {key} in its metadata")
    missing = [c for c in CATALOG_COLUMNS if c not in t.column_names]
    if missing:
        raise KeyError(f"{where} lacks column(s) {missing}")
    cols = {
        c: t.column(c).to_numpy(zero_copy_only=False) for c in CATALOG_COLUMNS
    }
    radii = _float_list(meta["source_catalog.aperture_radii.circle_arcsec"])
    ee = _float_list(meta["source_catalog.ee_fractions"])
    k = APCOR_APERTURE_INDEX
    if len(radii) != len(ee) or len(radii) <= k:
        raise ValueError(
            f"{where}: {len(radii)} aperture radii but {len(ee)} "
            "encircled-energy fractions"
        )
    if abs(radii[k] - APCOR_APERTURE_ARCSEC) > 1e-6:
        raise ValueError(
            f'{where}: aperture {k} is {radii[k]}", not the '
            f'{APCOR_APERTURE_ARCSEC}" aper08_flux the aperture correction '
            "reads"
        )
    info = {
        "filter": meta["roman.meta.instrument.optical_element"],
        "mjd": Time(meta["roman.meta.coadd_info.time_mean"], scale="utc").mjd,
        "ee08": ee[k],
        # The pipeline version goes into the SED block's header: the
        # commissioning pipeline will change, and a row must say which one
        # made it.  Absent from a future catalog, it reads "unknown".
        "romancal": meta.get(
            "roman.meta.calibration_software_version", "unknown"
        ),
    }
    return cols, info


def _float_list(text):
    """'[ 0.1  0.2 0.4]' (numpy's repr, as the catalogs store it) -> floats."""
    return [
        float(x) for x in text.strip().strip("[]").replace(",", " ").split()
    ]


def aperture_correction(cols, info):
    """``(apcor, scatter, n)``: the median of psf_mag - aperture_mag over
    the isolated, unflagged, bright point sources, the aperture magnitude
    being the 0.8" aperture flux divided by the catalog's own encircled-
    energy fraction there.

    Why: in the romancal 1.2.0 commissioning catalogs the PSF fit loses
    flux -- on KMT-2019-BLG-0253's skycells psf_flux is 0.13-0.43 mag
    FAINTER than the EE-corrected aperture (F213 ~0.2, F158 ~0.27, F146
    0.32-0.43, F106/F129 ~0.4), the same sense and size as a comparison
    with VVV.  So the PSF photometry (the right estimator in a crowded
    field) is tied to the aperture scale (the right total flux) on
    isolated stars, as in any PSF-photometry reduction.  ``apcor`` is NaN
    when fewer than QA_MIN_STARS stars qualify; the caller then rejects
    the catalog rather than using an uncorrected flux."""
    ok = _clean_points(cols, min_snr=APCOR_MIN_SNR)
    ok &= np.asarray(cols["nn_distance"]) > APCOR_ISOLATION
    ap = np.asarray(cols["aper08_flux"])
    with np.errstate(invalid="ignore"):
        ok &= np.isfinite(ap) & (ap > 0)
    n = int(ok.sum())
    if n < QA_MIN_STARS:
        return math.nan, math.nan, n
    d = -2.5 * np.log10(
        np.asarray(cols["psf_flux"])[ok] / (ap[ok] / info["ee08"])
    )
    med = float(np.median(d))
    return med, float(1.4826 * np.median(np.abs(d - med))), n


def apply_aperture_correction(cols, apcor):
    """``cols`` with psf_flux and psf_flux_err scaled by 10**(0.4 apcor)
    (a positive apcor -- PSF fainter than the aperture -- brightens)."""
    f = 10 ** (0.4 * apcor)
    out = dict(cols)
    out["psf_flux"] = np.asarray(cols["psf_flux"]) * f
    out["psf_flux_err"] = np.asarray(cols["psf_flux_err"]) * f
    return out


def propagate(ra, dec, pmra, pmdec, epoch_from, mjd_to):
    """(ra, dec) moved linearly by (pmra*, pmdec) [mas/yr; pmra includes
    cos dec] from Julian year ``epoch_from`` to ``mjd_to``."""
    dt = (2000.0 + (mjd_to - 51544.5) / 365.25) - epoch_from
    dec2 = dec + pmdec * dt / 3.6e6
    ra2 = ra + pmra * dt / 3.6e6 / math.cos(math.radians(dec))
    return ra2, dec2


def _sep_arcsec(ra1, dec1, ra2, dec2):
    """Small-angle separations, arcsec (vectorized over ra2/dec2)."""
    dra = (np.asarray(ra2) - ra1 + 180.0) % 360.0 - 180.0
    dra = dra * math.cos(math.radians(dec1))
    ddec = np.asarray(dec2) - dec1
    return 3600.0 * np.hypot(dra, ddec)


def measure(
    cols,
    info,
    fileset,
    ra,
    dec,
    pm=None,
    coord_epoch=2000.0,
    match_radius=DEFAULT_MATCH_RADIUS,
    crowd_radius=DEFAULT_CROWD_RADIUS,
):
    """The target's Match in one catalog."""
    m = Match(fileset=fileset, filter=info["filter"], mjd=info["mjd"])
    if pm is not None:
        ra, dec = propagate(ra, dec, pm[0], pm[1], coord_epoch, info["mjd"])
    sep = _sep_arcsec(ra, dec, cols["ra"], cols["dec"])
    if sep.size == 0 or np.nanmin(sep) > match_radius:
        m.problems.append(f'no source within {match_radius}"')
        return m
    i = int(np.nanargmin(sep))
    inside = int(np.count_nonzero(sep <= match_radius))
    if inside > 1:
        m.problems.append(
            f'ambiguous: {inside} sources within {match_radius}"'
        )
    m.sep = float(sep[i])
    m.star_ra, m.star_dec = float(cols["ra"][i]), float(cols["dec"][i])
    m.flux = float(cols["psf_flux"][i])
    m.flux_err = float(cols["psf_flux_err"][i])
    m.psf_gof = float(cols["psf_gof"][i])
    for c in FLAG_COLUMNS:
        if int(cols[c][i]) != 0:
            m.problems.append(f"{c}={int(cols[c][i])}")
    # Reported, not a problem: in the bulge the pipeline's extendedness
    # flips visit to visit on the same star (KMT-2019-BLG-0253: 8 of 10
    # good F146 coadds), and a close companion inside the PSF -- the very
    # blend a lens-flux analysis is about -- is one way to set it.
    m.extended = bool(cols["is_extended"][i])
    if not (math.isfinite(m.flux) and math.isfinite(m.flux_err)):
        m.problems.append("no PSF flux")
    elif m.flux <= 0 or m.flux_err <= 0:
        m.problems.append(f"PSF flux {m.flux:.4g} +/- {m.flux_err:.4g} nJy")
    # Crowding is about the MATCHED star's surroundings, not the requested
    # position's: measured from the star.
    around = _sep_arcsec(
        float(cols["ra"][i]), float(cols["dec"][i]), cols["ra"], cols["dec"]
    )
    near = np.flatnonzero(around <= crowd_radius)
    m.neighbors = sorted(
        (float(around[j]), float(cols["psf_flux"][j])) for j in near if j != i
    )
    if m.neighbors:
        m.problems.append(
            f'{len(m.neighbors)} catalog neighbor(s) within {crowd_radius}" '
            f'(nearest {m.neighbors[0][0]:.2f}")'
        )
    return m


def _clean_points(cols, min_snr=None):
    """Mask of the bright, unflagged point sources used to compare coadds
    (and, with ``min_snr``, to set the aperture correction)."""
    min_snr = QA_MIN_SNR if min_snr is None else min_snr
    ok = ~np.asarray(cols["is_extended"], dtype=bool)
    for c in FLAG_COLUMNS:
        ok &= np.asarray(cols[c]) == 0
    f, e = np.asarray(cols["psf_flux"]), np.asarray(cols["psf_flux_err"])
    with np.errstate(invalid="ignore", divide="ignore"):
        ok &= (f > 0) & (e > 0) & (f / e >= min_snr)
    return ok


def check_catalogs(catalogs):
    """{fileset: (verdict, offset, scatter, n)} for ``catalogs``, a list of
    (fileset, cols, info).  Per filter, the catalog whose clean point
    sources have the smallest median FWHM is the reference; every other
    catalog's PSF magnitudes of the stars it shares with it give a median
    offset and a robust scatter.  ``verdict`` is "" (fine), or why the
    catalog is unusable: a scatter above MAX_RELATIVE_SCATTER (an
    out-of-focus or otherwise broken coadd) or too few shared stars to
    tell.  A filter with ONE catalog cannot be checked; its verdict says
    so only through ``n = 0`` and it is not rejected."""
    from astropy.coordinates import SkyCoord

    out = {}
    by = {}
    for fs, cols, info in catalogs:
        by.setdefault(info["filter"], []).append((fs, cols))
    for f, group in by.items():
        prepared = []
        for fs, cols in group:
            ok = _clean_points(cols)
            fw = np.asarray(cols["fwhm"])[ok]
            fw = fw[np.isfinite(fw)]
            prepared.append(
                (
                    float(np.median(fw)) if fw.size else math.inf,
                    -int(ok.sum()),
                    fs,
                    cols,
                    ok,
                )
            )
        prepared.sort(key=lambda t: (t[0], t[1], t[2]))
        _, _, ref_fs, ref, ref_ok = prepared[0]
        out[ref_fs] = (
            "",
            0.0,
            0.0,
            int(ref_ok.sum()) if len(group) > 1 else 0,
        )
        if len(group) == 1:
            continue
        rc = SkyCoord(ref["ra"][ref_ok], ref["dec"][ref_ok], unit="deg")
        rm = -2.5 * np.log10(np.asarray(ref["psf_flux"])[ref_ok])
        for _, _, fs, cols, ok in prepared[1:]:
            if not ok.any():
                out[fs] = ("no clean point sources", math.nan, math.nan, 0)
                continue
            c = SkyCoord(cols["ra"][ok], cols["dec"][ok], unit="deg")
            idx, d, _ = c.match_to_catalog_sky(rc)
            hit = d.arcsec < QA_MATCH
            n = int(hit.sum())
            if n < QA_MIN_STARS:
                out[fs] = (
                    f"only {n} star(s) shared with the reference coadd "
                    f"{ref_fs}",
                    math.nan,
                    math.nan,
                    n,
                )
                continue
            dm = (
                -2.5 * np.log10(np.asarray(cols["psf_flux"])[ok][hit])
                - rm[idx[hit]]
            )
            med = float(np.median(dm))
            sd = float(1.4826 * np.median(np.abs(dm - med)))
            verdict = (
                f"image quality: {n} shared stars scatter {sd:.2f} mag "
                f"(offset {med:+.2f}) against {ref_fs}"
                if sd > MAX_RELATIVE_SCATTER
                else ""
            )
            out[fs] = (verdict, med, sd, n)
    return out


# ----------------------------------------------------------------------
# Per filter
# ----------------------------------------------------------------------
@dataclass
class Row:
    """One SED row: a filter's combined magnitude and whether it is live."""

    filter: str
    mag: float
    err: float
    stat: float
    n_used: int
    n_matched: int
    n_catalogs: int
    chi2_red: float
    zp_sys: float  # rms of the visits' zero points about their mean, mag
    n_extended: int
    mjd_min: float
    mjd_max: float
    live: bool
    reasons: list

    @property
    def svo(self):
        return f"Roman/WFI.{self.filter}"


def flux_to_ab(flux_njy):
    return 2.5 * math.log10(AB_ZEROPOINT_NJY / flux_njy)


def combine(matches, quality=None, floor=DEFAULT_FLOOR):
    """{filter: Row} from every Match.

    Each visit is first put on its filter's reference zero point
    (``quality[fileset]``'s offset from check_catalogs) and given the
    measured per-star repeatability (the filter's median coadd-to-coadd
    scatter / sqrt(2)) in quadrature with the pipeline's PSF-flux error,
    which alone is 10-100x too small.  The visits are averaged in flux with
    inverse-variance weights and the statistical error is inflated by
    sqrt(reduced chi2) when they scatter more than that.  The rms of the
    visits' zero points about their mean is carried as a systematic:
    ``err = hypot(stat, zp_sys, floor)``.  A filter with no usable match
    gets no row (the caller reports why)."""
    quality = quality or {}
    by = {}
    for m in matches:
        by.setdefault(m.filter, []).append(m)
    rows = {}
    for f, ms in sorted(by.items()):
        matched = [m for m in ms if m.matched]
        # A match with no finite, positive PSF flux carries a problem
        # (measure) and no number: it can explain a row, never feed one.
        usable = [
            m
            for m in matched
            if not m.rejected
            and math.isfinite(m.flux)
            and math.isfinite(m.flux_err)
            and m.flux > 0
            and m.flux_err > 0
        ]
        clean = [m for m in usable if m.clean]
        use = clean or usable
        if not use:
            continue
        sds = [
            quality[m.fileset][2]
            for m in ms
            if m.fileset in quality
            and not m.rejected
            and quality[m.fileset][3] > 0
            and quality[m.fileset][2] > 0
        ]
        repeat = (
            float(np.median(sds)) / math.sqrt(2)
            if sds
            else DEFAULT_REPEATABILITY
        )
        zps = np.array(
            [
                quality[m.fileset][1] if m.fileset in quality else 0.0
                for m in use
            ]
        )
        mags = np.array([flux_to_ab(m.flux) for m in use]) - zps
        merr = np.hypot(
            [2.5 / math.log(10) * m.flux_err / m.flux for m in use], repeat
        )
        fl = 10 ** (-0.4 * mags)
        er = fl * merr * math.log(10) / 2.5
        w = 1.0 / er**2
        mean = float(np.sum(w * fl) / np.sum(w))
        sig = float(1.0 / math.sqrt(np.sum(w)))
        chi2_red = (
            float(np.sum(w * (fl - mean) ** 2) / (len(use) - 1))
            if len(use) > 1
            else math.nan
        )
        if len(use) > 1 and chi2_red > 1:
            sig *= math.sqrt(chi2_red)
        stat = 2.5 / math.log(10) * sig / mean
        zp_sys = float(np.sqrt(np.mean((zps - zps.mean()) ** 2)))
        reasons = []
        if not clean:
            seen = []
            for m in use:
                for p in m.problems:
                    key = re.sub(r" \(nearest .*\)$", "", p)
                    if key not in seen:
                        seen.append(key)
            reasons = seen
        mjds = [m.mjd for m in use]
        rows[f] = Row(
            filter=f,
            mag=2.5 * math.log10(1.0 / mean),
            err=float(np.sqrt(stat**2 + zp_sys**2 + floor**2)),
            stat=stat,
            n_used=len(use),
            n_matched=len(matched),
            n_catalogs=len(ms),
            chi2_red=chi2_red,
            zp_sys=zp_sys,
            n_extended=sum(m.extended for m in use),
            mjd_min=min(mjds),
            mjd_max=max(mjds),
            live=bool(clean),
            reasons=reasons,
        )
    return rows


# ----------------------------------------------------------------------
# SED file
# ----------------------------------------------------------------------
def _decimal_year(mjd):
    return 2000.0 + (mjd - 51544.5) / 365.25


def sed_block(
    rows, phot_type=None, indent="  ", floor=DEFAULT_FLOOR, note=None
):
    """The block's lines (markers excluded) for ``rows`` ({filter: Row})."""
    lines = [
        f"{indent}# Roman WFI, MAST pipeline (romancal) Level-4 skycell "
        "catalogs, PSF flux tied to",
        f'{indent}# the EE-corrected 0.8" aperture on isolated stars '
        "(aperture correction),",
        f"{indent}# written by exozippy-getroman.  Each visit on its filter's "
        "reference zero point;",
        f"{indent}# err = hypot(stat, zp_sys, {floor}): zp_sys = rms of the "
        "visits' zero points,",
        f"{indent}# {floor} = calibration floor (commissioning, not declared "
        "final).",
        f"{indent}# Prompt commissioning products: an unresolved neighbor "
        "inside the PSF is",
        f"{indent}# not flagged; check against high-resolution imaging "
        "before trusting a",
        f"{indent}# lens flux at the 0.1-mag level.",
    ]
    if note:
        lines.append(f"{indent}# {note}")
    for r in rows.values():
        y0, y1 = _decimal_year(r.mjd_min), _decimal_year(r.mjd_max)
        epoch = f"{y0:.3f}" if abs(y1 - y0) < 5e-4 else f"{y0:.3f}-{y1:.3f}"
        chi = "" if math.isnan(r.chi2_red) else f", chi2_red {r.chi2_red:.2f}"
        desc = (
            f"{r.n_used} of {r.n_catalogs} catalog(s), epoch {epoch}, "
            f"stat {r.stat:.3f}, zp_sys {r.zp_sys:.3f}{chi}"
            + (f", flagged extended in {r.n_extended}" if r.n_extended else "")
        )
        body = [
            f'- name: "{r.svo}"',
            f"  mag: {r.mag:.4f}",
            f"  err: {r.err:.4f}",
            "  magsys: AB",
        ]
        if phot_type:
            body += ["  photType:", f"    pos: [{', '.join(phot_type)}]"]
        if r.live:
            lines.append(f"{indent}# {desc}")
            lines += [f"{indent}{b}" for b in body]
        else:
            lines.append(
                f"{indent}# NOT USED ({'; '.join(r.reasons)}): {desc}"
            )
            lines += [f"{indent}# {b}" for b in body]
    return lines


def split_block(text):
    """(text without the getroman block, the block's lines)."""
    lines = text.splitlines()
    if BLOCK_BEGIN not in lines:
        return text, []
    i = lines.index(BLOCK_BEGIN)
    if BLOCK_END not in lines[i:]:
        raise ValueError(
            "the exozippy-getroman block has a begin marker but no end "
            f"marker; fix the file by hand ({BLOCK_BEGIN!r} / {BLOCK_END!r})."
        )
    j = lines.index(BLOCK_END, i)
    outside = lines[:i] + lines[j + 1 :]
    while outside and outside[-1] == "":
        outside.pop()
    return "\n".join(outside) + ("\n" if outside else ""), lines[i + 1 : j]


def _list_indent(text):
    """The indentation of the ``filters:`` list's items in ``text``, so the
    block's items join the same YAML sequence.  Two spaces when the list is
    empty."""
    lines = text.splitlines()
    try:
        k = next(
            i for i, ln in enumerate(lines) if re.match(r"^filters\s*:", ln)
        )
    except StopIteration:
        raise ValueError("the SED file has no top-level 'filters:' key")
    for ln in lines[k + 1 :]:
        m = re.match(r"^(\s*)- ", ln)
        if m:
            return m.group(1)
        if re.match(r"^\S", ln) and not ln.startswith("#"):
            break
    return "  "


def write_sed(
    path, rows, phot_type=None, floor=DEFAULT_FLOOR, note=None, block_fn=None
):
    """Replace (or append) the getroman block of the SED file ``path``.

    The block goes at the END of the file, so it extends the ``filters:``
    list only when that list is the file's last top-level key; the result
    is parsed and the call raises, leaving the file untouched, unless every
    live row landed in ``filters``.  A missing file is created with the
    default model.  ``block_fn(indent)``, when given, builds the block's
    lines instead of sed_block (the GBTDS-catalog rows); ``rows`` is then
    only checked for where its live rows landed."""
    import yaml

    path = Path(path)
    text = path.read_text() if path.exists() else "model: NextGen\nfilters:\n"
    outside, _ = split_block(text)
    before = yaml.safe_load(outside) or {}
    n_before = len(before.get("filters") or [])
    indent = _list_indent(outside)
    block = (
        block_fn(indent)
        if block_fn is not None
        else sed_block(rows, phot_type, indent=indent, floor=floor, note=note)
    )
    new = outside + "\n".join([BLOCK_BEGIN] + block + [BLOCK_END]) + "\n"
    try:
        after = yaml.safe_load(new) or {}
    except yaml.YAMLError:
        after = {}
    n_live = sum(r.live for r in rows.values())
    got = after.get("filters") or []
    if len(got) != n_before + n_live or any(
        g.get("name") != r.svo
        for g, r in zip(got[n_before:], [r for r in rows.values() if r.live])
    ):
        raise ValueError(
            f"{path}: the Roman rows would not land in its 'filters:' list "
            "(is 'filters:' the last top-level key?); move it last, or add "
            "the rows by hand from this run's printout."
        )
    path.write_text(new)
    return path


# ----------------------------------------------------------------------
# The GBTDS Commissioning Catalog (gbtds_catalog.py)
# ----------------------------------------------------------------------
# The MAST PSF magnitude runs ~0.1-0.2 mag FAINT against the GBTDS catalog
# (its PSF flux deficit); the prediction subtracts the middle of that.
GBTDS_PREDICT_OFFSET = 0.15
# arcsec: the GBTDS star within this of the MAST-matched star's position is
# the same star (skycell-coadd vs per-image astrometry, both Gaia-tied).
GBTDS_ANCHOR_RADIUS = 0.1


@dataclass
class GbtdsRow:
    """One SED row from the GBTDS catalog."""

    filter: str
    mag: float
    err: float
    q: float
    live: bool
    reasons: list

    @property
    def svo(self):
        return f"Roman/WFI.{self.filter}"


def gbtds_predictions(matches, mag_guess=None):
    """{filter: predicted GBTDS AB mag} for the lookup.  The user's
    ``mag_guess`` ({filter: mag}) wins; otherwise each filter's median
    pipeline PSF magnitude over its matched catalogs -- the aperture
    correction undone, rejected catalogs included (a prediction only needs
    to be within a few tenths) -- brightened by GBTDS_PREDICT_OFFSET."""
    if mag_guess:
        return dict(mag_guess)
    raw = {}
    for m in matches:
        if not m.matched or not (m.flux > 0):
            continue
        mag = flux_to_ab(m.flux)
        if math.isfinite(m.apcor):
            mag += m.apcor  # the correction made the flux brighter
        raw.setdefault(m.filter, []).append(mag)
    return {
        f: float(np.median(v)) - GBTDS_PREDICT_OFFSET for f, v in raw.items()
    }


def gbtds_rows(star, err=None):
    """{filter: GbtdsRow} for every filter the catalog measured the star in.
    A saturated measurement is written commented out.  ``err``: one error
    for every row; None takes the per-filter ``DEFAULT_ERRS``."""
    from . import gbtds_catalog as gb

    out = {}
    for f in gb.FILTERS:
        if f not in star.mag:
            continue
        reasons = ["saturated"] if star.sat[f] else []
        out[f] = GbtdsRow(
            filter=f,
            mag=star.mag[f],
            err=gb.DEFAULT_ERRS[f] if err is None else err,
            q=star.q[f],
            live=not reasons,
            reasons=reasons,
        )
    return out


def _req_sep(star, requested):
    if requested is None:
        return star.sep
    return float(_sep_arcsec(requested[0], requested[1], star.ra, star.dec))


def gbtds_block(
    rows, star, release, phot_type=None, indent="  ", err=None, requested=None
):
    """The block's lines for GBTDS-catalog rows.  ``requested``: the
    (ra, dec) the user gave, whose distance to the star is reported."""
    from . import gbtds_catalog as gb

    lines = [
        f"{indent}# Roman WFI, The Roman GBTDS Commissioning Catalog (Terry et "
        "al. 2026, arXiv:2612.19240),",
        f"{indent}# doi:{release.doi} v{release.version}: rst1pass PSF "
        "photometry of the",
        f"{indent}# Level-2 images, AB, written by exozippy-getroman.  Star "
        f"{star.id},",
        f'{indent}# {_req_sep(star, requested):.3f}" from the requested '
        f"position (field {star.field}, WFI{star.det:02d}).",
        *(
            [
                f"{indent}# err = {err} in every filter (--gbtds-err); the "
                "catalog gives none."
            ]
            if err is not None
            else [
                f"{indent}# err: the catalog gives none.  {gb.DEFAULT_ERR} is "
                "its ~0.04 mag calibration",
                f"{indent}# floor (Terry et al. Section 4.1) with a star's "
                "~0.03 mag scatter between",
                f"{indent}# visits; F146 {gb.DEFAULT_ERRS['F146']}, for its "
                "one-PSF color term (Table 4).",
            ]
        ),
        f"{indent}# An unresolved neighbor inside the",
        f"{indent}# PSF is part of the star: check against high-resolution "
        "imaging.",
    ]
    unseen = [
        f for f in gb.FILTERS if f not in star.mag and star.cov.get(f, 0) > 0
    ]
    if unseen:
        lines.append(
            f"{indent}# Observed but not measured in: {', '.join(unseen)}."
        )
    for r in rows.values():
        body = [
            f'- name: "{r.svo}"',
            f"  mag: {r.mag:.4f}",
            f"  err: {r.err:.4f}",
            "  magsys: AB",
        ]
        if phot_type:
            body += ["  photType:", f"    pos: [{', '.join(phot_type)}]"]
        desc = f"{r.filter}: fit quality q {r.q:.3f}"
        if r.live:
            lines.append(f"{indent}# {desc}")
            lines += [f"{indent}{b}" for b in body]
        else:
            lines.append(
                f"{indent}# NOT USED ({'; '.join(r.reasons)}): {desc}"
            )
            lines += [f"{indent}# {b}" for b in body]
    return lines


def _gbtds(ra, dec, predicted, cache_dir, err, match_radius, source, report):
    """(star, release, rows) from the GBTDS catalog, or None when it does not
    cover the position or has no star there.  Misses go to ``report``."""
    from . import gbtds_catalog as gb

    try:
        release = gb.Release.latest()
        cov = gb.coverage(ra, dec, release, cache_dir)
    except Exception as e:
        report.miss(f"the GBTDS commissioning catalog record ({_why(e)})")
        return None
    if not any(cov.values()):
        report.ok(
            "GBTDS commissioning catalog: the position is outside its "
            "fields; using the MAST catalogs"
        )
        return None
    if not predicted:
        report.miss(
            "GBTDS catalog lookup: no magnitude to search near (no MAST "
            "detection); give --mag-guess"
        )
        return None
    try:
        star = gb.lookup(
            ra,
            dec,
            predicted,
            source or release.url(gb.MATCHED),
            match_radius=match_radius,
        )
    except Exception as e:
        report.miss(f"GBTDS catalog lookup ({_why(e)})")
        return None
    if star is None:
        report.miss(
            f'GBTDS catalog: no star within {match_radius}" at magnitudes '
            f"near {', '.join(f'{f} {m:.2f}' for f, m in predicted.items())}"
        )
        return None
    report.ok(
        f"GBTDS catalog v{release.version}: star {star.id} "
        f'({star.sep:.3f}" from the search position), '
        f"{len(star.mag)} filter(s)"
        + (f", read {star.nbytes / 1e6:.0f} MB" if star.nbytes else "")
    )
    return star, release, gbtds_rows(star, err)


def gbtds_anchor(matches):
    """(ra, dec) where the GBTDS lookup searches: the median position of
    the star the MAST catalogs matched (catalogs that passed the
    image-quality check only), or None when none did.  Both catalogs are
    tied to Gaia on the same images, so the star is found within
    GBTDS_ANCHOR_RADIUS of it even when the requested position is a few
    tenths of an arcsec off."""
    good = [m for m in matches if m.matched and not m.rejected and m.flux > 0]
    if not good:
        return None
    return (
        float(np.median([m.star_ra for m in good])),
        float(np.median([m.star_dec for m in good])),
    )


def _write_gbtds(
    out,
    ra,
    dec,
    sed,
    phot_type,
    cache_dir,
    mag_guess,
    gbtds_err,
    gbtds_match_radius,
    gbtds_file,
    report,
    match_radius=DEFAULT_MATCH_RADIUS,
):
    """The GBTDS-catalog step of getroman: look the star up and (with
    ``sed``) write its rows.  True when the catalog had the star."""
    if cache_dir is None:
        cache_dir = (Path(sed).parent if sed else Path(".")) / "roman"
    at = gbtds_anchor(out["matches"])
    if at is not None:
        lra, ldec = at
        radius = gbtds_match_radius
    else:
        lra, ldec = ra, dec
        radius = match_radius
    hit = _gbtds(
        lra,
        ldec,
        gbtds_predictions(out["matches"], mag_guess),
        cache_dir,
        gbtds_err,
        radius,
        gbtds_file,
        report,
    )
    if hit is None:
        return False
    star, release, grows = hit
    out["gbtds"] = star
    out["rows"] = grows
    for r in grows.values():
        msg = f"Roman {r.filter} (GBTDS) = {r.mag:.3f} +/- {r.err:.3f} AB"
        (report.ok if r.live else report.miss)(
            msg if r.live else f"{msg}, NOT USED: {'; '.join(r.reasons)}"
        )
    if sed is not None and grows:
        try:
            out["sed"] = write_sed(
                sed,
                grows,
                block_fn=lambda indent: gbtds_block(
                    grows,
                    star,
                    release,
                    phot_type,
                    indent,
                    gbtds_err,
                    requested=(ra, dec),
                ),
            )
            report.ok(
                f"{sum(r.live for r in grows.values())} live Roman row(s) "
                f"(GBTDS catalog) in {Path(sed).name}"
            )
        except Exception as e:
            report.miss(f"Roman rows in {sed} ({_why(e)})")
    return True


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def getroman(
    ra,
    dec,
    sed=None,
    phot_type=None,
    pm=None,
    coord_epoch=2000.0,
    match_radius=DEFAULT_MATCH_RADIUS,
    crowd_radius=DEFAULT_CROWD_RADIUS,
    floor=DEFAULT_FLOOR,
    cache_dir=None,
    report=None,
    source="auto",
    mag_guess=None,
    gbtds_err=None,
    gbtds_match_radius=None,
    gbtds_file=None,
):
    """Search, fetch, match, combine and (with ``sed``) write.  Returns
    ``{"coverage", "rows", "mast_rows", "matches", "gbtds", "sed"}``;
    ``report`` (an object with ``ok(msg)`` / ``miss(msg)``, e.g.
    prepplanet's Report) collects what was got and what was not.

    ``source``: "auto" (default) writes the GBTDS Commissioning Catalog's
    rows where it has the star and the MAST rows elsewhere; "gbtds" writes
    only the former, "mast" only the latter.  The MAST catalogs are always
    read: they predict the magnitude the GBTDS lookup searches near
    (``mag_guess``, {filter: AB mag}, overrides).  ``gbtds_file``: a local
    copy of MATCHED_CAT.parquet to read instead of Zenodo."""
    from . import gbtds_catalog as gb

    if source not in ("auto", "gbtds", "mast"):
        raise ValueError(
            f"source must be 'auto', 'gbtds' or 'mast', not {source!r}"
        )
    if gbtds_match_radius is None:
        gbtds_match_radius = GBTDS_ANCHOR_RADIUS
    report = report or _PrintReport()
    out = {
        "coverage": {},
        "rows": {},
        "mast_rows": {},
        "matches": [],
        "quality": {},
        "gbtds": None,
        "sed": None,
    }
    try:
        found = search(ra, dec)
    except Exception as e:
        report.miss(f"the MAST Roman archive search ({_why(e)})")
        found = None
    if found is not None:
        out["coverage"] = coverage(found)
        if not found:
            report.ok(
                f"Roman footprint: ({ra:.5f}, {dec:.5f}) is not covered by "
                "the MAST catalogs"
            )
    if not found:
        # The GBTDS catalog is built from the same images, so a position
        # MAST does not cover is not in it either; only a FAILED search
        # (found is None) with the user's magnitude guess is worth a try.
        if source != "mast" and found is None and mag_guess:
            _write_gbtds(
                out,
                ra,
                dec,
                sed,
                phot_type,
                cache_dir,
                mag_guess,
                gbtds_err,
                gbtds_match_radius,
                gbtds_file,
                report,
                match_radius=match_radius,
            )
        return out
    cats = skycell_catalogs(found)
    report.ok(
        "Roman footprint: "
        + ", ".join(f"{f} x{n}" for f, n in out["coverage"].items())
        + f" ({len(cats)} skycell catalog(s))"
    )
    if cache_dir is None:
        cache_dir = (Path(sed).parent if sed else Path(".")) / "roman"
    loaded = []
    for fileset, f in cats:
        try:
            cols, info = read_catalog(fetch_catalog(fileset, cache_dir))
        except Exception as e:
            report.miss(f"Roman catalog {fileset} ({_why(e)})")
            continue
        apcor, ap_sd, ap_n = aperture_correction(cols, info)
        info["apcor"] = (apcor, ap_sd, ap_n)
        if math.isfinite(apcor):
            cols = apply_aperture_correction(cols, apcor)
        loaded.append((fileset, cols, info))
    quality = check_catalogs(
        [x for x in loaded if math.isfinite(x[2]["apcor"][0])]
    )
    n_bad = 0
    for fileset, cols, info in loaded:
        m = measure(
            cols,
            info,
            fileset,
            ra,
            dec,
            pm=pm,
            coord_epoch=coord_epoch,
            match_radius=match_radius,
            crowd_radius=crowd_radius,
        )
        apcor, _, ap_n = info["apcor"]
        m.rejected = (
            quality[fileset][0]
            if math.isfinite(apcor)
            else f"no aperture correction (only {ap_n} isolated bright "
            "star(s))"
        )
        m.apcor = apcor
        n_bad += bool(m.rejected)
        out["matches"].append(m)
    out["quality"] = quality
    if n_bad:
        report.miss(
            f"{n_bad} of {len(loaded)} Roman catalog(s) failed the "
            "image-quality check (see the matches' 'rejected')"
        )
    rows = combine(out["matches"], quality=quality, floor=floor)
    out["mast_rows"] = rows
    for f in sorted({m.filter for m in out["matches"]} - set(rows)):
        ms = [m for m in out["matches"] if m.filter == f]
        why = (
            "every catalog failed the image-quality check"
            if all(m.rejected for m in ms)
            else f'no usable PSF flux within {match_radius}" in any '
            "catalog that passed the image-quality check"
        )
        report.miss(f"Roman {f} (MAST): {why}")
    for r in rows.values():
        msg = (
            f"Roman {r.filter} (MAST) = {r.mag:.3f} +/- {r.err:.3f} AB "
            f"({r.n_used}/{r.n_catalogs} catalogs)"
        )
        (report.ok if r.live else report.miss)(
            msg if r.live else f"{msg}, NOT USED: {'; '.join(r.reasons)}"
        )
    if source != "mast" and _write_gbtds(
        out,
        ra,
        dec,
        sed,
        phot_type,
        cache_dir,
        mag_guess,
        gbtds_err,
        gbtds_match_radius,
        gbtds_file,
        report,
        match_radius=match_radius,
    ):
        return out
    if source == "gbtds":
        return out
    out["rows"] = rows
    if sed is not None and rows:
        versions = sorted({info["romancal"] for _, _, info in loaded})
        try:
            out["sed"] = write_sed(
                sed,
                rows,
                phot_type=phot_type,
                floor=floor,
                note=f"Catalogs made by romancal {', '.join(versions)}; "
                "rerun when MAST reprocesses.",
            )
            report.ok(
                f"{sum(r.live for r in rows.values())} live Roman row(s) "
                f"in {Path(sed).name}"
            )
        except Exception as e:
            report.miss(f"Roman rows in {sed} ({_why(e)})")
    return out


class _PrintReport:
    def ok(self, msg):
        print(f"  got: {msg}", flush=True)

    def miss(self, msg):
        print(f"  could not get: {msg}", flush=True)


def _why(e):
    s = str(e).splitlines()[0][:200] if str(e) else ""
    if isinstance(e, urllib.error.HTTPError):
        s = f"HTTP {e.code}"
    return f"{type(e).__name__}: {s}"


def build_parser():
    p = argparse.ArgumentParser(
        prog="exozippy-getroman",
        description=(
            "Roman WFI photometry of one position from the MAST pipeline "
            "catalogs, written as rows of an EXOZIPPy SED file."
        ),
    )
    p.add_argument("--ra", type=float, help="RA, degrees (ICRS)")
    p.add_argument("--dec", type=float, help="Dec, degrees (ICRS)")
    p.add_argument(
        "--target",
        help="a name to resolve (Sesame) instead of --ra/--dec",
    )
    p.add_argument(
        "--sed",
        help="the SED file to write the rows into (created if absent); "
        "without it the rows are only printed",
    )
    p.add_argument(
        "--phot-type",
        help="comma-separated stars inside the Roman PSF, written as each "
        "row's photType pos (e.g. Source,Lens); omit for every star",
    )
    p.add_argument(
        "--pmra", type=float, help="proper motion, mas/yr (with cos dec)"
    )
    p.add_argument("--pmdec", type=float, help="proper motion, mas/yr")
    p.add_argument(
        "--coord-epoch",
        type=float,
        default=2000.0,
        help="Julian year of --ra/--dec when a proper motion is given "
        "(default 2000.0; Gaia DR3 is 2016.0)",
    )
    p.add_argument(
        "--match-radius",
        type=float,
        default=DEFAULT_MATCH_RADIUS,
        help=f"arcsec (default {DEFAULT_MATCH_RADIUS})",
    )
    p.add_argument(
        "--crowd-radius",
        type=float,
        default=DEFAULT_CROWD_RADIUS,
        help="a catalog neighbor inside this many arcsec makes a match "
        f"crowded (default {DEFAULT_CROWD_RADIUS})",
    )
    p.add_argument(
        "--floor",
        type=float,
        default=DEFAULT_FLOOR,
        help=f"calibration error floor, mag (default {DEFAULT_FLOOR})",
    )
    p.add_argument(
        "--cache-dir",
        help="where the catalogs are kept (default: roman/ beside the SED "
        "file, else ./roman)",
    )
    p.add_argument(
        "--source",
        choices=("auto", "gbtds", "mast"),
        default="auto",
        help="auto (default): the GBTDS Commissioning Catalog (Terry et al. "
        "2026) where it has the star, else the MAST pipeline catalogs; "
        "gbtds / mast: only that one",
    )
    p.add_argument(
        "--mag-guess",
        help="the star's expected AB magnitude(s) for the GBTDS lookup, "
        "e.g. F146=17.7 or F146=17.7,F158=17.5 (default: from the MAST "
        "catalogs)",
    )
    p.add_argument(
        "--gbtds-err",
        type=float,
        default=None,
        help="one error for every GBTDS-catalog row, mag (default 0.05, "
        "F146 0.06)",
    )
    p.add_argument(
        "--gbtds-file",
        help="a local copy of the GBTDS MATCHED_CAT.parquet, read instead "
        "of Zenodo",
    )
    return p


def _parse_mag_guess(text):
    """'F146=17.7,F158=17.5' -> {'F146': 17.7, 'F158': 17.5}.  Filter names
    are case-sensitive (F146, not f146)."""
    from . import gbtds_catalog as gb

    out = {}
    for item in (x.strip() for x in text.split(",")):
        if not item:
            continue
        f, eq, m = item.partition("=")
        f = f.strip()
        if not eq or f not in gb.FILTERS:
            raise SystemExit(
                f"--mag-guess: {item!r} is not <filter>=<mag> with a filter "
                f"in {', '.join(gb.FILTERS)}"
            )
        try:
            out[f] = float(m)
        except ValueError:
            raise SystemExit(f"--mag-guess: {m!r} is not a magnitude")
    return out


def run(args):
    if args.target:
        if args.ra is not None or args.dec is not None:
            raise SystemExit("give --target or --ra/--dec, not both")
        from astropy.coordinates import SkyCoord

        c = SkyCoord.from_name(args.target)
        ra, dec = float(c.ra.deg), float(c.dec.deg)
    elif args.ra is None or args.dec is None:
        raise SystemExit("give --ra and --dec, or --target")
    else:
        ra, dec = args.ra, args.dec
    if (args.pmra is None) != (args.pmdec is None):
        raise SystemExit("give both --pmra and --pmdec, or neither")
    pm = None if args.pmra is None else (args.pmra, args.pmdec)
    phot = (
        [s.strip() for s in args.phot_type.split(",") if s.strip()]
        if args.phot_type
        else None
    )
    return getroman(
        ra,
        dec,
        sed=args.sed,
        phot_type=phot,
        pm=pm,
        coord_epoch=args.coord_epoch,
        match_radius=args.match_radius,
        crowd_radius=args.crowd_radius,
        floor=args.floor,
        cache_dir=args.cache_dir,
        source=args.source,
        mag_guess=_parse_mag_guess(args.mag_guess) if args.mag_guess else None,
        gbtds_err=args.gbtds_err,
        gbtds_file=args.gbtds_file,
    )


def main(argv=None):
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
