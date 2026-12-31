"""The Roman GBTDS Commissioning Catalog (Terry et al. 2026), read remotely.

Terry et al. 2026, arXiv:2612.19240; data doi:10.5281/zenodo.24993197.

The RGES Project Infrastructure Team's catalog of the Galactic Bulge Time
Domain Survey commissioning fields: PSF photometry (Anderson's ``rst1pass``)
of every Level-2 image, eight WFI filters, AB, one row per star, released on
Zenodo (record 24993197, CC-BY-4.0).  exozippy-getroman prefers it to the
MAST pipeline catalogs wherever it covers the position: it is the catalog
the microlensing community will use, improve and understand, and in the
crowded bulge its PSF photometry has no aperture-correction step to go wrong
(for KMT-2019-BLG-0253 the MAST catalogs plus getroman's aperture correction
ran 0.07-0.17 mag brighter than it; our own Level-2 PSF photometry agreed
with it to 0.00-0.05).

**Reading one star without the 6 GB file.**  ``MATCHED_CAT.parquet`` holds
57 million stars in row groups of one million, sorted bright to faint in
F146 (then, for stars F146 did not measure, grouped by the filter their
position comes from and sorted in it).  The row groups' min/max statistics
are therefore a magnitude index.  Zenodo serves byte ranges, so a lookup
reads the parquet footer (~0.4 MB), keeps the row groups whose magnitude
range overlaps a window around a PREDICTED magnitude, reads only their
``ra``/``dec`` columns (~17 MB per group), and doubles the window until a
star lies within the match radius.  The prediction comes from the caller --
getroman uses the MAST catalog's PSF magnitude, which runs ~0.1-0.2 mag
faint against this catalog because the MAST PSF flux is the flux inside
12 pixels, not the total (Terry et al. 2026, Section 4) -- so a good guess costs one or two row groups.

Coverage is decided first, from the per-filter footprint files (~250 kB
each): a position outside every footprint never touches the big file.

The catalog has no per-star magnitude error.  The default, 0.05 mag (0.06 in
F146, below), is the paper's floor on its absolute calibration, "no better than ~0.04 mag"
and a lower limit for commissioning data (Terry et al. 2026, Section 4.1),
added in quadrature to the ~0.03 mag visit-to-visit scatter of one star in
the MAST catalogs.  We measured the scatter between this catalog and the MAST
catalogs at 16.5-20.5 AB as <~0.05 mag per star, which agrees.  F146 is
the least certain filter: it is measured with one PSF for all colors, and
its scatter against the MAST catalogs is 0.044 mag, against 0.010-0.026 in
the other seven (the paper's Table 4).  That excess, sqrt(0.044**2 -
0.02**2) ~ 0.04 mag, is added in quadrature to 0.05, so F146's default is
0.06 (``DEFAULT_ERRS``).  Saturated stars carry up to 50%
larger errors; getroman writes them as NOT USED.
"""

import io
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RECORD = 24993197
LATEST_URL = f"https://zenodo.org/api/records/{RECORD}/versions/latest"
USER_AGENT = "exozippy-getroman"
FILTERS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")
# The matched catalog's matching order, which is also the order of the row
# groups that hold the stars F146 did not measure.
MATCH_ORDER = ("F146", "F213", "F087", "F158", "F129", "F184", "F106", "F062")
MATCHED = "MATCHED_CAT.parquet"
DEFAULT_ERR = 0.05
# F146 also carries its single-PSF color term (module docstring).
DEFAULT_ERRS = {f: (0.06 if f == "F146" else DEFAULT_ERR) for f in FILTERS}
DEFAULT_MATCH_RADIUS = 0.06  # arcsec, the catalog's own matching radius
DEFAULT_WINDOW = 0.3  # mag, first half-width around the prediction
MAX_WINDOW = 1.2  # mag; beyond this the prediction is not worth trusting


def _get(url, headers=None, timeout=120, tries=6):
    """urlopen with backoff: Zenodo returns 500/504 under load."""
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    for k in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if k == tries - 1:
                raise
            time.sleep(5 * 2**k)


@dataclass
class Release:
    """One version of the Zenodo record: its id, version string and file
    URLs ({key: url})."""

    record: int
    version: str
    doi: str
    files: dict

    @classmethod
    def latest(cls):
        d = json.load(_get(LATEST_URL))
        return cls(
            record=int(d["id"]),
            version=str(d["metadata"].get("version", "unknown")),
            doi=str(d.get("doi", f"10.5281/zenodo.{d['id']}")),
            files={f["key"]: f["links"]["self"] for f in d["files"]},
        )

    def url(self, key):
        if key not in self.files:
            raise KeyError(
                f"GBTDS catalog record {self.record} (v{self.version}) has "
                f"no file {key!r}; it has {sorted(self.files)}"
            )
        return self.files[key]


# ----------------------------------------------------------------------
# Coverage
# ----------------------------------------------------------------------
def _inside(px, py, x, y):
    """Even-odd ray cast: is (x, y) inside the closed polygon (px, py)?"""
    x0, y0 = px, py
    x1, y1 = np.roll(px, -1), np.roll(py, -1)
    crosses = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return bool(np.count_nonzero(crosses & (x < xint)) % 2)


def coverage(ra, dec, release, cache_dir):
    """{filter: number of exposures whose footprint contains (ra, dec)},
    from the per-filter footprint files (cached in ``cache_dir``)."""
    cache_dir = Path(cache_dir) / f"gbtds_v{release.version}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    c = math.cos(math.radians(dec))
    for f in FILTERS:
        key = f"CAT.{f}.footprints.npz"
        path = cache_dir / key
        if not path.exists():
            if key not in release.files:
                continue
            part = path.with_suffix(".part")
            part.write_bytes(_get(release.url(key), timeout=300).read())
            part.rename(path)
        z = np.load(path, allow_pickle=False)
        n = 0
        for pra, pdec in zip(z["ra"], z["dec"]):
            # local tangent-plane offsets (arcsec) -- exposures are ~0.1 deg
            dra = ((pra - ra + 180.0) % 360.0 - 180.0) * c * 3600.0
            ddec = (pdec - dec) * 3600.0
            n += _inside(dra, ddec, 0.0, 0.0)
        out[f] = n
    return out


# ----------------------------------------------------------------------
# Remote lookup
# ----------------------------------------------------------------------
class RangeFile(io.RawIOBase):
    """A read-only file object over HTTP byte ranges, for pyarrow.  Counts
    the bytes it fetched (``fetched``) so a caller can report the cost."""

    def __init__(self, url):
        self.url, self.pos, self.fetched = url, 0, 0
        r = _get(url, headers={"Range": "bytes=0-0"})
        if r.status != 206:
            raise OSError(
                f"{url} does not serve byte ranges (HTTP {r.status})"
            )
        self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        b = _get(
            self.url,
            headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"},
            timeout=300,
        ).read()
        if len(b) != n:
            raise OSError(
                f"{self.url}: asked for {n} bytes at {self.pos}, got {len(b)}"
            )
        self.pos += n
        self.fetched += n
        return b

    def readinto(self, buf):
        b = self.read(len(buf))
        buf[: len(b)] = b
        return len(b)


@dataclass
class Star:
    """One matched catalog row."""

    id: str
    ra: float
    dec: float
    sep: float  # arcsec from the requested position
    field: str
    det: int
    mag: dict = field(default_factory=dict)  # {filter: AB mag}, measured only
    q: dict = field(default_factory=dict)
    sat: dict = field(default_factory=dict)
    cov: dict = field(default_factory=dict)  # exposures covering, every filter
    nbytes: int = 0
    row_groups: list = field(default_factory=list)


def _candidate_groups(md, names, predicted, window, done):
    """Row groups whose own sort filter's magnitude range overlaps
    predicted[filter] +/- window.  A row group holding one sort filter has
    pos_filt min == max == that filter; F146 groups are sorted in F146."""
    pi = names.index("pos_filt")
    out = []
    for g in range(md.num_row_groups):
        if g in done:
            continue
        rg = md.row_group(g)
        ps = rg.column(pi).statistics
        if ps is None or not ps.has_min_max:
            continue
        pmin, pmax = ps.min, ps.max
        if isinstance(pmin, bytes):
            pmin, pmax = pmin.decode(), pmax.decode()
        sorts = [pmin] if pmin == pmax else [pmin, pmax]
        for f in sorts:
            if f not in predicted:
                continue
            st = rg.column(names.index(f"{f}_mag")).statistics
            if st is None or not st.has_min_max:
                continue
            m = predicted[f]
            if st.max >= m - window and st.min <= m + window:
                out.append(g)
                break
    return out


def lookup(
    ra,
    dec,
    predicted,
    source,
    match_radius=DEFAULT_MATCH_RADIUS,
    window=DEFAULT_WINDOW,
    max_window=MAX_WINDOW,
):
    """The catalog star nearest (ra, dec) within ``match_radius`` arcsec,
    or None.  ``predicted``: {filter: expected AB mag} for the filter(s) the
    star is likely sorted in (F146 first).  ``source``: a URL (read by byte
    range) or a local path to MATCHED_CAT.parquet."""
    import pyarrow.parquet as pq

    if not predicted:
        raise ValueError("lookup needs at least one predicted magnitude")
    fobj = RangeFile(source) if str(source).startswith("http") else None
    pf = pq.ParquetFile(fobj if fobj is not None else source)
    md = pf.metadata
    names = [md.schema.column(i).name for i in range(md.num_columns)]
    c = math.cos(math.radians(dec))
    done = []
    while window <= max_window + 1e-9:
        for g in _candidate_groups(md, names, predicted, window, done):
            done.append(g)
            t = pf.read_row_group(g, columns=["ra", "dec"])
            r, d = t["ra"].to_numpy(), t["dec"].to_numpy()
            sep = np.hypot(((r - ra + 180) % 360 - 180) * c, d - dec) * 3600
            hit = np.flatnonzero(sep < match_radius)
            if not len(hit):
                continue
            i = int(hit[np.argmin(sep[hit])])
            cols = ["id", "ra", "dec", "field", "WFI_det"] + [
                f"{f}_{k}" for f in FILTERS for k in ("mag", "q", "sat", "cov")
            ]
            row = pf.read_row_group(g, columns=cols).slice(i, 1).to_pylist()[0]
            s = Star(
                id=row["id"],
                ra=row["ra"],
                dec=row["dec"],
                sep=float(sep[i]),
                field=str(row["field"]),
                det=int(row["WFI_det"]),
                row_groups=list(done),
            )
            for f in FILTERS:
                s.cov[f] = int(row[f"{f}_cov"])
                m = row[f"{f}_mag"]
                if m is not None and math.isfinite(m):
                    s.mag[f] = float(m)
                    s.q[f] = float(row[f"{f}_q"])
                    s.sat[f] = bool(row[f"{f}_sat"])
            s.nbytes = fobj.fetched if fobj is not None else 0
            return s
        window *= 2
    return None
