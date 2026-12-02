"""exozippy-prepplanet: collect every public input and starting value for a
named planetary system, in one directory.

    exozippy-prepplanet TOI-585 -p ~/modeling/toi585

What it does, in order (each step says what it got and what it could not):

1. **Names.**  One SIMBAD query resolves the name to its TIC ID and Gaia DR3
   source_id (``--tic`` / ``--source-id`` override either); the DR3 id is
   mapped to its DR4 counterpart through ``gaiadr4.dr3_neighbourhood``.
2. **SED and stellar priors** (exozippy-mkticsed): ``<name>.sed.yaml`` and
   ``<name>.params.yaml``.  Run only for a file that does not exist yet
   (``--overwrite`` regenerates both), so a hand-edited params file is never
   clobbered.
3. **Data** (exozippy-getdata): the TESS/Kepler/K2 light curves, and the Gaia
   DR4 epoch products -- epoch astrometry (``data_format: gaia_epoch``),
   single-lined epoch RVs (``Gaia<id>.DR4.GaiaRVS.rv``) and G/BP/RP epoch
   photometry (kept, and written as light curves that no fit uses yet).
   Existing files are kept (``--overwrite`` refetches).
4. **Starting values** (initval only -- never priors), each commented with
   its provenance:

   * the ExoFOP TOI table: per TOI, ``orbit.<p>.period``, ``orbit.<p>.tc``
     and ``planet.<p>.p = sqrt(depth)``;
   * the Gaia DR4 non-single-star orbit (``nss_two_body_orbit``, else
     ``rvs_two_body_orbit``): period, ``secosw``/``sesinw`` from
     (e, omega), ``tp``, ``planet.<p>.K``, and where the solution has them
     ``cosi`` and ``bigomega`` (Campbell elements, or converted from the
     Thiele-Innes constants).  It is attached to the TOI whose period it
     matches (within 1%); otherwise it is a companion of its own, ``B``.
     The TOI period and epoch win over the NSS ones where both exist (a
     transit times the orbit far better); the NSS values are then written
     as comments.
   * the star's position at the DR4 epoch-astrometry reference point and
     its Gaia DR3 proper motion, when the DR4 epoch astrometry is in hand.

   They go in a block of the params file delimited by ``# >>>
   exozippy-prepplanet`` / ``# <<< exozippy-prepplanet`` that every run
   regenerates; nothing outside it is touched, and a key already set outside
   it is written commented out instead of twice.
5. **Gaia DR4 catalogue values, commented out** -- the parallax (corrected
   by the catalogue's ``tentative_parallax_bias``, as the DR4 parallax-bias
   recipe says: parallax - tentative_parallax_bias), proper motion, systemic
   RV and G/BP/RP photometry -- in the same block of the params file and a
   like block of the SED file, each marked "DR4 -- pending review of the DR4
   papers and filter curves".  Gaia DR3 stays the active source.
6. **A starter fit** ``<name>.yaml`` (written only if absent, or with
   ``--overwrite``): the star, one planet and orbit per TOI (and the NSS
   companion), the SED, every light curve, and -- the default from DR4 on --
   the joint DR4 epoch astrometry (``GaiaDR4``) and DR4 epoch RVs
   (``GaiaRVS``) whenever their files exist.  The DR4 epoch photometry is
   listed commented out.

Archive login: see exozippy.utilities.gaiaarchive (``--gaia-credentials``,
default ``~/.gaia_credentials``; ``--no-gaia-login``).  Every step that
needs the network degrades to "could not get X (why)" rather than stopping
the others; the summary at the end lists both.
"""

import argparse
import csv
import io
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

from exozippy.utilities.gaiaarchive import DR4_PENDING

EXOFOP_TOI_URL = (
    "https://exofop.ipac.caltech.edu/tess/download_toi.php?toi={toi}"
    "&output=csv"
)
EXOFOP_TARGET_URL = (
    "https://exofop.ipac.caltech.edu/tess/target.php?id={id}&json"
)
BLOCK_BEGIN = (
    "# >>> exozippy-prepplanet: regenerated on every run; edit outside "
    "this block >>>"
)
BLOCK_END = "# <<< exozippy-prepplanet <<<"
# TOI dispositions that are not planet candidates: listed, not modeled.
TOI_REJECTED = ("FP", "FA")
NSS_PERIOD_MATCH = 0.01
NSS_COMPANION = "B"
J2000_JD = 2451545.0


class Report:
    """What prepplanet got and what it could not."""

    def __init__(self):
        self.got = []
        self.missed = []

    def ok(self, msg):
        self.got.append(msg)
        print(f"  got: {msg}", flush=True)

    def miss(self, msg):
        self.missed.append(msg)
        print(f"  could not get: {msg}", flush=True)

    def summary(self):
        lines = ["", "prepplanet summary", "  Got:"]
        lines += [f"    - {m}" for m in self.got] or ["    (nothing)"]
        lines.append("  Could not get:")
        lines += [f"    - {m}" for m in self.missed] or ["    (nothing)"]
        return "\n".join(lines)


def _why(e):
    return (
        f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
    )


# ----------------------------------------------------------------------
# Names
# ----------------------------------------------------------------------
def resolve_names(name, tic=None, source_id=None, simbad_ids=None):
    """``{"tic": str|None, "dr3": int|None}`` for ``name``.  One SIMBAD
    query (``simbad_ids``, a callable, replaceable in tests) unless both are
    given or readable off the name."""
    from exozippy.utilities import getastrometry, mkticsed

    out = {"tic": None, "dr3": None}
    if tic is not None:
        out["tic"] = str(tic).upper().replace("TIC", "").strip()
    else:
        m = re.fullmatch(r"\s*TIC\s*(\d+)\s*", str(name), re.IGNORECASE)
        if m:
            out["tic"] = m.group(1)
    if source_id is not None:
        out["dr3"] = int(source_id)
    elif re.match(r"\s*Gaia\s*(E?DR3)\b", str(name)):
        out["dr3"] = getastrometry.gaia_number(name)
    if out["tic"] is not None and out["dr3"] is not None:
        return out
    ids = (simbad_ids or mkticsed.simbad_ids)(name)
    _ids_into(ids, out)
    return out


def _ids_into(ids, out):
    """Fill ``out``'s missing tic/dr3 from a list of identifiers."""
    for i in ids:
        m = re.fullmatch(r"TIC\s*(\d+)", i.strip())
        if m and out["tic"] is None:
            out["tic"] = m.group(1)
        m = re.fullmatch(r"Gaia DR3\s+(\d+)", i.strip())
        if m and out["dr3"] is None:
            out["dr3"] = int(m.group(1))


def exofop_target(target):
    """ExoFOP-TESS's target record of ``target`` (a TIC ID or a name it
    knows): ``{"tic", "dr3", "tois"}``, the TOI host numbers as ints."""
    import json
    import urllib.parse

    tid = re.sub(r"^\s*TIC\s*", "", str(target), flags=re.IGNORECASE)
    d = json.loads(
        _http_get(EXOFOP_TARGET_URL.format(id=urllib.parse.quote(tid)))
    )
    info = d.get("basic_info") or {}
    out = {"tic": None, "dr3": None, "tois": []}
    if info.get("tic_id"):
        out["tic"] = str(info["tic_id"]).strip()
    _ids_into(str(info.get("star_names") or "").split(","), out)
    for t in d.get("tois") or []:
        m = re.search(r"(\d+)\.\d+", str(t.get("toi", "")))
        if m and int(m.group(1)) not in out["tois"]:
            out["tois"].append(int(m.group(1)))
    return out


# ----------------------------------------------------------------------
# ExoFOP TOI table
# ----------------------------------------------------------------------
def _http_get(url, timeout=120):
    import urllib.request

    req = urllib.request.Request(
        url, headers={"User-Agent": "exozippy-prepplanet"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _num(x):
    try:
        v = float(str(x).strip())
    except (TypeError, ValueError):
        return float("nan")
    return v


def parse_toi_table(text, tic):
    """The TOI rows of TIC ``tic`` from the ExoFOP TOI CSV (text), sorted
    by TOI: dicts with toi, period [d], epoch [BJD_TDB], depth_ppm,
    duration_hr and disposition."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if str(r.get("TIC ID", "")).strip() != str(tic):
            continue
        rows.append(
            {
                "toi": str(r["TOI"]).strip(),
                "period": _num(r.get("Period (days)")),
                "epoch": _num(r.get("Epoch (BJD)")),
                "depth_ppm": _num(r.get("Depth (ppm)")),
                "duration_hr": _num(r.get("Duration (hours)")),
                "disposition": (
                    str(r.get("TFOPWG Disposition") or "").strip()
                    or str(r.get("TESS Disposition") or "").strip()
                ),
            }
        )
    return sorted(rows, key=lambda r: float(r["toi"]))


def fetch_toi_rows(tic, tois, table_file=None):
    """The ExoFOP TOI rows of ``tic``: one small query per TOI host number
    in ``tois`` (``toi=585`` returns 585.01, .02, ...), or the rows of a
    local copy of the TOI table."""
    if table_file is not None:
        return parse_toi_table(Path(table_file).read_text(), tic)
    rows = []
    for n in tois:
        text = _http_get(EXOFOP_TOI_URL.format(toi=int(n))).decode(
            "utf-8", errors="replace"
        )
        rows += parse_toi_table(text, tic)
    return sorted(rows, key=lambda r: float(r["toi"]))


# ----------------------------------------------------------------------
# Gaia DR4 catalogue
# ----------------------------------------------------------------------
DR4_SOURCE_COLUMNS = (
    "source_id, ra, dec, ref_epoch, parallax, parallax_error, "
    "tentative_parallax_bias, pmra, pmra_error, pmdec, pmdec_error, ruwe, "
    "phot_g_mean_mag, phot_g_mean_flux_over_error, phot_bp_mean_mag, "
    "phot_bp_mean_flux_over_error, phot_rp_mean_mag, "
    "phot_rp_mean_flux_over_error, radial_velocity, radial_velocity_error, "
    "has_systemic_rv, rv_assumed_sb2, fraction_double_lined"
)


NSS_COLUMNS = (
    "source_id, solution_type, significance, period, period_error, "
    "t_periastron, t_periastron_error, eccentricity, eccentricity_error, "
    "arg_periastron, arg_periastron_error, inclination, inclination_error, "
    "pos_ascending_node, pos_ascending_node_error, semi_major_axis, "
    "a_thiele_innes, b_thiele_innes, f_thiele_innes, g_thiele_innes, "
    "semi_amplitude_primary, semi_amplitude_primary_error, "
    "semi_amplitude_secondary, center_of_mass_velocity, "
    "center_of_mass_velocity_error"
)


def _row(table):
    """A table's rows as plain dicts (masked -> nan/None)."""
    out = []
    for r in table:
        d = {}
        for c in table.colnames:
            v = r[c]
            if np.ma.is_masked(v):
                v = None
            elif isinstance(v, (np.floating, float)):
                v = float(v)
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (bytes, np.bytes_)):
                v = v.decode()
            elif isinstance(v, np.bool_):
                v = bool(v)
            d[c] = v
        out.append(d)
    return out


def fetch_dr4_catalogue(archive, dr4_id, report):
    """``{"source": dict|None, "nss": [rows], "rvs_orbit": [rows],
    "accel": [rows]}`` from gaiadr4."""
    out = {"source": None, "nss": [], "rvs_orbit": [], "accel": []}
    queries = {
        "source": f"SELECT {DR4_SOURCE_COLUMNS} FROM gaiadr4.gaia_source "
        f"WHERE source_id = {int(dr4_id)}",
        # Named columns, not *: the archive's VOTable declares
        # original_solution_types with arraysize '50x', which astropy's
        # parser rejects (2026-12-02), losing the whole answer.
        "nss": f"SELECT {NSS_COLUMNS} FROM gaiadr4.nss_two_body_orbit "
        f"WHERE source_id = {int(dr4_id)}",
        "rvs_orbit": "SELECT * FROM gaiadr4.rvs_two_body_orbit WHERE "
        f"source_id = {int(dr4_id)}",
        "accel": "SELECT * FROM gaiadr4.nss_acceleration_astro WHERE "
        f"source_id = {int(dr4_id)}",
    }
    for key, adql in queries.items():
        table = adql.split(" FROM ")[1].split()[0]
        try:
            rows = _row(archive.query(adql))
        except Exception as e:
            report.miss(f"{table} ({_why(e)})")
            continue
        if key == "source":
            if rows:
                out["source"] = rows[0]
                report.ok(f"{table} row of Gaia DR4 {dr4_id}")
            else:
                report.miss(f"{table}: no row for Gaia DR4 {dr4_id}")
        else:
            out[key] = rows
            if rows:
                kinds = ", ".join(
                    str(r.get("solution_type") or "orbit") for r in rows
                )
                report.ok(f"{table}: {len(rows)} solution(s) ({kinds})")
    return out


# A neighbour this close shares the RVS window on some scans: its spectrum
# then pulls the epoch RV by an amount that depends on the scan angle
# relative to the pair's position angle (TOI-568, a 1.1" pair: a ~15 km/s
# term in cos(scan angle - pair PA), measured 2026-12-02).
RVS_BLEND_ARCSEC = 2.0


def rvs_blend_warning(archive, dr4_id, source, report):
    """Lines warning that the DR4 epoch RVs may be blended -- a resolved
    pair in gaiadr4.nss_resolved_pair, or a gaiadr4.gaia_source neighbour
    within RVS_BLEND_ARCSEC -- or None.  Failures are reported, not
    raised."""
    found = []
    try:
        t = archive.query(
            "SELECT source_id, source_id_secondary, separation FROM "
            f"gaiadr4.nss_resolved_pair WHERE source_id = {int(dr4_id)} OR "
            f"source_id_secondary = {int(dr4_id)}"
        )
        for r in _row(t):
            found.append(
                f"gaiadr4.nss_resolved_pair: {r['source_id']} + "
                f"{r['source_id_secondary']} (separation "
                f"{_fmt_num(r['separation'], '.1f')} mas)"
            )
    except Exception as e:
        report.miss(f"gaiadr4.nss_resolved_pair ({_why(e)})")
    if source is not None and _finite(source.get("ra"), source.get("dec")):
        ra, dec = source["ra"], source["dec"]
        try:
            t = archive.query(
                "SELECT source_id, phot_g_mean_mag, DISTANCE(POINT(ra, dec), "
                f"POINT({ra:.8f}, {dec:.8f})) * 3600 AS sep FROM "
                "gaiadr4.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), "
                f"CIRCLE({ra:.8f}, {dec:.8f}, {RVS_BLEND_ARCSEC / 3600:.8f}))"
                f" AND source_id != {int(dr4_id)}"
            )
            for r in _row(t):
                found.append(
                    f"Gaia DR4 {r['source_id']} at {r['sep']:.2f} arcsec "
                    f"(G = {_fmt_num(r['phot_g_mean_mag'], '.2f')})"
                )
        except Exception as e:
            report.miss(
                f"the {RVS_BLEND_ARCSEC}-arcsec neighbour search ({_why(e)})"
            )
    if not found:
        return None
    lines = [
        f"a neighbour within ~{RVS_BLEND_ARCSEC} arcsec: "
        + "; ".join(found)
        + ".",
        "Its light can fall in the RVS window on some scans and add a "
        "scan-angle-dependent term to the Gaia epoch RVs (tens of km/s for "
        "a bright neighbour).  Check the GaiaRVS residuals against scan "
        "angle, or drop the instrument.",
    ]
    report.miss("WARNING: Gaia DR4 epoch RVs may be blended -- " + lines[0])
    return lines


def _fmt_num(v, spec):
    return format(v, spec) if _finite(v) else "?"


def fetch_dr3_pm(archive, dr3_id):
    """(pmra, pmdec) [mas/yr] of a Gaia DR3 source, or None."""
    t = archive.query(
        "SELECT pmra, pmdec FROM gaiadr3.gaia_source WHERE source_id = "
        f"{int(dr3_id)}"
    )
    if len(t) == 0 or np.ma.is_masked(t["pmra"][0]):
        return None
    return float(t["pmra"][0]), float(t["pmdec"][0])


# ----------------------------------------------------------------------
# Orbit elements
# ----------------------------------------------------------------------
def thiele_innes_to_campbell(A, B, F, G):
    """``(a0, inc_deg, omega_deg, bigomega_deg)`` from Thiele-Innes
    constants in Gaia's convention (which is EXOZIPPy's photocenter
    projection, orbit.physics.thiele_innes_xy):

        A + G = a (1 + cos i) cos(w + W),  B - F = a (1 + cos i) sin(w + W)
        A - G = a (1 - cos i) cos(w - W),  B + F = -a (1 - cos i) sin(w - W)

    The node is the one with bigomega in [0, 180) (an astrometric orbit
    alone does not tell the two nodes apart)."""
    s = math.atan2(B - F, A + G)
    d = math.atan2(-(B + F), A - G)
    r1 = math.hypot(A + G, B - F)
    r2 = math.hypot(A - G, B + F)
    a0 = 0.5 * (r1 + r2)
    cosi = (r1 - r2) / (r1 + r2)
    w = math.degrees(0.5 * (s + d))
    W = math.degrees(0.5 * (s - d))
    if W < 0:
        W += 180.0
        w += 180.0
    if W >= 180.0:
        W -= 180.0
        w -= 180.0
    return a0, math.degrees(math.acos(cosi)), w % 360.0, W


def ref_epoch_jd(ref_epoch):
    """A Gaia ``ref_epoch`` (Julian year, TCB) as a JD (TCB)."""
    return J2000_JD + (float(ref_epoch) - 2000.0) * 365.25


def tcb_to_tdb(jd):
    from astropy.time import Time

    return float(Time(jd, format="jd", scale="tcb").tdb.jd)


def _finite(*vals):
    return all(v is not None and np.isfinite(v) for v in vals)


def choose_nss(rows):
    """The NSS solution to start from: not an 'Alternative' /
    'PoorlyConstrained' one when another exists, then the most
    significant."""

    def rank(r):
        st = str(r.get("solution_type") or "")
        weak = "Alternative" in st or "PoorlyConstrained" in st
        sig = r.get("significance")
        return (weak, -(sig if _finite(sig) else 0.0))

    usable = [r for r in rows if _finite(r.get("period"))]
    return sorted(usable, key=rank)[0] if usable else None


def nss_starts(sol, ref_epoch, source):
    """``[(param, value, comment)]`` start values (suffix only, e.g.
    'period') of one NSS / RVS orbit row; plus notes."""
    st = sol.get("solution_type") or "rvs_two_body_orbit"
    src = f"Gaia DR4 {source} {st}"
    starts, notes = [], []
    P = sol.get("period")
    starts.append(("orbit", "period", P, f"{src}: P = {P:.6f} d"))
    e = sol.get("eccentricity")
    w = sol.get("arg_periastron")
    inc = sol.get("inclination")
    W = sol.get("pos_ascending_node")
    ti = [
        sol.get(k)
        for k in (
            "a_thiele_innes",
            "b_thiele_innes",
            "f_thiele_innes",
            "g_thiele_innes",
        )
    ]
    if not _finite(inc) and _finite(*ti):
        a0, inc, w_ti, W = thiele_innes_to_campbell(*ti)
        if not _finite(w):
            w = w_ti
        notes.append(
            f"{src}: Thiele-Innes A,B,F,G -> a0 = {a0:.4f} mas, i = "
            f"{inc:.3f} deg, omega = {w_ti:.3f} deg, Omega = {W:.3f} deg"
        )
    if _finite(e):
        if not _finite(w):
            w = 0.0
        se = math.sqrt(max(e, 0.0))
        starts.append(
            (
                "orbit",
                "secosw",
                se * math.cos(math.radians(w)),
                f"{src}: e = {e:.4f}, omega_* = {w:.2f} deg",
            )
        )
        starts.append(
            (
                "orbit",
                "sesinw",
                se * math.sin(math.radians(w)),
                f"{src}: e = {e:.4f}, omega_* = {w:.2f} deg",
            )
        )
    tp = sol.get("t_periastron")
    if _finite(tp) and ref_epoch is not None:
        jd = tcb_to_tdb(ref_epoch_jd(ref_epoch) + tp)
        starts.append(
            (
                "orbit",
                "tp",
                jd,
                f"{src}: t_periastron {tp:+.4f} d from ref_epoch "
                f"J{ref_epoch} (TCB), as BJD_TDB",
            )
        )
    K = sol.get("semi_amplitude_primary")
    if _finite(K):
        starts.append(("planet", "K", K * 1000.0, f"{src}: K1 = {K:.4f} km/s"))
    if _finite(inc):
        starts.append(
            (
                "orbit",
                "cosi",
                math.cos(math.radians(inc)),
                f"{src}: i = {inc:.3f} deg",
            )
        )
    if _finite(W):
        rv_node = _finite(K) or "SB" in str(st) or st == "rvs_two_body_orbit"
        starts.append(
            (
                "orbit",
                "bigomega",
                W,
                f"{src}: Omega = {W:.3f} deg"
                + (
                    ""
                    if rv_node
                    else " (astrometry alone: Omega and omega_* are each "
                    "ambiguous by 180 deg together)"
                ),
            )
        )
    return starts, notes


# ----------------------------------------------------------------------
# Params / SED blocks
# ----------------------------------------------------------------------
def _fmt(v):
    if isinstance(v, float):
        # The shortest string that round-trips: a catalogue BJD keeps
        # every digit it was published with.
        return repr(float(v))
    return str(v)


def split_block(text):
    """``(outside, inside)``: the file without its prepplanet block, and
    the block's lines."""
    lines = text.splitlines()
    if BLOCK_BEGIN not in lines:
        return text, []
    i = lines.index(BLOCK_BEGIN)
    if BLOCK_END not in lines[i:]:
        raise ValueError(
            "the prepplanet block has a begin marker but no end marker; "
            f"fix the file by hand (markers: {BLOCK_BEGIN!r} / {BLOCK_END!r})."
        )
    j = lines.index(BLOCK_END, i)
    outside = lines[:i] + lines[j + 1 :]
    while outside and outside[-1] == "":
        outside.pop()
    return "\n".join(outside) + ("\n" if outside else ""), lines[i + 1 : j]


def top_level_keys(text):
    return {
        m.group(1)
        for m in re.finditer(r"^([A-Za-z_][\w.\[\]-]*):", text, re.M)
    }


def write_block(path, block_lines):
    """Replace (or append) the prepplanet block of ``path``."""
    path = Path(path)
    text = path.read_text() if path.exists() else ""
    outside, _ = split_block(text)
    new = (
        outside
        + ("\n" if outside else "")
        + "\n".join([BLOCK_BEGIN] + block_lines + [BLOCK_END])
        + "\n"
    )
    path.write_text(new)


def params_block(starts, comments, existing_keys):
    """Lines of the params block: active starts (``(key, value,
    comment)``), or commented when ``key`` is set outside the block."""
    lines = []
    for c in comments:
        lines.append(f"# {c}" if c else "")
    for key, val, why in starts:
        if key in existing_keys:
            lines.append(
                f"# {key}: {{initval: {_fmt(val)}}}  # {why} "
                "-- already set above, not repeated"
            )
            continue
        lines.append(f"{key}:")
        lines.append(f"  initval: {_fmt(val)}   # {why} (start only)")
    return lines


def dr4_params_comments(src, star, nss):
    """Commented-out DR4 catalogue values (params file)."""
    if src is None:
        return []
    k = f"star.{star}"
    out = [
        "",
        f"Gaia DR4 catalogue values of Gaia DR4 {src['source_id']} "
        f"(ref_epoch J{src.get('ref_epoch')}, TCB).",
        f"{DR4_PENDING}.  Gaia DR3 (above) stays the active source.",
    ]
    plx, eplx, bias = (
        src.get("parallax"),
        src.get("parallax_error"),
        src.get("tentative_parallax_bias"),
    )
    if _finite(plx, eplx):
        if _finite(bias):
            out += [
                f"parallax {plx:.5f} - tentative_parallax_bias {bias:.5f} "
                f"mas (Lindegren et al. 2026, DR4 recipe: subtract it).",
                f"{k}.parallax: {{mu: {plx - bias:.5f}, sigma: "
                f"{eplx:.5f}}}   # {DR4_PENDING}; TODO: DR4 error "
                f"inflation / systematic floor",
            ]
        else:
            out.append(
                f"{k}.parallax: {{mu: {plx:.5f}, sigma: {eplx:.5f}}}   # "
                f"{DR4_PENDING}; RAW (no tentative_parallax_bias); TODO: "
                f"zero point"
            )
    for col, par in (("pmra", "pm_ra"), ("pmdec", "pm_dec")):
        v, e = src.get(col), src.get(col + "_error")
        if _finite(v, e):
            out.append(
                f"{k}.{par}: {{initval: {v:.5f}, sigma: {e:.5f}}}   # "
                f"{DR4_PENDING} (mas/yr)"
            )
    sysrv = [r for r in nss if _finite(r.get("center_of_mass_velocity"))]
    if sysrv:
        v = sysrv[0]["center_of_mass_velocity"]
        e = sysrv[0].get("center_of_mass_velocity_error")
        out.append(
            f"{k}.rv: {{mu: {v * 1000:.1f}, sigma: "
            f"{(e or 0.0) * 1000:.1f}}}   # {DR4_PENDING}; "
            "center_of_mass_velocity of the "
            f"{sysrv[0].get('solution_type') or 'rvs_two_body_orbit'} "
            "orbit (m/s); TODO: absolute RV zero point"
        )
    elif _finite(src.get("radial_velocity"), src.get("radial_velocity_error")):
        rv, erv = src["radial_velocity"], src["radial_velocity_error"]
        sysflag = src.get("has_systemic_rv")
        out.append(
            f"{k}.rv: {{mu: {rv * 1000:.1f}, sigma: {erv * 1000:.1f}}}   # "
            f"{DR4_PENDING}; gaia_source radial_velocity (m/s, "
            f"has_systemic_rv = {sysflag}); TODO: absolute RV zero point"
        )
    return [f"# {line}" if line else "" for line in out]


GAIA_DR4_BANDS = (
    ("G", "phot_g_mean_mag", "phot_g_mean_flux_over_error", 0.0036),
    ("Gbp", "phot_bp_mean_mag", "phot_bp_mean_flux_over_error", 0.0060),
    ("Grp", "phot_rp_mean_mag", "phot_rp_mean_flux_over_error", 0.0),
)
SED_FLOOR = 0.02


def dr4_sed_lines(src):
    """Commented-out DR4 G/BP/RP rows for the SED file."""
    if src is None:
        return []
    out = [
        f"# Gaia DR4 photometry of Gaia DR4 {src['source_id']}: {DR4_PENDING}.",
        "# The archive magnitudes are on the provisional v3.4 passbands; the",
        "# official DR4 (v3.5) system adds the offset noted on each row",
        "# (Gaia DR4 passband documentation).  No GAIA4 curve is in the",
        "# bolometric-correction grid yet -- TODO before enabling these.",
    ]
    for band, magcol, foecol, off in GAIA_DR4_BANDS:
        mag, foe = src.get(magcol), src.get(foecol)
        if not _finite(mag, foe) or foe <= 0:
            continue
        err = max(SED_FLOOR, 2.5 / math.log(10) / foe)
        out += [
            f'    # - name: "GAIA/GAIA4.{band}"   # TODO: no such curve yet',
            f"    #   mag: {mag:.6f}   # archive (v3.4); v3.5 adds {off:+.4f}",
            f"    #   err: {err:.6f}",
            "    #   magsys: Vega",
        ]
    return out


# ----------------------------------------------------------------------
# The starter fit
# ----------------------------------------------------------------------
_LC_RE = re.compile(
    r"^n\d{8}\.(?P<filter>[^.]+)\.(?P<tel>[^.]+)\..*\.(?P<sector>[SQC]\d+)"
    r"\.(?P<exptime>\d{4})\.(?P<author>[^.]+)\.(undeblended\.)?dat$"
)


def light_curves(path):
    """getdata's light-curve files in ``path``: [(file, filter, sector,
    exptime_s)]."""
    out = []
    for f in sorted(os.listdir(path)):
        m = _LC_RE.match(f)
        if m:
            out.append((f, m["filter"], m["sector"], int(m["exptime"])))
    return out


def starter_fit(
    name,
    star,
    planets,
    sed_file,
    params_file,
    lcs,
    rv_file,
    ast,
    phot_files,
    rv_blend=None,
):
    """The text of a starter fit config.  ``rv_blend``: a warning that the
    Gaia RVs may carry a neighbour's light (written above the instrument)."""
    L = [
        "# Starter fit written by exozippy-prepplanet.  Review before running:",
        "# planets come from the ExoFOP TOI table / the Gaia DR4 NSS orbit,",
        "# and every start is in the params file with its provenance.",
        "run:",
        f'  name: "{name}"',
        "",
        f'prefix: "fitresults/{name}"',
        "logger_level: INFO",
        "",
        "star:",
        f'  - name: "{star}"',
        "",
    ]
    if sed_file:
        L += ["sed:", f'  file: "{sed_file}"', ""]
    if planets:
        L.append("planet:")
        L += [f'  - name: "{p}"' for p in planets]
        L += ["", "orbit:"]
        L += [f'  - name: "{p}"' for p in planets]
        L.append("")
    if lcs:
        L.append("transit:")
        for f, filt, sector, exptime in lcs:
            L += [
                f'  - name: "{filt}_{sector}"',
                f'    file: "{f}"',
                f'    band: "{filt}"',
                f"    exptime_s: {exptime}",
            ]
    if phot_files:
        if not lcs:
            L.append("# transit:")
        L.append(f"  # Gaia DR4 epoch photometry -- {DR4_PENDING}:")
        for band, f in sorted(phot_files.items()):
            L += [
                f'  # - name: "GaiaDR4_{band.upper()}"',
                f'  #   file: "{os.path.basename(f)}"',
                f'  #   band: "GaiaDR4_{band.upper()}"   # TODO: DR4 passband',
                "  #   time_scale: tcb",
            ]
    if lcs or phot_files:
        L.append("")
    if lcs:
        L.append("band:")
        for filt in sorted({x[1] for x in lcs}):
            L += [f'  - name: "{filt}"', f'    filter: "{filt}"']
        L.append("")
    if rv_file:
        L += [
            "# Gaia DR4 epoch RVs: their own instrument, so gamma absorbs the",
            "# RVS zero point (BJD in TCB, converted by the reader).",
        ]
        if rv_blend:
            L += [f"# WARNING: {line}" for line in rv_blend]
        L += [
            "rvinstrument:",
            '  - name: "GaiaRVS"',
            f'    file: "{rv_file}"',
            '    time_scale: "tcb"',
            "",
        ]
    if ast:
        f, sid, epoch = ast
        L += [
            "# Gaia DR4 epoch astrometry, CCD by CCD (data_format: gaia_epoch).",
            "astrometryinstrument:",
            '  - name: "GaiaDR4"',
            f'    file: "{f}"',
            '    mode: "gaia"',
            '    data_format: "gaia_epoch"',
            f"    source_id: {sid}",
            f"    epoch: {epoch:.8f}      # J2017.5 TCB (the DR4 reference "
            "epoch) in BJD_TDB",
            "",
        ]
    L += [
        f'parameter_file: "{params_file}"',
        "",
        "sampler:",
        "  method: numpyro",
        "  tune: 1000",
        "  draws: 3000",
        "  target_accept: 0.95",
        "  recompute_trace: True",
    ]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------
# The driver
# ----------------------------------------------------------------------
def _planet_letter(i):
    return "bcdefghijklmnopqrstuvwxyz"[i]


def _match_nss(toi_rows, P):
    for i, r in enumerate(toi_rows):
        if (
            _finite(r["period"])
            and abs(r["period"] / P - 1) < NSS_PERIOD_MATCH
        ):
            return i
    return None


def _run_mkticsed(tic, star, path, name, params, sed, overwrite, report):
    from exozippy.utilities import mkticsed

    have_p, have_s = params.exists(), sed.exists()
    if have_p and have_s and not overwrite:
        report.ok(
            f"{params.name} and {sed.name} exist; kept (--overwrite "
            "regenerates them)"
        )
        return None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        kw = {}
        if have_p and not overwrite:
            kw["priorfile"] = str(Path(tmp) / "discard.params.yaml")
        if have_s and not overwrite:
            kw["sedfile"] = str(Path(tmp) / "discard.sed.yaml")
        kw.setdefault("priorfile", str(params))
        kw.setdefault("sedfile", str(sed))
        try:
            info = mkticsed.mkticsed(
                tic, star_name=star, outpath=str(path), name=name, **kw
            )
        except (Exception, SystemExit) as e:
            report.miss(f"SED / stellar priors from mkticsed ({_why(e)})")
            return None
    report.ok(
        "SED and stellar priors (mkticsed): "
        + ", ".join(
            p.name
            for p, had in ((params, have_p), (sed, have_s))
            if overwrite or not had
        )
    )
    return info


def prepplanet(
    target,
    path=".",
    name=None,
    star="Host",
    tic=None,
    source_id=None,
    gaia_credentials=None,
    gaia_login=True,
    overwrite=False,
    lightcurves=True,
    gaia_epoch=True,
    toi_table=None,
    archive=None,
):
    """Collect everything public for ``target`` into ``path``; returns the
    Report.  See the module docstring."""
    from exozippy.utilities import gaiaarchive, getastrometry, getdata

    path = Path(path).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    name = name or path.resolve().name
    params = path / f"{name}.params.yaml"
    sed = path / f"{name}.sed.yaml"
    fitfile = path / f"{name}.yaml"
    report = Report()
    if archive is None:
        archive = gaiaarchive.GaiaArchive(
            credentials_file=(gaia_credentials if gaia_login else False)
        )

    # 1. names
    print(f"[1/6] Resolving {target} ...", flush=True)
    try:
        ids = resolve_names(target, tic=tic, source_id=source_id)
    except Exception as e:
        ids = {"tic": tic, "dr3": source_id}
        report.miss(f"SIMBAD identifiers of {target} ({_why(e)})")
    exofop = {"tic": None, "dr3": None, "tois": []}
    m = re.fullmatch(r"\s*TOI[-\s]*(\d+)(\.\d+)?\s*", str(target), re.I)
    if m:
        exofop["tois"].append(int(m.group(1)))
    try:
        exofop = exofop_target(ids["tic"] or target)
        if m and int(m.group(1)) not in exofop["tois"]:
            exofop["tois"].append(int(m.group(1)))
        for k in ("tic", "dr3"):
            if ids[k] is None and exofop[k] is not None:
                ids[k] = exofop[k]
                report.ok(f"{k.upper()} from ExoFOP-TESS")
    except Exception as e:
        report.miss(f"the ExoFOP-TESS target record ({_why(e)})")
    if ids["tic"]:
        report.ok(f"TIC {ids['tic']}")
    else:
        report.miss(f"a TIC ID for {target} (give --tic)")

    # 2. SED + priors
    print("[2/6] SED and stellar priors (mkticsed) ...", flush=True)
    info = None
    if ids["tic"]:
        info = _run_mkticsed(
            ids["tic"], star, path, name, params, sed, overwrite, report
        )
    if ids["dr3"] is None and info and info.get("gaia_id"):
        ids["dr3"] = int(info["gaia_id"])
        report.ok(
            f"Gaia DR3 {ids['dr3']} from the TIC's Gaia cross-match (SIMBAD "
            "gave none)"
        )
    elif ids["dr3"] is not None:
        report.ok(f"Gaia DR3 {ids['dr3']}")
    else:
        report.miss(f"a Gaia DR3 source_id for {target} (give --source-id)")

    dr4 = None
    if ids["dr3"] is not None:
        try:
            dr4, note = gaiaarchive.dr4_source_id(archive, ids["dr3"])
            report.ok(note)
        except Exception as e:
            report.miss(
                f"the DR4 source_id of Gaia DR3 {ids['dr3']} ({_why(e)})"
            )

    # 3. data
    print("[3/6] Data ...", flush=True)
    if lightcurves and ids["tic"]:
        args = getdata.build_parser().parse_args(
            [f"TIC{ids['tic']}", "-p", str(path)]
            + (["-o"] if overwrite else [])
        )
        try:
            getdata.run(args)
            n = len(light_curves(path))
            (report.ok if n else report.miss)(
                f"{n} TESS/Kepler/K2 light curve file(s)"
                if n
                else "TESS/Kepler/K2 light curves (none found)"
            )
        except Exception as e:
            report.miss(f"TESS/Kepler/K2 light curves ({_why(e)})")
    ast = rv_file = None
    phot_files = {}
    if gaia_epoch and dr4 is not None:
        try:
            f = getastrometry.get_gaia_epoch_astrometry(
                f"Gaia DR4 {dr4}",
                path=str(path),
                source_id=dr4,
                archive=archive,
                overwrite=overwrite,
            )
            ast = f
            report.ok(f"Gaia DR4 epoch astrometry: {Path(f).name}")
        except Exception as e:
            report.miss(f"Gaia DR4 epoch astrometry ({_why(e)})")
        try:
            rv_file = getdata.get_gaia_epoch_rvs(
                dr4, str(path), archive, overwrite
            )
            (report.ok if rv_file else report.miss)(
                f"Gaia DR4 epoch RVs: {Path(rv_file).name}"
                if rv_file
                else "Gaia DR4 epoch RVs (no valid single-lined epochs)"
            )
        except Exception as e:
            report.miss(f"Gaia DR4 epoch RVs ({_why(e)})")
        try:
            phot_files = getdata.get_gaia_epoch_photometry(
                dr4, str(path), archive, overwrite
            )
            (report.ok if phot_files else report.miss)(
                "Gaia DR4 epoch photometry ("
                + ", ".join(sorted(phot_files))
                + "; not in the fit, "
                "pending review)"
                if phot_files
                else "Gaia DR4 epoch photometry (none)"
            )
        except Exception as e:
            report.miss(f"Gaia DR4 epoch photometry ({_why(e)})")

    # 4. catalogue values and starts
    print("[4/6] Starting values ...", flush=True)
    toi_rows = []
    if ids["tic"]:
        try:
            toi_rows = fetch_toi_rows(ids["tic"], exofop["tois"], toi_table)
            if toi_rows:
                report.ok(
                    "ExoFOP TOI(s): "
                    + ", ".join(
                        f"{r['toi']} ({r['disposition'] or '?'})"
                        for r in toi_rows
                    )
                )
            else:
                report.miss(f"ExoFOP TOI entries (none for TIC {ids['tic']})")
        except Exception as e:
            report.miss(f"the ExoFOP TOI table ({_why(e)})")
    cat = {"source": None, "nss": [], "rvs_orbit": [], "accel": []}
    rv_blend = None
    if dr4 is not None:
        cat = fetch_dr4_catalogue(archive, dr4, report)
        rv_blend = rvs_blend_warning(archive, dr4, cat["source"], report)
        if cat["source"] and (
            cat["source"].get("rv_assumed_sb2")
            or (cat["source"].get("fraction_double_lined") or 0) > 0
        ):
            try:
                xml = archive.datalink(dr4, "EPOCH_PARAMETERS_RVS_DOUBLE")
                if xml is not None:
                    f = path / f"Gaia{dr4}.DR4.epoch_rvs_double.xml"
                    f.write_bytes(xml)
                    report.ok(
                        f"Gaia DR4 double-lined epoch RVs kept as delivered "
                        f"({f.name}; not converted -- an SB2 fit is a "
                        "design decision)"
                    )
            except Exception as e:
                report.miss(f"Gaia DR4 double-lined epoch RVs ({_why(e)})")

    planets, starts, comments = [], [], []
    modeled = [r for r in toi_rows if r["disposition"] not in TOI_REJECTED]
    for r in toi_rows:
        if r["disposition"] in TOI_REJECTED:
            comments.append(
                f"TOI {r['toi']} is dispositioned {r['disposition']}; not "
                "modeled."
            )
    for i, r in enumerate(modeled):
        p = _planet_letter(i)
        planets.append(p)
        src = f"ExoFOP TOI {r['toi']}"
        if _finite(r["period"]) and r["period"] > 0:
            starts.append((f"orbit.{p}.period", r["period"], src))
        if _finite(r["epoch"]) and r["epoch"] > 0:
            starts.append(
                (f"orbit.{p}.tc", r["epoch"], f"{src} epoch (BJD_TDB)")
            )
        if _finite(r["depth_ppm"]) and r["depth_ppm"] > 0:
            starts.append(
                (
                    f"planet.{p}.p",
                    math.sqrt(r["depth_ppm"] * 1e-6),
                    f"{src}: sqrt(depth = {r['depth_ppm']:.0f} ppm)",
                )
            )
    sol = choose_nss(cat["nss"]) or choose_nss(cat["rvs_orbit"])
    if sol is not None:
        where = (
            "nss_two_body_orbit" if sol in cat["nss"] else "rvs_two_body_orbit"
        )
        ref = (cat["source"] or {}).get("ref_epoch") or 2017.5
        sstarts, notes = nss_starts(sol, ref, where)
        comments += notes
        # An astrometric orbit has no K; the RVS-only orbit of the same
        # source at the same period has one.
        if not any(par == "K" for _, par, _, _ in sstarts):
            for r in cat["rvs_orbit"]:
                K = r.get("semi_amplitude_primary")
                if (
                    _finite(K, r.get("period"))
                    and abs(r["period"] / sol["period"] - 1) < NSS_PERIOD_MATCH
                ):
                    sstarts.append(
                        (
                            "planet",
                            "K",
                            K * 1000.0,
                            f"Gaia DR4 rvs_two_body_orbit: K1 = {K:.4f} km/s "
                            f"at P = {r['period']:.4f} d",
                        )
                    )
                    break
        j = _match_nss(modeled, sol["period"])
        if j is None:
            p = NSS_COMPANION
            planets.append(p)
            comments.append(
                f"Gaia DR4 {where} ({sol.get('solution_type')}, P = "
                f"{sol['period']:.4f} d) matches no TOI period: modeled as "
                f"companion {p}."
            )
            taken = set()
        else:
            p = _planet_letter(j)
            comments.append(
                f"Gaia DR4 {where} ({sol.get('solution_type')}, P = "
                f"{sol['period']:.6f} d) is TOI {modeled[j]['toi']}'s orbit; "
                "its period and phase stay the TOI's (transits time them "
                "better)."
            )
            # tc (the transit) pins the phase better than t_periastron,
            # and seeding both would over-determine the start.
            taken = {"period", "tp"}
        for comp, par, val, why in sstarts:
            key = f"{comp}.{p}.{par}"
            if par in taken:
                comments.append(f"{key} alternative: {_fmt(val)} ({why})")
            else:
                starts.append((key, val, why))
    for r in cat["accel"]:
        comments.append(
            f"Gaia DR4 nss_acceleration_astro: {r.get('solution_type')} "
            "solution exists (a long-period companion); not seeded."
        )
    if ast:
        try:
            from exozippy.components.astrometryinstrument.astrometryinstrument import (  # noqa: E501
                read_gaia_epoch_astrometry,
            )

            _, meta = read_gaia_epoch_astrometry(ast, source_id=dr4)
            starts.append(
                (
                    f"star.{star}.ra",
                    meta["ra0"],
                    "the DR4 epoch-astrometry reference point ra0",
                )
            )
            starts.append(
                (
                    f"star.{star}.dec",
                    meta["dec0"],
                    "the DR4 epoch-astrometry reference point dec0",
                )
            )
        except Exception as e:
            report.miss(f"the epoch-astrometry reference point ({_why(e)})")
        if ids["dr3"] is not None:
            try:
                pm = fetch_dr3_pm(archive, ids["dr3"])
                if pm:
                    starts.append(
                        (f"star.{star}.pm_ra", pm[0], "Gaia DR3 pmra (mas/yr)")
                    )
                    starts.append(
                        (
                            f"star.{star}.pm_dec",
                            pm[1],
                            "Gaia DR3 pmdec (mas/yr)",
                        )
                    )
            except Exception as e:
                report.miss(f"the Gaia DR3 proper motion ({_why(e)})")

    # 5. write the blocks
    print("[5/6] Writing the params and SED blocks ...", flush=True)
    outside = split_block(params.read_text())[0] if params.exists() else ""
    head = [
        f"Starting values and Gaia DR4 values for {target} "
        f"(TIC {ids['tic']}, Gaia DR3 {ids['dr3']}, Gaia DR4 {dr4}).",
        "Starts are initval only (no priors), each with its source.",
    ]
    lines = params_block(starts, head + comments, top_level_keys(outside))
    lines += dr4_params_comments(
        cat["source"], star, cat["nss"] + cat["rvs_orbit"]
    )
    write_block(params, lines)
    report.ok(f"{params.name}: {len(starts)} start(s) in the prepplanet block")
    if sed.exists():
        sl = dr4_sed_lines(cat["source"])
        if sl:
            write_block(sed, sl)
            report.ok(f"{sed.name}: Gaia DR4 G/BP/RP rows, commented out")

    # 6. starter fit
    print("[6/6] Starter fit ...", flush=True)
    if not planets and not ast and not rv_file:
        report.miss(
            f"a starter fit ({fitfile.name}): no planet, orbit or DR4 epoch "
            "data to fit"
        )
    elif fitfile.exists() and not overwrite:
        report.ok(f"{fitfile.name} exists; kept (--overwrite rewrites it)")
    else:
        epoch = tcb_to_tdb(ref_epoch_jd(2017.5))
        text = starter_fit(
            name,
            star,
            planets,
            sed.name if sed.exists() else None,
            params.name,
            light_curves(path),
            Path(rv_file).name if rv_file else None,
            (Path(ast).name, dr4, epoch) if ast else None,
            phot_files,
            rv_blend=rv_blend,
        )
        fitfile.write_text(text)
        report.ok(
            f"{fitfile.name}: {len(planets)} planet(s)"
            + (", GaiaDR4 astrometry" if ast else "")
            + (", GaiaRVS" if rv_file else "")
        )
    print(report.summary(), flush=True)
    return report


def build_parser():
    p = argparse.ArgumentParser(
        prog="exozippy-prepplanet",
        description="Collect the public data and starting values for a "
        "named planetary system: mkticsed (SED + stellar priors), getdata "
        "(light curves + Gaia DR4 epoch astrometry/RVs/photometry), ExoFOP "
        "TOI and Gaia DR4 NSS starting values, and a starter fit.",
    )
    p.add_argument("target", help="SIMBAD-resolvable name, or TIC <id>")
    p.add_argument("-p", "--path", default=".", help="output directory")
    p.add_argument(
        "--name",
        default=None,
        help="base name of the files (default: the directory's name)",
    )
    p.add_argument(
        "--star-name", default="Host", dest="star", help="star instance name"
    )
    p.add_argument("--tic", default=None, help="TIC ID (else SIMBAD)")
    p.add_argument(
        "--source-id",
        default=None,
        type=int,
        dest="source_id",
        help="Gaia DR3 source_id (else SIMBAD / the TIC)",
    )
    p.add_argument(
        "--gaia-credentials",
        default=None,
        dest="gaia_credentials",
        help="Gaia archive credentials file (user on line 1, password on "
        "line 2); default ~/.gaia_credentials when it exists",
    )
    p.add_argument(
        "--no-gaia-login",
        action="store_true",
        dest="no_gaia_login",
        help="query the Gaia archive anonymously",
    )
    p.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="refetch data and regenerate the mkticsed files and the fit",
    )
    p.add_argument(
        "--no-lightcurves",
        action="store_true",
        dest="no_lightcurves",
        help="skip the TESS/Kepler/K2 light curves",
    )
    p.add_argument(
        "--no-gaia-epoch",
        action="store_true",
        dest="no_gaia_epoch",
        help="skip the Gaia DR4 epoch products",
    )
    p.add_argument(
        "--toi-table",
        default=None,
        dest="toi_table",
        help="a local copy of the ExoFOP TOI CSV (default: download it)",
    )
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    prepplanet(
        a.target,
        path=a.path,
        name=a.name,
        star=a.star,
        tic=a.tic,
        source_id=a.source_id,
        gaia_credentials=a.gaia_credentials,
        gaia_login=not a.no_gaia_login,
        overwrite=a.overwrite,
        lightcurves=not a.no_lightcurves,
        gaia_epoch=not a.no_gaia_epoch,
        toi_table=a.toi_table,
    )


if __name__ == "__main__":
    sys.exit(main())
