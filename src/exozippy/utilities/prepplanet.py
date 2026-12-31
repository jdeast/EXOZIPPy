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
   single-lined epoch RVs (``Gaia<id>.DR4.GaiaRVS.rv``), for a double-lined
   source both components' (``..._1.rv`` / ``..._2.rv``), and G/BP/RP
   epoch photometry.  Existing files are kept (``--overwrite`` refetches).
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
   * **A stellar companion is a star** (JDE, PR #638): double-lined, or a
     mass (at the orbit's inclination, else the minimum mass from K, P, e
     and the host's TIC mass) above 0.08 Msun.  An unmatched one becomes
     ``star B`` (``mist: False``; every SED row blends both stars) on a
     Keplerian orbit about the host, seeded by ``star.B.logmass``.  One that
     IS the TOI's transiting body stays planet ``b`` with a warning:
     EXOZIPPy cannot make a star eclipse a star (jdeast/EXOZIPPy#630).
   * the star's position at the DR4 epoch-astrometry reference point and
     its Gaia DR4 proper motion (the NSS orbit's astrometric solution when
     it has one, else gaia_source; DR3 only when DR4 has none), when the
     DR4 epoch astrometry is in hand.
   * the Gaia RV instrument's ``gamma`` from the DR4 systemic velocity: the
     RVS zero point is calibrated on RV standards, so Gaia is the ABSOLUTE
     reference and its ``gamma`` is the systemic velocity; any other RV
     instrument keeps a free, relative one.  Declaring it as ``star.rv`` is
     jdeast/EXOZIPPy#639.

   They go in a block of the params file delimited by ``# >>>
   exozippy-prepplanet`` / ``# <<< exozippy-prepplanet`` that every run
   regenerates; nothing outside it is touched.  A key already set outside
   it, or naming an instance the fit config does not declare, is written
   commented out.
5. **Gaia DR4 catalogue values, commented out** -- the parallax (corrected
   by the catalogue's ``tentative_parallax_bias``, as the DR4 parallax-bias
   recipe says: parallax - tentative_parallax_bias) and G/BP/RP photometry
   -- in the same block of the params file and a like block of the SED
   file, each marked "DR4 -- pending review of the DR4 papers and filter
   curves".  Gaia DR3 (mkticsed) stays the active parallax and G/BP/RP
   photometry until EXOZIPPy has the DR4 filter curves.
   **Roman WFI photometry** (exozippy-getroman), ALWAYS checked: one
   cone search of the MAST Roman archive at the star's Gaia position
   (moved by its proper motion to each Roman epoch), and, when the star
   is in the footprint, its pipeline-catalog magnitudes in the SED file's
   own ``# >>> exozippy-getroman`` block (``--no-roman`` skips it).  Most
   TOI hosts are outside the footprint, and a bright one saturates: its
   rows are written commented out, with the reason.
6. **A starter fit** ``<name>.yaml`` (written only if absent, or with
   ``--overwrite``): the star(s), one planet and orbit per TOI (and the NSS
   companion), the SED, every light curve, and -- the default from DR4 on --
   the joint DR4 epoch astrometry (``GaiaDR4``) and DR4 epoch RVs
   (``GaiaRVS``) whenever their files exist.  The G epoch photometry is in
   it when at least one G epoch falls in a predicted transit window
   (duration/2 + 3 sigma of the ephemeris propagated to that epoch);
   otherwise, and for BP/RP always, it is listed commented out.

A neighbour within 2 arcsec (``nss_resolved_pair`` or a DR4 source) blends
the RVS spectra: prepplanet predicts the scan-angle term's amplitude, kappa
f rho (exozippy.utilities.rvsblend), prints it in the summary and above the
Gaia RVs, and leaves them out of the starter fit when it exceeds their
errors (an in-model blend term is jdeast/EXOZIPPy#640).

Archive login: see exozippy.utilities.gaiaarchive (``--gaia-credentials``,
default ``~/.credentials/gaia.txt``; ``--no-gaia-login``).  Every step that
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
RVS_INSTRUMENT = "GaiaRVS"
# A companion above the hydrogen-burning limit is a star (JDE, PR #638).
STELLAR_MASS_MSUN = 0.08
# The mass function in solar masses: P [d] K^3 [km/s] (1 - e^2)^1.5 times
# this, 1 / (2 pi G) in those units.
MASS_FUNCTION_MSUN = 1.0361e-7
# Gaia G epochs inside a predicted transit window needed to put the G
# epoch photometry in the starter fit.
GAIA_TRANSIT_MIN_EPOCHS = 1
# The window: +/- (duration / 2 + EPHEMERIS_NSIGMA x the ephemeris
# uncertainty propagated to that epoch), or + EPHEMERIS_MARGIN_D when the
# TOI table gives no uncertainty.
EPHEMERIS_NSIGMA = 3.0
EPHEMERIS_MARGIN_D = 0.05
# The Gaia G band for a transit file: the DR3 curve until EXOZIPPy has the
# DR4 one, limb darkening from the nearest Claret table in effective
# wavelength (GAIA3.G 5822 A; Kepler 5978 A).
GAIA_G_BAND = "GaiaG"
GAIA_G_FILTER = "GAIA/GAIA3.G"
GAIA_G_CLARET = "Kepler"
# The issues the starter fit points at.
ISSUE_STAR_ECLIPSE = "jdeast/EXOZIPPy#630"
ISSUE_ABSOLUTE_RV = "jdeast/EXOZIPPy#639"
ISSUE_RVS_BLEND = "jdeast/EXOZIPPy#640"
ISSUE_SB2 = "jdeast/EXOZIPPy#499"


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
    by TOI: dicts with toi, period [d], period_err, epoch [BJD_TDB],
    epoch_err, depth_ppm, duration_hr and disposition."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if str(r.get("TIC ID", "")).strip() != str(tic):
            continue
        rows.append(
            {
                "toi": str(r["TOI"]).strip(),
                "period": _num(r.get("Period (days)")),
                "period_err": _num(r.get("Period (days) err")),
                "epoch": _num(r.get("Epoch (BJD)")),
                "epoch_err": _num(r.get("Epoch (BJD) err")),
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


ALL_SOURCE_RVS_COLUMNS = (
    "source_id, rv_nb_transits, rv_assumed_sb2, fraction_double_lined"
)


NSS_COLUMNS = (
    "source_id, solution_type, significance, ra, dec, pmra, pmra_error, "
    "pmdec, pmdec_error, period, period_error, "
    "t_periastron, t_periastron_error, eccentricity, eccentricity_error, "
    "arg_periastron, arg_periastron_error, inclination, inclination_error, "
    "pos_ascending_node, pos_ascending_node_error, semi_major_axis, "
    "a_thiele_innes, b_thiele_innes, f_thiele_innes, g_thiele_innes, "
    "semi_amplitude_primary, semi_amplitude_primary_error, "
    "semi_amplitude_secondary, center_of_mass_velocity, "
    "center_of_mass_velocity_error, velocity_scan_angle_cosine1, "
    "velocity_scan_angle_sine1"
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


def double_lined_evidence(source, all_source_rvs, orbits=()):
    """Reasons to retrieve ``EPOCH_PARAMETERS_RVS_DOUBLE`` for a DR4 source.

    Checks ``gaiadr4.gaia_source`` and ``gaiadr4.all_source_rvs`` for
    ``rv_assumed_sb2`` or ``fraction_double_lined > 0``, plus any SB2 row in
    ``nss_two_body_orbit`` / ``rvs_two_body_orbit``.
    """
    reasons = []
    for table, row in (
        ("gaiadr4.gaia_source", source),
        ("gaiadr4.all_source_rvs", all_source_rvs),
    ):
        if not row:
            continue
        hits = []
        if row.get("rv_assumed_sb2"):
            hits.append("rv_assumed_sb2 = True")
        frac = row.get("fraction_double_lined")
        if _finite(frac) and frac > 0:
            hits.append(f"fraction_double_lined = {float(frac):g}")
        if hits:
            reasons.append(f"{table} ({', '.join(hits)})")
    sb2_orbits = sorted(
        {
            str(r.get("solution_type"))
            for r in orbits
            if "SB2" in str(r.get("solution_type") or "")
        }
    )
    if sb2_orbits:
        reasons.append(
            f"NSS/RVS orbit solution_type ({', '.join(sb2_orbits)})"
        )
    return reasons


def fetch_dr4_catalogue(archive, dr4_id, report):
    """``{"source": dict|None, "all_source_rvs": dict|None, "nss": [rows],
    "rvs_orbit": [rows], "accel": [rows]}`` from gaiadr4."""
    out = {
        "source": None,
        "all_source_rvs": None,
        "nss": [],
        "rvs_orbit": [],
        "accel": [],
    }
    queries = {
        "source": f"SELECT {DR4_SOURCE_COLUMNS} FROM gaiadr4.gaia_source "
        f"WHERE source_id = {int(dr4_id)}",
        "all_source_rvs": f"SELECT {ALL_SOURCE_RVS_COLUMNS} "
        f"FROM gaiadr4.all_source_rvs WHERE source_id = {int(dr4_id)}",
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
        if key in ("source", "all_source_rvs"):
            if rows:
                out[key] = rows[0]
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


# A neighbour this close shares the RVS window on some scans.  RVS
# disperses along scan, so its spectrum pulls the epoch RV by ~ kappa f rho
# cos(psi - PA) in the scan angle psi (exozippy.utilities.rvsblend).
RVS_BLEND_ARCSEC = 2.0


def rvs_neighbours(archive, dr4_id, source, report):
    """The sources that can blend the DR4 epoch RVs: a resolved pair in
    gaiadr4.nss_resolved_pair, or a gaiadr4.gaia_source neighbour within
    RVS_BLEND_ARCSEC.  A list of dicts ``{source_id, sep_mas, pa_deg,
    delta_g, amplitude_kms, how}`` (PA east of north from the target;
    delta_g = G(neighbour) - G(target); amplitude kappa f rho, None when
    the contrast is unknown).  Failures are reported, not raised."""
    from exozippy.utilities import rvsblend

    g0 = (source or {}).get("phot_g_mean_mag")
    found = {}

    def add(sid, sep, pa, g, how):
        dg = g - g0 if _finite(g, g0) else None
        amp = (
            float(rvsblend.predicted_amplitude(sep, dg))
            if dg is not None and _finite(sep)
            else None
        )
        found.setdefault(
            int(sid),
            {
                "source_id": int(sid),
                "sep_mas": sep,
                "pa_deg": pa,
                "delta_g": dg,
                "amplitude_kms": amp,
                "how": how,
            },
        )

    try:
        t = archive.query(
            "SELECT source_id, source_id_secondary, separation, "
            "position_angle FROM gaiadr4.nss_resolved_pair WHERE source_id "
            f"= {int(dr4_id)} OR source_id_secondary = {int(dr4_id)}"
        )
        for r in _row(t):
            primary = int(r["source_id"]) == int(dr4_id)
            other = r["source_id_secondary"] if primary else r["source_id"]
            pa = r.get("position_angle")
            if _finite(pa) and not primary:
                pa = (pa + 180.0) % 360.0
            g = None
            try:
                gt = _row(
                    archive.query(
                        "SELECT source_id, phot_g_mean_mag FROM "
                        "gaiadr4.gaia_source WHERE source_id = "
                        f"{int(other)}"
                    )
                )
                g = gt[0].get("phot_g_mean_mag") if gt else None
            except Exception as e:
                report.miss(f"the G magnitude of Gaia DR4 {other} ({_why(e)})")
            add(other, r.get("separation"), pa, g, "gaiadr4.nss_resolved_pair")
    except Exception as e:
        report.miss(f"gaiadr4.nss_resolved_pair ({_why(e)})")
    if source is not None and _finite(source.get("ra"), source.get("dec")):
        ra, dec = source["ra"], source["dec"]
        try:
            t = archive.query(
                "SELECT source_id, ra, dec, phot_g_mean_mag FROM "
                "gaiadr4.gaia_source WHERE 1 = CONTAINS(POINT(ra, dec), "
                f"CIRCLE({ra:.8f}, {dec:.8f}, {RVS_BLEND_ARCSEC / 3600:.8f}))"
                f" AND source_id != {int(dr4_id)}"
            )
            for r in _row(t):
                sep, pa = rvsblend.separation_pa(ra, dec, r["ra"], r["dec"])
                add(
                    r["source_id"],
                    sep,
                    pa,
                    r.get("phot_g_mean_mag"),
                    f"gaiadr4.gaia_source within {RVS_BLEND_ARCSEC} arcsec",
                )
        except Exception as e:
            report.miss(
                f"the {RVS_BLEND_ARCSEC}-arcsec neighbour search ({_why(e)})"
            )
    return sorted(found.values(), key=lambda n: n["sep_mas"] or 0.0)


def rvs_blend(neighbours, rv_err_ms, report):
    """``(lines, drop)``: what to say about the neighbours' pull on the
    Gaia epoch RVs, and whether the predicted amplitude exceeds the RV
    errors (``rv_err_ms``, the files' median error; then GaiaRVS stays out
    of the starter fit).  ``(None, False)`` with no neighbour."""
    from exozippy.utilities import rvsblend

    if not neighbours:
        return None, False
    parts = []
    amps = []
    for n in neighbours:
        desc = (
            f"Gaia DR4 {n['source_id']} at {_fmt_num(n['sep_mas'], '.0f')} "
            f"mas, PA {_fmt_num(n['pa_deg'], '.1f')} deg, dG = "
            f"{_fmt_num(n['delta_g'], '+.2f')} mag ({n['how']})"
        )
        if n["amplitude_kms"] is not None:
            amps.append(n["amplitude_kms"])
            desc += (
                f": predicted RV term {n['amplitude_kms']:.2f} km/s x "
                "cos(scan angle - PA)"
            )
        parts.append(desc)
    amp = max(amps) if amps else None
    drop = amp is not None and _finite(rv_err_ms) and amp * 1e3 > rv_err_ms
    head = "Gaia DR4 epoch RVs may be blended -- " + "; ".join(parts) + "."
    lines = [
        head,
        "RVS disperses along scan: a neighbour at separation rho, PA "
        "(east of north) and flux fraction f shifts each epoch by ~ kappa f "
        f"rho cos(psi - PA), kappa = {rvsblend.RVS_KAPPA_KMS_PER_MAS:.3f} "
        "km/s/mas (exozippy.utilities.rvsblend; f from the G contrast, an "
        "estimate good to ~15%).",
    ]
    if amp is None:
        lines.append(
            "The contrast is unknown, so the amplitude is too: check the "
            "GaiaRVS residuals against scan angle (rvsblend.fit_blend_term)."
        )
    elif drop:
        lines.append(
            f"The predicted {amp:.2f} km/s exceeds the RV errors (median "
            f"{rv_err_ms / 1e3:.2f} km/s), so the Gaia RVs are left OUT of "
            f"the starter fit; fitting the term in the model is "
            f"{ISSUE_RVS_BLEND}."
        )
    else:
        lines.append(
            f"The predicted {amp:.2f} km/s is below the RV errors (median "
            f"{_fmt_num(rv_err_ms / 1e3 if _finite(rv_err_ms) else None, '.2f')}"
            " km/s); the Gaia RVs stay in the fit -- check their residuals "
            "against scan angle (rvsblend.fit_blend_term)."
        )
    report.miss("WARNING: " + " ".join(lines[:1] + lines[2:]))
    return lines, drop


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


def dr4_pm(sol, sol_table, source):
    """``(pmra, pmdec, why)`` [mas/yr] from Gaia DR4: the NSS orbit's
    astrometric solution when it has one (it models the orbit, so its pm
    is the barycentre's), else gaia_source; None when DR4 has neither."""
    if (
        sol is not None
        and sol_table == "nss_two_body_orbit"
        and _finite(sol.get("pmra"), sol.get("pmdec"))
    ):
        return (
            sol["pmra"],
            sol["pmdec"],
            f"Gaia DR4 nss_two_body_orbit {sol.get('solution_type')}",
        )
    if source is not None and _finite(source.get("pmra"), source.get("pmdec")):
        return source["pmra"], source["pmdec"], "Gaia DR4 gaia_source"
    return None


def systemic_rv(sol, cat):
    """``(rv_kms, err_kms, why)``: the DR4 systemic velocity -- the chosen
    NSS orbit's center_of_mass_velocity, else any NSS / RVS orbit's, else
    gaia_source radial_velocity -- or None."""
    rows = ([sol] if sol is not None else []) + cat["nss"] + cat["rvs_orbit"]
    for r in rows:
        if _finite(r.get("center_of_mass_velocity")):
            return (
                r["center_of_mass_velocity"],
                r.get("center_of_mass_velocity_error"),
                "Gaia DR4 center_of_mass_velocity of the "
                f"{r.get('solution_type') or 'rvs_two_body_orbit'} orbit",
            )
    src = cat["source"] or {}
    if _finite(src.get("radial_velocity")):
        return (
            src["radial_velocity"],
            src.get("radial_velocity_error"),
            "Gaia DR4 gaia_source radial_velocity (has_systemic_rv = "
            f"{src.get('has_systemic_rv')})",
        )
    return None


# ----------------------------------------------------------------------
# Companion mass
# ----------------------------------------------------------------------
def companion_mass(K_kms, P_d, e, m1, sini=1.0):
    """The companion mass [Msun] that gives the primary a semi-amplitude
    ``K_kms`` on a ``P_d``-day orbit of eccentricity ``e`` about a primary
    of ``m1`` Msun, at inclination sin i = ``sini`` (1: the minimum mass).
    Solves m2^3 sin^3 i / (m1 + m2)^2 = f(M) by bisection."""
    fm = MASS_FUNCTION_MSUN * P_d * K_kms**3 * (1.0 - e * e) ** 1.5
    lo, hi = 0.0, 1.0
    g = lambda m2: (m2 * sini) ** 3 / (m1 + m2) ** 2 - fm  # noqa: E731
    while g(hi) < 0:
        hi *= 2.0
        if hi > 1e6:
            return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def host_mass(params_text, star):
    """The host's mass [Msun] from the params file (mkticsed's TIC
    ``star.<star>.logmass`` start, or a ``mass`` / ``logmass`` entry), or
    None."""
    import yaml

    try:
        d = yaml.safe_load(params_text) or {}
    except Exception:
        return None
    for key, log in (
        (f"star.{star}.logmass", True),
        (f"star.{star}.mass", False),
    ):
        v = d.get(key)
        if isinstance(v, dict):
            v = v.get("initval", v.get("mu"))
        if isinstance(v, (int, float)) and math.isfinite(v):
            return 10.0**v if log else float(v)
    return None


def classify_companion(sol, K_kms, m1):
    """``(is_star, mass, why)`` for the NSS companion: a star when it is
    double-lined (it has its own lines) or when its mass -- at the orbit's
    inclination where the solution has one, else the minimum mass --
    exceeds STELLAR_MASS_MSUN.  ``mass`` [Msun] or None."""
    st = str(sol.get("solution_type") or "")
    K2 = sol.get("semi_amplitude_secondary")
    if "SB2" in st and _finite(K_kms, K2, m1) and K2 > 0:
        m2 = m1 * K_kms / K2
        return (
            True,
            m2,
            (
                f"double-lined ({st}): m2 = m1 K1/K2 = {m1:.3f} x "
                f"{K_kms:.3f}/{K2:.3f} = {m2:.3f} Msun"
            ),
        )
    if "SB2" in st:
        return True, None, f"double-lined ({st})"
    if not _finite(K_kms, m1, sol.get("period")):
        return (
            False,
            None,
            (
                "no K or no host mass: its mass is unknown, so it is seeded as "
                "a planet"
            ),
        )
    inc = sol.get("inclination")
    e = sol.get("eccentricity") if _finite(sol.get("eccentricity")) else 0.0
    sini = math.sin(math.radians(inc)) if _finite(inc) else 1.0
    m2 = companion_mass(K_kms, sol["period"], e, m1, sini)
    what = (
        f"m2 = {m2:.4f} Msun at i = {inc:.1f} deg"
        if _finite(inc)
        else f"m2 sin i >= {m2:.4f} Msun"
    )
    return (
        m2 > STELLAR_MASS_MSUN,
        m2,
        f"{what} (K = {K_kms:.3f} km/s, P = {sol['period']:.4f} d, e = "
        f"{e:.3f}, host {m1:.3f} Msun)",
    )


# ----------------------------------------------------------------------
# Gaia epoch photometry in transit
# ----------------------------------------------------------------------
def gaia_transit_epochs(bjd_tcb, toi_rows):
    """``(n_in, notes)``: the number of epochs (BJD_TCB) inside a predicted
    transit window of any TOI in ``toi_rows``, and one note per TOI.  The
    window is +/- (duration / 2 + EPHEMERIS_NSIGMA x sqrt(sigma_tc^2 + (n
    sigma_P)^2)) about the n-th transit, or + EPHEMERIS_MARGIN_D when the
    table gives no uncertainty."""
    t = np.asarray(bjd_tcb, dtype=float)
    if t.size:
        # TCB - TDB is ~20 s here: converted anyway, it is cheap.
        from astropy.time import Time

        t = Time(t, format="jd", scale="tcb").tdb.jd
    hit = np.zeros(t.shape, dtype=bool)
    notes = []
    for r in toi_rows:
        P, tc, dur = r.get("period"), r.get("epoch"), r.get("duration_hr")
        if not (_finite(P, tc, dur) and P > 0 and dur > 0):
            notes.append(f"TOI {r['toi']}: no period, epoch or duration")
            continue
        n = np.round((t - tc) / P)
        eP, etc = r.get("period_err"), r.get("epoch_err")
        if _finite(eP, etc):
            margin = EPHEMERIS_NSIGMA * np.sqrt(etc**2 + (n * eP) ** 2)
            how = f"{EPHEMERIS_NSIGMA:g}-sigma ephemeris"
        else:
            margin = EPHEMERIS_MARGIN_D
            how = f"{EPHEMERIS_MARGIN_D} d margin (no ephemeris errors)"
        inside = np.abs(t - tc - n * P) <= dur / 48.0 + margin
        hit |= inside
        notes.append(
            f"TOI {r['toi']}: {int(inside.sum())} G epoch(s) in transit "
            f"(duration {dur:.2f} h + {how})"
        )
    return int(hit.sum()), notes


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


# The components whose instance a params key names (comp.instance.param).
_INSTANCE_COMPONENTS = (
    "star",
    "planet",
    "orbit",
    "rvinstrument",
    "transit",
    "band",
    "astrometryinstrument",
)


def params_block(starts, comments, existing_keys, declared=None):
    """Lines of the params block: active starts (``(key, value,
    comment)``), or commented when ``key`` is set outside the block, or
    names an instance the fit config (``declared``, from
    declared_instances) does not declare -- the config would raise on it."""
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
        inst = ".".join(key.split(".")[:2])
        if (
            declared is not None
            and key.split(".")[0] in _INSTANCE_COMPONENTS
            and inst not in declared
        ):
            lines.append(
                f"# {key}: {{initval: {_fmt(val)}}}  # {why} "
                f"-- the fit config declares no {inst}"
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
        f"Parallax and photometry: {DR4_PENDING}; Gaia DR3 (mkticsed, "
        "above) stays their active source.  The DR4 proper motion and "
        "systemic RV are the active starts above.",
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
                f"{k}.{par}: {{mu: {v:.5f}, sigma: {e:.5f}}}   # "
                f"gaia_source (mas/yr); as a prior: {DR4_PENDING}"
            )
    sysrv = [r for r in nss if _finite(r.get("center_of_mass_velocity"))]
    why = (
        f"not declared in a corrected-RV fit ({ISSUE_ABSOLUTE_RV}); the "
        f"{RVS_INSTRUMENT} gamma start above carries it"
    )
    if sysrv:
        v = sysrv[0]["center_of_mass_velocity"]
        e = sysrv[0].get("center_of_mass_velocity_error")
        out.append(
            f"{k}.rv: {{mu: {v * 1000:.1f}, sigma: "
            f"{(e or 0.0) * 1000:.1f}}}   # center_of_mass_velocity of the "
            f"{sysrv[0].get('solution_type') or 'rvs_two_body_orbit'} "
            f"orbit (m/s); {why}"
        )
    elif _finite(src.get("radial_velocity"), src.get("radial_velocity_error")):
        rv, erv = src["radial_velocity"], src["radial_velocity_error"]
        sysflag = src.get("has_systemic_rv")
        out.append(
            f"{k}.rv: {{mu: {rv * 1000:.1f}, sigma: {erv * 1000:.1f}}}   # "
            f"gaia_source radial_velocity (m/s, has_systemic_rv = "
            f"{sysflag}); {why}"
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
        "# Until then the Gaia DR3 G/BP/RP rows (GAIA/GAIA3.*, from mkticsed)",
        "# are the active Gaia photometry (JDE, PR #638).",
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


def _entry(lines, active, indent="  "):
    """A YAML list entry (``lines`` = its 'key: value' lines, the first
    one the ``name:``), commented out unless ``active``."""
    c = "" if active else "# "
    out = [f"{indent}{c}- {lines[0]}"]
    out += [f"{indent}{c}  {line}" for line in lines[1:]]
    return out


def starter_fit(
    name,
    star,
    planets,
    sed_file,
    params_file,
    lcs,
    rv_entries,
    ast,
    phot_entries,
    companion_stars=(),
    body_notes=(),
):
    """The text of a starter fit config.

    ``planets``: planet bodies, each on its own Keplerian orbit about
    ``star``; ``companion_stars``: star bodies, likewise (a stellar
    companion is a star, KELT-4's way; components/orbit/orbit.md).
    ``rv_entries``: ``{name, file, active, notes, star_ndx?}`` per RV file;
    ``phot_entries``: ``{band, file, active, notes}`` per Gaia epoch
    photometry file (an active one gets the Gaia G band block);
    ``body_notes``: comment lines written above the bodies."""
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
    ]
    L += [f"# {line}" for line in body_notes]
    L += ["star:", f'  - name: "{star}"']
    for s in companion_stars:
        L += [f'  - name: "{s}"', "    mist: False"]
    L.append("")
    if sed_file:
        if companion_stars:
            L.append(
                "# Every SED row with no photType is the blend of all the "
                "stars (sed.md)."
            )
        L += ["sed:", f'  file: "{sed_file}"', ""]
    if planets:
        L.append("planet:")
        L += [f'  - name: "{p}"' for p in planets]
        L.append("")
    bodies = list(planets) + list(companion_stars)
    if bodies:
        L.append("orbit:")
        for b in bodies:
            L += [
                f'  - name: "{b}"',
                f'    primary: ["{star}"]',
                f'    companion: ["{b}"]',
            ]
        L.append("")
    live_phot = [p for p in phot_entries if p["active"]]
    if lcs or phot_entries:
        L.append("transit:" if (lcs or live_phot) else "# transit:")
    for f, filt, sector, exptime in lcs:
        L += [
            f'  - name: "{filt}_{sector}"',
            f'    file: "{f}"',
            f'    band: "{filt}"',
            f"    exptime_s: {exptime}",
        ]
    for p in phot_entries:
        L += [f"  # {line}" for line in p["notes"]]
        L += _entry(
            [
                f'name: "GaiaDR4_{p["band"].upper()}"',
                f'file: "{os.path.basename(p["file"])}"',
                f'band: "{GAIA_G_BAND if p["band"] == "g" else "GaiaDR4_" + p["band"].upper()}"',
                'time_scale: "tcb"',
            ],
            p["active"],
        )
    if lcs or phot_entries:
        L.append("")
    if lcs or live_phot:
        L.append("band:")
        for filt in sorted({x[1] for x in lcs}):
            L += [f'  - name: "{filt}"', f'    filter: "{filt}"']
        if live_phot:
            L += [
                f'  - name: "{GAIA_G_BAND}"',
                f'    filter: "{GAIA_G_FILTER}"   # TODO: the DR4 G passband '
                "once EXOZIPPy has it",
                f'    claret_filter: "{GAIA_G_CLARET}"   # nearest Claret '
                "table in effective wavelength",
            ]
        L.append("")
    if rv_entries:
        L += [
            "# Gaia DR4 epoch RVs (BJD in TCB, converted by the reader).  The "
            "RVS zero",
            "# point is calibrated on ground-based RV standards, so Gaia is "
            "the ABSOLUTE",
            "# reference: the Gaia instrument's gamma IS the systemic "
            "velocity (seeded in the params",
            "# file), and any other RV instrument you add keeps a free gamma "
            "relative to it.",
            f"# Naming it star.rv is {ISSUE_ABSOLUTE_RV}.",
        ]
        live = any(e["active"] for e in rv_entries)
        L.append("rvinstrument:" if live else "# rvinstrument:")
        for e in rv_entries:
            L += [f"  # {line}" for line in e.get("notes", ())]
            body = [
                f'name: "{e["name"]}"',
                f'file: "{e["file"]}"',
                'time_scale: "tcb"',
            ]
            if e.get("star_ndx"):
                body.append(f'star_ndx: "{e["star_ndx"]}"')
            L += _entry(body, e["active"])
        L.append("")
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


def declared_instances(fit_text):
    """``{"star.Host", "orbit.b", "rvinstrument.GaiaRVS", ...}``: the named
    instances a fit config declares (uncommented), or None when it does
    not parse."""
    import yaml

    try:
        d = yaml.safe_load(fit_text) or {}
    except Exception:
        return None
    out = set()
    for comp, entries in d.items():
        if isinstance(entries, list):
            for e in entries:
                if isinstance(e, dict) and e.get("name") is not None:
                    out.add(f"{comp}.{e['name']}")
    return out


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


def roman_position(dr4_source, dr3_astrometry, info):
    """``(ra, dec, (pmra, pmdec) or None, epoch)`` to look the star up in
    the Roman archive at: the Gaia DR4 source (position at its
    ``ref_epoch`` plus its proper motion), else Gaia DR3 (2016.0), else
    the TIC position from mkticsed (J2000, no proper motion -- a fast
    mover then misses the match radius and is reported unmatched), else
    None.  ``dr3_astrometry`` is a callable returning the DR3 row or None,
    so it is queried only when DR4 has nothing."""
    src = dr4_source
    if src is not None and _finite(src.get("ra"), src.get("dec")):
        pm = (
            (src["pmra"], src["pmdec"])
            if _finite(src.get("pmra"), src.get("pmdec"))
            else None
        )
        return src["ra"], src["dec"], pm, float(src["ref_epoch"])
    row = dr3_astrometry()
    if row is not None:
        pm = (
            (row["pmra"], row["pmdec"])
            if _finite(row.get("pmra"), row.get("pmdec"))
            else None
        )
        return row["ra"], row["dec"], pm, 2016.0
    if info and _finite(info.get("ra"), info.get("dec")):
        return float(info["ra"]), float(info["dec"]), None, 2000.0
    return None


def fetch_dr3_astrometry(archive, dr3_id):
    """``{"ra", "dec", "pmra", "pmdec"}`` of a Gaia DR3 source (epoch
    2016.0), or None."""
    t = archive.query(
        "SELECT ra, dec, pmra, pmdec FROM gaiadr3.gaia_source WHERE "
        f"source_id = {int(dr3_id)}"
    )
    if len(t) == 0:
        return None
    return {
        k: (None if np.ma.is_masked(t[k][0]) else float(t[k][0]))
        for k in ("ra", "dec", "pmra", "pmdec")
    }


def _run_getroman(ids, dr4_source, info, archive, path, sed, report):
    """Step 5b: the Roman WFI photometry of the star (exozippy-getroman),
    ALWAYS checked: one archive cone search, and the catalogs only when
    the star is in the Roman footprint.  The rows go in the SED file's own
    getroman block when that file exists; a bright host is saturated
    (flagged) and its rows come out commented, with the reason."""
    from exozippy.utilities import getroman

    print("      Roman WFI photometry (getroman) ...", flush=True)

    def dr3():
        if ids["dr3"] is None:
            return None
        try:
            return fetch_dr3_astrometry(archive, ids["dr3"])
        except Exception as e:
            report.miss(
                f"the Gaia DR3 position for the Roman lookup ({_why(e)})"
            )
            return None

    pos = roman_position(dr4_source, dr3, info)
    if pos is None:
        report.miss("Roman WFI photometry (no position for the star)")
        return None
    ra, dec, pm, epoch = pos
    return getroman.getroman(
        ra,
        dec,
        sed=sed if sed.exists() else None,
        pm=pm,
        coord_epoch=epoch,
        cache_dir=path / "roman",
        report=report,
    )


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
    roman=True,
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
                + ")"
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
    cat = {
        "source": None,
        "all_source_rvs": None,
        "nss": [],
        "rvs_orbit": [],
        "accel": [],
    }
    neighbours = []
    if dr4 is not None:
        cat = fetch_dr4_catalogue(archive, dr4, report)
        neighbours = rvs_neighbours(archive, dr4, cat["source"], report)
    sol = choose_nss(cat["nss"]) or choose_nss(cat["rvs_orbit"])
    where = None
    if sol is not None:
        where = (
            "nss_two_body_orbit" if sol in cat["nss"] else "rvs_two_body_orbit"
        )

    # Double-lined epoch RVs: one file per component.
    rv_double = {}
    sb2_reasons = double_lined_evidence(
        cat["source"],
        cat["all_source_rvs"],
        cat["nss"] + cat["rvs_orbit"],
    )
    if sb2_reasons and gaia_epoch and dr4 is not None:
        try:
            rv_double = getdata.get_gaia_epoch_rvs_double(
                dr4, str(path), archive, overwrite
            )
            (report.ok if rv_double else report.miss)(
                "Gaia DR4 double-lined epoch RVs: "
                + ", ".join(Path(f).name for _, f in sorted(rv_double.items()))
                if rv_double
                else "Gaia DR4 double-lined epoch RVs (none valid)"
            )
        except Exception as e:
            report.miss(f"Gaia DR4 double-lined epoch RVs ({_why(e)})")

    planets, companion_stars, starts, comments = [], [], [], []
    body_notes = []
    if sb2_reasons:
        sb2_note = (
            f"Gaia DR4 flags double-lined RVs ({'; '.join(sb2_reasons)}): "
            "the single-lined file blends both components."
        )
        if not rv_double:
            sb2_note += " Double-lined epoch RVs were not retrieved."
        comments.append(sb2_note)
        report.ok(sb2_note) if rv_double else report.miss(sb2_note)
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
    outside = split_block(params.read_text())[0] if params.exists() else ""
    companion = None  # (body name, is_star)
    if sol is not None:
        ref = (cat["source"] or {}).get("ref_epoch") or 2017.5
        sstarts, notes = nss_starts(sol, ref, where)
        comments += notes
        c1, s1 = (
            sol.get("velocity_scan_angle_cosine1"),
            sol.get("velocity_scan_angle_sine1"),
        )
        if _finite(c1, s1):
            comments.append(
                f"Gaia DR4 {where} ({sol.get('solution_type')}) fitted an RV "
                f"scan-angle term of {math.hypot(c1, s1):.2f} km/s "
                "(velocity_scan_angle_cosine1/sine1): a blended RVS "
                "spectrum (exozippy.utilities.rvsblend)."
            )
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
        K_ms = next((v for _, par, v, _ in sstarts if par == "K"), None)
        m1 = host_mass(outside, star)
        is_star, m2, mwhy = classify_companion(
            sol, K_ms / 1000.0 if K_ms is not None else None, m1
        )
        j = _match_nss(modeled, sol["period"])
        if j is None:
            p = NSS_COMPANION
            if is_star:
                companion_stars.append(p)
                comments.append(
                    f"Gaia DR4 {where} ({sol.get('solution_type')}, P = "
                    f"{sol['period']:.4f} d) matches no TOI period: a "
                    f"STELLAR companion, star {p} on orbit {p} ({mwhy})."
                )
            else:
                planets.append(p)
                comments.append(
                    f"Gaia DR4 {where} ({sol.get('solution_type')}, P = "
                    f"{sol['period']:.4f} d) matches no TOI period: modeled "
                    f"as companion {p} ({mwhy})."
                )
            taken = set()
        else:
            p = _planet_letter(j)
            comments.append(
                f"Gaia DR4 {where} ({sol.get('solution_type')}, P = "
                f"{sol['period']:.6f} d) is TOI {modeled[j]['toi']}'s orbit; "
                "its period and phase stay the TOI's (transits time them "
                f"better).  {mwhy}."
            )
            if is_star:
                warn = (
                    f"WARNING: {p} IS A STAR ({mwhy}), but it is the TOI's "
                    f"transiting/eclipsing body and EXOZIPPy cannot make a "
                    f"star eclipse a star ({ISSUE_STAR_ECLIPSE}), so it is "
                    f"written as planet {p}, the only option today."
                )
                comments.append(warn)
                body_notes.append(warn)
                report.miss(warn)
            # tc (the transit) pins the phase better than t_periastron,
            # and seeding both would over-determine the start.
            taken = {"period", "tp"}
        companion = (p, is_star and j is None)
        for comp, par, val, why in sstarts:
            if companion[1] and comp == "planet":
                # A star's K follows from the masses: seed its mass.
                comments.append(f"orbit.{p}.{par}: {_fmt(val)} ({why})")
                continue
            key = f"{comp}.{p}.{par}"
            if par in taken:
                comments.append(f"{key} alternative: {_fmt(val)} ({why})")
            else:
                starts.append((key, val, why))
        if companion[1] and m2 is not None and m2 > 0:
            starts.append(
                (
                    f"star.{p}.logmass",
                    math.log10(m2),
                    f"{mwhy}"
                    + (
                        ""
                        if _finite(sol.get("inclination"))
                        or "SB2" in str(sol.get("solution_type"))
                        else "; the minimum mass"
                    ),
                )
            )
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
        # DR4 first: "assume DR4 is better; this is just a starting point"
        # (JDE, PR #638).  DR3 only when DR4 has no proper motion.
        pm = dr4_pm(sol, where, cat["source"])
        if pm is not None:
            starts.append(
                (f"star.{star}.pm_ra", pm[0], f"{pm[2]} pmra (mas/yr)")
            )
            starts.append(
                (f"star.{star}.pm_dec", pm[1], f"{pm[2]} pmdec (mas/yr)")
            )
        elif ids["dr3"] is not None:
            try:
                pm = fetch_dr3_pm(archive, ids["dr3"])
                if pm:
                    starts.append(
                        (
                            f"star.{star}.pm_ra",
                            pm[0],
                            "Gaia DR3 pmra (mas/yr; DR4 has none)",
                        )
                    )
                    starts.append(
                        (
                            f"star.{star}.pm_dec",
                            pm[1],
                            "Gaia DR3 pmdec (mas/yr; DR4 has none)",
                        )
                    )
            except Exception as e:
                report.miss(f"the Gaia DR3 proper motion ({_why(e)})")

    # The Gaia RV instruments of the starter fit.
    rv_entries = []
    rv_errs = []
    for f in [rv_file] + [rv_double[k] for k in sorted(rv_double)]:
        if f:
            try:
                rv_errs.append(np.loadtxt(f, ndmin=2)[:, 2])
            except Exception:
                pass
    rv_err_ms = (
        float(np.median(np.concatenate(rv_errs))) if rv_errs else float("nan")
    )
    blend_lines, blend_drop = rvs_blend(neighbours, rv_err_ms, report)
    blend_notes = [f"WARNING: {line}" for line in blend_lines or ()]
    if rv_double:
        sec_star = companion[0] if companion and companion[1] else None
        if 1 in rv_double:
            rv_entries.append(
                {
                    "name": f"{RVS_INSTRUMENT}_1",
                    "file": Path(rv_double[1]).name,
                    "active": not blend_drop,
                    "notes": blend_notes
                    + ["Double-lined: the primary's velocities."],
                }
            )
        if 2 in rv_double:
            why2 = (
                f"Double-lined: the secondary's velocities, on star "
                f"{sec_star}.  Off: every RV instrument must observe the "
                f"same star for now ({ISSUE_SB2})."
                if sec_star
                else "Double-lined: the secondary's velocities.  Off: the "
                "companion is not a star body of this fit, and every RV "
                f"instrument must observe the same star for now "
                f"({ISSUE_SB2}; a star eclipsing a star is "
                f"{ISSUE_STAR_ECLIPSE})."
            )
            rv_entries.append(
                {
                    "name": f"{RVS_INSTRUMENT}_2",
                    "file": Path(rv_double[2]).name,
                    "active": False,
                    "notes": [why2],
                    "star_ndx": sec_star,
                }
            )
    if rv_file:
        if rv_double:
            rv_entries.append(
                {
                    "name": RVS_INSTRUMENT,
                    "file": Path(rv_file).name,
                    "active": False,
                    "notes": [
                        "Single-lined velocities of a double-lined source "
                        "blend both components' lines: off in favour of "
                        f"{RVS_INSTRUMENT}_1."
                    ],
                }
            )
        else:
            notes = list(blend_notes)
            if sb2_reasons:
                notes.append(
                    "WARNING: double-lined source "
                    f"({'; '.join(sb2_reasons)}): the single-lined file "
                    "blends both components (double-lined epoch RVs were "
                    "not retrieved)."
                )
            rv_entries.append(
                {
                    "name": RVS_INSTRUMENT,
                    "file": Path(rv_file).name,
                    "active": not blend_drop,
                    "notes": notes,
                }
            )
    live_rv = [e["name"] for e in rv_entries if e["active"]]
    sysv = systemic_rv(sol, cat)
    if live_rv and sysv is not None:
        v, ev, why = sysv
        starts.append(
            (
                f"rvinstrument.{live_rv[0]}.gamma",
                round(v * 1000.0, 1),
                f"{why} (m/s): Gaia is the absolute RV reference, so this "
                f"gamma IS the systemic velocity ({ISSUE_ABSOLUTE_RV})",
            )
        )

    # Gaia epoch photometry: in the fit when it covers a transit.
    phot_entries = []
    for band in sorted(phot_files):
        f = phot_files[band]
        if band != "g":
            phot_entries.append(
                {
                    "band": band,
                    "file": f,
                    "active": False,
                    "notes": [
                        f"Gaia DR4 {band.upper()} epoch photometry: off (no "
                        f"DR4 {band.upper()} passband in EXOZIPPy yet)."
                    ],
                }
            )
            continue
        try:
            t = np.loadtxt(f, ndmin=2)[:, 0]
        except Exception as e:
            report.miss(f"the Gaia G epochs of {Path(f).name} ({_why(e)})")
            t = np.array([])
        n_in, notes = gaia_transit_epochs(t, modeled)
        live = n_in >= GAIA_TRANSIT_MIN_EPOCHS
        head = (
            f"Gaia DR4 G epoch photometry: {n_in} of {len(t)} epochs in a "
            "predicted transit window"
            + (
                "; in the fit."
                if live
                else f" (fewer than {GAIA_TRANSIT_MIN_EPOCHS}); off."
            )
        )
        phot_entries.append(
            {"band": band, "file": f, "active": live, "notes": [head] + notes}
        )
        (report.ok if live else report.miss)(
            head + (" " + "; ".join(notes) if notes else "")
        )

    # 6 (built first: the params block must not name an instance the fit
    # config does not declare).
    fit_text, declared = None, None
    write_fit = False
    if not planets and not companion_stars and not ast and not live_rv:
        report.miss(
            f"a starter fit ({fitfile.name}): no planet, orbit or DR4 epoch "
            "data to fit"
        )
        if fitfile.exists():
            declared = declared_instances(fitfile.read_text())
    elif fitfile.exists() and not overwrite:
        report.ok(f"{fitfile.name} exists; kept (--overwrite rewrites it)")
        declared = declared_instances(fitfile.read_text())
    else:
        epoch = tcb_to_tdb(ref_epoch_jd(2017.5))
        fit_text = starter_fit(
            name,
            star,
            planets,
            sed.name if sed.exists() else None,
            params.name,
            light_curves(path),
            rv_entries,
            (Path(ast).name, dr4, epoch) if ast else None,
            phot_entries,
            companion_stars=companion_stars,
            body_notes=body_notes,
        )
        declared = declared_instances(fit_text)
        write_fit = True

    # 5. write the blocks
    print("[5/6] Writing the params and SED blocks ...", flush=True)
    head = [
        f"Starting values and Gaia DR4 values for {target} "
        f"(TIC {ids['tic']}, Gaia DR3 {ids['dr3']}, Gaia DR4 {dr4}).",
        "Starts are initval only (no priors), each with its source.",
    ]
    lines = params_block(
        starts, head + comments, top_level_keys(outside), declared
    )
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
    if roman:
        _run_getroman(ids, cat["source"], info, archive, path, sed, report)

    print("[6/6] Starter fit ...", flush=True)
    if write_fit:
        fitfile.write_text(fit_text)
        report.ok(
            f"{fitfile.name}: {len(planets)} planet(s)"
            + (
                f", {len(companion_stars)} companion star(s)"
                if companion_stars
                else ""
            )
            + (", GaiaDR4 astrometry" if ast else "")
            + (f", {', '.join(live_rv)}" if live_rv else "")
            + (
                ", Gaia G epoch photometry"
                if any(p["active"] for p in phot_entries)
                else ""
            )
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
        "line 2); default ~/.credentials/gaia.txt when it exists",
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
    p.add_argument(
        "--no-roman",
        action="store_true",
        dest="no_roman",
        help="skip the Roman WFI footprint check and photometry",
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
        roman=not a.no_roman,
    )


if __name__ == "__main__":
    sys.exit(main())
