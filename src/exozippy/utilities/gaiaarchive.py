"""The Gaia archive for the input-preparation helpers: an optionally
logged-in session, the DR3 -> DR4 source match, and the Gaia DR4 epoch
products (epoch radial velocities and epoch photometry) written as
EXOZIPPy input files.

Login
-----
The archive's anonymous TAP queue is shared by every anonymous user (50
jobs); on a busy day -- DR4 release day, 2026-12-02, all day -- it answers
HTTP 429 "User (anonymous) has reached the maximum number of jobs".  A
registered archive account has a queue of its own.  ``GaiaArchive`` logs in
through astroquery (``GaiaClass.login(credentials_file=...)``, which logs in
to BOTH the TAP server and the data server) when a credentials file exists:
``--gaia-credentials <file>``, default ``~/.credentials/gaia.txt`` (user name on
line 1, password on line 2, as astroquery reads it).  The file is read by
astroquery only; nothing here reads, prints or logs its contents.  When the
login fails, or the logged-in queue answers 429, the session falls back to
anonymous access and says so; ``--no-gaia-login`` never logs in.

DataLink products (``datalink``) are requested with ``DATA_STRUCTURE =
DATAMODEL_GAIA``: since DR4 the data server refuses the older ``RAW``
structure with HTTP 500, "The 'RAW' data structure has been deprecated - use
'DATAMODEL_GAIA' instead" (measured 2026-12-02).

DR3 and DR4 source identifiers
------------------------------
DR4 re-identified some sources; ``gaiadr4.dr3_neighbourhood`` maps a DR3
source_id to its DR4 counterpart(s).  ``dr4_source_id`` takes the row
flagged ``probable_match`` (else the nearest).  For most bright stars the
two identifiers are equal.

Epoch radial velocities (EPOCH_PARAMETERS_RVS_SINGLE)
-----------------------------------------------------
The DR4 data model (``rvs_epoch_parameters_single``; Gaia DR4
documentation, chapter "Datamodel", section "Spectroscopy") has one row per
field-of-view transit: ``obs_time_rv`` [d], the mean BARYCENTRIC observing
time over the CCDs used, as BJD(TCB) - 2455197.5 (the VOTable's TIMESYS:
TCB, origin 2455197.5, BARYCENTER); ``radial_velocity`` [km/s], in the solar
system barycentric frame (a pipeline ``rv_systematic_corr`` already
applied); ``radial_velocity_error`` [km/s], which "includes a correction to
mitigate the original known underestimation" (``raw_radial_velocity_error``
is the model's own); and ``rv_validity_flag`` -- "only a small subset of the
produced data is considered valid".  ``write_gaia_epoch_rvs`` keeps the
valid transits (``rv_validity_flag`` true, no ``emission_lines``, finite RV
and error) and writes EXOZIPPy's RV format: ``BJD_TCB RV[m/s] err[m/s]``,
read with ``time_scale: tcb`` (the reader converts to BJD_TDB).

Zero point.  The RVS zero point is calibrated on ground-based RV
standards, so these velocities are ABSOLUTE in a way most spectrographs'
are not (an iodine cell is relative by construction; many pipelines'
zero points depend on the template).  Policy (PR #638): when a GaiaRVS
instrument is in a fit, it defines the absolute systemic velocity.  In a
corrected-RV fit EXOZIPPy does not declare ``star.rv`` and every RV
instrument has a free ``gamma`` (rvinstrument.md), so today the GaiaRVS
``gamma`` IS the absolute systemic velocity and the other instruments'
gammas are relative to it; tying it to ``star.rv`` by name is
jdeast/EXOZIPPy#639.

A close neighbour (within ~2 arcsec) blends the RVS spectra: RVS disperses
along scan, so the epoch RV carries a term ~ kappa f rho cos(psi - PA) in
the scan angle psi (exozippy.utilities.rvsblend has the estimate, the
transit_id -> scan-angle match and a least-squares fit).
exozippy-prepplanet predicts its amplitude for a catalogued neighbour and
keeps GaiaRVS out of the starter fit when it exceeds the RV errors.

Double-lined epochs (EPOCH_PARAMETERS_RVS_DOUBLE, ``rvs_epoch_parameters_
double``) carry BOTH components' velocities per transit:
``radial_velocity_primary`` / ``_secondary`` [km/s] with their errors and
``rv_validity_flag_primary`` / ``_secondary``, the same ``obs_time_rv`` and
TIMESYS, plus ``is_reordered`` ("whether the primary/secondary
velocities have been swapped"; the columns are written as delivered) and
``covariance_v1_v2``.  ``write_gaia_epoch_rvs_double`` writes one RV
file per component (``..._1.rv`` the primary, ``..._2.rv`` the
secondary), each from its own valid transits.

Epoch photometry (EPOCH_PHOTOMETRY)
-----------------------------------
One row per transit: ``g_obs_time`` / ``bp_obs_time`` / ``rp_obs_time``
[d, BJD(TCB) - 2455197.5] and transit-averaged fluxes [e-/s] with errors.
``write_gaia_epoch_photometry`` writes one normalized light curve per band
(``time flux err``; time BJD_TCB, so ``time_scale: tcb``), median-normalized,
no clipping.  The DR4 data model has no per-transit rejection flag in this
product (DR3's ``rejected_by_photometry`` is gone), so every finite
transit is written.  exozippy-prepplanet puts the G file in its starter
fit as a transit light curve when at least one G epoch falls in a
predicted transit window (band: the DR3 G curve until a DR4 one exists);
BP and RP stay commented out.
"""

import io
import os
import time
import zipfile

import numpy as np

GAIA_DR4_RELEASE = "Gaia DR4"
DEFAULT_CREDENTIALS = "~/.credentials/gaia.txt"
# The time origin of every DR4 epoch product: 2010-01-01T00:00:00 TCB.
GAIA_TIME_ORIGIN = 2455197.5
KMS_TO_MS = 1000.0
DATALINK_ATTEMPTS = 3
DATALINK_BACKOFF_S = 20

# What every DR4-catalogue value written commented out says about itself.
DR4_PENDING = "DR4 -- pending review of the DR4 papers and filter curves"


class GaiaArchiveBusy(RuntimeError):
    """The archive refused the request because a job queue is full."""


def _is_busy(exc):
    text = str(exc)
    return "429" in text or "maximum number of jobs" in text


class GaiaArchive:
    """One session with the Gaia archive (TAP + DataLink), logged in when a
    credentials file is available.

    ``credentials_file``: a path, None for the default (used only when it
    exists), or False never to log in.  Nothing connects until the first
    request, so constructing one is free (tests replace ``query`` and
    ``datalink``).
    """

    def __init__(self, credentials_file=None, verbose=True):
        if credentials_file is None:
            default = os.path.expanduser(DEFAULT_CREDENTIALS)
            credentials_file = default if os.path.isfile(default) else False
        elif credentials_file is not False:
            credentials_file = os.path.expanduser(str(credentials_file))
            if not os.path.isfile(credentials_file):
                raise FileNotFoundError(
                    f"Gaia archive credentials file {credentials_file!r} "
                    f"does not exist (user name on line 1, password on "
                    f"line 2)."
                )
        self.credentials_file = credentials_file
        self.verbose = verbose
        self.logged_in = False
        self._gaia = None
        self._data = None

    def _say(self, msg):
        if self.verbose:
            print(msg, flush=True)

    def _connect(self, login=True):
        """Build the astroquery clients (and log in) on first use."""
        if self._gaia is not None:
            return
        from astroquery.gaia import GaiaClass
        from astroquery.utils.tap import TapPlus

        # The data-server client is built here and handed to GaiaClass so
        # that GaiaClass.login logs THIS object in too, and the raw
        # DataLink answer (the zip) can be read without astroquery
        # unpacking it into the working directory.
        self._data = TapPlus(
            url="https://gea.esac.esa.int/",
            server_context="data-server",
            tap_context="tap",
            upload_context="Upload",
            table_edit_context="TableTool",
            data_context="data",
            datalink_context="datalink",
            verbose=False,
        )
        self._gaia = GaiaClass(
            datalink_handler=self._data, show_server_messages=False
        )
        if login and self.credentials_file:
            try:
                self._gaia.login(credentials_file=self.credentials_file)
            except Exception as e:  # network failure during login
                self._say(
                    f"Gaia archive: login failed ({type(e).__name__}); "
                    f"continuing anonymously."
                )
                return
            # astroquery logs (does not raise) a refused login; its own
            # flag says whether a session cookie came back.
            self.logged_in = bool(
                getattr(self._gaia, "_TapPlus__isLoggedIn", False)
            )
            if self.logged_in:
                self._say(
                    f"Gaia archive: logged in (credentials from "
                    f"{self.credentials_file})."
                )
            else:
                self._say(
                    "Gaia archive: login refused; continuing anonymously "
                    "(the anonymous queue is shared and may be full)."
                )
        elif self.credentials_file is False:
            self._say(
                "Gaia archive: anonymous (no credentials file; a "
                f"{DEFAULT_CREDENTIALS} with user/password on two lines "
                f"gives you a queue of your own)."
            )

    def _anonymous(self):
        """Drop the login and reconnect anonymously."""
        self._gaia = None
        self._data = None
        self.logged_in = False
        self._connect(login=False)

    def query(self, adql):
        """An ADQL query (synchronous) as an astropy Table.  Raises
        GaiaArchiveBusy, with what to do, when the queue is full."""
        self._connect()
        try:
            return self._gaia.launch_job(adql).get_results()
        except Exception as e:
            if not _is_busy(e):
                raise
            if self.logged_in:
                self._say(
                    "Gaia archive: the logged-in queue is full (HTTP 429); "
                    "retrying anonymously."
                )
                self._anonymous()
                try:
                    return self._gaia.launch_job(adql).get_results()
                except Exception as e2:
                    if _is_busy(e2):
                        raise GaiaArchiveBusy(
                            "the Gaia archive's queues are full (HTTP 429, "
                            "logged in and anonymous); try again later."
                        ) from e2
                    raise
            raise GaiaArchiveBusy(
                "the Gaia archive's anonymous queue is full (HTTP 429: it "
                "is shared by every anonymous user).  Log in: put your "
                "archive user name and password on two lines of "
                f"{DEFAULT_CREDENTIALS} (or name a file with "
                "--gaia-credentials), or try again later."
            ) from e

    def datalink(self, source_id, retrieval_type, release=GAIA_DR4_RELEASE):
        """The DataLink product ``retrieval_type`` of ``source_id`` as the
        VOTable bytes inside the archive's zip, or None when the archive
        has no such product for the source."""
        import tempfile

        self._connect()
        params = {
            "ID": str(int(source_id)),
            "RELEASE": release,
            "RETRIEVAL_TYPE": retrieval_type,
            "DATA_STRUCTURE": "DATAMODEL_GAIA",
            "FORMAT": "votable",
            "USE_ZIP_ALWAYS": "true",
            "VALID_DATA": "false",
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "datalink.zip")
            for attempt in range(DATALINK_ATTEMPTS):
                try:
                    self._data.load_data(params_dict=params, output_file=path)
                    break
                except (ConnectionError, OSError) as e:
                    # The data server drops connections under load
                    # (RemoteDisconnected all of DR4 day); a few spaced
                    # retries, then give up loudly.
                    if attempt + 1 == DATALINK_ATTEMPTS:
                        raise
                    wait = DATALINK_BACKOFF_S * (attempt + 1)
                    self._say(
                        f"Gaia archive: {retrieval_type} of {source_id} "
                        f"failed ({type(e).__name__}); retrying in {wait} s."
                    )
                    time.sleep(wait)
            return unpack_datalink_zip(
                open(path, "rb").read(), source_id, retrieval_type
            )


def unpack_datalink_zip(blob, source_id, retrieval_type):
    """The one VOTable of a DataLink zip (bytes), or None for an empty
    bundle (the source has no such product)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        xml = [n for n in z.namelist() if n.endswith(".xml")]
        if not xml:
            return None
        if len(xml) != 1:
            raise ValueError(
                f"the {retrieval_type} DataLink bundle for {source_id} "
                f"holds {z.namelist()}; expected one VOTable."
            )
        return z.read(xml[0])


# ----------------------------------------------------------------------
# DR3 -> DR4
# ----------------------------------------------------------------------
def dr4_source_id(archive, dr3_source_id):
    """``(dr4_source_id, note)`` for a DR3 source_id, from
    ``gaiadr4.dr3_neighbourhood``: the probable match, else the nearest.
    Raises when DR4 lists no neighbour."""
    t = archive.query(
        "SELECT source_id, dr3_source_id, angular_distance, "
        "magnitude_difference, probable_match FROM "
        f"gaiadr4.dr3_neighbourhood WHERE dr3_source_id = {int(dr3_source_id)}"
    )
    if len(t) == 0:
        raise ValueError(
            f"gaiadr4.dr3_neighbourhood lists no DR4 source for Gaia DR3 "
            f"{dr3_source_id}."
        )
    prob = np.array(
        [str(p).lower() in ("true", "1") for p in t["probable_match"]]
    )
    rows = np.flatnonzero(prob) if prob.any() else np.arange(len(t))
    i = rows[np.argmin(np.asarray(t["angular_distance"], dtype=float)[rows])]
    sid = int(t["source_id"][i])
    note = (
        f"Gaia DR3 {dr3_source_id} -> DR4 {sid} "
        f"({float(t['angular_distance'][i]):.3f} mas"
        f"{', probable match' if prob[i] else ', NOT flagged probable_match'}"
        f"{'' if len(t) == 1 else f'; {len(t)} DR4 neighbours'})"
    )
    return sid, note


# ----------------------------------------------------------------------
# Epoch RVs
# ----------------------------------------------------------------------
def _table(xml_bytes):
    """(Table, [TIMESYS]) of a DR4 DataLink VOTable."""
    from astropy.io.votable import parse

    vot = parse(io.BytesIO(xml_bytes))
    timesys = [ts for res in vot.resources for ts in res.time_systems]
    return vot.get_first_table().to_table(), timesys


def _check_timesys(timesys, what):
    for ts in timesys:
        if (
            str(ts.timescale).upper() != "TCB"
            or float(ts.timeorigin) != GAIA_TIME_ORIGIN
        ):
            raise ValueError(
                f"{what}: TIMESYS says {ts.timescale} from JD "
                f"{ts.timeorigin}; the DR4 data model is TCB from "
                f"{GAIA_TIME_ORIGIN}."
            )


def _require(table, cols, what):
    missing = [c for c in cols if c not in table.colnames]
    if missing:
        raise ValueError(
            f"{what}: missing column(s) {missing} of the DR4 data model."
        )


def _filled(col, fill):
    return np.ma.filled(np.ma.asarray(col), fill)


def read_gaia_epoch_rvs(xml_bytes, source_id=None, transit_ids=False):
    """The valid single-lined epoch RVs of a DR4 EPOCH_PARAMETERS_RVS_SINGLE
    VOTable: ``(bjd_tcb, rv_ms, err_ms, n_rows)``, plus the rows'
    ``transit_id`` as a fifth element when ``transit_ids`` (to match the
    epoch astrometry's scan angles, exozippy.utilities.rvsblend)."""
    what = "EPOCH_PARAMETERS_RVS_SINGLE"
    t, timesys = _table(xml_bytes)
    _check_timesys(timesys, what)
    _require(
        t,
        [
            "source_id",
            "obs_time_rv",
            "radial_velocity",
            "radial_velocity_error",
            "rv_validity_flag",
        ],
        what,
    )
    for col, unit in (
        ("radial_velocity", "km / s"),
        ("radial_velocity_error", "km / s"),
        ("obs_time_rv", "d"),
    ):
        have = t[col].unit
        if have is not None and str(have) != unit:
            raise ValueError(f"{what}: {col} is in {have}, not {unit}.")
    if source_id is not None:
        t = t[np.asarray(t["source_id"], dtype=np.int64) == int(source_id)]
    n = len(t)
    time = _filled(t["obs_time_rv"], np.nan).astype(float)
    rv = _filled(t["radial_velocity"], np.nan).astype(float)
    err = _filled(t["radial_velocity_error"], np.nan).astype(float)
    ok = _filled(t["rv_validity_flag"], False).astype(bool)
    if "emission_lines" in t.colnames:
        ok &= ~_filled(t["emission_lines"], False).astype(bool)
    ok &= np.isfinite(time) & np.isfinite(rv) & np.isfinite(err) & (err > 0)
    order = np.argsort(time[ok])
    out = (
        time[ok][order] + GAIA_TIME_ORIGIN,
        rv[ok][order] * KMS_TO_MS,
        err[ok][order] * KMS_TO_MS,
        n,
    )
    if transit_ids:
        tid = np.asarray(t["transit_id"], dtype=np.int64)
        out += (tid[ok][order],)
    return out


def write_gaia_epoch_rvs(xml_bytes, out_path, source_id):
    """Write the valid epoch RVs as an EXOZIPPy RV file; returns the number
    written (0 writes nothing)."""
    bjd, rv, err, n = read_gaia_epoch_rvs(xml_bytes, source_id)
    if len(bjd) == 0:
        return 0
    header = (
        f"Gaia DR4 epoch radial velocities (RVS, single-lined) of Gaia DR4 "
        f"{source_id}: {len(bjd)} of {n} transits (rv_validity_flag true, "
        f"no emission lines).\n"
        "Gaia Collaboration (2026), Gaia DR4; ESA/Gaia/DPAC.  Times are "
        "BJD in TCB (config: time_scale: tcb); RV and err in m/s\n"
        "(radial_velocity, radial_velocity_error), barycentric, on Gaia's "
        "absolute zero point.\n"
        "BJD_TCB  RV[m/s]  err[m/s]"
    )
    np.savetxt(
        out_path,
        np.column_stack([bjd, rv, err]),
        fmt=["%.6f", "%.2f", "%.2f"],
        header=header,
    )
    return len(bjd)


# The two components of EPOCH_PARAMETERS_RVS_DOUBLE: (file suffix, column
# suffix).
RVS_DOUBLE_COMPONENTS = ((1, "primary"), (2, "secondary"))


def read_gaia_epoch_rvs_double(xml_bytes, source_id=None):
    """The valid epoch RVs of both components of a DR4
    EPOCH_PARAMETERS_RVS_DOUBLE VOTable: ``({1: (bjd_tcb, rv_ms, err_ms),
    2: (...)}, n_rows)``, 1 the primary and 2 the secondary, each from the
    transits valid for that component."""
    what = "EPOCH_PARAMETERS_RVS_DOUBLE"
    t, timesys = _table(xml_bytes)
    _check_timesys(timesys, what)
    cols = ["source_id", "obs_time_rv"]
    for _, comp in RVS_DOUBLE_COMPONENTS:
        cols += [
            f"radial_velocity_{comp}",
            f"radial_velocity_{comp}_error",
            f"rv_validity_flag_{comp}",
        ]
    _require(t, cols, what)
    for col in cols:
        have = t[col].unit
        want = "d" if col == "obs_time_rv" else "km / s"
        if col.startswith(("radial", "obs")) and have is not None:
            if str(have) != want:
                raise ValueError(f"{what}: {col} is in {have}, not {want}.")
    if source_id is not None:
        t = t[np.asarray(t["source_id"], dtype=np.int64) == int(source_id)]
    n = len(t)
    time = _filled(t["obs_time_rv"], np.nan).astype(float)
    out = {}
    for k, comp in RVS_DOUBLE_COMPONENTS:
        rv = _filled(t[f"radial_velocity_{comp}"], np.nan).astype(float)
        err = _filled(t[f"radial_velocity_{comp}_error"], np.nan).astype(float)
        ok = _filled(t[f"rv_validity_flag_{comp}"], False).astype(bool)
        ok &= np.isfinite(time) & np.isfinite(rv) & np.isfinite(err)
        ok &= err > 0
        order = np.argsort(time[ok])
        out[k] = (
            time[ok][order] + GAIA_TIME_ORIGIN,
            rv[ok][order] * KMS_TO_MS,
            err[ok][order] * KMS_TO_MS,
        )
    return out, n


def rvs_double_name(source_id, k):
    """The RV file name of component ``k`` (1 primary, 2 secondary)."""
    return f"Gaia{source_id}.DR4.GaiaRVS_{k}.rv"


def write_gaia_epoch_rvs_double(xml_bytes, path, source_id):
    """Write one EXOZIPPy RV file per component of a double-lined source;
    returns ``{k: (file, n)}`` for the components with valid epochs."""
    comps, n = read_gaia_epoch_rvs_double(xml_bytes, source_id)
    out = {}
    for k, comp in RVS_DOUBLE_COMPONENTS:
        bjd, rv, err = comps[k]
        if len(bjd) == 0:
            continue
        fname = os.path.join(path, rvs_double_name(source_id, k))
        header = (
            f"Gaia DR4 epoch radial velocities (RVS, double-lined) of Gaia "
            f"DR4 {source_id}, the {comp} component: {len(bjd)} of {n} "
            f"transits (rv_validity_flag_{comp} true).\n"
            "Gaia Collaboration (2026), Gaia DR4; ESA/Gaia/DPAC.  Times are "
            "BJD in TCB (config: time_scale: tcb); RV and err in m/s\n"
            f"(radial_velocity_{comp}, radial_velocity_{comp}_error), "
            "barycentric.\n"
            "BJD_TCB  RV[m/s]  err[m/s]"
        )
        np.savetxt(
            fname,
            np.column_stack([bjd, rv, err]),
            fmt=["%.6f", "%.2f", "%.2f"],
            header=header,
        )
        out[k] = (fname, len(bjd))
    return out


# ----------------------------------------------------------------------
# Epoch photometry
# ----------------------------------------------------------------------
GAIA_PHOT_BANDS = ("g", "bp", "rp")


def read_gaia_epoch_photometry(xml_bytes, band, source_id=None):
    """``(bjd_tcb, flux, err)`` of one band (g, bp, rp) of a DR4
    EPOCH_PHOTOMETRY VOTable, median-normalized, finite transits only."""
    what = "EPOCH_PHOTOMETRY"
    if band not in GAIA_PHOT_BANDS:
        raise ValueError(
            f"band must be one of {GAIA_PHOT_BANDS}; got {band!r}"
        )
    t, timesys = _table(xml_bytes)
    _check_timesys(timesys, what)
    cols = [f"{band}_obs_time", f"{band}_flux", f"{band}_flux_error"]
    _require(t, ["source_id"] + cols, what)
    if source_id is not None:
        t = t[np.asarray(t["source_id"], dtype=np.int64) == int(source_id)]
    time, flux, err = (_filled(t[c], np.nan).astype(float) for c in cols)
    ok = (
        np.isfinite(time)
        & np.isfinite(flux)
        & np.isfinite(err)
        & (flux > 0)
        & (err > 0)
    )
    time, flux, err = time[ok], flux[ok], err[ok]
    order = np.argsort(time)
    time, flux, err = time[order], flux[order], err[order]
    if len(flux) == 0:
        return time, flux, err
    med = np.median(flux)
    return time + GAIA_TIME_ORIGIN, flux / med, err / med


def write_gaia_epoch_photometry(xml_bytes, path, source_id):
    """Write one normalized light curve per band; returns {band: (file,
    n)} for the bands with data.  File names follow getdata's
    ``nYYYYMMDD.<filter>.<telescope>.<target>.dat``."""
    import datetime

    out = {}
    for band in GAIA_PHOT_BANDS:
        bjd, flux, err = read_gaia_epoch_photometry(xml_bytes, band, source_id)
        if len(bjd) == 0:
            continue
        date = (
            datetime.datetime(2000, 1, 1)
            + datetime.timedelta(days=bjd[0] - 2451544.5)
        ).strftime("n%Y%m%d")
        fname = os.path.join(
            path, f"{date}.GaiaDR4_{band.upper()}.Gaia.Gaia{source_id}.dat"
        )
        np.savetxt(
            fname,
            np.column_stack([bjd, flux, err]),
            fmt=["%.6f", "%.7f", "%.7f"],
            header=(
                f"Gaia DR4 epoch photometry, {band.upper()} band, of Gaia "
                f"DR4 {source_id}; transit-averaged fluxes / their median.  "
                f"BJD_TCB (config: time_scale: tcb).\n"
                "Passband: the DR4 G/BP/RP curves (not in EXOZIPPy yet).\n"
                "BJD_TCB  flux  err"
            ),
        )
        out[band] = (fname, len(bjd))
    return out
