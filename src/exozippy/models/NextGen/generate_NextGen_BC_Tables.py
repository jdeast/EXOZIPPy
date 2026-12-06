"""
Build the shipped NextGen bolometric-correction tables from the
full-resolution BT-NextGen (AGSS2009) spectra.

Two steps, mirroring models/MIST/generate_MIST_EEP_Tables.py (see
README.md in this directory for the workflow):

1. Resample every raw spectrum on the (teff, logg, feh) grid of
   NextGen.grid.yaml onto the common R = 20000 wavelength grid and cache
   them as one parquet file per feh (``feh{+X.X}.spectra.parquet``, ~0.7 GB
   each) in SPECTRA_PROCESSED_PATH. Reading the ~13 MB ASCII spectra is
   the slow part (~1 s each, ~7000 of them), so it is done once; step 2
   can then be re-run for new filters in minutes. Incremental
   (process_missing_spectra): only the (teff, logg, feh) nodes the
   parquets do not hold yet are resampled.

2. Compute BC_X(teff, logg, feh, Av) with BolometricCorrection for every
   filter set in FILTER_SETS and write one table per facility,
   ``models/NextGen/BCs/{FACILITY}.bc.parquet`` (bc_grid.write_bc_table).
   Incremental on every axis and filter: only the (node, filter) cells
   the tables do not hold yet are computed (plan_bc_work), so extending
   NextGen.grid.yaml (e.g. to larger Av) or adding a filter to
   FILTER_SETS costs only the new cells.
"""

from __future__ import annotations

import datetime
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import yaml

from exozippy.components.sed.bc_grid import (
    _KEY_DECIMALS,
    BC_PARAM_COLS,
    DEFAULT_FILTER_ROOT,
    DEFAULT_MODEL_ROOT,
    GRID_KEY_COLS,
    _load_alias_table,
    bc_nodes_to_compute,
    bc_table_filter_columns,
    bc_table_path,
    ensure_bc_tables,
    facility_from_svo_name,
    read_bc_meta,
    read_bc_table,
    resolve_filter_name,
    write_bc_table,
)
from exozippy.components.sed.extinction import TABLE_RV
from exozippy.components.sed.magsys import MAGSYS_COLUMNS, magsys_table_path
from exozippy.filters.filter import Filter
from exozippy.models.NextGen.bc_tables import FBOL_TABLE
from exozippy.models.NextGen.bolometric_correction import (
    EXTINCTION,
    L0,
    NORMALIZATION,
    BolometricCorrection,
    _filter_set_data,
    bolometric_flux,
)
from exozippy.models.NextGen.nextgen_spectra import (
    SPECTRA_RAW_PATH_DEFAULT,
    WAVELENGTH_PTS,
    find_spectrum_file,
    process_spectrum,
)

logger = logging.getLogger(__name__)

try:
    from tqdm.auto import tqdm
except ImportError:

    def tqdm(iterable, **kwargs):
        return iterable


# -------------------------------------------------------------------
# Defining Default Paths / Settings
# -------------------------------------------------------------------

MODEL = "NextGen"

# replace with your path to where the resampled spectra should be cached
SPECTRA_PROCESSED_PATH_DEFAULT = Path(
    "/Volumes/Data/Spectra/BT-NextGen_AGSS2009_processed/"
)

# Fixed R_V of the tables' law (components/sed/extinction.py, TABLE_LAW;
# recorded per column as filter_meta "extinction")
RV = TABLE_RV

# Magnitude system of the zeropoints BolometricCorrection uses
MAG_SYSTEM = "Vega"

# Band-average weighting (see bolometric_correction.py's docstring):
# "detector" = per filter from its SVO DetectorType
FLUX_WEIGHTING = "detector"

# Filters to compute BCs for, grouped by facility (the facility must be the
# SVO id's prefix -- it names the output table). This is the list of every
# shipped column; add a filter here and re-run step 2 to ship a new one.
#
# Every column is VEGA-referenced (MAG_SYSTEM above), including the filters
# whose catalogs are natively AB (SLOAN, PAN-STARRS, GALEX, Euclid). The SED
# converts an AB row onto the column's Vega system with the column's
# m_AB - m_Vega offset, which write_magsys_table ships beside the tables
# together with each filter's NATIVE_SYSTEM below (review 1.9.1).
FILTER_SETS: Dict[str, List[str]] = {
    "2MASS": ["2MASS/2MASS.J", "2MASS/2MASS.H", "2MASS/2MASS.Ks"],
    "GAIA": [
        "GAIA/GAIA2r.G",
        "GAIA/GAIA2r.Gbp",
        "GAIA/GAIA2r.Grp",
        "GAIA/GAIA3.G",
        "GAIA/GAIA3.Gbp",
        "GAIA/GAIA3.Grp",
    ],
    "TYCHO": [
        # uses Grossmann et al 1995 for calibration
        "TYCHO/TYCHO.B",
        "TYCHO/TYCHO.V",
        # uses Bessell 2000 for calibration
        "TYCHO/TYCHO.B_bes",
        "TYCHO/TYCHO.V_bes",
        # uses Mann & von Braun 2014 for calibration
        "TYCHO/TYCHO.B_MvB",
        "TYCHO/TYCHO.V_MvB",
    ],
    "SLOAN": [
        "SLOAN/SDSS.u",
        "SLOAN/SDSS.g",
        "SLOAN/SDSS.r",
        "SLOAN/SDSS.i",
        "SLOAN/SDSS.z",
    ],
    "WISE": ["WISE/WISE.W1", "WISE/WISE.W2", "WISE/WISE.W3", "WISE/WISE.W4"],
    "GALEX": [
        "GALEX/GALEX.FUV",
        "GALEX/GALEX.NUV",
    ],
    "Generic": [
        # Cousins filters
        "Generic/Cousins.I",
        "Generic/Cousins.R",
        # Bessell filters
        "Generic/Bessell.U",
        "Generic/Bessell.B",
        "Generic/Bessell.V",
        "Generic/Bessell.R",
        "Generic/Bessell.I",
        # Stromgren filters
        "Generic/Stromgren.u",
        "Generic/Stromgren.v",
        "Generic/Stromgren.b",
        "Generic/Stromgren.y",
        # Johnson original generic filters
        "Generic/Johnson.U",
        "Generic/Johnson.B",
        "Generic/Johnson.V",
        "Generic/Johnson.R",
        "Generic/Johnson.I",
        "Generic/Johnson.J",
        "Generic/Johnson.M",
    ],
    "Keck": [
        "Keck/NIRC2.Kp",
        "Keck/NIRC2.J",
        "Keck/NIRC2.Brgamma",
        "Keck/NIRC2.H",
        "Keck/NIRC2.Ks",
    ],
    "TESS": ["TESS/TESS.Red"],
    # The full Roman WFI imaging set (master shipped these as a text table
    # built from the downsampled spectra by make_bc.py, an older generator
    # removed 2026-12).
    "Roman": [
        "Roman/WFI.F062",
        "Roman/WFI.F087",
        "Roman/WFI.F106",
        "Roman/WFI.F129",
        "Roman/WFI.F146",
        "Roman/WFI.F158",
        "Roman/WFI.F184",
        "Roman/WFI.F213",
    ],
    "Gemini": [
        "Gemini/Zorro.EO_562",
        "Gemini/Zorro.EO_832",
    ],
    "PAN-STARRS": [
        "PAN-STARRS/PS1.g",
        "PAN-STARRS/PS1.r",
        "PAN-STARRS/PS1.i",
        "PAN-STARRS/PS1.z",
    ],
    "Kepler": ["Kepler/Kepler.K"],
    "Euclid": [
        "Euclid/NISP.Y",
        "Euclid/NISP.J",
        "Euclid/NISP.H",
        # Euclid Q2 VIS photometry of the Roman-bulge events (BC-2026-10-26)
        "Euclid/VIS.vis",
    ],
    # The Roman-bulge microlensing SEDs (BC-2026-10-26, review 8.6.37):
    # HST GO 17776 (THOR) and GO 17923 photometry, VVV / VIRAC and DECaPS2
    # catalog photometry.
    "HST": [
        "HST/ACS_WFC.F606W",
        "HST/ACS_WFC.F814W",
        "HST/WFC3_UVIS1.F606W",
        "HST/WFC3_UVIS1.F814W",
        "HST/WFC3_UVIS2.F606W",
        "HST/WFC3_UVIS2.F814W",
        "HST/WFC3_IR.F098M",
        "HST/WFC3_IR.F127M",
        "HST/WFC3_IR.F139M",
        "HST/WFC3_IR.F153M",
        "HST/WFC3_IR.F167N",
    ],
    "VISTA": [
        "Paranal/VISTA.Z",
        "Paranal/VISTA.Y",
        "Paranal/VISTA.J",
        "Paranal/VISTA.H",
        "Paranal/VISTA.Ks",
    ],
    "DECam": [
        "CTIO/DECam.g",
        "CTIO/DECam.r",
        "CTIO/DECam.i",
        "CTIO/DECam.z",
        "CTIO/DECam.Y",
    ],
    # BC-2026-10-26 item 6: every mulensinstrument band needed a BC column
    # once an sed: block was on (since 2026-11 only a band whose SED flux is
    # read does, and a missing one is synthesized -- components/sed/sed.md),
    # and MOA-II's wide red band is the one SVO
    # carries (MOA/MOA-II.R; there is no MOA-II.Red id).  IRAC.I1 for
    # OGLE-2017-BLG-1275's Spitzer source flux, UKIDSS H for catalog rows.
    "MOA": ["MOA/MOA-II.R"],
    "Spitzer": ["Spitzer/IRAC.I1"],
    "UKIRT": ["UKIRT/UKIDSS.H"],
}


# The magnitude system each filter's catalogs publish in -- what an SED row
# with no `magsys:` means (JDE ruling 2026-10-01).  Every FILTER_SETS entry
# must have one (_check_filter_sets); "" declares that the filter has NO
# native system, so a row in it must state one.  Where MIST's
# filters/filter_magsys.txt lists the filter, the two must agree
# (magsys_table raises otherwise).  SVO's own `MagSys` field is not usable
# for this: it reads "Vega" for SDSS, PS1 and GALEX alike.
NATIVE_SYSTEM: Dict[str, str] = {
    **{f: "Vega" for f in FILTER_SETS["2MASS"]},  # Cohen+2003
    **{f: "Vega" for f in FILTER_SETS["GAIA"]},  # Gaia VEGAMAG
    **{f: "Vega" for f in FILTER_SETS["TYCHO"]},
    **{f: "AB" for f in FILTER_SETS["SLOAN"]},  # Fukugita+1996
    **{f: "Vega" for f in FILTER_SETS["WISE"]},  # Wright+2010
    **{f: "AB" for f in FILTER_SETS["GALEX"]},  # Morrissey+2007
    **{f: "Vega" for f in FILTER_SETS["Generic"]},
    **{f: "Vega" for f in FILTER_SETS["Keck"]},
    **{f: "Vega" for f in FILTER_SETS["TESS"]},  # TIC Tmag
    # Roman WFI: AB -- Roman photometry will be delivered in AB magnitudes
    # (email from Alison Duck, 2026-10-01).  MIST's filter_magsys.txt
    # carries its WFIRST_* columns as Vega, but under different column names
    # (WFIRST_R062 vs our WFI_F062), so magsys_table's MIST cross-check does
    # not compare them; the email is the authority here.
    **{f: "AB" for f in FILTER_SETS["Roman"]},
    # Zorro speckle photometry is a contrast between two stars, where the
    # system cancels; an absolute Zorro magnitude has no catalog to follow.
    **{f: "" for f in FILTER_SETS["Gemini"]},
    **{f: "AB" for f in FILTER_SETS["PAN-STARRS"]},  # Tonry+2012
    # Kepler Kp: UNRESOLVED (JDE 2026-10-01: "I'm not sure about the
    # Roman/Kepler system. Raise until we figure it out." -- Roman since
    # resolved, above).  KIC Kp is built from SDSS-like g r i, while MIST
    # carries Kp as Vega.  No native system, so a row must state one.
    **{f: "" for f in FILTER_SETS["Kepler"]},
    **{f: "AB" for f in FILTER_SETS["Euclid"]},
    # THOR (GO 17776) publishes VEGAMAG columns, as does the KMT-2016-0212
    # calibration (radish, 2026-10-26); a row may still state its own system.
    **{f: "Vega" for f in FILTER_SETS["HST"]},
    **{f: "Vega" for f in FILTER_SETS["VISTA"]},  # VVV / VIRAC
    **{f: "AB" for f in FILTER_SETS["DECam"]},  # DECaPS2
    # MOA photometry is instrumental and calibrated per event against a
    # catalog; Vega is the convention radish asked for (2026-10-26).
    **{f: "Vega" for f in FILTER_SETS["MOA"]},
    **{f: "Vega" for f in FILTER_SETS["Spitzer"]},  # IRAC Vega (Reach+2005)
    **{f: "Vega" for f in FILTER_SETS["UKIRT"]},  # UKIDSS Vega (Hewett+2006)
}


def read_grid_yaml(model_root: Path | str = DEFAULT_MODEL_ROOT) -> dict:
    """The (teff, logg, feh, av) axes the tables are built on."""
    path = Path(model_root) / MODEL / "BCs" / f"{MODEL}.grid.yaml"
    with open(path, "r") as f:
        grid = yaml.safe_load(f)["grid"]
    return {k: np.array(v, dtype=float) for k, v in grid.items()}


# -------------------------------------------------------------------
# Step 1: Resample Raw Spectra into Per-feh Parquet Files
# -------------------------------------------------------------------


def _node_key(teff, logg) -> tuple:
    """A (teff, logg) node, rounded like the BC table keys."""
    return (
        round(float(teff), _KEY_DECIMALS),
        round(float(logg), _KEY_DECIMALS),
    )


def _processed_filename(feh: float) -> str:
    return f"feh{feh:+.1f}.spectra.parquet"


def process_raw_spectra_for_feh(
    feh: float,
    teff_pts: Sequence[float],
    logg_pts: Sequence[float],
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
    processed_path: Path = SPECTRA_PROCESSED_PATH_DEFAULT,
    n_workers: int = 4,
    save: bool = True,
    only_nodes: Sequence[tuple] | None = None,
) -> pd.DataFrame:
    """
    Resample the raw spectrum of every (teff, logg) node at one feh onto
    nextgen_spectra.WAVELENGTH_PTS, taking the first alpha in
    ALPHA_GRID_PTS order that has a spectrum on disk.

    `only_nodes`, a collection of (teff, logg) pairs, restricts the work
    to those nodes (process_missing_spectra passes the ones a feh's
    parquet does not hold yet). With `save`, the result is written as that
    feh's parquet -- so a partial run should go through
    process_missing_spectra, which merges instead.

    Returns (and optionally saves) a DataFrame with one row per node:
    teff, logg, feh, alpha, flux (F_lambda in erg/s/cm^2/A, an array on
    WAVELENGTH_PTS).
    """
    only = (
        None
        if only_nodes is None
        else {_node_key(t, g) for t, g in only_nodes}
    )
    nodes = []
    missing = []
    for teff in teff_pts:
        for logg in logg_pts:
            if only is not None and _node_key(teff, logg) not in only:
                continue
            try:
                alpha, path = find_spectrum_file(teff, logg, feh, raw_path)
            except FileNotFoundError:
                missing.append((teff, logg))
                continue
            nodes.append((float(teff), float(logg), alpha, path))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} (teff, logg) nodes at feh={feh} have no raw "
            f"spectrum in {raw_path} at any alpha: {missing}"
        )

    paths = [path for *_, path in nodes]
    desc = f"feh{feh:+.1f}"
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            fluxes = list(
                tqdm(
                    pool.map(process_spectrum, paths, chunksize=4),
                    total=len(paths),
                    desc=desc,
                    leave=False,
                )
            )
    else:
        fluxes = [
            process_spectrum(p) for p in tqdm(paths, desc=desc, leave=False)
        ]

    df = pd.DataFrame(
        {
            "teff": [n[0] for n in nodes],
            "logg": [n[1] for n in nodes],
            "feh": float(feh),
            "alpha": [n[2] for n in nodes],
            "flux": fluxes,
        }
    )
    df.attrs["meta"] = {
        "model": "BT-NextGen (AGSS2009)",
        "raw_path": str(raw_path),
        "flux_unit": "erg/s/cm^2/A",
        "wavelength_unit": "Angstrom",
        "wavelength_resolution": Filter.RESOLUTION,
        "wavelength_min_micron": Filter._LAMBDA_MIN,
        "wavelength_max_micron": Filter._LAMBDA_MAX,
        "n_wavelength": len(WAVELENGTH_PTS),
    }

    if save:
        processed_path.mkdir(parents=True, exist_ok=True)
        df.to_parquet(
            processed_path / _processed_filename(feh), compression="snappy"
        )

    return df


def process_missing_spectra(
    grid: dict | None = None,
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
    processed_path: Path = SPECTRA_PROCESSED_PATH_DEFAULT,
    n_workers: int = 4,
    skip_unavailable: bool = False,
) -> Dict[float, int]:
    """
    Step 1, incrementally: bring every feh parquet up to the (teff, logg,
    feh) axes of `grid` (default: NextGen.grid.yaml), resampling ONLY the
    nodes it does not hold yet.

    Only the teff/logg columns of an existing parquet are read to find
    what it holds; the flux column is read (and the file rewritten) only
    when there is something to add. The Av axis needs no spectra, so an
    extension along Av alone makes this a no-op.

    The raw grid is not a rectangle (logg 5.5 stops at 5000 K).  With
    ``skip_unavailable`` the nodes SVO's index does not list at any alpha
    (fetch_raw_spectra.available_nodes, the pipeline's authority on what
    exists) are left out instead of raising; pad_missing_nodes then fills
    their BC rows from the nearest lower-gravity plane.

    Returns {feh: number of nodes processed}.
    """
    grid = read_grid_yaml() if grid is None else grid
    unavailable = set()
    if skip_unavailable:
        from exozippy.models.NextGen.fetch_raw_spectra import (
            available_nodes,
            svo_index,
        )

        exists = available_nodes(svo_index(raw_path))
        unavailable = {
            (float(t), float(g), float(z))
            for z in grid["feh"]
            for g in grid["logg"]
            for t in grid["teff"]
            if (round(float(t), 6), round(float(g), 6), round(float(z), 6))
            not in exists
        }
        if unavailable:
            print(
                f"{len(unavailable)} grid node(s) have no BT-NextGen spectrum "
                f"on SVO at any alpha and are skipped (pad_missing_nodes "
                f"fills their BC rows)"
            )
    done = {}
    for feh in grid["feh"]:
        path = processed_path / _processed_filename(feh)
        want = {
            _node_key(t, g)
            for t in grid["teff"]
            for g in grid["logg"]
            if (float(t), float(g), float(feh)) not in unavailable
        }
        if path.exists():
            have = pd.read_parquet(path, columns=["teff", "logg"])
            want -= {_node_key(t, g) for t, g in zip(have.teff, have.logg)}
        if not want:
            print(f"feh={feh:+.1f}: every node already processed")
            done[float(feh)] = 0
            continue
        print(f"feh={feh:+.1f}: processing {len(want)} missing node(s)")
        df_new = process_raw_spectra_for_feh(
            feh,
            grid["teff"],
            grid["logg"],
            raw_path=raw_path,
            processed_path=processed_path,
            n_workers=n_workers,
            save=False,
            only_nodes=want,
        )
        if path.exists():
            df_old = load_processed_spectra(feh, processed_path)
            meta = df_old.attrs.get("meta", {})
            df_new = pd.concat([df_old, df_new], ignore_index=True)
            df_new.attrs["meta"] = meta
        df_new = df_new.sort_values(["teff", "logg"]).reset_index(drop=True)
        processed_path.mkdir(parents=True, exist_ok=True)
        df_new.to_parquet(path, compression="snappy")
        done[float(feh)] = len(want)
    return done


def load_processed_spectra(
    feh: float, processed_path: Path = SPECTRA_PROCESSED_PATH_DEFAULT
) -> pd.DataFrame:
    """Read one step-1 parquet, checking its wavelength grid is current."""
    path = processed_path / _processed_filename(feh)
    df = pd.read_parquet(path, engine="pyarrow")
    n_wave = df.attrs.get("meta", {}).get("n_wavelength")
    if n_wave != len(WAVELENGTH_PTS):
        raise ValueError(
            f"{path} was resampled onto {n_wave} wavelengths, but the "
            f"current grid has {len(WAVELENGTH_PTS)}; re-run step 1 for it."
        )
    return df


# -------------------------------------------------------------------
# Step 2: Compute and Write the BC Tables
# -------------------------------------------------------------------


def _check_filter_sets(filter_sets: Dict[str, List[str]]) -> None:
    for facility, filters in filter_sets.items():
        wrong = [f for f in filters if facility_from_svo_name(f) != facility]
        if wrong:
            raise ValueError(
                f"Filter set '{facility}' contains {wrong}, whose SVO "
                f"facility prefix is not '{facility}'. Group filters by "
                f"their SVO prefix -- it names the table they are read from."
            )


def _index_spectra(df_spec: pd.DataFrame) -> pd.DataFrame:
    """Index a step-1 frame by its (teff, logg) node, rounded like the BC
    table keys. Rounds the index only -- the flux column is ~0.7 GB."""
    df_spec = df_spec.set_index(["teff", "logg"])
    df_spec.index = pd.MultiIndex.from_arrays(
        [
            np.round(
                df_spec.index.get_level_values(n).astype(float),
                _KEY_DECIMALS,
            )
            for n in ("teff", "logg")
        ],
        names=["teff", "logg"],
    )
    return df_spec


# Provenance a column must carry for its existing values to count as
# already computed by THIS pipeline. A column written by another pipeline --
# e.g. make_bc.py, an older generator removed 2026-12 that used the
# downsampled Zenodo spectra, whose columns old tables may still hold -- or
# converted from the legacy text tables is
# replaced in full rather than extended, so no column ends up mixing two
# pipelines.
GENERATOR = "models/NextGen/generate_NextGen_BC_Tables.py"
SPECTRA_TAG = (
    "BT-NextGen (AGSS2009), full resolution resampled to "
    f"R={Filter.RESOLUTION}"
)


def _reusable(filter_meta: dict) -> bool:
    # "normalization" since review 8.9.13: a column normalized by sigma
    # Teff^4 (every column before it, including a synthesized cache
    # column) is not current and is recomputed in full.  "extinction"
    # since 2026-12 (one law, components/sed/extinction.py): a column
    # reddened with models/extinction_law.ascii is not current either.
    return (
        filter_meta.get("generator") == GENERATOR
        and filter_meta.get("spectra") == SPECTRA_TAG
        and filter_meta.get("normalization") == NORMALIZATION
        and filter_meta.get("extinction") == EXTINCTION
    )


def plan_bc_work(
    filter_sets: Dict[str, List[str]] = FILTER_SETS,
    model_root: Path = DEFAULT_MODEL_ROOT,
    overwrite: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    What generate_bc_tables would compute, without computing it.

    Returns {facility: DataFrame} with one row per (teff, logg, feh, Av)
    node of NextGen.grid.yaml at which at least one of the facility's
    filters is still missing, and one boolean column per filter (MIST
    column name; True = compute that cell). A facility with nothing to do
    is left out. `overwrite=True` plans every cell.
    """
    _check_filter_sets(filter_sets)
    grid = read_grid_yaml(model_root)
    alias_df = _load_alias_table()
    reusable = (lambda meta: False) if overwrite else _reusable

    # The tables are published on Zenodo, not tracked (models/NextGen/
    # bc_tables.py): fetch any that are absent BEFORE planning, or a fresh
    # checkout would plan -- and then write -- a facility's table from
    # scratch holding only the columns asked for here, dropping every other
    # published column.  allow_local_changes: this pipeline merges into
    # these files, so a table that already differs from the pin (an
    # interrupted run being resumed) is its own work, not corruption.
    ensure_bc_tables(
        model_root, MODEL, list(filter_sets), allow_local_changes=True
    )

    plan = {}
    for fac, filters in filter_sets.items():
        cols = [
            resolve_filter_name(f, alias_df, alias="MIST") for f in filters
        ]
        todo = bc_nodes_to_compute(
            bc_table_path(model_root, MODEL, fac), grid, cols, reusable
        )
        if len(todo):
            plan[fac] = todo
    return plan


def _summarize_plan(plan: Dict[str, pd.DataFrame], n_nodes: int) -> None:
    if not plan:
        logger.debug(
            "Every requested BC column is already computed; nothing to do."
        )
        return
    for fac, todo in plan.items():
        cols = [c for c in todo.columns if c not in GRID_KEY_COLS]
        counts = ", ".join(f"{c}: {int(todo[c].sum())}" for c in cols)
        logger.debug(
            f"{fac}: cells to compute (of {n_nodes} grid nodes) -- {counts}"
        )


def generate_bc_tables(
    filter_sets: Dict[str, List[str]] = FILTER_SETS,
    processed_path: Path = SPECTRA_PROCESSED_PATH_DEFAULT,
    model_root: Path = DEFAULT_MODEL_ROOT,
    save: bool = True,
    overwrite: bool = False,
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
    unavailable: Sequence[tuple] | None = None,
    native_systems: Dict[str, str] | None = None,
) -> Dict[str, pd.DataFrame]:
    """
    Compute BCs for every filter set on the NextGen.grid.yaml axes from
    the step-1 spectra and write one table per facility -- computing ONLY
    the (node, filter) cells the tables do not already hold.

    Incremental on every axis: add Av (or teff, logg, feh) values to
    NextGen.grid.yaml, or filters to a facility's list, and re-run; the
    existing cells are read from the tables (plan_bc_work) and skipped.
    A [Fe/H] with nothing to compute is never loaded, and at each node
    BolometricCorrection runs only for the filters and Av values missing
    there. Existing values are never rewritten: new cells are merged in
    cell by cell (write_bc_table), and each table is checkpointed after
    every [Fe/H], so an interrupted run resumes where it stopped.

    A column this pipeline did not write (the removed make_bc.py, legacy
    conversion) is
    recomputed in full; `overwrite=True` recomputes everything.

    feh is the outer loop so each (large) processed-spectra file is read
    once for all filter sets.

    A grid node SVO lists NO spectrum for (`unavailable_grid_nodes`, read
    from the SVO index cached under `raw_path`) is padded here
    (`_pad_spectrum`): an INTERIOR hole -- both Teff neighbours on the grid
    have a spectrum at the same (logg, feh); four such nodes, whose SVO
    files are empty -- from the spectrum linearly interpolated along Teff;
    any other (the hot end of the logg 5.5 plane) exactly as
    `pad_missing_nodes` pads it, from the spectrum of the nearest
    lower-gravity node, which gives the same numbers as copying that
    node's rows (a BC depends on its node only through the spectrum).  The
    node is recorded in the table's ``meta["padding"]`` with the columns
    padded there.  This is what
    lets a NEW column be added to a table whose padded rows already exist
    -- pad_missing_nodes skips a node it padded before, so it cannot fill
    a column that did not exist then.  A node missing from the processed
    spectra that SVO DOES list is still an error (step 1 is unfinished).

    `unavailable`, when given, is that set of (teff, logg, feh) nodes
    stated by the caller instead of read from SVO's index: the on-the-fly
    synthesis (bc_synthesis.py) derives it from the PUBLISHED step-1 bundle,
    which is a complete step-1 product by construction (every node SVO lists
    was processed), so a node it lacks is one SVO has no spectrum for -- and
    a fit then needs no SVO index and no network beyond the bundle.
    `native_systems` ({svo id: "Vega" | "AB" | ""}) extends NATIVE_SYSTEM
    for filters outside FILTER_SETS (passed on to write_magsys_table).

    Returns {facility: DataFrame of the newly computed cells} (NaN where a
    cell was not computed).
    """
    grid = read_grid_yaml(model_root)
    plan = plan_bc_work(filter_sets, model_root, overwrite=overwrite)
    _summarize_plan(plan, int(np.prod([len(v) for v in grid.values()])))

    alias_df = _load_alias_table()
    svo_of = {
        fac: {resolve_filter_name(f, alias_df, alias="MIST"): f for f in fs}
        for fac, fs in filter_sets.items()
    }
    generated = datetime.date.today().isoformat()
    table_meta = {
        "mag_system": MAG_SYSTEM,
        "Rv": RV,
        "L0_W": L0,
        "model": MODEL,
        "normalization": NORMALIZATION,
        "extinction": EXTINCTION,
    }

    # Existing columns this run recomputes from scratch (written by another
    # pipeline, or everything under overwrite): their old values are
    # dropped on the facility's first checkpoint, so an interrupted run
    # never leaves old-pipeline cells under this pipeline's metadata.
    reusable = (lambda meta: False) if overwrite else _reusable
    to_replace = {}
    for fac in plan:
        path = bc_table_path(model_root, MODEL, fac)
        if path.is_file():
            fmeta = read_bc_meta(path).get("filters", {})
            to_replace[fac] = [
                c
                for c in bc_table_filter_columns(path)
                if c in svo_of[fac] and not reusable(fmeta.get(c, {}))
            ]

    # The padded nodes: SVO's index is the authority (read lazily, only
    # when a node is missing locally, so a complete run needs no index).
    key = lambda *v: tuple(round(float(x), _KEY_DECIMALS) for x in v)
    if unavailable is not None:
        unavailable = {key(*n) for n in unavailable}
    padding = {}
    existing_alpha = {}
    for fac in plan:
        path = bc_table_path(model_root, MODEL, fac)
        old = read_bc_meta(path).get("padding", []) if path.is_file() else []
        padding[fac] = {key(p["teff"], p["logg"], p["feh"]): p for p in old}

    out: Dict[str, list] = {fac: [] for fac in plan}
    fehs = sorted({f for todo in plan.values() for f in todo["feh"].unique()})
    for feh in tqdm(fehs, desc="feh"):
        df_spec = _index_spectra(load_processed_spectra(feh, processed_path))
        for fac, todo in plan.items():
            cols = [c for c in todo.columns if c not in GRID_KEY_COLS]
            sub = todo[todo["feh"] == feh]
            recs, filter_meta = [], {}
            for (teff, logg), node in sub.groupby(["teff", "logg"]):
                need = node[cols]
                ncols = [c for c in cols if need[c].any()]
                try:
                    row = df_spec.loc[(teff, logg)]
                except KeyError:
                    if unavailable is None:
                        unavailable = {
                            key(*n)
                            for n in unavailable_grid_nodes(grid, raw_path)
                        }
                    if key(teff, logg, feh) not in unavailable:
                        raise FileNotFoundError(
                            f"No step-1 spectrum for teff={teff}, logg={logg}, "
                            f"feh={feh} in {processed_path}; re-run step 1 "
                            f"(it processes only the missing nodes)."
                        ) from None
                    row, record = _pad_spectrum(
                        df_spec, grid, teff, logg, feh, processed_path
                    )
                    k = key(teff, logg, feh)
                    if k not in padding[fac]:
                        padding[fac][k] = {**record, "columns": list(ncols)}
                    if existing_alpha.get(fac) is None:
                        existing_alpha[fac] = _table_alphas(
                            bc_table_path(model_root, MODEL, fac)
                        )
                    if k in existing_alpha[fac]:
                        # The row's other columns come from the spectrum
                        # the published table used; keep their label.
                        row = {**row, "alpha": existing_alpha[fac][k]}
                av = node["Av"].values
                bc_obj = BolometricCorrection(
                    [svo_of[fac][c] for c in ncols],
                    {"teff": teff, "logg": logg, "feh": feh, "av": av},
                    spectrum=(float(row["alpha"]), np.asarray(row["flux"])),
                    weighting=FLUX_WEIGHTING,
                )
                if list(bc_obj.filters_MIST) != ncols:
                    raise RuntimeError(
                        f"BolometricCorrection named the columns "
                        f"{bc_obj.filters_MIST}, expected {ncols}."
                    )
                # Keep only the cells that were missing; NaN leaves the
                # table's existing value in place.
                vals = np.where(need[ncols].values, bc_obj.BC_by_av, np.nan)
                for a, v in zip(av, vals):
                    recs.append(
                        {
                            "teff": teff,
                            "logg": logg,
                            "feh": feh,
                            "alpha": bc_obj.alpha,
                            "Av": a,
                            "Rv": RV,
                            **dict(zip(ncols, v)),
                        }
                    )
                for col, svo_id, zp, weighting in zip(
                    ncols,
                    bc_obj.filters_SVO,
                    bc_obj.filter_zero_pts,
                    bc_obj.filter_weightings,
                ):
                    filter_meta[col] = {
                        "svo_id": svo_id,
                        "zeropoint_Fl_Vega": float(zp),
                        "flux_weighting": weighting,
                        "spectra": SPECTRA_TAG,
                        "generator": GENERATOR,
                        "normalization": NORMALIZATION,
                        "extinction": EXTINCTION,
                        "generated": generated,
                    }
            if not recs:
                continue
            df = pd.DataFrame(recs)
            df = df[BC_PARAM_COLS + [c for c in cols if c in filter_meta]]
            out[fac].append(df)
            if save:
                # Checkpoint: this [Fe/H]'s cells are on disk before the
                # next [Fe/H] is started.
                path = bc_table_path(model_root, MODEL, fac)
                write_bc_table(
                    df,
                    path,
                    filter_meta,
                    table_meta={
                        "facility": fac,
                        **table_meta,
                        **(
                            {"padding": list(padding[fac].values())}
                            if padding[fac]
                            else {}
                        ),
                    },
                    allow_new_nodes=True,
                    replace_columns=to_replace.pop(fac, ()),
                )
        del df_spec

    if save:
        for fac in out:
            logger.debug(f"Wrote {bc_table_path(model_root, MODEL, fac)}")
        # The offsets are a property of the columns just written (profile,
        # weighting, zeropoint), so they are rewritten with them -- a
        # regenerated column cannot keep a stale offset.
        write_magsys_table(filter_sets, model_root, native_systems)
    return {
        fac: pd.concat(frames, ignore_index=True)
        for fac, frames in out.items()
        if frames
    }


# -------------------------------------------------------------------
# Padding: the grid nodes no spectrum exists for
# -------------------------------------------------------------------


def _pad_spectrum(df_spec, grid, teff, logg, feh, processed_path):
    """The (alpha, flux) row to compute an unavailable node's BCs from,
    and the padding record naming its source.

    An interior hole (both Teff grid neighbours have a spectrum at this
    logg) takes the spectrum linearly interpolated along Teff -- far
    closer to the missing model than a plane 0.5 dex away in gravity.
    Anything else takes the nearest lower-gravity spectrum (the
    pad_missing_nodes rule).  Raises when neither exists.
    """
    teffs = sorted(float(t) for t in grid["teff"])
    i = teffs.index(float(teff))
    if 0 < i < len(teffs) - 1:
        t0, t1 = teffs[i - 1], teffs[i + 1]
        if (t0, logg) in df_spec.index and (t1, logg) in df_spec.index:
            r0, r1 = df_spec.loc[(t0, logg)], df_spec.loc[(t1, logg)]
            if float(r0["alpha"]) != float(r1["alpha"]):
                raise ValueError(
                    f"Cannot interpolate teff={teff}, logg={logg}, feh={feh}: "
                    f"its Teff neighbours have alpha {r0['alpha']} and "
                    f"{r1['alpha']}."
                )
            w = (float(teff) - t0) / (t1 - t0)
            flux = (1 - w) * np.asarray(r0["flux"]) + w * np.asarray(
                r1["flux"]
            )
            row = {"alpha": float(r0["alpha"]), "flux": flux}
            record = {
                "teff": float(teff),
                "logg": float(logg),
                "feh": float(feh),
                "from_teff": [t0, t1],
            }
            return row, record
    lower = [g for t, g in df_spec.index if t == teff and g < logg]
    if not lower:
        raise ValueError(
            f"No spectrum to pad teff={teff}, logg={logg}, feh={feh} from in "
            f"{processed_path}: no Teff neighbours on both sides and no "
            f"lower-gravity plane."
        )
    source = max(lower)
    r = df_spec.loc[(teff, source)]
    row = {"alpha": float(r["alpha"]), "flux": np.asarray(r["flux"])}
    record = {
        "teff": float(teff),
        "logg": float(logg),
        "feh": float(feh),
        "from_logg": float(source),
    }
    return row, record


# -------------------------------------------------------------------
# The per-node bolometric flux (review 8.9.13)
# -------------------------------------------------------------------

FBOL_COLUMNS = [
    "teff",
    "logg",
    "feh",
    "alpha",
    "fbol",
    "fbol_over_sigmaT4",
    "source",
]


def fbol_table_path(model_root: Path | str = DEFAULT_MODEL_ROOT) -> Path:
    return Path(model_root) / MODEL / "BCs" / FBOL_TABLE


def write_fbol_table(
    processed_path: Path = SPECTRA_PROCESSED_PATH_DEFAULT,
    model_root: Path = DEFAULT_MODEL_ROOT,
    unavailable: Sequence[tuple] | None = None,
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """The bolometric flux of the spectrum behind every grid node, the
    normalization of every BC column (``bolometric_correction.
    bolometric_flux``), written to ``BCs/NextGen.fbol.parquet``.

    One row per (teff, logg, feh) node of NextGen.grid.yaml: ``fbol``
    (erg/s/cm^2, at the model's outer radius), ``fbol_over_sigmaT4`` and
    ``source`` -- ``"own"``, or for a node no spectrum exists for the
    spectrum step 2 computes it from (``_pad_spectrum``): ``"from_logg
    <g>"`` for the hot end of the logg 5.5 plane, ``"from_teff <t0>
    <t1>"`` for the four interior holes, whose F_bol is then that of the
    spectrum linearly interpolated along Teff (the one the runtime grid
    and every column added since #495 use; the tables' older columns hold
    values from the original spectra SVO no longer serves, whose F_bol is
    unknown).  ``alpha`` is the [alpha/Fe] of the spectrum used.

    A ONE-TIME product published with the tables: no consumer integrates
    a spectrum for F_bol at fit or load time (``spectral_bc.py`` and the
    SED figure read this table).  `unavailable` as for
    ``generate_bc_tables`` (the synthesis passes the bundle's own list).
    """
    grid = read_grid_yaml(model_root)
    key = lambda *v: tuple(round(float(x), _KEY_DECIMALS) for x in v)
    if unavailable is not None:
        unavailable = {key(*n) for n in unavailable}
    from astropy import constants as const

    sigma_cgs = const.sigma_sb.cgs.value
    recs = []
    for feh in tqdm(grid["feh"], desc="feh"):
        df_spec = _index_spectra(load_processed_spectra(feh, processed_path))
        for logg in grid["logg"]:
            for teff in grid["teff"]:
                teff, logg = float(teff), float(logg)
                k = (round(teff, _KEY_DECIMALS), round(logg, _KEY_DECIMALS))
                if k in df_spec.index:
                    r = df_spec.loc[k]
                    alpha, flux, source = r["alpha"], r["flux"], "own"
                else:
                    if unavailable is None:
                        unavailable = {
                            key(*n)
                            for n in unavailable_grid_nodes(grid, raw_path)
                        }
                    if key(teff, logg, feh) not in unavailable:
                        raise FileNotFoundError(
                            f"No step-1 spectrum for teff={teff}, "
                            f"logg={logg}, feh={feh} in {processed_path}; "
                            f"re-run step 1."
                        )
                    row, record = _pad_spectrum(
                        df_spec, grid, teff, logg, feh, processed_path
                    )
                    alpha, flux = row["alpha"], row["flux"]
                    if "from_teff" in record:
                        t0, t1 = record["from_teff"]
                        source = f"from_teff {t0:g} {t1:g}"
                    else:
                        source = f"from_logg {record['from_logg']:g}"
                fbol = float(bolometric_flux(WAVELENGTH_PTS, flux))
                recs.append(
                    (
                        teff,
                        logg,
                        float(feh),
                        float(alpha),
                        fbol,
                        fbol / (sigma_cgs * teff**4),
                        source,
                    )
                )
        del df_spec
    df = pd.DataFrame(recs, columns=FBOL_COLUMNS)
    df = df.sort_values(["feh", "logg", "teff"]).reset_index(drop=True)
    df.attrs = {
        "meta": {
            "model": MODEL,
            "quantity": (
                "fbol: the spectrum's own bolometric flux, erg/s/cm^2 "
                "(F_lambda at the model's outer radius); "
                "fbol_over_sigmaT4 = fbol / (sigma_SB teff^4)"
            ),
            "normalization": NORMALIZATION,
            "spectra": SPECTRA_TAG,
            "generator": GENERATOR + " (write_fbol_table)",
            "generated": datetime.date.today().isoformat(),
            "padding": (
                "source 'from_logg g': no spectrum exists, F_bol of the "
                "nearest lower-gravity spectrum the BC rows were padded "
                "from; 'from_teff t0 t1': one of the four interior nodes "
                "SVO serves no spectrum for, F_bol of the spectrum "
                "linearly interpolated between the two Teff neighbours "
                "(_pad_spectrum)"
            ),
        }
    }
    out = fbol_table_path(model_root) if out_path is None else Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out)
    return df


def _table_alphas(path) -> dict:
    """{(teff, logg, feh): alpha} of a table's rows (empty if no table)."""
    if not Path(path).is_file():
        return {}
    df = read_bc_table(path)
    return {
        tuple(round(float(x), _KEY_DECIMALS) for x in (t, g, z)): float(a)
        for t, g, z, a in zip(df.teff, df.logg, df.feh, df.alpha)
    }


def unavailable_grid_nodes(
    grid: dict | None = None,
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
) -> list:
    """The (teff, logg, feh) nodes of `grid` that SVO lists no BT-NextGen
    spectrum for at any alpha -- the index is the authority, never the
    local raw directory, which is empty on most machines."""
    from exozippy.models.NextGen.fetch_raw_spectra import (
        available_nodes,
        svo_index,
    )

    grid = read_grid_yaml() if grid is None else grid
    exists = available_nodes(svo_index(raw_path))
    return [
        (float(t), float(g), float(z))
        for z in grid["feh"]
        for g in grid["logg"]
        for t in grid["teff"]
        if (round(float(t), 6), round(float(g), 6), round(float(z), 6))
        not in exists
    ]


def pad_missing_nodes(
    filter_sets: Dict[str, List[str]] = FILTER_SETS,
    model_root: Path = DEFAULT_MODEL_ROOT,
    raw_path: Path = SPECTRA_RAW_PATH_DEFAULT,
    grid: dict | None = None,
    save: bool = True,
) -> Dict[str, int]:
    """
    Fill the BC rows of the grid nodes NO spectrum exists for from the
    nearest lower-gravity plane that has one, so the tables stay a full
    rectangle on the extended logg axis.

    Why.  BT-NextGen's raw grid is ragged: the logg 5.5 plane exists only
    to 5000 K (logg 6.0 to 4000 K).  The loader (bc_grid.complete_axes)
    reads only the largest COMPLETE box of a table, so a half plane at 5.5
    would be trimmed away -- or cost the hot end of the Teff axis -- and
    the ceiling would stay at 5.0, where an M dwarf below ~0.2 Msun sits
    above it (logg 5.16 at 0.11 Msun) and the grid barrier pushes its
    mass.  No star lives at logg 5.5 and 6000 K, so the padded cells are
    never interpolated near a real star; they exist to make the box
    rectangular.

    What.  For each unavailable node (teff, logg, feh), the row of
    (teff, logg', feh) with the largest logg' < logg that the table holds
    is copied, at every Av and for every filter column of the facility,
    into the node.  `alpha` is copied with it (it is the provenance of the
    spectrum actually used) and the padding is recorded in the table's
    metadata, ``meta["padding"]``: one record per padded node naming the
    plane it was copied from.  Runs BEFORE step 2 (generate_bc_tables),
    which then plans nothing for those nodes.  A column added LATER is
    padded by step 2 itself (this function skips a node it padded before),
    from the same lower-gravity spectrum -- see generate_bc_tables.

    Returns {facility: number of padded rows}.
    """
    grid = read_grid_yaml(model_root) if grid is None else grid
    missing = unavailable_grid_nodes(grid, raw_path)
    if not missing:
        print(
            "pad_missing_nodes: every grid node has a spectrum; nothing to pad"
        )
        return {}
    ensure_bc_tables(
        model_root, MODEL, list(filter_sets), allow_local_changes=True
    )
    loggs = sorted(float(g) for g in grid["logg"])
    counts: Dict[str, int] = {}
    for fac in filter_sets:
        path = bc_table_path(model_root, MODEL, fac)
        if not path.is_file():
            raise FileNotFoundError(
                f"pad_missing_nodes: {path} does not exist; step 2 has to have "
                f"written the facility's table once before it can be padded"
            )
        df = read_bc_table(path)
        meta = df.attrs.get("meta", {})
        fcols = bc_table_filter_columns(path)
        have = {
            (round(t, 6), round(g, 6), round(z, 6))
            for t, g, z in zip(df.teff, df.logg, df.feh)
        }
        rows, records = [], []
        for teff, logg, feh in missing:
            if (round(teff, 6), round(logg, 6), round(feh, 6)) in have:
                continue  # already padded (a rerun)
            source = None
            for g in reversed([g for g in loggs if g < logg]):
                if (round(teff, 6), round(g, 6), round(feh, 6)) in have:
                    source = g
                    break
            if source is None:
                raise ValueError(
                    f"pad_missing_nodes: no lower-gravity row to pad "
                    f"teff={teff}, logg={logg}, feh={feh} from in {path}"
                )
            src = df[
                np.isclose(df.teff, teff)
                & np.isclose(df.logg, source)
                & np.isclose(df.feh, feh)
            ]
            if src.empty or src[fcols].isna().any().any():
                raise ValueError(
                    f"pad_missing_nodes: the source plane logg={source} is "
                    f"itself incomplete at teff={teff}, feh={feh} in {path}; "
                    f"finish step 2 for it first"
                )
            # to_dict, not itertuples: a column named like 2MASS_J is
            # renamed positionally by namedtuples.
            for r in src.to_dict("records"):
                rec = {
                    "teff": teff,
                    "logg": logg,
                    "feh": feh,
                    "Av": float(r["Av"]),
                }
                rec.update({c: r[c] for c in ["alpha", "Rv"] + fcols})
                rows.append(rec)
            records.append(
                {"teff": teff, "logg": logg, "feh": feh, "from_logg": source}
            )
        if not rows:
            counts[fac] = 0
            continue
        new = pd.DataFrame(rows)[BC_PARAM_COLS + fcols]
        padding = list(meta.get("padding", [])) + records
        counts[fac] = len(rows)
        if save:
            write_bc_table(
                new,
                path,
                filter_meta={
                    c: meta.get("filters", {}).get(c, {}) for c in fcols
                },
                table_meta={"padding": padding},
                allow_new_nodes=True,
            )
            print(
                f"{fac}: padded {len(records)} node(s), {len(rows)} rows -> {path}"
            )
    return counts


# -------------------------------------------------------------------
# The per-column magnitude-system record (review 1.9.1)
# -------------------------------------------------------------------


def _mist_native_systems() -> Dict[str, str]:
    """MIST's per-filter native system (filters/filter_magsys.txt)."""
    path = DEFAULT_FILTER_ROOT / "filter_magsys.txt"
    df = pd.read_csv(path, sep=r"\s+")
    return dict(zip(df["filter"], df["system"]))


def magsys_table(
    filter_sets: Dict[str, List[str]] = FILTER_SETS,
    native_systems: Dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    One row per BC column of `filter_sets`: its native magnitude system
    (NATIVE_SYSTEM) and m_AB - m_Vega, the AB magnitude of the column's
    Vega zero.

    The offset is computed by BolometricCorrection's own filter-set data
    (`filter_ab_minus_vega`): the same processed filter profile, the same
    flux weighting (FLUX_WEIGHTING) and the same SVO Vega zeropoint that
    the column's BCs are divided by, integrated against the AB reference
    spectrum. It needs the filter profiles only, not the spectra. The
    zeropoint and weighting are recorded with it so the SED can check the
    record against the column's filter_meta (components/sed/magsys.py).

    `native_systems` ({svo id: system}) adds entries for filters outside
    NATIVE_SYSTEM -- a column synthesized for one fit (bc_synthesis.py),
    whose band states its system.  It may not contradict NATIVE_SYSTEM.

    Raises for a filter with no NATIVE_SYSTEM entry, and for one whose
    entry disagrees with MIST's filter_magsys.txt where MIST lists it.
    """
    if MAG_SYSTEM != "Vega":
        raise RuntimeError(
            f"magsys_table records m_AB - m_Vega for Vega-referenced columns; "
            f"MAG_SYSTEM is {MAG_SYSTEM!r}."
        )
    _check_filter_sets(filter_sets)
    mist_native = _mist_native_systems()
    extra = dict(native_systems or {})
    clash = {
        f: (NATIVE_SYSTEM[f], s)
        for f, s in extra.items()
        if f in NATIVE_SYSTEM and NATIVE_SYSTEM[f] != s
    }
    if clash:
        raise ValueError(
            f"native_systems contradicts NATIVE_SYSTEM for {clash} "
            f"(filter: (NATIVE_SYSTEM, given))."
        )
    natives = {**extra, **NATIVE_SYSTEM}
    rows = []
    for fac, filters in filter_sets.items():
        missing = [f for f in filters if f not in natives]
        if missing:
            raise ValueError(
                f"No NATIVE_SYSTEM entry for {missing} (facility '{fac}'). "
                f"Declare the magnitude system its catalogs publish in "
                f"('Vega' or 'AB'), or '' if it has none."
            )
        data = _filter_set_data(tuple(filters), FLUX_WEIGHTING)
        for i, svo in enumerate(filters):
            col = data["filters_MIST"][i]
            native = natives[svo]
            if col in mist_native and native and mist_native[col] != native:
                raise ValueError(
                    f"The native system of {svo} is given as {native}, but "
                    f"MIST's filter_magsys.txt lists {col} as "
                    f"{mist_native[col]}."
                )
            rows.append(
                {
                    "column": col,
                    "svo_id": data["filters_SVO"][i],
                    "native_system": native,
                    "zeropoint_Fl_Vega": float(data["filter_zero_pts"][i]),
                    "flux_weighting": data["filter_weightings"][i],
                    "ab_minus_vega": float(data["filter_ab_minus_vega"][i]),
                }
            )
    return pd.DataFrame(rows, columns=list(MAGSYS_COLUMNS))


def write_magsys_table(
    filter_sets: Dict[str, List[str]] = FILTER_SETS,
    model_root: Path = DEFAULT_MODEL_ROOT,
    native_systems: Dict[str, str] | None = None,
    model: str = MODEL,
    generator: str = GENERATOR,
) -> Path:
    """
    Write (or update) the magnitude-system record beside the tables,
    `{model_root}/{model}/BCs/{model}.magsys.csv`, for the columns of
    `filter_sets`.  `model` / `generator` name another model family whose
    columns are Vega-referenced through the same profiles, weighting and
    zeropoints (the PHOENIX tables, models/PHOENIX/
    generate_PHOENIX_LD_Tables.py). Rows for other columns already in the file are kept, so
    a partial regeneration updates only what it rewrote.  Written beside
    and replaced, so a fit reading the record concurrently (the per-user
    synthesized-column cache, bc_synthesis.py) never sees half a file.
    `native_systems`: see magsys_table.
    """
    path = magsys_table_path(model_root, model)
    new = magsys_table(filter_sets, native_systems)
    if path.is_file():
        old = pd.read_csv(path, comment="#", keep_default_na=False)
        old = old[~old["column"].isin(new["column"])]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("column", kind="stable").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(
            f"# Written by {generator} (write_magsys_table); do not edit.\n"
            f"# One row per {model} BC column: the filter's native magnitude\n"
            "# system ('' = none; a .sed row in it must state magsys) and\n"
            "# ab_minus_vega = m_AB - m_Vega for the column's Vega zero,\n"
            "# from the same profile, flux weighting and Vega zeropoint as\n"
            "# the column's BCs (components/sed/magsys.py checks the last\n"
            "# three against the column's filter_meta).\n"
        )
        new.to_csv(f, index=False, float_format="%.10g")
    os.replace(tmp, path)
    logger.debug(f"Wrote {path}")
    return path


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

SPECTRA_RAW_PATH = SPECTRA_RAW_PATH_DEFAULT
SPECTRA_PROCESSED_PATH = SPECTRA_PROCESSED_PATH_DEFAULT


def __main_step1_process_raw_spectra__():

    # Only the (teff, logg, feh) nodes not yet in the processed parquets.
    process_missing_spectra(
        raw_path=SPECTRA_RAW_PATH,
        processed_path=SPECTRA_PROCESSED_PATH,
    )


def __main_step2_generate_bc_tables__():

    generate_bc_tables(
        filter_sets=FILTER_SETS,
        processed_path=SPECTRA_PROCESSED_PATH,
        save=True,
    )


# depending on what you want to run, you can comment out either step
if __name__ == "__main__":
    # generate_bc_tables and write_magsys_table also run inside a fit (via
    # bc_synthesis), where their progress is DEBUG; run as a script, show it.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("exozippy").setLevel(logging.DEBUG)
    __main_step1_process_raw_spectra__()
    __main_step2_generate_bc_tables__()
