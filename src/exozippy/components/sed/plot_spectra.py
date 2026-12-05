"""
Fetch of the R = 150 model spectra that the SED FIGURE draws.

The NextGen spectra resampled to R = 150 (Zenodo record ``nextgen_spectra``)
are plotting spectra: ``components/sed/plot.Plot`` reads them to draw the
model curve under the photometry.  They are NOT used to compute any
bolometric correction.  The published BC tables are built from the
full-resolution spectra (``models/NextGen/generate_NextGen_BC_Tables.py``),
and a column the tables lack is synthesized from the R = 20000 spectra
(``models/NextGen/bc_synthesis.py``).  An older generator, make_bc.py,
synthesized columns from these R = 150 spectra (~2 percent wrong); it was
removed 2026-12, and with it the downsampling warning this fetch used to
emit.
"""

from __future__ import annotations

from pathlib import Path

from ...utilities import zenodo_assets
from ...utilities.zenodo import fetch_assets
from .bc_grid import DEFAULT_MODEL_ROOT

# The plotting spectra on Zenodo, keyed by model name. The record id, sizes
# and md5s live in utilities/zenodo_assets.py with every other Zenodo pin
# (review 4.9.2); this table only says which record belongs to which model.
# A model with no entry (PHOENIX) fetches nothing, and plot.Plot falls back
# to the NextGen curve with a warning.
_MODEL_DATA = {"NextGen": zenodo_assets.assets("nextgen_spectra")}


def ensure_model_data(model: str, model_root: Path | str = DEFAULT_MODEL_ROOT):
    """Download the model's plotting spectra from Zenodo if not present.

    They are too large to ship in the package (~260 MB) and are
    git-ignored, so they are fetched on first use and cached alongside the
    model's BC tables, in ``{model_root}/{model}/BCs/`` -- where
    ``plot.Plot`` looks for them.  The mechanics (retries, the
    .part-then-rename, the size/md5 checks) live in
    ``utilities.zenodo.fetch_assets``.
    """
    fetch_assets(_MODEL_DATA.get(model, {}), Path(model_root) / model / "BCs")


def fetch_all() -> None:
    """Fetch every published plotting-spectra grid into its default place.

    The owner hook for the ``nextgen_spectra`` record
    (``zenodo_assets.OWNERS``): the pre-fetch that ``zenodo
    .fetch_every_record`` runs before the test suite and in CI.
    """
    for model in _MODEL_DATA:
        ensure_model_data(model)
