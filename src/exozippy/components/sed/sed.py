import importlib
import importlib.util
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
import yaml
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from exozippy.components.component import (
    Component,
    SEDFluxSource,
    in_topology,
    resolve_star_ref,
)
from exozippy.components.parameter import Parameter
from exozippy.config import user_entry
from exozippy.constants import ANG_TO_MICRON_CONST, LOG_L0_CONST, LUM_CONST
from exozippy.outputs.prose import get_collector

from ..orbit.bodies import component_instance_names
from ..star.physics import calc_logg_from_logmass, calc_luminosity

# this import is required even though it's not used explicitly
# it registers all the mathematical relations
from . import physics
from .bc_grid import (
    DEFAULT_MODEL_ROOT,
    PUBLISHED_BC_MODELS,
    RegularGridInterpolator,
    _load_alias_table,
    build_bc_grid,
    facility_from_svo_name,
    locate_bc_column,
    model_root_of,
    peek_grid_axes,
    read_bc_meta,
    resolve_filter_name,
    synthesized_model_root,
)
from .magsys import (
    AB,
    VEGA,
    check_record_matches_column,
    magsys_table_path,
    parse_magsys,
    read_magsys_table,
)
from .physics import *
from .sight_line_dust import SightLineDust

logger = logging.getLogger(__name__)

#: The label every SED photometry row registers under (``photometric_readers``).
SED_ROW = "sed photometry"

# The star parameter the fitted-R_V mode adds (sed.md, "The spectral mode").
# Not "rv": that is the star's systemic radial velocity.
RV_DUST = "rv_dust"
# The sight line's near-infrared extinction exponent, declared with rv_dust
# under fit_rv_dust (sed.md, "The near-infrared slope"; extinction.py).
NIR_ALPHA = "nir_alpha"


def fit_rv_dust_from_config(block):
    """The ``fit_rv_dust`` switch of an ``sed:`` block (a dict, or the one-element
    list the base Component wraps it in).  Absent is False; anything but a
    YAML boolean raises (``bool("false")`` is True)."""
    if isinstance(block, list):
        if len(block) != 1:
            raise ValueError(
                f"sed is a singleton block; got a list of {len(block)}."
            )
        block = block[0]
    value = (block or {}).get("fit_rv_dust", False)
    if not isinstance(value, bool):
        raise ValueError(
            f"sed.fit_rv_dust must be true or false (a YAML boolean), not {value!r}."
        )
    return value


def sed_fits_rv_dust(system):
    """Does this system's SED fit R_V?  For readers that may run before the
    SED instance exists: ``in_topology`` returns the built instance or the
    raw block, and both answer."""
    sed = in_topology(system, "sed")
    if sed is None:
        return False
    if isinstance(sed, Component):
        return sed.fit_rv_dust
    return fit_rv_dust_from_config(sed)


@dataclass(frozen=True)
class SEDReader:
    """One likelihood term that reads star ``star``'s SED-predicted flux."""

    label: str
    star: int


@dataclass(frozen=True)
class DataFreeInventory:
    """What this SED's data can and cannot constrain (reviews 2.9.11/2.9.15).

    Derived from the topology by ``SED.data_free_inventory`` -- from who
    READS each star's predicted flux, not from a hand-kept list of
    configurations -- so the errscale pin, the unseen-star pins and the
    no-grid fallback all ask one question and cannot disagree.

    ``n_rows``       usable photometric rows (the ``.sed`` file's filters).
    ``n_free``       free SED parameters those rows must determine: errscale
                     plus, per star a row names, its free photometric
                     coordinates (``SED.PHOTOMETRIC_DOF``).
    ``readers``      star index -> labels of the terms that read its flux.
    ``severed``      stars no BC grid can host, cut from the SED (2.9.15).
    ``star_knobs``   the star parameters that exist only as inputs to the
                     SED forward model (``SED.STAR_KNOBS``).
    """

    n_rows: int
    n_free: int
    readers: dict
    severed: tuple
    star_knobs: tuple

    @property
    def pin_errscale(self):
        """Too few rows to fit an error scale beside the stars (JDE
        2026-09-10: "if we only have two (or 1?) band and we're fitting an
        errscale, we don't have enough dof ... pin errscale to 1")."""
        return self.n_rows < self.n_free

    @property
    def unread_stars(self):
        """Stars whose SED flux no likelihood term reads."""
        return tuple(i for i, labels in self.readers.items() if not labels)

    @property
    def data_free(self):
        """{parameter path: element indices} of SED knobs NO data reads.

        ``sed.errscale`` with no photometric row (nothing reads it at all),
        and each ``STAR_KNOBS`` parameter on every unread star.  A star's
        radius/teff/feh are not listed: they stay wherever a relation, a
        track or a user prior reads them, which is ``Star``'s
        structure-activity rule to decide.
        """
        out = {"sed.errscale": (0,) if self.n_rows == 0 else ()}
        for knob in self.star_knobs:
            out[f"star.{knob}"] = self.unread_stars
        return out


def load_model_plot_module(plot_path: Path, model: str):
    """Import a model family's ``BCs/plot.py``, wherever it lives.

    ``importlib.import_module("exozippy.models.<model>.BCs.plot")`` can only
    ever resolve inside the installed package, so a configured
    ``model_root:`` pointing at a user directory could not be reached at all
    -- the fixed package namespace either raised or, worse, imported the
    packaged model of the same name (review 1.9.5).

    A path inside the package still goes through the ordinary dotted
    import, so its module identity matches a normal
    ``from exozippy.models... import`` elsewhere.  Anything else is loaded
    from its file by spec and registered in ``sys.modules`` under a
    path-derived name, so a second call reuses it instead of re-executing
    the module.
    """
    plot_path = Path(plot_path).resolve()
    if not plot_path.is_file():
        raise FileNotFoundError(
            f"No plot module for SED model '{model}' at {plot_path}. A model "
            "family directory must carry BCs/plot.py (see "
            "src/exozippy/models/NextGen/BCs/plot.py)."
        )

    try:
        rel = plot_path.relative_to(Path(DEFAULT_MODEL_ROOT).resolve())
    except ValueError:
        rel = None
    if rel is not None:
        return importlib.import_module(
            "exozippy.models." + ".".join(rel.with_suffix("").parts)
        )

    mod_name = "exozippy._model_plot_" + str(plot_path).replace(
        os.sep, "_"
    ).replace(".", "_")
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(mod_name, plot_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[mod_name]
        raise
    return module


def plot_class_from(module, plot_path):
    """The model's Plot subclass in ``module``.

    Selected by SUBCLASSING, not by being the first ``class`` statement in
    the file, which is what an ast parse of the source used to pick: a
    helper class defined above it would silently have been instantiated as
    the plotter (review 1.9.5).  Zero or several candidates is a real
    ambiguity and raises rather than picking one.
    """
    from .plot import Plot

    candidates = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type)
        and issubclass(obj, Plot)
        and obj is not Plot
        and obj.__module__ == module.__name__
    ]
    if len(candidates) != 1:
        raise TypeError(
            f"{plot_path} defines {len(candidates)} subclass(es) of "
            f"components.sed.plot.Plot ({[c.__name__ for c in candidates]}); "
            "exactly one is required so the SED figure's model plotter is "
            "unambiguous."
        )
    return candidates[0]


class SED(SightLineDust, Component):
    """
    Spectral Energy Distribution likelihood driven by a precomputed
    grid of bolometric corrections (BCs).

    Architecture:
      * __init__ pulls the SED config (file, model, error floors) and
        injects the BC grid's axis limits as star-parameter bounds.
      * load_data parses the .sed file, resolves each filter row's
        photType (which stars it blends or differences, and for a color
        row in which second filter) into 0/1 pos and neg matrices over
        the system's stars, and builds one
        pytensor BC interpolator over (teff, logg, feh, Av) whose
        trailing axis spans the .sed filters plus any Band-referenced
        filters (so other components can request flux predictions).
      * build_likelihood predicts per-star apparent magnitudes via
        m_pred = m_bol - BC + distance modulus, combines them per row
        (flux sums for blends, -2.5*log10(F_pos/F_neg) for
        differential mags, following EXOFASTv2's exofast_multised, with
        F_neg in a second filter for a color row),
        and adds a Normal likelihood with the sampled errscale.
      * predict_star_appmag / predict_blend_appmag expose calibrated
        flux predictions to other components (mulensing f_source
        constraint, transit deblending, astrometry fluxfrac).

    Notes
    -----
    * logg for the BC interpolation is reconstructed from
      (star.mass, star.radiussed) — NOT the star component's
      star.logg (which uses star.radius).
    * By default R_V is the BC tables' (3.1 for NextGen).  ``fit_rv_dust:
      true`` computes the BCs from the spectra at a fitted per-star R_V
      (``star.rv_dust``; spectral_bc.py, sed.md "The spectral mode") and a
      fitted near-infrared slope (``sed.nir_alpha``; "The near-infrared
      slope").
    """

    # factory.discover_components() maps a Component subclass to a
    # YAML key by lowercasing the class name. "SED" -> "sed" is what
    # we want here, so no yaml_key override needed.

    def __init__(self, config, config_manager):

        # 1. Initialize the base Component
        # sets self.config and self.config_manager
        # SED is a singleton component, but Component.__init__ expects a
        # list of dicts for its n_elements / names bookkeeping (enumerate +
        # .get("name", ...)). Wrap a bare dict into a 1-element list for
        # the base, then restore the dict shape the rest of SED expects
        # for its self.config.get(...) access pattern below.
        base_cfg = (
            [{"name": "sed", **config}] if isinstance(config, dict) else config
        )
        super().__init__(base_cfg, config_manager)
        self.config = config if isinstance(config, dict) else config[0]

        self.label = "SED Parameters"
        self.model_root = Path(
            self.config.get("model_root", DEFAULT_MODEL_ROOT)
        )

        # for now lets assume only one SED file
        self.sedfile = self.config.get("file")
        # read in sed file to get model
        with open(self.sedfile, "r") as f:
            self.SED_yaml = yaml.safe_load(f)
        self.sedmodel = self._resolve_sed_model(self.SED_yaml.get("model"))

        self.teffsedfloor = self.config.get("teffsedfloor", 0.020)
        self.fbolsedfloor = self.config.get("fbolsedfloor", 0.024)

        # The fitted-R_V mode: BCs from the R = 3000 spectra, reddened with
        # a CCM89 law at the sight line's R_V (spectral_bc.py).  ONE
        # parameter, sed.rv_dust, sampled here; each star the SED reads
        # derives star.rv_dust from it (sed.md, "The spectral mode").  So
        # rv_dust is NOT a per-star knob (STAR_KNOBS / PHOTOMETRIC_DOF stay
        # the table mode's; the errscale count adds it once,
        # data_free_inventory), but the forward model and the dilution
        # start solver read each star's value.
        self.fit_rv_dust = fit_rv_dust_from_config(self.config)
        # The sight-line dust profile (review 8.9.8; sed.md, "The sight-line
        # dust profile"): its config keys, one spelling each, checked here.
        self._parse_dust_config()
        self._dust_plan = None
        self.spectral = None
        self._spectral_take = None
        if self.fit_rv_dust:
            self._STAR_NODE_DEPS = SED._STAR_NODE_DEPS + (RV_DUST,)
            self.FLUX_FRACTION_INPUTS = SED.FLUX_FRACTION_INPUTS + (RV_DUST,)

        # Data buckets — filled by load_data.
        self.user_filters = []
        self.mist_filters = []
        self.mags = np.array([])
        self.errs = np.array([])
        self.bc_grid_data = [None]
        self.bc_interpolator = [None]

        # Cached (nstars, n_all_filters) predicted-mag graph node, built
        # lazily by _predicted_appmag_node and shared by the likelihood,
        # the plot compiler, and the cross-component predict_* API.
        self._m_pred_matrix = None

        # BC table path -> read_bc_meta of it, filled lazily by
        # _column_magsys (one read per table per instance).
        self._bc_table_meta = {}
        # Per grid column, the BC table it was read from (published, or the
        # synthesized-column cache); filled by _locate_grid_columns.
        self._grid_column_tables = []
        # Grid filters read from the synthesized-column cache (the paper
        # draft names them); filled by _locate_grid_columns.
        self.synthesized_filters = []

        # Grid-axis caches, filled by _inject_grid_bounds below, which
        # puts ALL FOUR of the BC grid's axes onto star Parameters
        # through the override channel: teffsed, feh and av are sampled,
        # so their grid extents are hard bounds the logit transform
        # cannot leave, and loggsed is derived, so its grid extent is a
        # soft barrier (steepness measured by
        # whitening.measure_barrier_scales; pinnable with bound_scale).
        #
        # The loggsed half is why star.loggsed exists as a Parameter at
        # all. It used to be reconstructed inline from (star.logmass,
        # star.radiussed) inside _predicted_appmag_node, so there was
        # nothing for the override channel to bound -- and bounding its
        # two inputs separately does NOT bound their combination, which
        # is what loggsed is. A draw whose loggsed left the grid
        # (NextGen: 0.0 to 5.0 dex) was therefore linearly EXTRAPOLATED
        # off the edge cell rather than penalized, because
        # RegularGridInterpolator is built below with fill_value=None
        # and so computes out_of_bounds and then discards it. The
        # extrapolation is still what the interpolator returns -- the
        # barrier supplies the restoring force that keeps the sampler
        # from living out there, which a NaN or a -inf wall could not.
        self.grid_axes = [None]
        # {parameter path: {lower, upper, source}} for the bounds that
        # ARE the grid's extent; published by grid_bound_paths().  Empty
        # until _inject_grid_bounds fills it (no grid, no claim).
        self._grid_bound_paths = {}
        # Stars no BC grid can host, cut from the SED by the no-grid
        # fallback (revise_after_starts, review 2.9.15).  Empty unless the
        # fallback fired; every reader of a predicted flux asks
        # can_predict() rather than this set.
        self.severed_stars = frozenset()
        # SED flux sources other components provide (Component.
        # sed_flux_sources; sed.md, "SED flux sources"): evaluated like a
        # star, after the stars on the source axis.  Filled by load_data.
        self.providers = []
        self._inject_grid_bounds()

    # ------------------------------------------------------------------
    # (pre-phase) Coordinate star parameter bounds with the BC grid.
    #
    # The BC interpolator can't extrapolate meaningfully beyond its
    # grid in ex: (teff, logg, feh, av). Letting the sampler wander
    # outside those ranges produces NaNs or garbage. Rather than push
    # that responsibility onto the user's YAML, we read the grid axes
    # here and register them on config_manager's cross-component
    # override channel BEFORE any component's build_parameters() runs.
    #
    # Why this works timing-wise:
    #   System.__init__ instantiates every Component in one loop, then
    #   System.build_model() calls build_parameters() for every
    #   component in a second loop. So any add_override call from
    #   SED.__init__ is visible by the time star.build_parameters()
    #   calls config_manager.resolve().
    #
    # Why add_override and not user_params:
    #   These bounds are a VALIDITY LIMIT of this component's model grid,
    #   not a start value and not a user statement.  Writing them into
    #   config_manager.user_params (what this did until 2026-08) made the
    #   provenance ledger, export_solution, initval_source and the GUI all
    #   report that the user had bounded star.teffsed/feh/av themselves, and
    #   left finalize_user_params registering `star.av` & co. as leaf symbols
    #   in the relaxation engine (which is where export_solution's "orphaned
    #   2-part star rows" came from).  add_override is the same "overrides"
    #   channel a component uses for its OWN parameters -- layered under the
    #   user, so the user still wins -- reachable by path.
    #
    # Why the bound-tightening semantics are safe:
    #   ConfigManager.resolve() applies `max` to competing lower bounds
    #   and `min` to competing upper bounds. So:
    #     * user silent  + grid bound  -> grid bound wins
    #     * user tighter + grid bound  -> user wins
    #     * user looser  + grid bound  -> grid wins, with a warning naming
    #       the parameter (safe: the sampler is kept inside the region the
    #       interpolator can actually evaluate)
    #   The third line is what the old `setdefault` could never do -- it saw
    #   the user's key, left it alone, and never applied the grid bound at
    #   all -- so this comment was wrong from the day it was written.
    #
    # Why loggsed is here too, and why it behaves differently:
    #   teffsed, feh and av are SAMPLED, so two finite bounds put them on
    #   the logit transform and the grid extent is their exact support --
    #   they cannot leave the grid at all.  loggsed is DERIVED
    #   (calc_logg_from_logmass on logmass and radiussed), so the same
    #   bound becomes a soft barrier: ~0 well inside the grid, growing
    #   linearly outside, with the steepness measured at startup
    #   (whitening.measure_barrier_scales) rather than hand-tuned.  That
    #   is the right shape for it -- the interpolator does not go NaN off
    #   its edge, it extrapolates off the edge cell, so what was missing
    #   was never a wall but a restoring force.
    # ------------------------------------------------------------------
    def _requested_filter_labels(self):
        """Every filter label this SED will ask the BC grid for: the .sed
        file's rows and the band blocks' filters. Parsed straight from the
        config (load_data does the full resolution later), so the bounds
        below can reflect what THESE filters' tables cover -- a table
        extended to larger Av for some filters but not yet for others must
        not bound this fit onto nodes one of its filters lacks."""
        rows = self.SED_yaml.get("filters") or []
        labels = [c.get("name") for c in rows]
        # A color row's second filter is a grid column like any row's.
        labels += [c.get("neg_filter") for c in rows]
        # Read exactly as _collect_band_filters does: system_config is an
        # internal attribute and must exist; only the band block itself is
        # legitimately optional.
        for cfg in self.config_manager.system_config.get("band") or []:
            labels.append(cfg.get("filter"))
        # A malformed label (a neg_filter that is not a string) is refused,
        # naming its row, by _process_SED_yaml at load_data; the bounds peek
        # only needs the well-formed ones.
        return [lbl for lbl in labels if lbl and isinstance(lbl, str)]

    def _inject_grid_bounds(self, extra_filters=()):
        """Put the grid's extent on the star parameters (see above).

        ``extra_filters`` are filter labels known only at stage 1 -- the
        ones a component reads directly (``Component.sed_flux_filters``) --
        so load_data calls this a second time with them: the grid box is
        then the one EVERY requested column covers.  The override channel
        replaces a path's fields, and the box over more columns is never
        larger, so the second call can only tighten.
        """
        try:
            axes = peek_grid_axes(
                model=self.sedmodel,
                model_root=self.model_root,
                filters=self._requested_filter_labels() + list(extra_filters),
            )
        except FileNotFoundError as e:
            # If the grid isn't findable at construction time,
            # defer to load_data's own error handling rather than
            # crashing here — the user's config may be wrong but
            # that's a load-time failure, not an init failure.
            logger.warning(
                f"SED could not peek grid axes for model={self.sedmodel} "
                f"at {self.model_root}: {e}. Skipping bound injection."
            )
            # The `return` was missing, so the handler never worked: `axes`
            # is unbound on this path and the next line raised
            # UnboundLocalError immediately after promising to skip.
            return

        self.grid_axes = axes

        teff_lo = float(axes["teff_pts"].min())
        teff_hi = float(axes["teff_pts"].max())
        logg_lo = float(axes["logg_pts"].min())
        logg_hi = float(axes["logg_pts"].max())
        feh_lo = float(axes["feh_pts"].min())
        feh_hi = float(axes["feh_pts"].max())
        av_lo = float(axes["av_pts"].min())
        av_hi = float(axes["av_pts"].max())

        overrides = {
            "star.teffsed": {"lower": teff_lo, "upper": teff_hi},
            "star.loggsed": {"lower": logg_lo, "upper": logg_hi},
            "star.feh": {"lower": feh_lo, "upper": feh_hi},
            "star.av": {"lower": av_lo, "upper": av_hi},
        }

        # 2-part (broadcast) paths: every star is interpolated on the same
        # grid, so every star gets the same validity limits.
        for key, bounds in overrides.items():
            self.config_manager.add_override(key, **bounds)

        # Remembered so the wrap-up's near-bound check can say WHICH KIND of
        # wall these are (diagnostics.grid_bounded_paths).  A posterior
        # against an error-scale bound is the fit telling you something; a
        # posterior against one of THESE is the interpolator running out of
        # grid, and the values there are the edge cell carried outward.  The
        # override channel cannot carry the sentence itself -- it applies
        # numeric fields only, and `near_bound_remedy` is defaults.yaml-only
        # by design (config.py) -- so the provenance is published here
        # instead of being written onto a parameter this component does not
        # own.
        self._grid_bound_paths = {
            key: {
                "lower": bounds["lower"],
                "upper": bounds["upper"],
                "source": f"{self.sedmodel} bolometric-correction grid",
            }
            for key, bounds in overrides.items()
        }

    # A flux source's inputs on the grid's axes: the three sampled ones are
    # hard support (logit), loggsed a soft barrier if it is derived.
    _GRID_AXIS_OF = {
        "teffsed": "teff_pts",
        "loggsed": "logg_pts",
        "feh": "feh_pts",
        "av": "av_pts",
    }

    def _bound_flux_sources(self):
        """Stage 3: the grid's extent on every SED flux source's grid-axis
        inputs, at their INDEX paths through the override channel -- the
        same validity limit ``_inject_grid_bounds`` puts on the stars (a
        source's start outside it then has no raw coordinate and the build
        refuses it, as for a star a row reads) -- and published in
        ``grid_bound_paths`` so the wrap-up's near-bound check names the
        wall."""
        axes = self.grid_axes
        if not isinstance(axes, dict):
            return
        for prov in self.providers:
            for key, axis in self._GRID_AXIS_OF.items():
                path = prov.paths[key]
                lo = float(axes[axis].min())
                hi = float(axes[axis].max())
                self.config_manager.add_override(path, lower=lo, upper=hi)
                self._grid_bound_paths[path] = {
                    "lower": lo,
                    "upper": hi,
                    "source": f"{self.sedmodel} bolometric-correction grid",
                }

    def grid_bound_paths(self):
        """{parameter path: {lower, upper, source}} for grid-extent bounds.

        The hook ``diagnostics.grid_bounded_paths`` duck-types for.  Empty
        until ``_inject_grid_bounds`` has run (no grid, no claim).
        """
        return dict(self._grid_bound_paths)

    @property
    def prefix(self):
        return "sed"

    @classmethod
    def get_utilities(cls):
        from ...utilities import getroman, mkdust, mkticsed
        from ...utilities.registry import (
            UtilitySpec,
            argparse_subprocess_runner,
        )

        return [
            UtilitySpec(
                name="mkticsed",
                label="Build SED + priors from TIC/Gaia",
                description=(
                    "Query TICv8.2 and associated catalogs to write an "
                    "EXOZIPPy SED file and stellar priors params.yaml."
                ),
                component_keys=["sed"],
                available=True,
                build_parser=mkticsed.build_parser,
                run=argparse_subprocess_runner("exozippy.utilities.mkticsed"),
            ),
            UtilitySpec(
                name="mkdust",
                label="Dust-map prior for the sight line",
                description=(
                    "Query the extinction maps at a position and write the "
                    "sed.dust_anchor prior (every map, all but one commented "
                    "out)."
                ),
                component_keys=["sed"],
                available=True,
                build_parser=mkdust.build_parser,
                run=argparse_subprocess_runner("exozippy.utilities.mkdust"),
            ),
            UtilitySpec(
                name="getroman",
                label="Roman WFI photometry",
                description=(
                    "Search the MAST Roman archive at a position and write "
                    "the pipeline-catalog WFI magnitudes as SED rows "
                    "(crowded, flagged or out-of-focus data commented out)."
                ),
                component_keys=["sed"],
                available=True,
                build_parser=getroman.build_parser,
                run=argparse_subprocess_runner("exozippy.utilities.getroman"),
            ),
        ]

    # The model the SED file's `model:` key defaults to.
    DEFAULT_SED_MODEL = "NextGen"

    def _resolve_sed_model(self, raw):
        """The SED file's ``model:`` -- which family of bolometric-correction
        tables the fit reads (``bc_grid.PUBLISHED_BC_MODELS``: NextGen, the
        default, or PHOENIX).  Absent means NextGen.  The name is
        CASE-SENSITIVE: a case variant of a published model raises naming
        the right spelling rather than being accepted.  Under the default
        model root only a published model exists; an explicit
        ``model_root:`` may hold any family with a ``{model}/BCs/`` tree,
        whose absence the readers report."""
        if raw is None:
            return self.DEFAULT_SED_MODEL
        where = f"SED file {self.sedfile}: model: {raw!r}"
        if not isinstance(raw, str):
            raise ValueError(
                f"{where} must be a model name, one of "
                f"{sorted(PUBLISHED_BC_MODELS)}."
            )
        if raw in PUBLISHED_BC_MODELS:
            return raw
        variant = [m for m in PUBLISHED_BC_MODELS if m.lower() == raw.lower()]
        if variant:
            raise ValueError(
                f"{where} is not a model name; model names are "
                f"case-sensitive -- did you mean {variant[0]!r}?"
            )
        if Path(self.model_root) == Path(DEFAULT_MODEL_ROOT):
            raise ValueError(
                f"{where} has no published bolometric-correction tables; "
                f"the published models are {sorted(PUBLISHED_BC_MODELS)} "
                f"(another family is read from a `model_root:` tree holding "
                f"{raw}/BCs/)."
            )
        return raw

    @classmethod
    def config_schema(cls):
        return [
            {
                "key": "file",
                "kind": "datafile",
                "accepts": "*.sed",
                "required": True,
                "doc": (
                    "SED photometry file (YAML content): declares 'model' "
                    "(the bolometric-correction tables: NextGen, the "
                    "default, or PHOENIX), "
                    "'nstars', and a 'filters' list of per-band rows "
                    "(bandname, magnitude, errors, photType blend spec; "
                    "neg_filter makes a row a color between two filters)."
                ),
            },
            {
                "key": "model_root",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Directory holding the stellar-model trees (BC "
                    "tables, evolutionary grids). Defaults to the "
                    "packaged model root."
                ),
            },
            {
                "key": "teffsedfloor",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": "Systematic effective-temperature error floor. Default 0.020.",
            },
            {
                "key": "fbolsedfloor",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": "Systematic bolometric-flux error floor. Default 0.024.",
            },
            {
                "key": "fit_rv_dust",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "true: compute the bolometric corrections from the R = "
                    "3000 model spectra at every evaluation, reddened with "
                    "the Cardelli et al. (1989) law at a fitted per-star "
                    "R_V (star.rv_dust). Default false: the tabulated BCs "
                    "at R_V = 3.1."
                ),
            },
            {
                "key": "distance_constrains_av",
                "kind": "option",
                "accepts": [True, False],
                "required": False,
                "doc": (
                    "The sight-line dust profile: every SED object's A_V is "
                    "one monotone A_V(d) at its distance. On by default "
                    "when the objects the SED reads sit at two or more "
                    "distances; false frees every A_V."
                ),
            },
            {
                "key": "dust_bins",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Number of profile bins (equal shares of the dust "
                    "layer). Default one per object at its own distance, "
                    "between 3 and 6; 1 is the smooth exponential layer."
                ),
            },
            {
                "key": "dust_scale_height",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": "Dust layer scale height (pc), the profile's prior center. Default 164 (Nataf et al. 2013).",
            },
            {
                "key": "dust_anchor_band",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Filter whose extinction the anchored total (sed."
                    "dust_anchor) is stated in, e.g. a NIR map's Ks. "
                    "Default: A_V itself."
                ),
            },
            {
                "key": "fit_rv_dust_near",
                "kind": "option",
                "accepts": [True, False],
                "required": False,
                "doc": (
                    "Near/far R_V split under fit_rv_dust: dust in front of "
                    "a sampled boundary has its own R_V (sed.rv_dust_near). "
                    "On by default when an SED row reads an object nearer "
                    "than the far group (lens light)."
                ),
            },
        ]

    def sed_flux_filters(self, system):
        """The dust anchor's band, read straight off the grid on the
        reference spectrum (sight_line_dust.py)."""
        if (
            self.dust_anchor_band is None
            or self.distance_constrains_av is False
        ):
            return set()
        return {self.dust_anchor_band}

    # ------------------------------------------------------------------
    # 1) register_parameters — declare the manifest for stage 3.
    # ------------------------------------------------------------------
    def register_parameters(self, system):
        # in future could foresee doing per facility error scaling
        self.manifest = {"errscale": None}
        # The sight line's R_V under fit_rv_dust: one sampled number every
        # read star's star.rv_dust derives from (sed/defaults.yaml).
        if self.fit_rv_dust:
            self.manifest[RV_DUST] = None
            # ...and its near-infrared extinction exponent (extinction.py):
            # one sampled number for the whole sight line, every layer and
            # every source.
            self.manifest[NIR_ALPHA] = None

        # The SED's own temperature is what its colors pin, independently
        # of everything else, so a contradiction elsewhere must not move it
        # first (review 3.14.22, Q3).  Its radius is NOT declared: the
        # photometry measures R/d (F ~ R^2 T^4 / d^2), so the radius trades
        # freely against the distance and is exactly the kind of quantity
        # that should absorb a pinned stellar density before an
        # evolutionary-model mass does.  Declared on the SED's OWN
        # parameter: where the stellar tie makes teffsed derived, this
        # promotes nothing and star.teff stays an ordinary seed.
        cm = self.config_manager
        for si in range(len(system.star.names)):
            cm.declare_likelihood_backed(f"star.{si}.teffsed")
        self._bound_flux_sources()
        # The sight-line dust profile (sight_line_dust.py): its SED-level
        # parameters, when the plan is on.
        self._register_dust(system)

        # errscale multiplies the photometric errors, so it is identified
        # only by the residual scatter of rows the stars' own parameters
        # have not absorbed.  With fewer rows than free SED parameters there
        # is no such scatter -- and with none at all (`filters: []`, the
        # DC2018 sweep shape) nothing reads errscale and it sampled its
        # U(0.001, 1000) prior: the "500x errscale inflation" once read off
        # those fits was this (review 2.9.11).  So it is pinned at 1.0
        # through the overrides channel, which layers UNDER the params file:
        # a user who states errscale still wins.
        inv = self.data_free_inventory(system)
        if inv.pin_errscale:
            self.manifest["errscale"] = {
                "overrides": {"sigma": [0.0], "initval": [1.0]}
            }
            why = (
                "no photometric rows, so nothing reads it"
                if inv.n_rows == 0
                else f"{inv.n_rows} photometric row(s) against {inv.n_free} "
                f"free SED parameters (errscale + "
                f"{inv.n_free - 1} stellar and sight-line), so the rows leave "
                f"no residual "
                f"scatter to measure it from"
            )
            log = logger.debug if inv.n_rows == 0 else logger.warning
            log(
                f"[{self.prefix}] errscale pinned at 1.0: {why}. Give "
                f"'sed.errscale' a prior or bounds in the params file to fit "
                f"it anyway."
            )

    # ------------------------------------------------------------------
    # 2) load_data — parse .sed file and build one BC interpolator
    # ------------------------------------------------------------------
    # The keys a .sed filter row may carry.  Anything else raises naming
    # the row: a misspelled `neg_filter` would otherwise turn a color into
    # a same-filter differential row in silence.
    ROW_KEYS = (
        "name",
        "mag",
        "err",
        "magsys",
        "photType",
        "neg_filter",
        "neg_magsys",
        "color_filter",
    )

    def _row_where(self, i):
        """How an error names .sed row ``i``: the file, the row index and
        its filter."""
        return f"{self.sedfile}, filter row {i} ({self.filters[i]!r})"

    def _process_SED_yaml(self):
        # An empty (or absent) filter list is legal: the SED component can
        # still serve cross-component flux predictions (e.g. the mulensing
        # f_source constraint) through Band-referenced filters alone.
        filter_dict = self.SED_yaml.get("filters") or []
        self.nfilters = len(filter_dict)

        # per filter information
        self.filters = [c.get("name") for c in filter_dict]
        self.photType_unprocessed = [c.get("photType") for c in filter_dict]
        for i, c in enumerate(filter_dict):
            unknown = sorted(set(c) - set(self.ROW_KEYS))
            if unknown:
                raise ValueError(
                    f"{self._row_where(i)}: unknown key(s) {unknown}. A row "
                    f"takes {list(self.ROW_KEYS)} (sed.md)."
                )

        # A COLOR row (review 8.9.10): `neg_filter` names the filter of the
        # row's neg side, so the row is -2.5 log10(F_pos(name) /
        # F_neg(neg_filter)).  Absent, the row is absolute or a same-filter
        # differential, exactly as before.  Its second filter is a grid
        # column of its own, appended after the rows' own filters:
        # row_filters is every column the rows read, neg_col the column of
        # each row's neg side (its own column on a same-filter row).
        self.neg_filters = []
        for i, c in enumerate(filter_dict):
            nf = c.get("neg_filter")
            if nf is not None and (not isinstance(nf, str) or not nf):
                raise ValueError(
                    f"{self._row_where(i)}: neg_filter must be a filter "
                    f"name; got {nf!r}."
                )
            if "neg_magsys" in c and nf is None:
                raise ValueError(
                    f"{self._row_where(i)}: neg_magsys without neg_filter.  "
                    f"A same-filter differential row has one magnitude "
                    f"system (it cancels); neg_magsys is the system of a "
                    f"color row's second filter."
                )
            self.neg_filters.append(nf)
        self.color_rows = np.array(
            [nf is not None for nf in self.neg_filters], dtype=bool
        )
        color_idx = np.flatnonzero(self.color_rows)
        self.row_filters = list(self.filters) + [
            self.neg_filters[i] for i in color_idx
        ]
        self.neg_col = np.arange(self.nfilters, dtype=int)
        self.neg_col[color_idx] = self.nfilters + np.arange(color_idx.size)

        # A DIFFERENTIAL COLOR row (review 8.9.11): `color_filter` names a
        # second filter b, and the row is the difference of two same-filter
        # differentials, [m_pos(a) - m_neg(a)] - [m_pos(b) - m_neg(b)] --
        # four fluxes in two filters: the Delta(V-I) of a source from the
        # red clump.  Its second filter is a grid column of its own too,
        # appended after the color rows' (color_col; the row's own column
        # on every other row).
        self.color_filters = []
        for i, c in enumerate(filter_dict):
            cf = c.get("color_filter")
            if cf is not None and (not isinstance(cf, str) or not cf):
                raise ValueError(
                    f"{self._row_where(i)}: color_filter must be a filter "
                    f"name; got {cf!r}."
                )
            if cf is not None and self.neg_filters[i] is not None:
                raise ValueError(
                    f"{self._row_where(i)}: color_filter and neg_filter "
                    f"together.  neg_filter makes the row a color "
                    f"(pos side in one filter, neg side in another); "
                    f"color_filter makes it a differential color (both "
                    f"sides in both filters).  A row is one of them."
                )
            if cf is not None and "neg_magsys" in c:
                raise ValueError(
                    f"{self._row_where(i)}: neg_magsys on a differential "
                    f"color row: every magnitude system cancels there "
                    f"(each filter is on both sides), and neg_magsys is "
                    f"the system of a color row's neg_filter."
                )
            self.color_filters.append(cf)
        self.dcolor_rows = np.array(
            [cf is not None for cf in self.color_filters], dtype=bool
        )
        dcolor_idx = np.flatnonzero(self.dcolor_rows)
        self.color_col = np.arange(self.nfilters, dtype=int)
        self.color_col[dcolor_idx] = len(self.row_filters) + np.arange(
            dcolor_idx.size
        )
        self.row_filters += [self.color_filters[i] for i in dcolor_idx]

        # The row's magnitude system AS STATED, translated to the one
        # internal spelling at this boundary (None = not stated; an unknown
        # spelling raises naming the row).  The system each row is actually
        # in -- the stated one, else the filter's native one -- is resolved
        # against the BC columns' record in _convert_to_bc_system, once the
        # grid has named each row's column.
        self._magsys_stated = [
            parse_magsys(c.get("magsys"), self._row_where(i))
            for i, c in enumerate(filter_dict)
        ]
        # A color row's second filter has its own system, stated or native.
        self._neg_magsys_stated = [
            parse_magsys(
                c.get("neg_magsys"),
                f"{self._row_where(i)}, neg_filter {c.get('neg_filter')!r}",
            )
            for i, c in enumerate(filter_dict)
        ]

        # One observation per filter row (a row may be the blended or
        # differential magnitude of several stars; which stars is encoded
        # in photType and resolved into self.pos_matrix / self.neg_matrix by
        # load_data).
        # mag_reported is the file's number in the row's own system; the
        # fitted (and plotted) self.mag is set by _convert_to_bc_system.
        self.mag_reported = np.array(
            [c.get("mag") for c in filter_dict], dtype=float
        )
        self.err = np.array([c.get("err") for c in filter_dict], dtype=float)

    def _resolve_source_ref(self, ref, star_names):
        """A photType reference as a SOURCE index: a star (name, path or
        index -- the shared translator, so `photType` accepts exactly what
        every other star reference does), or an SED flux source by its
        bare NAME, at ``nstars + k``.  A provider has no index spelling: an
        index always means a star (one spelling, and no ambiguity), and a
        provider name that is also a star name was refused when the
        providers were collected (``_collect_flux_sources``)."""
        names = [p.name for p in self.providers]
        if isinstance(ref, str) and ref in names:
            return len(star_names) + names.index(ref)
        try:
            return resolve_star_ref(ref, star_names, "photType")
        except ValueError as exc:
            if not names:
                raise
            raise ValueError(
                f"{exc} SED flux sources (by name only): {names}."
            ) from None

    @staticmethod
    def _combo_label(pos, neg, star_names):
        """Human-readable label for a pos/neg combination, e.g. 'A+B' or 'A-(B+C)'."""
        plus = "+".join(star_names[i] for i in pos)
        if not neg:
            return plus
        if len(pos) > 1:
            plus = f"({plus})"
        minus = "+".join(star_names[i] for i in neg)
        if len(neg) > 1:
            minus = f"({minus})"
        return f"{plus}-{minus}"

    def _build_blend_matrix(self, star_names):
        """
        Resolve each filter row's photType into two 0/1 coefficient
        matrices over the system's stars, ``pos_matrix`` and ``neg_matrix``
        (shape (nfilters, nstars)): the row predicts
        -2.5*log10(F_pos / F_neg), F_pos the summed flux of its pos stars in
        the row's filter and F_neg that of its neg stars in the neg side's
        filter (``neg_col``; EXOFASTv2 exofast_multised convention, extended
        to two filters).  A row with no neg stars is absolute.

        photType schema per filter row:
            photType:
              pos: [Lens, Source]   # stars added in flux space
              neg: [0, Companion]   # optional; makes the row differential:
                                    #   mag = -2.5*log10(F_pos / F_neg)
        `blend: [...]` is accepted as an alias for `pos` (original schema).
        Star references may be names or integer indices. A missing photType
        means the blend of all stars (the historical default).

        A COLOR row (``neg_filter``) takes its neg stars in that second
        filter, so pos and neg may name the same star -- the color of one
        star -- where a same-filter row naming a star on both sides would
        be identically zero and raises.  A color row must have neg stars.
        """
        nstars = len(star_names)
        # The column axis is the SED SOURCES: the stars, then the flux
        # sources other components provide (sed.md, "SED flux sources").
        source_names = list(star_names) + [p.name for p in self.providers]
        nsources = len(source_names)
        pos_matrix = np.zeros((self.nfilters, nsources), dtype=int)
        neg_matrix = np.zeros((self.nfilters, nsources), dtype=int)
        combo_labels = []

        for i, phot in enumerate(self.photType_unprocessed):
            if phot is None:
                pos, neg = list(range(nstars)), []
            elif isinstance(phot, dict):
                unknown = set(phot) - {"pos", "neg", "blend"}
                if unknown:
                    raise ValueError(
                        f"Unknown photType key(s) {sorted(unknown)} for "
                        f"``{self.filters[i]}``. Allowed: pos, neg, blend "
                        f"(alias for pos)."
                    )
                if "blend" in phot and "pos" in phot:
                    raise ValueError(
                        f"photType for ``{self.filters[i]}`` sets both "
                        f"'blend' and 'pos'; 'blend' is an alias for 'pos' — "
                        f"use one."
                    )
                pos_refs = phot.get("pos", phot.get("blend"))
                if not pos_refs:
                    raise ValueError(
                        f"photType for ``{self.filters[i]}`` needs a "
                        f"non-empty 'pos' (or 'blend') star list."
                    )
                pos = [
                    self._resolve_source_ref(r, star_names)
                    for r in np.atleast_1d(pos_refs)
                ]
                neg = [
                    self._resolve_source_ref(r, star_names)
                    for r in np.atleast_1d(phot.get("neg") or [])
                ]
            else:
                raise ValueError(
                    f"photType for ``{self.filters[i]}`` must be a mapping "
                    f"with 'pos'/'neg' (or 'blend') star lists; got {phot!r}."
                )

            color = bool(self.color_rows[i])
            if color and not neg:
                raise ValueError(
                    f"{self._row_where(i)}: a color row (neg_filter "
                    f"{self.neg_filters[i]!r}) needs a non-empty photType "
                    f"'neg' star list -- the stars measured in "
                    f"{self.neg_filters[i]!r}."
                )
            if self.dcolor_rows[i] and not neg:
                raise ValueError(
                    f"{self._row_where(i)}: a differential color row "
                    f"(color_filter {self.color_filters[i]!r}) needs both "
                    f"a 'pos' and a non-empty 'neg' list: it is "
                    f"[pos - neg] in {self.filters[i]!r} minus [pos - neg] "
                    f"in {self.color_filters[i]!r}."
                )
            overlap = set(pos) & set(neg)
            if overlap and not color:
                raise ValueError(
                    f"photType for ``{self.filters[i]}`` lists star(s) "
                    f"{sorted(overlap)} in both pos and neg."
                )

            pos_matrix[i, pos] = 1
            neg_matrix[i, neg] = 1
            label = self._combo_label(pos, neg, source_names)
            if color:
                label = (
                    f"{self._combo_label(pos, [], source_names)} "
                    f"[{self.filters[i]}] - "
                    f"{self._combo_label(neg, [], source_names)} "
                    f"[{self.neg_filters[i]}]"
                )
            elif self.dcolor_rows[i]:
                label = (
                    f"{label} [{self.filters[i]} - {self.color_filters[i]}]"
                )
            combo_labels.append(label)

        self.pos_matrix = pos_matrix
        self.neg_matrix = neg_matrix
        self.combo_labels = combo_labels

    # The inputs an SED flux source's ``paths`` must name: what the forward
    # model reads for a star (``_predicted_appmag_node``), plus ``rv_dust``
    # under ``fit_rv_dust``.
    SOURCE_INPUTS = (
        "teffsed",
        "loggsed",
        "feh",
        "av",
        "radiussed",
        "distance",
    )

    @staticmethod
    def _split_path(path):
        """``"comp.<i>.param"`` -> ``(comp, i, param)``; any other shape is
        a provider's bookkeeping error and raises naming it."""
        parts = str(path).split(".")
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError(
                f"SED flux source path {path!r} is not 'comp.<index>.param'."
            )
        return parts[0], int(parts[1]), parts[2]

    def _source_inputs(self):
        """The inputs a flux source must provide in this SED's mode."""
        return self.SOURCE_INPUTS + ((RV_DUST,) if self.fit_rv_dust else ())

    def _collect_flux_sources(self, system, star_names):
        """Every component's ``sed_flux_sources`` (Component hook), checked.

        Asked at stage 1, generically: this component knows no provider by
        name.  A provider name that is a star name, two providers with one
        name, or a path map that does not cover exactly this mode's
        ``_source_inputs`` RAISES, naming the owner -- a row could not tell
        which object it reads, or the forward model would read a value
        nobody declared.
        """
        out, owner = [], {}
        need = set(self._source_inputs())
        for comp in system.active_components.values():
            for src in comp.sed_flux_sources(system):
                if not isinstance(src, SEDFluxSource):
                    raise TypeError(
                        f"[{comp.prefix}] sed_flux_sources must return "
                        f"SEDFluxSource objects; got {type(src).__name__}."
                    )
                if src.name in star_names:
                    raise ValueError(
                        f"SED flux source {src.name!r} (from {comp.prefix}) "
                        f"has the name of a star; a photType name must name "
                        f"one object. Rename one of them."
                    )
                if src.name in owner:
                    raise ValueError(
                        f"SED flux source name {src.name!r} is provided by "
                        f"both {owner[src.name]} and {comp.prefix}."
                    )
                got = set(src.paths)
                if got != need:
                    raise ValueError(
                        f"SED flux source {src.name!r} ({comp.prefix}) maps "
                        f"{sorted(got)}; this SED reads {sorted(need)}"
                        + (
                            " (sed.fit_rv_dust adds rv_dust)"
                            if self.fit_rv_dust
                            else ""
                        )
                        + "."
                    )
                for path in src.paths.values():
                    self._split_path(path)
                owner[src.name] = comp.prefix
                out.append(src)
        return out

    def _collect_provider_filters(self, system):
        """Filter labels components read directly off the grid
        (``Component.sed_flux_filters``), not already a column."""
        alias_df = _load_alias_table()
        known = {
            resolve_filter_name(n, alias_df, alias="MIST")
            for n in list(self.row_filters) + list(self.band_filters)
        }
        out = []
        for comp in system.active_components.values():
            for label in sorted(comp.sed_flux_filters(system)):
                mist = resolve_filter_name(label, alias_df, alias="MIST")
                if mist in known:
                    continue
                known.add(mist)
                out.append(label)
        return out

    def _ensure_model_data(self):
        """Fetch the R = 150 plotting spectra from Zenodo if not cached.

        These serve only the SED figure (plot.Plot); no BC is computed
        from them. Delegates to plot_spectra.ensure_model_data so the
        record table has exactly one home -- this used to be a verbatim
        copy of it, which is how such a table goes stale.
        """
        from .plot_spectra import ensure_model_data

        # self.model_root, NOT DEFAULT_MODEL_ROOT: everything else in this
        # component reads the model under the configured root, so fetching
        # into the package root instead left a `model_root:` user with the
        # spectra in a directory nothing would look in -- 259 MB downloaded
        # twice, once uselessly (review 1.9.5).
        ensure_model_data(self.sedmodel, self.model_root)

    def consumed_sed_bands(self, system):
        """{band name: [component prefix, ...]} for every band whose
        SED-predicted flux some component reads.

        Asked of EVERY component through the generic hook
        ``Component.sed_flux_bands`` -- this component knows nothing about
        which components read a band's flux or why; each one declares it.
        Called at stage 1, so every answer comes from construction-time
        state (raw config, params file).
        """
        out = {}
        for comp in system.active_components.values():
            for band in comp.sed_flux_bands(system):
                out.setdefault(band, []).append(comp.prefix)
        return out

    def _collect_band_filters(self, consumed):
        """
        Gather the band blocks' filters that go into the BC grid, so the
        cross-component flux predictions (mulensing zeropoint, transit
        dilution, astrometry fluxfrac) share this SED's grid.

        ``consumed`` is ``consumed_sed_bands``: {band name: [reader, ...]}.
        Which band filters go in is decided by whether the filter HAS a BC
        column (published, or synthesized earlier into the per-user cache --
        ``bc_grid.locate_bc_column``) and whether its band's flux is READ:

          * a column exists: in, read or not, so predicted magnitudes, the
            reported zeropoint and the outputs keep working;
          * no column, read: in, and its column is synthesized from the
            full-resolution spectra before the grid build
            (``self._to_synthesize``; models/NextGen/bc_synthesis.py) --
            which needs the filter's native magnitude system from the band's
            ``mag_system:`` and raises without it.  Where synthesis does not
            apply (an explicit model_root, the machine cache off) it is
            passed on and build_bc_grid refuses it naming the request path.
            Dropping it instead would silently lose the constraint the band
            exists to carry (review 2.9.6);
          * no column, not read: left out, with one INFO line saying nothing
            reads its SED flux.  Requiring a column nobody reads is what
            failed a microlensing fit whose MOA band had no zeropoint.

        The one case skipped with a WARNING is a filter label with no SVO
        identity at all -- neither in the alias table nor SVO-shaped
        ("Facility/Instrument.Band"), e.g. gj1214's "MIRILRS": there is no
        bandpass to synthesize a column FROM.

        Returns the filter labels to append to the BC grid build,
        deduplicated against the .sed file's own filters.  Sets
        ``self._to_synthesize`` ({MIST column: (svo id, native system,
        where)}) and ``self._band_mag_systems`` ({MIST column: {band: stated
        system}}, checked against the column's record after the build).
        """
        sys_cfg = self.config_manager.system_config
        band_cfgs = sys_cfg.get("band") or []
        band_names = component_instance_names(sys_cfg, "band")
        alias_df = _load_alias_table()

        known_mist = {
            resolve_filter_name(n, alias_df, alias="MIST")
            for n in self.row_filters
        }
        # One entry per distinct filter: two band blocks may share a filter
        # (one read, one not), and the filter goes in if either needs it.
        pending = {}
        for band, cfg in zip(band_names, band_cfgs):
            label = cfg.get("filter")
            if not label:
                continue
            mist = resolve_filter_name(label, alias_df, alias="MIST")
            if mist in known_mist:
                continue
            entry = pending.setdefault(
                mist,
                {"label": label, "bands": [], "readers": [], "stated": {}},
            )
            entry["bands"].append(band)
            entry["readers"].extend(consumed.get(band, []))
            stated = parse_magsys(
                cfg.get("mag_system"),
                f"[band] {band!r} mag_system",
            )
            if stated is not None:
                entry["stated"][band] = stated

        self._to_synthesize = {}
        self._band_mag_systems = {}
        synth_root = synthesized_model_root(self.model_root, self.sedmodel)
        extra = []
        for mist, entry in pending.items():
            label, bands = entry["label"], entry["bands"]
            svo = resolve_filter_name(label, alias_df, alias="SVO")
            facility = facility_from_svo_name(svo)
            try:
                path = locate_bc_column(
                    self.model_root, self.sedmodel, facility, mist
                )
            except FileNotFoundError:
                # This model_root has no BC tree for the model at all: no
                # column, exactly as far as this choice is concerned (the
                # grid build raises the model-level error if it gets there).
                path = None
            if entry["stated"]:
                self._band_mag_systems[mist] = dict(entry["stated"])
            if path is not None:
                known_mist.add(mist)
                extra.append(label)
                continue
            if "/" not in svo:
                logger.warning(
                    f"SED: no BC column for band filter '{label}' "
                    f"(band(s) {bands}, facility '{facility}'). That label "
                    f"resolves to no SVO filter id, so there is no bandpass "
                    f"to compute one from -- give the band a "
                    f"'Facility/Instrument.Band' filter. Flux predictions "
                    f"in this band will be unavailable."
                )
                continue
            if not entry["readers"]:
                logger.debug(
                    f"SED: band(s) {bands} filter '{label}' ({svo}) has no "
                    f"{self.sedmodel} BC column, and no component reads its "
                    f"SED flux, so it is left out of the BC grid (no "
                    f"predicted magnitude or zeropoint is reported in it)."
                )
                continue
            readers = sorted(set(entry["readers"]))
            where = f"[band] {bands} (filter {svo!r}, read by {readers})"
            known_mist.add(mist)
            extra.append(label)
            if synth_root is None:
                logger.info(
                    f"SED: {where} has no {self.sedmodel} BC column, and a "
                    f"column cannot be synthesized here (model_root "
                    f"{self.model_root}, or the machine cache is off); the "
                    f"grid build refuses it with the request path."
                )
                continue
            self._to_synthesize[mist] = (
                svo,
                self._synthesis_native_system(svo, entry["stated"], where),
                where,
            )
        return extra

    def _synthesis_native_system(self, svo, stated, where):
        """The native magnitude system a synthesized column is recorded
        with: the band's ``mag_system:``, REQUIRED -- the column's
        m_AB - m_Vega record (magsys.py) needs it, and a guess would put
        every AB light curve or row in that band off by the offset.  A
        filter the generator already lists (``NATIVE_SYSTEM``) carries its
        own, which a stated one must match.  Raises naming the band and the
        key."""
        from ...models.NextGen.generate_NextGen_BC_Tables import NATIVE_SYSTEM

        systems = set(stated.values())
        if len(systems) > 1:
            raise ValueError(
                f"{where}: the band blocks of one filter state different "
                f"mag_system values {stated}; a filter has one native "
                f"magnitude system."
            )
        given = next(iter(systems), None)
        known = NATIVE_SYSTEM.get(svo)
        if known:
            if given is not None and given != known:
                raise ValueError(
                    f"{where}: mag_system: {given} contradicts the native "
                    f"system {known} the {self.sedmodel} generator records "
                    f"for {svo} (NATIVE_SYSTEM)."
                )
            return known
        if given is None:
            raise ValueError(
                f"{where}: the published {self.sedmodel} BC tables have no "
                f"column for this filter, so it is synthesized from the "
                f"full-resolution spectra -- and its magnitude-system record "
                f"(m_AB - m_Vega) needs the filter's native system, which "
                f"is not guessed.  State it on the band block with the "
                f"'mag_system' key: `mag_system: Vega` or `mag_system: AB` "
                f"(case-sensitive)."
            )
        return given

    def _synthesize_missing_columns(self):
        """Synthesize every column ``_collect_band_filters`` found missing
        and read (models/NextGen/bc_synthesis.py), before the grid build
        reads them.  Imported lazily: a fit whose columns all exist never
        loads the generator."""
        if not self._to_synthesize:
            return
        from ...models.NextGen.bc_synthesis import synthesize_column

        for svo, native, where in self._to_synthesize.values():
            synthesize_column(svo, native, f"SED {where}")

    def _column_table(self, col_idx):
        """The BC table grid column ``col_idx`` was read from: published,
        or the per-user synthesized-column cache (``_locate_grid_columns``,
        right after the grid build)."""
        return self._grid_column_tables[col_idx]

    def _locate_grid_columns(self):
        """After the grid build: which table each grid column came from
        (``self._grid_column_tables``), and ``self.synthesized_filters``,
        the grid filters read from the per-user synthesized-column cache
        (this fit's synthesis, or an earlier one's) -- for the magnitude-
        system record, the INFO line and the paper draft.  build_bc_grid
        read every column, so a column no table holds is a bookkeeping
        error and raises."""
        alias_df = _load_alias_table()
        self._grid_column_tables = []
        for i, name in enumerate(self.all_filters):
            col = self.mist_filters[i]
            svo = resolve_filter_name(name, alias_df, alias="SVO")
            fac = facility_from_svo_name(svo)
            path = locate_bc_column(self.model_root, self.sedmodel, fac, col)
            if path is None:
                raise RuntimeError(
                    f"SED grid column {i} ({name!r}, BC column {col}) is in "
                    f"the grid but in no {self.sedmodel} BC table."
                )
            self._grid_column_tables.append(path)

        synth_root = synthesized_model_root(self.model_root, self.sedmodel)
        self.synthesized_filters = []
        if synth_root is None:
            return
        for i, name in enumerate(self.all_filters):
            path = self._grid_column_tables[i]
            if model_root_of(path) == synth_root:
                self.synthesized_filters.append(name)
                if self.mist_filters[i] not in self._to_synthesize:
                    logger.debug(
                        f"SED: filter '{name}' (BC column "
                        f"{self.mist_filters[i]}) is not in the published "
                        f"{self.sedmodel} tables; reading the column "
                        f"synthesized earlier from the full-resolution "
                        f"spectra, cached at {path}."
                    )

    def _check_band_mag_systems(self):
        """A band's ``mag_system:`` must agree with the native system its
        column RECORDS.  It declares the native system only where a column
        is synthesized; on a published or already-cached column it is
        either redundant or wrong, and a wrong one would otherwise be
        silently ignored."""
        for mist, stated in self._band_mag_systems.items():
            if mist not in self.mist_filters:
                continue  # left out of the grid: nothing to check against
            col_idx = self.mist_filters.index(mist)
            rec, record_path = self._column_record(
                col_idx, f"[band] {sorted(stated)}"
            )
            native = rec["native_system"]
            for band, system in stated.items():
                if system != native:
                    raise ValueError(
                        f"[band] {band!r} mag_system: {system} contradicts "
                        f"the native system {native or 'none'} recorded for "
                        f"BC column {mist} in {record_path}.  The key only "
                        f"declares the native system of a SYNTHESIZED "
                        f"column; drop it, or correct it."
                    )

    def load_data(self, system):
        if self.sedfile is None:
            raise ValueError(f"sed is missing the required 'file' key")

        self._ensure_model_data()
        self._process_SED_yaml()

        # Star bookkeeping: the blend matrix is indexed over the system's
        # stars, referenced by name or index in each row's photType.
        star_names = list(system.star.names)
        self.nstars = system.star.n_elements
        yaml_nstars = self.SED_yaml.get("nstars")
        if yaml_nstars is not None and int(yaml_nstars) != self.nstars:
            logger.warning(
                f"SED file declares nstars={yaml_nstars} but the system "
                f"defines {self.nstars} star(s); using the system value."
            )
        self.providers = self._collect_flux_sources(system, star_names)
        self.source_names = star_names + [p.name for p in self.providers]
        self.nsources = len(self.source_names)
        self._build_blend_matrix(star_names)

        # Filters from the .sed file first (their columns feed the SED
        # likelihood), then any Band-referenced filters for cross-component
        # flux predictions -- those with a BC column, and those whose SED
        # flux a component reads (synthesized below if they have none).
        self.band_filters = self._collect_band_filters(
            self.consumed_sed_bands(system)
        )
        # Filters a component reads straight off the grid (sed_flux_filters:
        # the red clump's V and I at A_V = 0), after the band filters.  The
        # grid box is re-peeked over them too, so a flux source is never
        # bounded onto nodes one of its columns lacks.
        self.provider_filters = self._collect_provider_filters(system)
        if self.provider_filters:
            self._inject_grid_bounds(extra_filters=self.provider_filters)
        self.all_filters = (
            list(self.row_filters) + self.band_filters + self.provider_filters
        )
        if not self.all_filters:
            raise ValueError(
                "SED has no usable filters: the .sed file lists none and no "
                "band block references a filter with a BC column or one "
                "whose SED flux a component reads."
            )
        self._synthesize_missing_columns()

        # The star parameter bounds, from config_manager.resolve():
        # _inject_grid_bounds() registered the grid's coverage on the
        # override channel during __init__, so these are already tightened
        # to it (and to any tighter user bound). Only the grid points needed
        # to cover them are read -- e.g. an Av upper limit of 0.09 reads
        # Av = 0, 0.05, 0.1 -- and only this fit's filter columns. Bounds
        # may differ per star (user overrides); keep every grid point any
        # star can reach. loggsed is derived and only soft-bounded, so its
        # axis is read in full: the barrier lets a draw sit past its bound.
        bounds = {}
        for axis, name in (("teff", "teffsed"), ("feh", "feh"), ("av", "av")):
            cfg = self.config_manager.resolve("star", name)
            bounds[axis] = (
                float(np.min(cfg["lower"])),
                float(np.max(cfg["upper"])),
            )
        # ...and every grid point a flux source can reach (its own bounds;
        # register_parameters overlays the grid's on them at stage 3).
        for prov in self.providers:
            for axis, key in (
                ("teff", "teffsed"),
                ("feh", "feh"),
                ("av", "av"),
            ):
                comp, idx, param = self._split_path(prov.paths[key])
                cfg = self.config_manager.resolve(comp, param, element=idx)
                lo, hi = bounds[axis]
                bounds[axis] = (
                    min(lo, float(np.min(cfg["lower"]))),
                    max(hi, float(np.max(cfg["upper"]))),
                )

        grid = build_bc_grid(
            user_filter_names=self.all_filters,
            model=self.sedmodel,
            model_root=self.model_root,
            bounds=bounds,
        )
        self.bc_grid_data = grid
        self.mist_filters = grid["filter_order"]
        self._check_color_columns()
        self._locate_grid_columns()
        self._check_band_mag_systems()
        self._convert_to_bc_system()

        # Column lookup by user-facing name, MIST name, or SVO name so
        # other components can ask for a filter in whatever convention
        # their config uses.
        alias_df = _load_alias_table()
        self.filter_columns = {}
        for col, name in enumerate(self.all_filters):
            keys = {
                name,
                resolve_filter_name(name, alias_df, alias="MIST"),
                resolve_filter_name(name, alias_df, alias="SVO"),
            }
            for key in keys:
                self.filter_columns.setdefault(key, col)

        self.bc_interpolator = RegularGridInterpolator(
            points=[
                grid["teff_pts"],
                grid["logg_pts"],
                grid["feh_pts"],
                grid["av_pts"],
            ],
            values=grid["bc_values"],
        )
        # The same grid as numpy, for start-value solvers that need an SED
        # prediction before any graph exists (predict_flux_fraction_at).
        self._bc_grid_np = (
            [
                np.asarray(grid[k], dtype=float)
                for k in ("teff_pts", "logg_pts", "feh_pts", "av_pts")
            ],
            np.asarray(grid["bc_values"], dtype=float),
        )

        # The fitted-R_V mode computes the BCs from the spectrum instead.
        # The tables above still name every column, resolve its magnitude
        # system and bound the star (their box is the runtime grid's box or
        # smaller), so the two paths share everything but the BC itself.
        if self.fit_rv_dust:
            from exozippy.models.NextGen.runtime_spectra import (
                load_runtime_grid,
            )

            from .spectral_bc import SpectralBC

            if self.sedmodel != "NextGen":
                raise ValueError(
                    f"sed.fit_rv_dust reads the NextGen runtime spectra; this "
                    f"SED's model is {self.sedmodel!r}."
                )
            # One spectral column per DISTINCT filter: rows may repeat a
            # filter (two rows in I, a color row's second filter), and the
            # filter-set integrals take each filter once.  `_spectral_take`
            # maps the grid's columns onto them (None when it is the
            # identity, so a file without a repeat builds the graph it
            # always did).
            mist = list(self.mist_filters)
            first = {}
            for label, m in zip(self.all_filters, mist):
                first.setdefault(m, label)
            uniq = list(first)
            self.spectral = SpectralBC(
                load_runtime_grid(self.model_root),
                [first[m] for m in uniq],
                law="ccm89_nir",
            )
            if self.spectral.filters_mist != uniq:
                raise RuntimeError(
                    f"The spectral BCs' columns {self.spectral.filters_mist} "
                    f"are not the BC grid's distinct columns {uniq}."
                )
            take = [uniq.index(m) for m in mist]
            self._spectral_take = (
                None if take == list(range(len(uniq))) else np.asarray(take)
            )
            self._warn_mid_ir_law()

    #: Past this mean wavelength (micron) the near-IR power law is
    #: EXTRAPOLATED: every Galactic-center study finds the law grayer
    #: there (extinction.py).
    MID_IR_LAW_MICRON = 3.0

    def _warn_mid_ir_law(self):
        """Under fit_rv_dust, say which fitted filters lie where the near-IR
        power law is extrapolated (WISE W2-W4, Spitzer IRAC): their
        extinction is underestimated by an unknown factor."""
        sp = self.spectral
        lam = (sp.M @ sp.centre_um) / sp.M.sum(axis=1)
        far = [
            f for f, w in zip(sp.filters, lam) if w > self.MID_IR_LAW_MICRON
        ]
        if far:
            logger.warning(
                f"{self.log_tag()} The near-infrared extinction power law is "
                f"extrapolated past {self.MID_IR_LAW_MICRON:g} micron, where "
                f"the measured law is grayer, so the extinction in "
                f"{', '.join(far)} is underestimated.\nOn a reddened sight "
                f"line, drop those rows from the .sed file or widen their "
                f"errors."
            )

    def _check_color_columns(self):
        """A color row's two filters must be two BC columns.  ``neg_filter``
        naming the row's own column (in any alias spelling) is a
        same-filter differential row, whose one spelling has no
        ``neg_filter``."""
        for i in np.flatnonzero(self.color_rows):
            col = self.mist_filters[i]
            if self.mist_filters[self.neg_col[i]] == col:
                raise ValueError(
                    f"{self._row_where(i)}: neg_filter "
                    f"{self.neg_filters[i]!r} is the row's own filter (BC "
                    f"column {col}).  A same-filter differential row is "
                    f"spelled without neg_filter."
                )
        for i in np.flatnonzero(self.dcolor_rows):
            col = self.mist_filters[i]
            if self.mist_filters[self.color_col[i]] == col:
                raise ValueError(
                    f"{self._row_where(i)}: color_filter "
                    f"{self.color_filters[i]!r} is the row's own filter (BC "
                    f"column {col}): the differential color would be "
                    f"identically zero."
                )

    # ------------------------------------------------------------------
    # The ONE place a row's magnitude system is applied (review 1.9.1).
    #
    # Every BC column is referenced to its table's `mag_system` (Vega for
    # all of NextGen), so an AB magnitude is moved onto it before anything
    # reads self.mag: the likelihood, plot(), plot_data() and the residual
    # panel all read the converted number, so the figure shows what is
    # fitted.  Only the magnitude CENTRE moves; an additive offset leaves
    # the error unchanged.  A differential row (photType neg) is
    # -2.5 log10(F_pos/F_neg) in one band, where the offset cancels
    # exactly, so it is not shifted -- but its system is still resolved,
    # so a misspelled or unrecordable system still raises.  A COLOR row's
    # two filters each have a system (``magsys``, ``neg_magsys``; unstated
    # = native), and m_a - m_b moves onto Vega by the pos side's offset
    # MINUS the neg side's: a Vega color is the reported one minus
    # [m_AB - m_Vega](a) on an AB side a, plus [m_AB - m_Vega](b) on an AB
    # side b.
    # ------------------------------------------------------------------
    def _convert_to_bc_system(self):
        self.magsys = []
        self.neg_magsys = []
        self.ab_minus_vega = np.zeros(self.nfilters)
        if self.nfilters == 0:
            # Band filters only: no photometry row has a system to apply.
            self.mag = self.mag_reported
            return

        has_neg = self.neg_matrix.any(axis=1)
        for i in range(self.nfilters):
            name = self.filters[i]
            col = self.mist_filters[i]
            where = f"{self.sedfile}, filter row {i} ({name!r}, column {col})"
            color = bool(self.color_rows[i])
            system, offset = self._column_magsys(
                i,
                self._magsys_stated[i],
                where,
                differential_note=(
                    ""
                    if color
                    else (
                        " (for a differential row either gives the same "
                        "fit: the system cancels)"
                    )
                ),
            )
            self.magsys.append(system)
            if self.dcolor_rows[i]:
                # Every system cancels (each filter is on both sides), but
                # the second filter's record is still resolved and checked
                # against its column.
                j = int(self.color_col[i])
                self._column_magsys(
                    j,
                    None,
                    f"{where}, color_filter {self.color_filters[i]!r} "
                    f"(column {self.mist_filters[j]})",
                    differential_note=" (either gives the same fit: a "
                    "differential color cancels every system)",
                )
                self.neg_magsys.append(None)
                continue
            if not color:
                self.neg_magsys.append(None)
                if system == AB and not has_neg[i]:
                    self.ab_minus_vega[i] = offset
                continue
            j = int(self.neg_col[i])
            neg_system, neg_offset = self._column_magsys(
                j,
                self._neg_magsys_stated[i],
                f"{where}, neg_filter {self.neg_filters[i]!r} (column "
                f"{self.mist_filters[j]})",
                key="neg_magsys",
            )
            self.neg_magsys.append(neg_system)
            self.ab_minus_vega[i] = (offset if system == AB else 0.0) - (
                neg_offset if neg_system == AB else 0.0
            )

        # What the likelihood fits and the figures plot: the row's
        # magnitude on its column's Vega system.
        self.mag = self.mag_reported - self.ab_minus_vega
        converted = np.flatnonzero(self.ab_minus_vega)
        for i in converted:
            if self.color_rows[i]:
                logger.debug(
                    f"SED: color row {i} ({self.filters[i]} "
                    f"{self.magsys[i]} - {self.neg_filters[i]} "
                    f"{self.neg_magsys[i]}); fitting "
                    f"{self.mag_reported[i]:.4f} - "
                    f"{self.ab_minus_vega[i]:.4f} = {self.mag[i]:.4f} "
                    f"(Vega - Vega)."
                )
                continue
            logger.debug(
                f"SED: {self.filters[i]} is AB; fitting "
                f"{self.mag_reported[i]:.4f} - {self.ab_minus_vega[i]:.4f} "
                f"= {self.mag[i]:.4f} (Vega)."
            )

    def _column_magsys(
        self, col_idx, stated, where, differential_note="", key="magsys"
    ):
        """(system, m_AB - m_Vega) for grid column ``col_idx``.

        The ONE resolution of a magnitude in one BC column, shared by the
        SED's own rows (``_convert_to_bc_system``) and by every
        cross-component consumer of an ABSOLUTE predicted magnitude
        (``filter_magsys``; the mulensing zeropoint, issue #313).
        ``stated`` is the already-parsed internal spelling or None; None
        means the filter's NATIVE system (JDE 2026-10-01), and a filter
        with none recorded raises naming ``where``.  The column's record
        is checked against the table's own ``filter_meta`` first, so an
        offset cannot outlive the column it was computed for.  The offset
        is returned whatever the system; the caller applies it only to an
        AB magnitude.
        """
        col = self.mist_filters[col_idx]
        rec, record_path = self._column_record(col_idx, where)
        table = self._column_table(col_idx)
        fac = table.name[: -len(".bc.parquet")]

        table_meta = self._bc_table_meta
        if table not in table_meta:
            table_meta[table] = read_bc_meta(table)
        meta = table_meta[table]
        if meta.get("mag_system") != VEGA:
            raise ValueError(
                f"{where}: the {fac} BC table's mag_system is "
                f"{meta.get('mag_system')!r}; the AB conversion "
                f"(m_AB - m_Vega per column) needs a Vega-referenced "
                f"column."
            )
        if col not in meta.get("filters", {}):
            raise ValueError(
                f"{where}: the {fac} BC table carries no filter_meta "
                f"for column {col}, so its magnitude-system record "
                f"cannot be checked against it."
            )
        check_record_matches_column(
            rec, col, meta["filters"][col], record_path
        )

        system = stated
        if system is None:
            # Unstated means the filter's native system (JDE
            # 2026-10-01); a filter with none recorded must state it.
            system = rec["native_system"]
            if not system:
                raise ValueError(
                    f"{where}: no {key} is stated and {col} has "
                    f"no native magnitude system ({record_path}: none "
                    f"exists for it, or it is UNRESOLVED -- Kepler Kp, "
                    f"JDE 2026-10-01). "
                    f"State it with `{key}: Vega` or `{key}: AB`"
                    f"{differential_note}."
                )
        return system, float(rec["ab_minus_vega"])

    def _column_record(self, col_idx, where):
        """(magnitude-system record row, record path) of grid column
        ``col_idx``, from the record beside the table the column was read
        from -- the published ``NextGen.magsys.csv``, or the synthesized-
        column cache's own.  Raises naming ``where`` if it has no row."""
        col = self.mist_filters[col_idx]
        root = model_root_of(self._column_table(col_idx))
        record = read_magsys_table(root, self.sedmodel)
        record_path = magsys_table_path(root, self.sedmodel)
        if col not in record.index:
            raise ValueError(
                f"{where}: BC column {col} has no magnitude-system record in "
                f"{record_path}. Re-run write_magsys_table in "
                f"models/NextGen/generate_NextGen_BC_Tables.py for its "
                f"facility."
            )
        return record.loc[col], record_path

    def filter_magsys(self, filter_key, stated, where):
        """(system, m_AB - m_Vega) of a magnitude in one grid filter.

        For a cross-component consumer that compares an ABSOLUTE magnitude
        in its own system against this SED's Vega-referenced prediction
        (``predict_*_appmag`` always return the BC column's system, Vega).
        ``stated`` is a ``magsys.parse_magsys`` result (None = the filter's
        native system).  The offset is m_AB - m_Vega, whatever the system;
        a caller holding an AB magnitude subtracts it to reach Vega, and
        one holding Vega ignores it.  Same resolution, checks and errors as
        an SED row (``_column_magsys``).
        """
        return self._column_magsys(
            self.filter_column(filter_key), stated, where
        )

    # ------------------------------------------------------------------
    # 3) build_maps — the star axis is handled by pos/neg_matrix; nothing
    #    to convert here.
    # ------------------------------------------------------------------
    def build_maps(self):
        pass

    # ------------------------------------------------------------------
    # Shared prediction nodes. Both the likelihood and the plotting
    # compiler (and other components, via the predict_* API below) need
    # the same (nstars, nfilters) apparent-magnitude graph; build it
    # once and cache the node.
    # ------------------------------------------------------------------
    # Star Parameters the BC forward model below reads directly.  They are
    # not declared as manifest deps of anything on this component, so a
    # cross-component caller that runs at stage 6 (mulensinstrument's derived
    # zeropoint) can reach here before the topological order has built them.
    _STAR_NODE_DEPS = (
        "teffsed",
        "radiussed",
        "logmass",
        "loggsed",
        "feh",
        "av",
        "distance",
    )

    # Built at STAGE 6 (the mulensing zeropoint expression asks for it while
    # parameters are still being materialized), so it cannot be dropped at
    # the top of stage 7 the way transit's dilution node is.
    per_build_caches = ("_m_pred_matrix", "_dust_parts_cache")

    # sed.av_anchor's A_V on the reference spectrum (sight_line_dust.py).
    context_dep_names = frozenset({"anchor_av"})
    aligned_context_deps = frozenset({"anchor_av"})

    def add_parameter(self, model, param_name, system, context_nodes=None):
        """Inject the dust profile's context nodes (sight_line_dust.py)."""
        if not context_nodes and self._dust_plan is not None:
            context_nodes = self.dust_context(param_name, system) or None
        return super().add_parameter(model, param_name, system, context_nodes)

    def _ensure_star_nodes(self, system):
        """Materialize the star Parameters ``_predicted_appmag_node`` reads.

        This is the same lazy build ``Component.add_parameter`` performs for
        a declared cross-component dep ("star.mass[lens_map]"); these are
        read through the predict_* API instead of being declared, so the
        build has to happen here.  A no-op at stage 7, where every manifest
        parameter already exists.
        """
        star = getattr(system, "star", None)
        if star is None:
            return
        model = pm.modelcontext(None)
        for name in self._STAR_NODE_DEPS:
            # The shared build-time predicate, not a local isinstance: a
            # Parameter left over from an EARLIER model must be rebuilt, or
            # the SED forward model consumes the previous build's nodes
            # (review 3.14.12).
            if not Component._parameter_is_current(star, name, model):
                star.add_parameter(model, name, system)

    def source_input_node(self, system, path):
        """The scalar node an SED flux source's input ``path``
        (``"comp.<i>.param"``) names, materializing that Parameter for THIS
        build if it is not current -- the lazy build ``_ensure_star_nodes``
        does for the stars, and for the same reason (the forward model can
        be asked for at stage 6, before the topological order reaches the
        provider)."""
        comp_name, idx, param = self._split_path(path)
        comp = getattr(system, comp_name, None)
        if comp is None:
            raise ValueError(
                f"SED flux source path {path!r}: no component {comp_name!r}."
            )
        model = pm.modelcontext(None)
        if not Component._parameter_is_current(comp, param, model):
            comp.add_parameter(model, param, system)
        return getattr(comp, param).value[idx]

    def _source_vectors(self, system):
        """{input: (nsources,) node}: the stars' inputs, then each flux
        source's (``SOURCE_INPUTS`` + rv_dust under fit_rv_dust).  With no
        flux source the star vectors are returned untouched, so the graph
        is exactly the stars-only one (bit-identical start logp)."""
        self._ensure_star_nodes(system)
        star = system.star
        # loggsed is derived from logmass + radiussed (NOT radius) by the
        # star component.  Read the Parameter rather than recomputing the
        # expression here: the grid's logg extent is a soft bound ON THAT
        # PARAMETER (_inject_grid_bounds), so the quantity the barrier
        # restrains and the quantity the interpolator is handed have to be
        # the same node.
        out = {
            "teffsed": star.teffsed.value,  # K,        (nstars,)
            "loggsed": star.loggsed.value,  # dex(cm/s2)
            "feh": star.feh.value,  # dex
            "av": star.av.value,  # mag
            "radiussed": star.radiussed.value,  # R_sun
            "distance": star.distance.value,  # pc
        }
        if self.fit_rv_dust:
            out[RV_DUST] = star.rv_dust.value
        if not self.providers:
            return out
        for key in list(out):
            extra = [
                self.source_input_node(system, prov.paths[key])
                for prov in self.providers
            ]
            out[key] = pt.concatenate([out[key], pt.stack(extra)])
        return out

    def nir_alpha_node(self, system):
        """The sight line's near-IR extinction exponent, ``sed.nir_alpha``
        (a scalar node), materialized for THIS build if it is not current
        -- the forward model, the red clump and the dust anchor can each
        ask for it at stage 6 before the topological order reaches it."""
        if not self.fit_rv_dust:
            raise ValueError(
                f"[{self.prefix}] nir_alpha exists only under fit_rv_dust."
            )
        model = pm.modelcontext(None)
        if not Component._parameter_is_current(self, NIR_ALPHA, model):
            self.add_parameter(model, NIR_ALPHA, system)
        # The singleton's one element: a SCALAR, so it broadcasts over every
        # source and every bin alike.
        return self.nir_alpha.value[0]

    def nir_alpha_start(self):
        """``sed.nir_alpha``'s start (numpy start-value solvers), read the
        way they read sed.rv_dust's."""
        if not self.fit_rv_dust:
            raise ValueError(
                f"[{self.prefix}] nir_alpha exists only under fit_rv_dust."
            )
        return float(
            np.atleast_1d(
                self.config_manager.resolve("sed", NIR_ALPHA, element=0)[
                    "initval"
                ]
            )[0]
        )

    def bc_node(self, teff, logg, feh, av, rv=None, alpha=None):
        """(n, n_all_filters) bolometric corrections at (n,) coordinate
        vectors: the table interpolator, or under ``fit_rv_dust`` the
        spectral path at ``rv`` and the sight line's near-IR exponent
        ``alpha`` (``nir_alpha_node``; both required there, ignored here).
        THE one evaluation of this SED's grid -- the forward model calls
        it, and a component reading a BC directly (the red clump's (V-I)_0
        and its band extinctions) calls it too, so there is never a second
        grid (components.md, "A plot never recomputes the model")."""
        if self.fit_rv_dust:
            if rv is None or alpha is None:
                raise ValueError(
                    "SED.bc_node: fit_rv_dust needs rv and alpha "
                    "(sed.nir_alpha_node)."
                )
            # Interpolate the spectrum, redden it at the star's own R_V and
            # the sight line's alpha, integrate the bands (spectral_bc.py).
            bc = self.spectral.bc_node(teff, logg, feh, av, rv, alpha)
            if self._spectral_take is not None:
                bc = bc[:, self._spectral_take]
            return bc
        # RegularGridInterpolator.evaluate expects shape (ntest, ndim).
        coords = pt.stack([teff, logg, feh, av], axis=-1)
        return self.bc_interpolator.evaluate(coords)  # (n, n_filters)

    def bc_np(self, filter_key, teff, logg, feh, av, rv=None, alpha=None):
        """``bc_node`` for one point and one filter, as numpy (start-value
        solvers), with coordinates clipped to the grid -- the twin
        ``predict_flux_fraction_at`` uses.  Under ``fit_rv_dust`` ``rv``
        and ``alpha`` (``nir_alpha_start``) are required."""
        col = self.filter_column(filter_key)
        if self.fit_rv_dust:
            if self._spectral_take is not None:
                col = int(self._spectral_take[col])
            return float(
                self.spectral.bc_np(teff, logg, feh, av, rv, alpha)[col]
            )
        from scipy.interpolate import RegularGridInterpolator as _RGI

        axes, bc_values = self._bc_grid_np
        coords = [
            float(np.clip(c, ax[0], ax[-1]))
            for c, ax in zip((teff, logg, feh, av), axes)
        ]
        return float(_RGI(axes, bc_values[..., col])([coords])[0])

    def appmag_np(
        self,
        filter_key,
        teff,
        logg,
        feh,
        av,
        radius,
        distance,
        rv=None,
        alpha=None,
    ):
        """Predicted apparent magnitude of one source in one filter, as
        numpy: the forward model of ``_predicted_appmag_node`` at a point
        (start-value solvers; the red clump's extinction seed)."""
        bc = self.bc_np(filter_key, teff, logg, feh, av, rv, alpha)
        lbol = LUM_CONST * radius**2 * teff**4
        mbol = -2.5 * np.log10(lbol) + LOG_L0_CONST
        return float(mbol - bc + 5.0 * np.log10(distance) - 5.0)

    def _predicted_appmag_node(self, system):
        """Per-source predicted apparent mags, shape (nsources,
        n_all_filters): the stars, then the SED flux sources."""
        if getattr(self, "_m_pred_matrix", None) is not None:
            return self._m_pred_matrix

        v = self._source_vectors(system)
        teffsed = v["teffsed"]
        radiussed = v["radiussed"]
        distance = v["distance"]
        bc = self.bc_node(
            teffsed,
            v["loggsed"],
            v["feh"],
            v["av"],
            v.get(RV_DUST),
            self.nir_alpha_node(system) if self.fit_rv_dust else None,
        )

        # Bolometric luminosity
        Lbol = calc_luminosity(radiussed, teffsed)
        # Absolute bolometric magnitude from bolometric luminosity.
        # M_bol = -2.5 log10(L_bol / L_0) with the IAU 2015 zero point.
        # See physics.calc_absbolmag, which adds constants.LOG_L0_CONST
        # (= 2.5 log10(L_0 / L_sun) = M_bol_sun = 4.7400).
        Mbol_abs = calc_absbolmag(Lbol)  # (nstars,)

        # Absolute magnitude per star per filter.
        M_abs = calc_absmag_from_bc(Mbol_abs[:, None], bc)

        # Predicted apparent magnitude using the distance modulus.
        self._m_pred_matrix = calc_appmag(M_abs, distance[:, None])
        return self._m_pred_matrix

    def _combined_appmag_node(self, system):
        """
        Predicted magnitude for each .sed filter row, combining stars per
        the pos/neg matrices: blended rows are flux sums, differential rows
        are -2.5*log10(F_pos/F_neg) (exofast_multised convention), with
        F_neg in the neg side's filter (``neg_col``: the row's own column,
        or a color row's second one).  Shape (nfilters,).
        """
        m_all = self._predicted_appmag_node(system)
        m_app = m_all[:, : self.nfilters]
        F = 10 ** (-0.4 * m_app)  # (nstars, nfilters)
        Cpos = self.pos_matrix  # (nfilters, nstars)
        Cneg = self.neg_matrix
        F_pos = pt.sum(Cpos * F.T, axis=1)  # (nfilters,)
        # Without a color row every neg side reads its row's own column, so
        # the graph is the same-filter one (start logp bit-identical).
        F_negside = (
            10 ** (-0.4 * m_all[:, self.neg_col])
            if self.color_rows.any()
            else F
        )
        F_neg = pt.sum(Cneg * F_negside.T, axis=1)
        has_neg = self.neg_matrix.any(axis=1)  # static numpy mask
        F_neg_safe = pt.switch(pt.as_tensor(has_neg), F_neg, 1.0)
        m_rows = -2.5 * (pt.log10(F_pos) - pt.log10(F_neg_safe))
        idx = np.flatnonzero(self.dcolor_rows)
        if idx.size == 0:
            # No differential color row: the graph it always was.
            return m_rows
        # A differential color row subtracts the same differential in its
        # color_filter, [m_pos(b) - m_neg(b)]; only those rows enter (a
        # static index set, assembled with set_subtensor, never a where).
        F_b = 10 ** (-0.4 * m_all[:, self.color_col[idx]])  # (nsrc, nd)
        Fp_b = pt.sum(self.pos_matrix[idx] * F_b.T, axis=1)
        Fn_b = pt.sum(self.neg_matrix[idx] * F_b.T, axis=1)
        m_b = -2.5 * (pt.log10(Fp_b) - pt.log10(Fn_b))
        return pt.set_subtensor(m_rows[idx], m_rows[idx] - m_b)

    # ------------------------------------------------------------------
    # Public flux-prediction API for other components (mulensinstrument
    # f_source constraint, transit deblending, astrometry fluxfrac).
    # Component-specific SED logic stays here; callers just hand over a
    # star index (or indices) and a filter in any supported naming
    # convention (user/VOID, MIST, or SVO).
    # ------------------------------------------------------------------
    def filter_column(self, filter_key):
        """Grid column for a filter name; raises KeyError with guidance."""
        if filter_key in self.filter_columns:
            return self.filter_columns[filter_key]
        alias_df = _load_alias_table()
        for alias in ("MIST", "SVO"):
            resolved = resolve_filter_name(filter_key, alias_df, alias=alias)
            if resolved in self.filter_columns:
                return self.filter_columns[resolved]
        raise KeyError(
            f"Filter '{filter_key}' is not in this SED's BC grid. "
            f"Available: {sorted(self.filter_columns)}. Band-referenced "
            f"filters are only included when their BC tables exist."
        )

    def has_filter(self, filter_key):
        try:
            self.filter_column(filter_key)
            return True
        except KeyError:
            return False

    # The star parameters that exist ONLY as inputs to this component's
    # forward model: Star declares them inside its `sed` branch and nothing
    # else reads them, so on a star whose SED flux nothing reads they are
    # read by nothing at all (Star pins them there).  The rest of what the
    # forward model reads (_STAR_NODE_DEPS) has other readers: feh is
    # Star's structure-activity question, distance and logmass belong to
    # the galactic model, the IMF and the kinematics.
    STAR_KNOBS = ("av", "radiussed", "teffsed")

    # Per star, what a set of photometric rows has to determine before an
    # error scale can be measured from what is left: the BC grid's three
    # SAMPLED axes (the three _inject_grid_bounds bounds hard) and one flux
    # scale (radiussed -- distance is exactly degenerate with it in the
    # photometry, so the two count once).  loggsed is derived, and logmass
    # reaches the magnitudes only through it, where the BCs barely move.
    PHOTOMETRIC_DOF = ("teffsed", "feh", "av", "radiussed")

    def photometric_readers(self, system):
        """Every likelihood term that reads a star's SED-predicted flux.

        THE single readership predicate for this component, in the shape of
        ``Star.structure_consumers`` and ``Band.ld_consumers``: one list of
        ``SEDReader(label, star)``, from which ``seen_star_mask`` and
        ``data_free_inventory`` are both derived.  A star is read when:

          * an SED filter row names it, on either side (``pos_matrix`` or
            ``neg_matrix`` column non-zero);
          * a microlensing light curve TIES its source flux to the SED --
            a prediction in its band AND a user-stated zeropoint ``mu`` and
            ``sigma`` (``MulensInstrument.sed_tie_mask``).  With no stated
            tie the zeropoint is only reported, so nothing reads the
            source's flux through it (review 2.9.11; until then every
            source counted as read);
          * an unresolved background's flux is tied to a light curve
            (``Background.sed_read_stars``: the primary source and the
            tied instance's psf_stars, whose SED fluxes the derived
            fluxratio subtracts);
          * a light curve with a prediction carries
            ``sed_constrains_blend: true``: f_blend is tied to the
            non-source stars' predicted flux through the zeropoint, which
            reads the source's too -- so every star;
          * a transit references a band (the dilution reads the host's flux
            fraction against every other star -- conservatively, every
            star);
          * an absolute-astrometry instrument references a band (photocenter
            fluxfrac: host and companion -- conservatively, every star).

        Why it matters: a lens no photometric term sees keeps a free teff
        whose only constraint is a Ks tie -- Ks is a weak thermometer for a
        hot star -- so its posterior width grows with the lens mass and
        marginalizing over it tilts pi_rel low (the DC2018 sweep2 lens
        masses came out 2-5x high; star.md, "Photometrically unseen
        stars").

        Reads raw configs where the parsed maps may not exist yet (this is
        called at stage 3, and other components' build_maps ordering is not
        guaranteed) -- the same ruling as ``Band.ld_consumers``.  A
        ``mulensinstrument`` block no component backs (a premature block)
        is answered conservatively: its source read, its blend tie as
        configured.
        """
        star = system.star
        n = int(star.n_elements)
        names = list(getattr(star, "names", None) or [])
        out = []

        def _mark(label, stars):
            for i in stars:
                i = int(i)
                if 0 <= i < n:
                    out.append(SEDReader(label, i))

        def _cfgs(comp):
            if comp is None:
                return []
            cfg = getattr(comp, "config", None)
            if cfg is None:
                cfg = comp
            return [c or {} for c in (cfg if isinstance(cfg, list) else [cfg])]

        def _star_index(ref):
            if isinstance(ref, (int, np.integer)):
                return int(ref)
            try:
                return int(resolve_star_ref(ref, names, "body"))
            except Exception:  # noqa: BLE001 -- an unresolvable body is not ours to diagnose here
                return None

        # 1. SED filter rows (pos/neg matrices built in load_data, stage 1).
        # Their columns past the stars are SED flux sources, which
        # provider_readers reports: an SEDReader is a star.
        bm = np.asarray(self.pos_matrix) | np.asarray(self.neg_matrix)
        if bm.size:
            _mark(SED_ROW, np.nonzero((bm[:, :n] != 0).any(axis=0))[0])

        # 2. microlensing source ties, 3. blend-tied light curves.
        src = in_topology(system, "source")
        src_idx = []
        smap = getattr(src, "star_map", None)
        if smap is not None:
            src_idx = [int(i) for i in np.atleast_1d(smap)]
        else:
            for c in _cfgs(src):
                i = _star_index(c.get("body"))
                if i is not None:
                    src_idx.append(i)
        mi = in_topology(system, "mulensinstrument")
        if isinstance(mi, Component):
            tied = mi.sed_tie_mask(system)
            pred = mi.sed_prediction_mask(system)
            # A severed star (revise_after_starts) has no prediction, so a
            # tie that needs one is dropped: the zeropoint where a SOURCE is
            # severed (sed_prediction_mask already says so), the blend tie
            # where a NON-source is.
            others = [i for i in range(n) if i not in src_idx]
            blend_ok = self.can_predict(others)
            for i, (c, lc) in enumerate(zip(mi.config, mi.names)):
                if tied[i]:
                    _mark(f"zeropoint tie ({lc})", src_idx)
                if (
                    pred[i]
                    and blend_ok
                    and src_idx
                    and c.get("sed_constrains_blend", False)
                ):
                    _mark(f"blend tie ({lc})", range(n))
        elif mi is not None:
            _mark("mulensinstrument", src_idx)
            if src_idx and any(
                bool(c.get("sed_constrains_blend", False)) for c in _cfgs(mi)
            ):
                _mark("blend tie", range(n))

        # 3b. the unresolved background's light-curve tie (background.md):
        # its derived flux reads the primary source's and every psf_stars
        # member's predicted flux in the tied band.
        bg = in_topology(system, "background")
        if isinstance(bg, Component):
            _mark("background light-curve tie", bg.sed_read_stars(system))

        # 4. transit seddeblend, 5. absolute astrometry: conservative.
        if in_topology(system, "band") is not None:
            from exozippy.components.transit.transit import Transit

            if Transit.sed_reads_dilution(
                _cfgs(in_topology(system, "transit")), n
            ):
                _mark("transit dilution", range(n))
            if any(
                "band" in c
                for c in _cfgs(in_topology(system, "astrometryinstrument"))
            ):
                _mark("astrometric fluxfrac", range(n))
        return out

    def provider_readers(self, system):
        """{flux-source name: [labels]} of the terms reading each SED flux
        source -- today only SED rows (no cross-component tie reads one).
        The sibling of ``photometric_readers``, kept apart so an SEDReader
        stays a STAR index and nothing star-side (``seen_star_mask``,
        ``Star.structure_consumers``, the unseen-star pins) changes."""
        n = int(system.star.n_elements)
        bm = np.asarray(self.pos_matrix) | np.asarray(self.neg_matrix)
        out = {}
        for k, prov in enumerate(self.providers):
            read = bm.size and bool((bm[:, n + k] != 0).any())
            out[prov.name] = [SED_ROW] if read else []
        return out

    def seen_star_mask(self, system):
        """Which stars some likelihood term actually SEES through the SED.

        True where ``photometric_readers`` names the star.  Every other
        star's SED-side parameters (``STAR_KNOBS``) are read by nothing at
        all, and its radius/teff/feh only by whatever relation or user prior
        names it.  ``Star`` pins the SED-side knobs for the unseen stars
        (opt-in pin, a params entry still frees one) and marks this
        component as reading only the seen stars, so their radius/teff/feh
        take the structural inactive tier unless a relation reads them.
        The floors below are masked to the same stars.
        """
        seen = np.zeros(int(system.star.n_elements), dtype=bool)
        for r in self.photometric_readers(system):
            seen[r.star] = True
        return seen

    def data_free_inventory(self, system):
        """The SED knobs no data constrains, derived from the topology.

        One answer shared by every consumer (reviews 2.9.11, 2.9.15):
        ``register_parameters`` pins errscale from it, ``Star`` pins the
        ``STAR_KNOBS`` of the unread stars and lets their structure fall to
        the inactive tier, and the no-grid fallback severs a star by
        removing it from the readers -- after which the same inventory says
        what severing left unconstrained.  See ``DataFreeInventory``.

        ``n_free`` counts, for each star a photometric row names, the
        ``PHOTOMETRIC_DOF`` coordinates the user has not pinned
        (``sigma: 0``), plus errscale itself.  A coordinate with a prior
        still counts: the rule is JDE's "fewer usable photometric rows than
        free SED parameters", not an information count.
        """
        readers = self.photometric_readers(system)
        n = int(system.star.n_elements)
        read_by = {i: [] for i in range(n)}
        for r in readers:
            if r.label not in read_by[r.star]:
                read_by[r.star].append(r.label)
        row_stars = sorted({r.star for r in readers if r.label == SED_ROW})
        # Under the sight-line dust profile a star's A_V is DERIVED from the
        # profile, and its own coordinate is the scatter about it, av_frac;
        # the profile's anchor (and the split's near R_V and boundary) are
        # counted once, below.
        plan = self.dust_plan(system)
        dof = self.photometric_dof(plan)
        pinned = {p: set(system.star.user_pinned_stars(p)) for p in dof}
        n_free = 1 + sum(
            1 for s in row_stars for p in dof if s not in pinned[p]
        )
        # A flux source a row reads brings its own count (SEDFluxSource.
        # photometric_dof); one no row reads constrains nothing here.
        prov_read = self.provider_readers(system)
        read_providers = [p for p in self.providers if prov_read[p.name]]
        n_free += sum(p.photometric_dof for p in read_providers)
        # The sight line's R_V and near-IR exponent are ONE free coordinate
        # each however many sources the rows read (unless the user pinned
        # it).
        if self.fit_rv_dust and (row_stars or read_providers):
            n_free += sum(
                1
                for name in (RV_DUST, NIR_ALPHA)
                if not self._sightline_param_user_pinned(name)
            )
        if plan.on and (row_stars or read_providers):
            n_free += 1 + (2 if plan.split else 0)
        return DataFreeInventory(
            n_rows=int(self.nfilters),
            n_free=n_free,
            readers={i: tuple(v) for i, v in read_by.items()},
            severed=tuple(sorted(self.severed_stars)),
            star_knobs=self.star_knobs(plan),
        )

    def star_knobs(self, plan):
        """``STAR_KNOBS``, plus ``av_frac`` under the dust profile (where av
        is derived and av_frac is the star's own extinction coordinate)."""
        return self.STAR_KNOBS + (("av_frac",) if plan.on else ())

    def photometric_dof(self, plan):
        """``PHOTOMETRIC_DOF``, with av_frac for av under the profile."""
        if not plan.on:
            return self.PHOTOMETRIC_DOF
        return tuple(
            "av_frac" if p == "av" else p for p in self.PHOTOMETRIC_DOF
        )

    def _sightline_param_user_pinned(self, name):
        """Did the params file pin sed.<name> (sigma: 0)?"""
        user = getattr(self.config_manager, "user_params", None) or {}
        for key in (
            f"{self.prefix}.{name}",
            f"{self.prefix}.0.{name}",
            f"{self.prefix}.{self.names[0]}.{name}",
        ):
            entry = user_entry(user, key)
            if entry is not None and entry.get("sigma") == 0:
                return True
        return False

    def can_predict(self, star_indices):
        """Can this SED predict the (blended) flux of ``star_indices``?

        False when any of them was severed by the no-grid fallback
        (``revise_after_starts``): its bolometric corrections would be the
        grid's edge cell extrapolated, and no grid hosts it.
        """
        return not (set(int(i) for i in star_indices) & self.severed_stars)

    # The BC grid's SAMPLED axes: two finite grid-extent bounds put each on
    # the logit transform, so the grid box IS its support and a start outside
    # it has no raw coordinate (Parameter.build_pymc refuses it).  loggsed,
    # the fourth axis, is derived and only soft-bounded, so an off-grid
    # loggsed start is a warning (_declare_grid_support), not a reason to
    # sever.
    _SAMPLED_GRID_AXES = ("teffsed", "feh", "av")

    # Readers whose link to a star the fallback may cut: a cross-component
    # TIE (one prior term each), not the SED's own photometry.
    _SEVERABLE_READERS = ("zeropoint tie", "blend tie")

    def revise_after_starts(self, system):
        """The no-grid fallback (review 2.9.15): SEVER a star no BC grid
        can host, and drop what severing leaves unconstrained.

        Runs after stage 4, the first point at which a data-derived start
        exists (Component.revise_after_starts).  A star the SED reads whose
        solved start lies outside the grid box on a sampled axis
        (``_SAMPLED_GRID_AXES``) has no raw coordinate on that axis, so the
        build would refuse it.  JDE's ruling on 2.9.13 stands -- "raising is
        the right move when we try to include the SED but we have no grid for
        it" -- so where SED PHOTOMETRY (or a transit dilution or astrometric
        fluxfrac) reads the star, nothing is severed and the build raises as
        before.  Where the star is read only through a cross-component TIE
        (the microlensing zeropoint and blend ties, ``_SEVERABLE_READERS``),
        the SED is not what the fit is about, and the fallback applies:

          * the star joins ``severed_stars``; ``can_predict`` then refuses
            it, so the ties that need its flux are dropped -- a severed
            SOURCE has no zeropoint tie on any light curve (its zeropoint
            element is inactive, the user's prior on it unused), a severed
            non-source no blend tie;
          * what that leaves unread is exactly ``data_free_inventory``'s
            answer, so the second registration pass pins its ``STAR_KNOBS``
            (Star's unread-star pin, which also lifts its loggsed barrier)
            and lets radius/teff/feh fall to the inactive tier unless a
            relation, a track or a user prior reads them -- the light
            curve's own constraints (rho, and through star_constrains_rho
            the source radius) are untouched.

        Returns one (message, param_paths) per severed star; System.prepare
        re-runs stages 3-4 and logs and records each.  Loud by design: the
        fitted parameter set no longer matches the config the user wrote,
        and a sweep where some events severed is not one population unless
        it says so.  The ``.sed`` model is the long-term answer (a grid that
        reaches the star, review 2.9.14).
        """
        if self.severed_stars or not self._grid_bound_paths:
            return []
        star = system.star
        n = int(star.n_elements)
        cm = self.config_manager
        inv = self.data_free_inventory(system)
        off = {}
        plan = self.dust_plan(system)
        axes = tuple(
            a for a in self._SAMPLED_GRID_AXES if not (plan.on and a == "av")
        )
        for param in axes:
            cfg = cm.resolve("star", param, shape=(n,), names=star.names)
            init = np.asarray(cfg["initval"], dtype=float)
            lo = np.asarray(cfg["lower"], dtype=float)
            hi = np.asarray(cfg["upper"], dtype=float)
            sig = cfg.get("sigma")
            fixed = (
                np.zeros(n, dtype=bool)
                if sig is None
                else np.asarray(sig, dtype=float) == 0.0
            )
            for i in range(n):
                # An unread star's knobs are pinned and a pinned element is
                # never bound-checked: it cannot raise, so it needs nothing.
                if not inv.readers[i] or fixed[i] or lo[i] <= init[i] <= hi[i]:
                    continue
                off.setdefault(i, []).append(
                    f"{param} = {init[i]:.6g} (start from "
                    f"{cm.initval_source('star', param, element=i)}) is "
                    f"outside the grid's [{lo[i]:.6g}, {hi[i]:.6g}]"
                )
        if not off:
            return []

        severed = []
        for i, why in sorted(off.items()):
            readers = inv.readers[i]
            fixed_by = [
                r for r in readers if not r.startswith(self._SEVERABLE_READERS)
            ]
            if fixed_by:
                logger.warning(
                    f"[{self.prefix}] star '{star.names[i]}': "
                    f"{'; '.join(why)} of the {self.sedmodel} bolometric-"
                    f"correction grid, and it is read by "
                    f"{', '.join(fixed_by)} -- the SED itself, so the "
                    f"no-grid fallback does NOT apply and the build will "
                    f"refuse the start (review 2.9.13: raising is right when "
                    f"the SED is included but no grid covers the star)."
                )
                continue
            severed.append((i, why, readers))
        if not severed:
            return []

        self.severed_stars = frozenset(i for i, _, _ in severed)
        after = self.data_free_inventory(system)
        knob_paths = [
            f"star.{star.names[j]}.{knob}"
            for knob in after.star_knobs
            for j in after.data_free[f"star.{knob}"]
        ]
        out = []
        for i, why, readers in severed:
            name = star.names[i]
            newly_unread = [
                star.names[j]
                for j in after.unread_stars
                if j != i and inv.readers[j]
            ]
            msg = (
                f"SED link SEVERED for star '{name}' (review 2.9.15): "
                f"{'; '.join(why)} of the {self.sedmodel} bolometric-"
                f"correction grid, so no grid can host it. It was read only "
                f"through {', '.join(readers)}; those ties are DROPPED, and "
                f"what that leaves unconstrained is no longer fitted: "
                f"{'/'.join(after.star_knobs)} pinned"
                + (
                    f" (also on {', '.join(newly_unread)}, read only through "
                    f"a dropped tie)"
                    if newly_unread
                    else ""
                )
                + ", radius/teff/feh inactive unless a relation, a track or "
                f"a user prior reads them. The fitted parameter set no "
                f"longer matches the config; a sweep in which some events "
                f"severed is not one population unless it says so. A BC "
                f"grid that reaches this star (the .sed file's 'model:') "
                f"restores the link."
            )
            out.append((msg, knob_paths))
        return out

    def predict_star_appmag(self, star_idx, filter_key, system):
        """Predicted apparent magnitude of one star in one filter (scalar node)."""
        col = self.filter_column(filter_key)
        return self._predicted_appmag_node(system)[star_idx, col]

    def predict_blend_appmag(self, star_indices, filter_key, system):
        """Predicted apparent magnitude of the flux sum of several stars."""
        col = self.filter_column(filter_key)
        m = self._predicted_appmag_node(system)[:, col]  # (nstars,)
        idx = np.asarray(list(star_indices), dtype=int)
        F_sum = pt.sum(10 ** (-0.4 * m[idx]))
        return -2.5 * pt.log10(F_sum)

    def predict_flux_fraction(
        self, star_idx, filter_key, system, star_indices=None
    ):
        """
        Fraction of the total flux of the stars ``star_indices`` (default:
        all modeled stars) contributed by one star in one filter. Used for
        the transit seddeblend prior and the astrometric photocenter
        fluxfrac.  ``star_indices`` must include ``star_idx``.
        """
        col = self.filter_column(filter_key)
        m = self._predicted_appmag_node(system)[:, col]  # (nstars,)
        F = 10 ** (-0.4 * m)
        if star_indices is None:
            return F[star_idx] / pt.sum(F)
        if star_idx not in star_indices:
            raise ValueError(
                f"predict_flux_fraction: star {star_idx} is not among "
                f"star_indices {list(star_indices)}"
            )
        idx = np.asarray(list(star_indices), dtype=int)
        return F[star_idx] / pt.sum(F[idx])

    # Star values predict_flux_fraction_at reads, per star (internal units,
    # which are the user units for all six).
    FLUX_FRACTION_INPUTS = (
        "teffsed",
        "loggsed",
        "feh",
        "av",
        "radiussed",
        "distance",
    )

    def predict_flux_fraction_at(
        self, star_idx, filter_key, values, star_indices
    ):
        """``predict_flux_fraction`` evaluated numerically, with no graph.

        For start-value solvers (the relaxation engine runs at stage 4, long
        before the SED's nodes exist).  ``values`` maps each name in
        ``FLUX_FRACTION_INPUTS`` to a ``{star index: value}`` dict covering
        ``star_indices``.  Same physics as ``_predicted_appmag_node``: the
        flux in the band goes as R^2 Teff^4 10^(0.4 BC) / d^2, BC linearly
        interpolated on the grid with coordinates clipped to it, as a start
        value only needs to be close.  Every input is a relaxation-engine
        symbol (sed/symbolic_physics.py), so ``probe_start`` reads them all.
        """
        from scipy.interpolate import RegularGridInterpolator as _RGI

        if star_idx not in star_indices:
            raise ValueError(
                f"predict_flux_fraction_at: star {star_idx} is not among "
                f"star_indices {list(star_indices)}"
            )
        col = self.filter_column(filter_key)
        axes, bc_values = self._bc_grid_np
        interp = _RGI(axes, bc_values[..., col])
        flux = {}
        for j in star_indices:
            if self.fit_rv_dust:
                bc = self.bc_np(
                    filter_key,
                    values["teffsed"][j],
                    values["loggsed"][j],
                    values["feh"][j],
                    values["av"][j],
                    values[RV_DUST][j],
                    self.nir_alpha_start(),
                )
            else:
                coords = [
                    values["teffsed"][j],
                    values["loggsed"][j],
                    values["feh"][j],
                    values["av"][j],
                ]
                coords = [
                    float(np.clip(c, ax[0], ax[-1]))
                    for c, ax in zip(coords, axes)
                ]
                bc = float(interp([coords])[0])
            flux[j] = (
                values["radiussed"][j] ** 2
                * values["teffsed"][j] ** 4
                * 10 ** (0.4 * bc)
                / values["distance"][j] ** 2
            )
        return flux[star_idx] / sum(flux.values())

    # ------------------------------------------------------------------
    # 4) build_likelihood — Normal likelihood over the .sed filter rows
    #    (blended/differential magnitudes), plus the teffsed/fbolsed
    #    floor potentials tying the SED-side parameters to the primary
    #    stellar parameters.
    # ------------------------------------------------------------------
    @staticmethod
    def _fractional_floor_logp(value, sed_value, floor):
        """Per-element Gaussian logp with sigma = floor * value, NORMALIZED.

        Same shape as ``relations._add_penalty(..., normalize=True)``, and
        normalized for the same reason: sigma tracks a sampled quantity, so
        -log(sigma) is a function of the parameters and not a constant.
        The 2pi is dropped, exactly as it is there.
        """
        sigma = value * floor
        return -0.5 * pt.sqr((value - sed_value) / sigma) - pt.log(
            pt.abs(sigma)
        )

    def build_likelihood(self, model, system):
        star = system.star

        teff = star.teff.value  # K
        teffsed = star.teffsed.value  # K
        fbol = star.fbol.value  # erg/s/cm2
        fbolsed = star.fbolsed.value  # erg/s/cm2

        if self.nfilters > 0:
            m_pred = self._combined_appmag_node(system)  # (nfilters,)

            mag_data = pm.Data(f"sed_mag_data", self.mag)
            err_data = pm.Data(f"sed_mag_err", self.err)

            sigma = err_data * self.errscale.value

            pm.Normal(
                f"{self.prefix}.model",
                mu=m_pred,
                sigma=sigma,
                observed=mag_data,
            )
            self._add_magsys_prose(system)

        # These link the SED-derived teff/fbol to the star's own, with a user
        # settable FRACTIONAL error floor -- so sigma is a function of a
        # sampled parameter, not a constant, and the -log(sigma) term is kept.
        #
        # That is the house convention and the reason for it is statistical,
        # not cosmetic (components/relations.py `_add_penalty`, and mann vs
        # torres): with sigma proportional to x, dropping the normalization
        # leaves a -d/dx log(x) = -1/x tilt, i.e. exactly 1 nat of free
        # likelihood per e-fold of x, pushing teff and fbol up for no
        # physical reason. torres drops the term only because ITS sigma is a
        # constant in dex, where it is an additive constant.
        # Masked to the stars this SED actually predicts a flux for (see
        # `seen_star_mask`): a floor on a star nothing photometric reads
        # would be a likelihood term tying two unconstrained quantities to
        # each other, and it is what made `Star.structure_consumers` count
        # the SED as reading EVERY star's radius/teff (2026-09).
        seen_w = pt.as_tensor_variable(
            np.asarray(self.seen_star_mask(system), dtype=float)
        )
        self.teffsed_floor_prior = pm.Potential(
            "sed.teffsed_floor_prior",
            pt.sum(
                seen_w
                * self._fractional_floor_logp(teff, teffsed, self.teffsedfloor)
            ),
        )
        self.fbolsed_floor_prior = pm.Potential(
            "sed.fbolsed_floor_prior",
            pt.sum(
                seen_w
                * self._fractional_floor_logp(fbol, fbolsed, self.fbolsedfloor)
            ),
        )

        self._declare_grid_support(system)
        self._add_data_free_prose(system)
        self._add_synthesized_prose(system)
        self._add_spectral_prose(system)
        self._add_model_prose(system)
        self._add_dust_prose(system)

    # ------------------------------------------------------------------
    # The BC grid's support, as the reports see it.
    #
    # Three of the four grid axes are sampled star Parameters whose grid
    # extent IS their support (the logit transform), so "U(lo, hi)" is a
    # true statement about them and nothing needs declaring.  loggsed is
    # derived, so its grid extent is a soft barrier that
    # Parameter.build_pymc adds generically -- and _own_prior_str reports
    # a derived parameter carrying two finite bounds as "U(lo, hi)",
    # which is exactly the prior a barrier is NOT.  The barrier is added
    # by parameter.py rather than here, but the reason it exists is this
    # component's, so this component declares it (see "Reporting
    # component-added priors" in src/exozippy/components/parameter.md).
    #
    # The same pass is where an off-grid START is reported.  It has to be
    # a warning and not a raise: the interpolator extrapolates rather
    # than failing there, so such a fit HAS been running -- refusing it
    # now would break configs that produced published numbers, and the
    # barrier will pull the chain back on-grid by itself.  The message
    # names the star, the value, the grid and the two real remedies,
    # because "your star is off the grid" is a statement about the model
    # grid's coverage, not about a typo in the params file.
    # ------------------------------------------------------------------
    def _declare_grid_support(self, system):
        from ...outputs.texutils import latex_escape

        axes = self.grid_axes
        if not isinstance(axes, dict) or "logg_pts" not in axes:
            return
        star = getattr(system, "star", None)
        loggsed = getattr(star, "loggsed", None)
        if not isinstance(loggsed, Parameter):
            return

        lo = float(axes["logg_pts"].min())
        hi = float(axes["logg_pts"].max())

        loggsed.add_prior_contribution(
            latex=(
                rf"soft bound to the {latex_escape(self.sedmodel)} "
                rf"bolometric-correction grid"
            ),
            text=f"soft bound to the {self.sedmodel} BC grid",
            supersedes_bounds=True,
            # NOT the default "normalized on": this is a barrier at the
            # interval's edges, not a density over it.
            support_phrase="whose logg support is",
        )
        if self.fit_rv_dust:
            support = (
                r"The model spectra are interpolated on a regular grid in "
                r"effective temperature, surface gravity and metallicity, "
                r"and the extinction is bounded to the range the "
                r"bolometric-correction tables cover; each star is held "
                r"inside that support, the temperature, metallicity and "
                r"extinction as hard bounds on the sampled parameters and "
                r"the surface gravity -- which is derived from the mass "
                r"and radius, so that bounding its inputs would not bound "
                r"it -- as a soft barrier at the grid edge."
            )
        else:
            support = (
                r"The bolometric corrections are interpolated on a regular "
                r"grid in effective temperature, surface gravity, metallicity "
                r"and extinction; each star is held inside that grid's "
                r"support, the first, third and fourth as hard bounds on the "
                r"sampled parameters and the surface gravity -- which is "
                r"derived from the mass and radius, so that bounding its "
                r"inputs would not bound it -- as a soft barrier at the grid "
                r"edge."
            )
        get_collector(system).add(
            support,
            section="priors",
            key=f"{self.prefix}.bc_grid_support",
            rank=20,
        )

        # loggsed is DERIVED, so it has no initval of its own -- its start
        # is its expression evaluated at its inputs' starts.  Evaluate the
        # registered physics function on those (in internal units, which
        # for both inputs are their user units) rather than open-coding
        # LOGG_CONST + logmass - 2*log10(radiussed) a second time.
        try:
            start = np.atleast_1d(
                calc_logg_from_logmass(
                    np.asarray(star.logmass.initval, dtype=float),
                    np.asarray(star.radiussed.initval, dtype=float),
                ).eval()
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"SED: could not evaluate the loggsed start: {exc}")
            return
        names = list(getattr(star, "names", []) or [])
        scales = np.atleast_1d(
            np.asarray(
                loggsed.bound_scale
                if loggsed.bound_scale is not None
                else np.nan,
                dtype=float,
            )
        )
        # A star whose SED flux nothing reads has no barrier (Star lifts it,
        # `_unread_loggsed_bounds`) and no bolometric correction anyone
        # uses, so its position against the grid means nothing.
        seen = self.seen_star_mask(system)
        for i, val in enumerate(start):
            if not np.isfinite(val) or lo <= val <= hi or not seen[i]:
                continue
            label = names[i] if i < len(names) else str(i)
            scale = scales[i] if i < scales.size else scales[0]
            logger.warning(
                f"SED: star '{label}' starts at loggsed = {val:.4f} "
                f"dex(cm/s2), OUTSIDE the {self.sedmodel} bolometric-"
                f"correction grid's logg axis [{lo:g}, {hi:g}]. The "
                f"interpolator EXTRAPOLATES off its edge cell there, so "
                f"this star's bolometric corrections are NOT measured "
                f"quantities -- they are the edge cell's slope carried "
                f"outward. " + self._barrier_advice(label, val, lo, hi, scale)
            )

    # The second half of the off-grid warning: what the barrier will do
    # about it.  Split out because the two cases say opposite things and
    # BOTH have to be true statements -- a message that still described a
    # measured, effectively-clamping barrier after the user had softened
    # it with bound_scale would be exactly the kind of stale advice that
    # teaches people to stop reading warnings.  Note the notice itself is
    # NOT conditional on the barrier: it keys on the VALUE being off the
    # grid, so softening the barrier can never silence it.
    @staticmethod
    def _barrier_advice(label, val, lo, hi, scale):
        edge = hi if val > hi else lo
        if np.isfinite(scale) and scale > 0:
            # potentials.soft_*_bound: steepness = 4.4 / (scale * softness),
            # softness = 0.01, and the penalty is log(sigmoid(arg)).
            steep = 4.4 / (scale * 0.01)
            arg = -abs(val - edge) * steep
            penalty = arg - np.log1p(np.exp(arg)) if arg < 0 else -np.log(2.0)
            return (
                f"The soft bound on star.{label}.loggsed has been "
                f"DELIBERATELY WIDENED (bound_scale = {scale:g} dex -> "
                f"transition width {0.01 * scale:g} dex, slope {steep:g} "
                f"nats per dex), so this start is admitted at a cost of "
                f"{-penalty:.2f} nats rather than pulled back to the edge. "
                f"That is a choice to accept an extrapolated bolometric "
                f"correction; the restoring force still grows with the "
                f"excursion. Treat the resulting corrections accordingly."
            )
        return (
            f"The soft bound on star.{label}.loggsed will pull the chain "
            f"back onto the grid, and its steepness is measured "
            f"(transition width 1% of loggsed's own posterior width), so a "
            f"start this far out is effectively clamped to the edge. If "
            f"the star genuinely lives off this grid, either use a BC "
            f"model whose logg axis covers it (the .sed file's 'model:' "
            f"key) or widen the barrier in your params file -- "
            f"star.{label}.loggsed: {{bound_scale: X}} in dex, which sets "
            f"the transition width to 0.01*X and the slope to 4.4/(0.01*X) "
            f"nats per dex -- and treat the resulting bolometric "
            f"corrections as extrapolated."
        )

    # ------------------------------------------------------------------
    # 6) compile_plotters — stash the compiled pytensor functions we
    #    need to evaluate the model at arbitrary MCMC draws. For SED
    #    the "time grid" concept doesn't apply (measurements are
    #    per-filter at a single epoch), so we just need one compiled
    #    function per SED that returns predicted mags given the full
    #    parameter bundle.
    # ------------------------------------------------------------------
    def compile_plotters(self, model, system):
        star = system.star

        param_symbols = [p.value for p in system.plot_params]

        # All compiled functions take the FULL plot-parameter bundle
        # (vectors stay vectors) and return per-star / per-row arrays:
        #   _compiled_mag_predictors : (nstars, n_row_columns) per-star app
        #                              mags in every column a row reads
        #                              (row_filters: the rows' own, then
        #                              the color rows' second filters)
        #   _compiled_combined_mag   : (nfilters,) blended/diff row mags
        #   _compiled_logg_calc      : (nstars,) loggsed
        # In the model's context: with no SED rows and no other reader
        # (a transit with seddeblend: false), nothing built the magnitude
        # matrix at stage 7, so it is built here and may have to
        # materialize star nodes.
        with model:
            m_star_node = self._predicted_appmag_node(system)[
                :, : len(self.row_filters)
            ]
            # (nsources,) each: the stars' inputs, then each flux source's
            source_vectors = self._source_vectors(system)
            # The figure reddens with the fit's law, so it also needs the
            # sight line's near-IR exponent: one value, broadcast per source.
            figure_inputs = dict(source_vectors)
            if self.fit_rv_dust:
                figure_inputs[NIR_ALPHA] = pt.ones_like(
                    source_vectors["av"]
                ) * self.nir_alpha_node(system)
        loggsed_node = source_vectors["loggsed"]
        self._source_input_keys = tuple(
            k for k in figure_inputs if k != "loggsed"
        )

        # Retain a symbolic model node so plot_data can derive param_deps
        # (graph walk) and hand G5 the tensors behind the model traces.
        self._sed_mag_node = m_star_node
        self._sed_combined_node = (
            self._combined_appmag_node(system)
            if self.nfilters > 0
            else m_star_node
        )

        try:
            self._compiled_mag_predictors = pytensor.function(
                inputs=param_symbols,
                outputs=m_star_node,
                on_unused_input="ignore",
            )
            self._compiled_logg_calc = pytensor.function(
                inputs=param_symbols,
                outputs=loggsed_node,
                on_unused_input="ignore",
            )
            # The figure's per-source spectrum inputs, off the SAME nodes
            # the forward model reads (a flux source's come from its own
            # parameter paths), never from the draw dict by hand.
            self._compiled_source_inputs = pytensor.function(
                inputs=param_symbols,
                outputs=[figure_inputs[k] for k in self._source_input_keys],
                on_unused_input="ignore",
            )
            if self.nfilters > 0:
                self._compiled_combined_mag = pytensor.function(
                    inputs=param_symbols,
                    outputs=self._combined_appmag_node(system),
                    on_unused_input="ignore",
                )
            else:
                self._compiled_combined_mag = None
            # The sight-line dust profile's figure (sight_line_dust.py).
            with model:
                self._compile_dust_plotter(
                    system, param_symbols, source_vectors
                )
        except Exception as e:
            # Don't let plotting infra kill model build; warn
            # and leave None in place so plot() skips gracefully.
            logger.warning(f"SED plotter compile failed: {e}")
            self._compiled_mag_predictors = None
            self._compiled_logg_calc = None
            self._compiled_source_inputs = None
            self._compiled_combined_mag = None

    # ------------------------------------------------------------------
    # Shared data preparation. Both the matplotlib plot() path and the
    # GUI plot_data() path build the model plot object here, so the two
    # paths always operate on identical arrays (see chart.Chart).
    # ------------------------------------------------------------------
    def _make_plot_obj(self, system, points):
        """
        Instantiate the SED-model plot class (e.g. NextGenPlot), which
        interpolates the model spectra, computes model flux at Earth, and
        converts observed magnitudes to flux for the given draws.
        """
        sed = system.sed
        plot_class_path = Path(
            sed.model_root / sed.sedmodel / "BCs" / "plot.py"
        )
        module = load_model_plot_module(plot_class_path, sed.sedmodel)
        return plot_class_from(module, plot_class_path)(system, points)

    def _source_label(self, name):
        """A source's legend/trace label: "Star <name>" for a star, the
        bare name for an SED flux source (the red clump is not a star)."""
        if name in {p.name for p in self.providers}:
            return name
        return f"Star {name}"

    @staticmethod
    def _identity_styles(plot_obj):
        """
        Fixed-order categorical identity -> color/marker/linestyle maps
        (dataviz: assign hues by identity, never cycle by position).
        Stars take the first nstars palette slots (star_names order); any
        additional multi-star combination measured in the data (e.g.
        "B+C") takes the next slot, in order of first appearance -- so a
        given identity's spectrum curve and data-point marker always
        share one color/style, and up to 8 distinct identities never
        collide (beyond 8 they wrap, matching the palette's design cap).
        Shared by plot() and plot_data() so the saved PDF and the GUI
        charts always style an identity the same way.
        """
        identities = list(plot_obj.star_names)
        for combo in list(plot_obj.unique_combos) + list(
            plot_obj.row_only_labels
        ):
            if combo not in identities:
                identities.append(combo)
        n_colors = len(plot_obj.colors_obs)
        n_markers = len(plot_obj.markers)
        n_lines = len(plot_obj.linetypes)
        id_color = {
            name: plot_obj.colors_obs[i % n_colors]
            for i, name in enumerate(identities)
        }
        id_marker = {
            name: plot_obj.markers[i % n_markers]
            for i, name in enumerate(identities)
        }
        id_line = {
            name: plot_obj.linetypes[i % n_lines]
            for i, name in enumerate(identities)
        }
        return id_color, id_marker, id_line

    @staticmethod
    def _sub_combos(plot_obj):
        """
        Multi-star combinations the data actually measure (e.g. "B+C"
        from an "A-(B+C)" differential row), excluding the full nstars
        set (that one is plotted as "Total" and isn't duplicated here).
        Returns (label, sorted star-index list) pairs, size >= 2 only.
        Shared by plot() and plot_data().
        """
        all_idx = frozenset(range(plot_obj.n_stars_only))
        sub_combos = []
        seen_combos = set()
        for row in range(plot_obj.nfilters):
            for idx in (
                np.flatnonzero(plot_obj.pos_matrix[row]),
                np.flatnonzero(plot_obj.neg_matrix[row]),
            ):
                combo = frozenset(idx)
                if (
                    len(combo) >= 2
                    and combo != all_idx
                    and combo not in seen_combos
                ):
                    seen_combos.add(combo)
                    combo_idx = sorted(combo)
                    label = "+".join(plot_obj.star_names[i] for i in combo_idx)
                    sub_combos.append((label, combo_idx))
        return sub_combos

    # ------------------------------------------------------------------
    # 7) plot — observed mag vs predicted mag per filter, per SED.
    #
    # Deliberately NOT delegated to plotrender.plot_via_specs: the SED
    # PDF is a single TWO-axes figure (spectra+photometry on top, the
    # magnitude-residual subplot below, sharex, 3:1 height ratio) with
    # per-identity linestyles and a paired line+marker legend -- none of
    # which the one-axes Chart meta/style vocabulary can express.
    # The arrays and the identity styling still come from the same
    # helpers plot_data() uses (_make_plot_obj, _identity_styles,
    # _sub_combos), so the hand-drawn PDF and the GUI charts cannot
    # drift apart on content.
    # ------------------------------------------------------------------
    def plot(self, system, points, filename_prefix="debug"):
        if isinstance(points, dict):
            points = [points]
        if not points:
            logger.warning("[sed] plot: no points provided.")
            return
        # The dust profile's figure needs no photometry row (a row-less SED
        # still places its stars on the profile).
        if getattr(self, "_compiled_dust", None) is not None:
            self.plot_dust_profile(system, points, filename_prefix)
        if self.nfilters == 0:
            logger.debug(
                "[sed] plot: no catalog photometry rows; skipping the SED plot."
            )
            return
        if getattr(self, "_compiled_mag_predictors", None) is None:
            logger.warning(
                "[sed] plot: plotting functions failed to compile "
                "(see the earlier 'SED plotter compile failed' warning); "
                "skipping SED plot."
            )
            return

        # retrieve model plotting class and build the shared data object
        plot_obj = self._make_plot_obj(system, points)

        fig, (ax_top, ax_bot) = plt.subplots(
            2,
            1,
            figsize=(max(6, 0.6 * plot_obj.nfilters + 2), 6),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        plt.subplots_adjust(wspace=0, hspace=0.05)

        # fixed-order categorical identity -> color/marker/linestyle
        # (shared with plot_data; see _identity_styles)
        id_color, id_marker, id_line = self._identity_styles(plot_obj)

        # ---- model spectra: one line per star, plus the blended total, ----
        # ---- plus any other multi-star combination the data measure    ----
        # ---- (e.g. "B+C" from an "A-(B+C)" differential row); the full  ----
        # ---- nstars set is "Total" and isn't duplicated here.           ----
        sub_combos = self._sub_combos(plot_obj)

        alpha_spec = 0.7 if plot_obj.ndraws == 1 else 0.15
        x_spec = plot_obj.df_wave["wavelength_micron"]
        wave_ang = plot_obj.df_wave["wavelength_angstrom"]
        for d, draw in enumerate(plot_obj.draws):
            for nstar in range(plot_obj.nstars):
                name = plot_obj.star_names[nstar]
                # plot the per-star spectrum (translucent line, no marker)
                y_spec = np.log10(
                    plot_obj.flux_model_draws[d][nstar] * wave_ang
                )
                ax_top.plot(
                    x_spec,
                    y_spec,
                    ls=id_line[name],
                    color=id_color[name],
                    alpha=alpha_spec,
                    label=self._source_label(name),
                )
            if plot_obj.n_stars_only > 1:
                # blended total of the STARS (exofast_multised plots this in
                # black); an SED flux source is not part of the blend
                total = np.sum(
                    plot_obj.flux_model_draws[d][: plot_obj.n_stars_only],
                    axis=0,
                )
                ax_top.plot(
                    x_spec,
                    np.log10(total * wave_ang),
                    color="#001219",
                    lw=1.2,
                    alpha=alpha_spec,
                )
            for label, combo_idx in sub_combos:
                combo_flux = np.sum(
                    plot_obj.flux_model_draws[d][combo_idx], axis=0
                )
                ax_top.plot(
                    x_spec,
                    np.log10(combo_flux * wave_ang),
                    ls=id_line[label],
                    color=id_color[label],
                    lw=1.0,
                    alpha=alpha_spec,
                )

        # ---- observed photometry: one point per plot point (a blended  ----
        # ---- row contributes one, a differential row contributes two,  ----
        # ---- one per constituent side), colored/markered by its star   ----
        # ---- combination                                               ----
        x = plot_obj.wave_filter * ANG_TO_MICRON_CONST
        xerr = plot_obj.wave_err * ANG_TO_MICRON_CONST

        y = np.log10(plot_obj.flux_obs * plot_obj.wave_filter)
        y_limits_from_err = np.log10(
            plot_obj.f_limits_from_err * plot_obj.wave_filter
        )

        # initialize yerr array
        yerr = np.zeros(np.shape(y_limits_from_err))
        yerr[0] = y - y_limits_from_err[0]
        yerr[1] = y_limits_from_err[1] - y

        combined_pred_med = np.median(plot_obj.combined_pred_draws, axis=0)
        alpha_res = 1.0 if plot_obj.nstars == 1 else 0.5

        for p in range(plot_obj.npoints):
            label = plot_obj.point_labels[p]
            color = id_color[label]
            marker = id_marker[label]
            edgecolor = "#FFFFFF"

            ax_top.errorbar(
                x[p : p + 1],
                y[p : p + 1],
                xerr=xerr[:, p : p + 1],
                yerr=yerr[:, p : p + 1],
                fmt="",
                color=color,
                capsize=3,
                linestyle="None",
                zorder=3,
            )
            ax_top.scatter(
                x[p],
                y[p],
                color=color,
                marker=marker,
                edgecolors=edgecolor,
                s=85,
                linewidths=1.5,
                zorder=3,
            )

        # ---- residuals: one per filter ROW (the actual measurement),  ----
        # ---- against its combined (blend/diff/color) prediction; a     ----
        # ---- color row's sits between its two filters                 ----
        wave_row = plot_obj.row_wave_eff() * ANG_TO_MICRON_CONST
        for row in range(plot_obj.nfilters):
            # use the pos-side point's color/marker for this row's residual;
            # a differential color row has no point and uses its own label
            if plot_obj.dcolor_rows[row]:
                label = plot_obj.combo_labels[row]
            else:
                p = np.where(
                    (plot_obj.point_row == row) & (plot_obj.point_side == 1)
                )[0][0]
                label = plot_obj.point_labels[p]
            color = id_color[label]
            marker = id_marker[label]

            residual = plot_obj.mag_obs[row] - combined_pred_med[row]
            ax_bot.errorbar(
                wave_row[row],
                residual,
                yerr=plot_obj.mag_obs_err[row],
                capsize=3,
                fmt=marker,
                color=color,
                alpha=alpha_res,
            )

        ax_top.set_xscale("log")

        # set y limits dynamically
        plot_obj._get_ylim()
        ax_top.set_ylim(plot_obj.y_lower, plot_obj.y_upper)
        ax_top.set_ylabel(r"log $\lambda F_\lambda$ (erg s$^{-1}$ cm$^{-2}$)")

        if plot_obj.nstars == 1:
            # Two artists per star: translucent line + opaque marker
            legend_handles = []
            for nstar in range(plot_obj.nstars):
                name = plot_obj.star_names[nstar]
                line = Line2D(
                    [0],
                    [0],
                    color=id_color[name],
                    linestyle=id_line[name],
                    alpha=0.7,
                    label=self._source_label(name),
                )
                marker = Line2D(
                    [0],
                    [0],
                    color="none",
                    marker=id_marker[name],
                    markerfacecolor=id_color[name],
                    markeredgecolor="#FFFFFF",
                    markeredgewidth=1.5,
                    markersize=8,
                    alpha=1.0,
                )
                legend_handles.append((line, marker))

            labels = [
                self._source_label(plot_obj.star_names[nstar])
                for nstar in range(plot_obj.nstars)
            ]

            ax_top.legend(
                handles=legend_handles,
                labels=labels,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=-5)},
                fontsize="small",
                handlelength=5.0,
            )
        else:
            # per-star spectrum lines, the blended total, and one marker
            # entry per observed star combination ("A+B", "A-(B+C)", ...)
            legend_handles, labels = [], []
            for nstar in range(plot_obj.nstars):
                name = plot_obj.star_names[nstar]
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=id_color[name],
                        linestyle=id_line[name],
                        alpha=0.7,
                    )
                )
                labels.append(self._source_label(name))
            if plot_obj.n_stars_only > 1:
                legend_handles.append(
                    Line2D([0], [0], color="#001219", lw=1.2)
                )
                labels.append("Total")
            for label, combo_idx in sub_combos:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=id_color[label],
                        linestyle=id_line[label],
                        lw=1.0,
                        alpha=0.7,
                    )
                )
                labels.append(label)
            for combo in plot_obj.unique_combos:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color="none",
                        marker=id_marker[combo],
                        markerfacecolor=id_color[combo],
                        markeredgecolor="#FFFFFF",
                        markeredgewidth=1.5,
                        markersize=8,
                    )
                )
                labels.append(combo)

            ax_top.legend(
                handles=legend_handles, labels=labels, fontsize="small"
            )

        ax_bot.set_xscale("log")
        ax_bot.set_xlim(5e-2, 30)
        ax_bot.set_ylabel("Residuals (mag)")
        ax_bot.set_xlabel(r"$\lambda$ ($\mu$m)")
        # horizontal line for match between obs and pred
        ax_bot.axhline(0.0, color="#001219", lw=1, zorder=1, ls="dashed")

        plt.tight_layout()
        pdf_path = f"{filename_prefix}_SED.pdf"
        plt.savefig(pdf_path)
        plt.close(fig)

    def _filter_wave_eff_micron(self):
        """Effective wavelength (micron) of each .sed filter row (a color
        row's pos-side filter)."""
        from ...filters import filter as VOID

        alias_df = _load_alias_table()
        waves = []
        for f in self.filters:
            svo = resolve_filter_name(f, alias_df, "SVO")
            waves.append(VOID.Filter(svo).WavelengthEff)  # angstrom
        return np.asarray(waves, dtype=float) * ANG_TO_MICRON_CONST

    def plot_data(self, system, point=None):
        """
        GUI chart for the SED: observed photometry vs wavelength plus
        (with a point) the model spectra. point=None returns a data-only
        preview (observed magnitude vs effective wavelength) without
        loading the model spectra or requiring build_model(). See
        Component.plot_data and chart.Chart.
        """
        from exozippy.chart import Chart, Trace

        if point is not None and getattr(self, "_compiled_dust", None):
            dust_charts = self.dust_profile_charts(system, point)
        else:
            dust_charts = []
        if self.nfilters == 0:
            # No catalog photometry rows -- the SED only serves
            # cross-component flux predictions; nothing else to chart.
            return dust_charts

        # ---- Data-only preview: observed mag vs effective wavelength --
        # A color row's value is a magnitude DIFFERENCE between two
        # filters, with no place on a magnitude-vs-wavelength axis, so the
        # preview leaves it out (the model chart below places each of its
        # sides against the model, as for a differential row).
        if point is None:
            keep = ~(self.color_rows | self.dcolor_rows)
            if not keep.any():
                return []
            wave = self._filter_wave_eff_micron()[keep]
            traces = [
                Trace(
                    name="observed",
                    role="data",
                    kind="scatter",
                    x=wave,
                    y=self.mag[keep],
                    yerr=self.err[keep],
                )
            ]
            return [
                Chart(
                    id=f"{self.prefix}.photometry",
                    component={"yaml_key": self.prefix, "instance": None},
                    title="SED Photometry (observed)",
                    xlabel="Wavelength [micron]",
                    # self.mag: AB rows already converted (the fitted values)
                    ylabel="Apparent Magnitude (Vega)",
                    traces=traces,
                    param_deps=[],
                    x_log=True,
                    y_inverted=True,
                )
            ]

        # ---- Model mode: model spectra + observed flux points ---------
        if getattr(self, "_compiled_mag_predictors", None) is None:
            logger.warning(
                "[sed] plot_data: plotters failed to compile; "
                "returning data-only spec."
            )
            return self.plot_data(system, point=None)

        plot_obj = self._make_plot_obj(system, [point])
        wave_micron = np.asarray(
            plot_obj.df_wave["wavelength_micron"], dtype=float
        )
        deps = self._model_trace_param_deps(
            getattr(self, "_sed_combined_node", None), system
        )

        # Plot log10(lambda * F_lambda) on a LINEAR axis -- the same quantity and
        # units the matplotlib SED plot() uses (the standard SED representation).
        # Doing the log10 here, rather than shipping raw flux (~1e-13) to a log
        # axis, keeps the JSON payload at normal scale: raw flux at that magnitude
        # would round to 0.0 in the serializer and collapse the curve to a flat
        # line. log10 of a non-positive value -> non-finite -> serialized as None
        # (a gap), the right behaviour for a missing point.
        def _log10(a):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log10(np.asarray(a, dtype=float))

        wave_ang = np.asarray(
            plot_obj.df_wave["wavelength_angstrom"], dtype=float
        )

        # same fixed identity -> color/marker mapping the PDF uses (the
        # PDF's per-identity LINESTYLES have no Chart style key, so
        # every model curve renders solid here)
        id_color, id_marker, _id_line = self._identity_styles(plot_obj)

        traces = []
        # Each trace's star or star combination, which its color/marker
        # follows: a renderer pairs a star's spectrum with its photometry by
        # this, never by parsing the trace names.
        identity = {}
        # per-star model spectra: lambda * F_lambda at Earth, from the shared helper
        for nstar in range(plot_obj.nstars):
            name = plot_obj.star_names[nstar]
            identity[self._source_label(name)] = name
            traces.append(
                Trace(
                    name=self._source_label(name),
                    role="model",
                    kind="line",
                    x=wave_micron,
                    y=_log10(plot_obj.flux_model_draws[0][nstar] * wave_ang),
                    node=getattr(self, "_sed_mag_node", None),
                    style={"color": id_color[name]},
                )
            )
        if plot_obj.n_stars_only > 1:
            identity["Total"] = "Total"
            traces.append(
                Trace(
                    name="Total",
                    role="model",
                    kind="line",
                    x=wave_micron,
                    y=_log10(
                        np.sum(
                            plot_obj.flux_model_draws[0][
                                : plot_obj.n_stars_only
                            ],
                            axis=0,
                        )
                        * wave_ang
                    ),
                    node=getattr(self, "_sed_mag_node", None),
                    style={"color": "#001219", "lw": 1.2},
                )
            )
        # any other multi-star combination the data measure (e.g. "B+C"
        # from an "A-(B+C)" differential row), matching the PDF's curves
        for label, combo_idx in self._sub_combos(plot_obj):
            identity[label] = label
            traces.append(
                Trace(
                    name=label,
                    role="model",
                    kind="line",
                    x=wave_micron,
                    y=_log10(
                        np.sum(plot_obj.flux_model_draws[0][combo_idx], axis=0)
                        * wave_ang
                    ),
                    node=getattr(self, "_sed_mag_node", None),
                    style={"color": id_color[label], "lw": 1.0},
                )
            )

        # observed photometry points (one per plot point; angstrom -> micron),
        # one trace per star combination so each keeps its identity
        # color/marker. Error bars are asymmetric in log space; the flux
        # limits carry the +/-. xerr spans the filter bandwidth.
        wave_obs = plot_obj.wave_filter * ANG_TO_MICRON_CONST
        xerr_obs = plot_obj.wave_err * ANG_TO_MICRON_CONST
        log_yobs = _log10(plot_obj.flux_obs * plot_obj.wave_filter)
        y_lim = _log10(plot_obj.f_limits_from_err * plot_obj.wave_filter)
        yerr = np.vstack([log_yobs - y_lim[0], y_lim[1] - log_yobs])
        point_labels = np.asarray(plot_obj.point_labels)

        # The O-C of every plotted point, in the chart's own unit (dex of
        # lambda*F_lambda): log10(observed) - log10(model) for that point's
        # star combination.  Each point's flux is its filter row's magnitude
        # through the zero point -- a differential row's side anchored on the
        # model flux of the OTHER side (_calc_obs_flux_from_obs_mag) -- so the
        # flux ratio is set by the row's magnitude residual alone:
        # -0.4 * side * (m_obs - m_pred), with m_pred the row's combined
        # (blended or differential) prediction at this point.
        row_oc = plot_obj.mag_obs - plot_obj.combined_pred_draws[0]
        point_oc = -0.4 * plot_obj.point_side * row_oc[plot_obj.point_row]
        residual_traces = []
        for combo in plot_obj.unique_combos:
            mask = point_labels == combo
            style = {"color": id_color[combo], "marker": id_marker[combo]}
            identity[combo] = combo
            traces.append(
                Trace(
                    name=combo,
                    role="data",
                    kind="scatter",
                    x=wave_obs[mask],
                    y=log_yobs[mask],
                    yerr=yerr[:, mask],
                    xerr=xerr_obs[:, mask],
                    style=style,
                )
            )
            # Same name, points and error bars as the data trace above, so a
            # renderer can pair the two.
            residual_traces.append(
                Trace(
                    name=combo,
                    role="residual",
                    kind="scatter",
                    x=wave_obs[mask],
                    y=point_oc[mask],
                    yerr=yerr[:, mask],
                    xerr=xerr_obs[:, mask],
                    style=dict(style),
                )
            )

        # Focus the y-axis on the observed data (same window matplotlib uses):
        # the model spectra tail off to ~1e-78 at the far UV/IR edges, so letting
        # the axis autorange to those would squash the interesting region.
        plot_obj._get_ylim()

        return dust_charts + [
            Chart(
                id=f"{self.prefix}.sed",
                component={"yaml_key": self.prefix, "instance": None},
                title="Spectral Energy Distribution",
                xlabel="Wavelength [micron]",
                ylabel="log10(lambda F_lambda [erg/s/cm2])",
                traces=traces,
                param_deps=deps,
                x_log=True,
                # same wavelength window the PDF's shared x-axis uses
                x_range=[5e-2, 30.0],
                y_range=[
                    float(plot_obj.y_lower),
                    float(plot_obj.y_upper),
                ],
                meta={
                    # Annotation keys for the Chart renderers. plot()
                    # itself stays hand-drawn (two-axes figure; see the
                    # comment above plot()), but file_tag records the PDF
                    # basename it saves ({prefix}_SED.pdf) and figsize its
                    # per-filter width.
                    "file_tag": "SED",
                    "figsize": (max(6, 0.6 * plot_obj.nfilters + 2), 6),
                    # The modeling draft's figure caption (standing rule:
                    # a component fills in its own). LaTeX, verbatim.
                    "caption": (
                        "Spectral energy distribution. Points are the "
                        "broadband photometry, with horizontal bars "
                        "spanning each filter's bandpass and vertical bars "
                        "the quoted magnitude uncertainty; curves are the "
                        "extinguished model spectra at the plotted draw, "
                        "one per star, scaled to Earth by the stellar "
                        "radius and distance. Magnitudes are on the Vega "
                        "system the bolometric corrections are referenced "
                        "to, and are converted to flux with its zero points"
                        + (
                            "; AB photometry is plotted after the same "
                            "per-filter conversion that is fitted."
                            if np.any(self.ab_minus_vega)
                            else "."
                        )
                    ),
                    "residuals": residual_traces,
                    # The summary figure draws lambda*F_lambda itself, on a
                    # log axis (this chart's y is log10 of it), each trace
                    # colored by its star or star combination.
                    "summary": {
                        "layout": "spectrum",
                        "y_log10": True,
                        "identity": identity,
                        "xlabel": r"Wavelength [$\mu$m]",
                        "ylabel": (
                            r"$\lambda F_\lambda$ [erg s$^{-1}$ cm$^{-2}$]"
                        ),
                    },
                },
            )
        ]

    def _add_magsys_prose(self, system):
        """The AB-conversion sentence, declared where the conversion is fitted.

        Only when a row is actually shifted (an AB row that is not
        differential, or an AB side of a color row): an all-Vega SED does
        nothing worth a sentence, and its draft is unchanged.
        """
        from ...outputs.prose import join_names
        from ...outputs.texutils import latex_escape

        names = {}
        for i in np.flatnonzero(self.ab_minus_vega):
            if not self.color_rows[i]:
                names[self.filters[i]] = None
                continue
            if self.magsys[i] == AB:
                names[self.filters[i]] = None
            if self.neg_magsys[i] == AB:
                names[self.neg_filters[i]] = None
        if not names:
            return
        bands = join_names(latex_escape(n) for n in names)
        get_collector(system).add(
            "The bolometric corrections are referenced to the Vega "
            "magnitude system, so the photometry reported on the AB system "
            r"\citep{Oke:1983} (" + bands + ") is converted to Vega before "
            "it is fitted, with a per-filter offset $m_{\\rm AB} - "
            "m_{\\rm Vega}$ computed from the same filter transmission "
            "curve, flux weighting and Vega zero point as that filter's "
            "bolometric corrections. ",
            section="data",
            key=f"{self.prefix}.magsys",
            rank=21.5,
        )

    def _add_synthesized_prose(self, system):
        """The draft says which bolometric corrections are NOT from the
        published tables: a column synthesized from the full-resolution
        spectra (models/NextGen/bc_synthesis.py) for a filter the tables
        lack, by this fit or an earlier one (``synthesized_filters``).  It is
        computed exactly as the published columns are, but a reader
        reproducing the fit from the published tables alone would not find
        it, so the paper must say where it came from."""
        from ...outputs.prose import join_names
        from ...outputs.texutils import latex_escape

        names = list(dict.fromkeys(self.synthesized_filters))
        if not names:
            return
        filters = join_names(latex_escape(n) for n in names)
        get_collector(system).add(
            f"The bolometric corrections in {filters}, which the published "
            r"tables \citep{Eastman:2026bc} do not include, were computed "
            "for this fit from the BT-NextGen (AGSS2009) model spectra "
            r"resampled to $R = 20000$ \citep{Eastman:2026spectra}, by the "
            "same procedure, filter transmission curves, flux weighting, "
            "extinction law and Vega zero points as the published "
            "tables. ",
            section="data",
            key=f"{self.prefix}.synthesized_bcs",
            rank=21.6,
        )

    def _add_model_prose(self, system):
        """Which atmospheres the bolometric corrections come from, declared
        only for the PHOENIX tables (a NextGen draft is unchanged)."""
        if self.sedmodel != "PHOENIX":
            return
        get_collector(system).add(
            r"The bolometric corrections are interpolated from tables "
            r"computed from the PHOENIX-ACES model atmospheres "
            r"\citep{Husser:2013}: each band flux is integrated from the "
            r"models' specific intensities through the filter's "
            r"transmission curve, reddened with the tables' extinction law, "
            r"and referenced to the model's own bolometric flux at the same "
            r"radius. ",
            section="stellar",
            key=f"{self.prefix}.bc_model",
            rank=20.1,
        )

    def _add_spectral_prose(self, system):
        """How the fitted-R_V mode computes a band magnitude, declared only
        in that mode (a table-mode draft is unchanged)."""
        if not self.fit_rv_dust:
            return
        get_collector(system).add(
            r"The bolometric corrections are computed at every model "
            r"evaluation rather than interpolated from tables: the "
            r"BT-NextGen (AGSS2009) model spectra \citep{Allard:2011, "
            r"Allard:2012}, resampled to a resolution of 3000, are "
            r"interpolated linearly in the logarithm of the flux, reddened "
            r"with the \citet{Cardelli:1989} extinction law with the "
            r"optical coefficients of \citet{ODonnell:1994} at each star's "
            r"own $A_V$ and $R_V$ blueward of $0.909\,\mu$m, joined "
            r"continuously there to a near-infrared power law "
            r"$A_\lambda \propto \lambda^{-\alpha_{\rm NIR}}$ whose "
            r"exponent is a parameter of the sight line "
            r"\citep[cf.][]{Nishiyama:2009, Nataf:2013, Nataf:2016}, and "
            r"integrated through each filter's "
            r"transmission curve with the same flux weighting and Vega "
            r"zero point as the tabulated corrections.",
            section="stellar",
            key=f"{self.prefix}.spectral_bc",
            rank=20.2,
        )

    def _add_data_free_prose(self, system):
        """The draft says when the SED fitted less than its config asked.

        Two cases, both decided by ``data_free_inventory``: an errscale
        pinned because the photometry could not measure it (only when there
        IS photometry -- with none there is no SED fit to describe), and a
        star severed by the no-grid fallback (review 2.9.15), which a paper
        must state: its fitted parameter set differs from the config's.
        """
        from ...outputs.prose import join_names
        from ...outputs.texutils import latex_escape

        inv = self.data_free_inventory(system)
        prose = get_collector(system)
        if inv.pin_errscale and inv.n_rows > 0:
            prose.add(
                f"With only {inv.n_rows} photometric measurements against "
                f"{inv.n_free} free SED parameters, the photometry cannot "
                r"measure an error scaling, so $\sigma_{\rm SED}$ is fixed "
                "at 1. ",
                section="sampling",
                key=f"{self.prefix}.errscale_pinned",
                rank=21.5,
            )
        if inv.severed:
            names = join_names(
                latex_escape(system.star.names[i]) for i in inv.severed
            )
            prose.add(
                f"The starting temperature of {names} lies outside the "
                f"{latex_escape(self.sedmodel)} bolometric-correction grid, "
                "so no grid can predict its flux: its link to the SED (the "
                "photometric zeropoint and blend ties) is severed, and the "
                "SED-side parameters it leaves unconstrained are fixed rather "
                "than fitted. ",
                section="stellar",
                key=f"{self.prefix}.severed",
                rank=20.5,
            )
