import logging
import weakref
from collections import namedtuple

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from exozippy.components.band import ldgrid
from exozippy.components.band.claret import (
    claret_band_lookup,
    interpolate,
    interpolate_node,
    kipping_from_quadratic,
    nearest_claret_band,
)
from exozippy.components.component import Component
from exozippy.components.parameterization import (
    merge_overrides,
    mode_manifest,
    pin_unselected,
)
from exozippy.components.sed.bc_grid import (
    AMBIGUOUS_FILTER_ALIASES,
    _load_alias_table,
    facility_from_svo_name,
    resolve_filter_name,
)
from exozippy.models.Claret.claret_tables import (
    AXIS_ORDER,
    BOX,
    TABLE_BANDS,
    load_table,
)

logger = logging.getLogger(__name__)


# One (band, star) registration by one limb-darkening consumer.  `star` is
# the star index whose atmosphere that consumer's limb darkening describes,
# or None when the consumer cannot determine it on its own (see
# Band.ld_consumers).  `label` names the consumer in error messages.  There
# is deliberately no record of WHAT KIND of consumer it is: nothing about a
# band's limb darkening -- the Claret tie included -- may depend on whether a
# transit, an RM block, a Doppler tomography dataset or a microlensing light
# curve reads it.
LDConsumer = namedtuple("LDConsumer", "label band star")

# The Claret tie's start-value seed keeps the sampled Kipping coordinates
# (or a linear u1) this far inside [0, 1]: a start ON the edge has no raw
# (logit) coordinate.  Reached only when the table's center lies outside the
# physical triangle (some infrared quadratic and blue linear nodes do).
_SEED_EDGE = 1e-3


class Band(Component):
    """Photometric band with limb-darkening coefficients.

    One Band instance per filter. Instruments reference a band by name.
    Supports linear (sample u1) and quadratic Kipping (sample q1/q2, derive u1/u2) laws.
    All bands must declare the same law: the limb-darkening manifest is
    shared by the whole band vector, so the two laws cannot coexist (see
    `_parse_ld_laws`).

    Band is the single carrier of filter identity for instruments: each
    element's user-facing `filter:` string is resolved through the shared
    filter alias table (exozippy/filters/filternames.txt) into canonical
    MIST (`filter_mist`) and SVO (`filter_svo`) names, which the SED
    flux-prediction hooks (mulensing f_source constraint, transit
    deblending, astrometry fluxfrac) key on.
    """

    # Accepted `ld_law:` spellings. An unrecognized value raises rather than
    # falling through to the quadratic branch: a silently ignored law key is
    # the same bug class as `IMF: Salpeter` (PR #82), and here it would also
    # silently change the sampled parameter set (q1/q2 instead of u1).
    LD_LAWS = ("quadratic", "linear")

    # What each law's parameters ARE, as a parameterization mode table (see
    # components/parameterization.py): the quadratic law samples the Kipping
    # pair and derives (u1, u2) from it; the linear law samples u1 itself and
    # has no Kipping coordinates and no second coefficient at all.  Bands may
    # differ -- q1/q2 and u2 are then INACTIVE on the linear bands (not
    # parameters of theirs: pinned for bookkeeping, no potential, no table row)
    # and u1 is derived on the quadratic ones and sampled on the linear ones.
    LD_MODE_TABLE = {
        "quadratic": {
            "q1": None,
            "q2": None,
            "u1": "default",
            "u2": "default",
        },
        "linear": {"u1": None},
    }

    # The coordinate each law actually SAMPLES.  Read by the unread-band autopin
    # (a sigma on a derived element is a silent no-op, so pinning u1 on a
    # quadratic band would pin nothing) and by anything else that needs to know
    # which knob a band's limb darkening turns.
    LD_SAMPLED_PARAMS = {"quadratic": ("q1", "q2"), "linear": ("u1",)}

    # Where a tied band's table prediction comes from (``ld_source:``):
    # the Claret tables (ATLAS, three axes) or the PHOENIX tables generated
    # from specific intensities (band/ldgrid.py; four axes, A_V the fourth).
    LD_SOURCES = ("claret", "phoenix")

    # The label Star.structure_consumers files the tie's readership under.
    # Declared here, read there through the component, so the two cannot
    # spell it differently (Band compares against it to ask "does anything
    # ELSE read this star's Teff").
    CLARET_CONSUMER_LABEL = "band(star_constrains_ld)"

    # The derived offsets' context deps (u - u_Claret): the table prediction
    # is built in add_parameter from the star's (teff, logg, feh), not
    # resolved as a manifest parameter, so graph.py leaves it out of the
    # build order; one entry per band, so the expression may be sliced to
    # the tied bands (Component._element_expression).  The
    # mulensinstrument.zeropoint pattern (components/sed/sed.md).
    context_dep_names = frozenset({"u1_claret", "u2_claret"})
    aligned_context_deps = frozenset({"u1_claret", "u2_claret"})

    @property
    def prefix(self):
        return "band"

    @classmethod
    def config_schema(cls):
        return [
            {
                "key": "filter",
                "kind": "option",
                "accepts": None,
                "required": True,
                "doc": (
                    "Filter/bandpass name; resolved through the shared "
                    "filter alias table (exozippy/filters/filternames.txt) "
                    "into a canonical name at load time."
                ),
            },
            {
                "key": "star_ndx",
                "kind": "ref",
                "accepts": ["star"],
                "required": False,
                "doc": (
                    "Index or name of the star whose limb darkening this "
                    "band models ('star.<name>' works too). Default 0, but "
                    "the LD consumers are asked: a value contradicting the "
                    "star a transit / finite-source microlensing / RM "
                    "consumer reads is refused, and with the key absent "
                    "their answer is used."
                ),
            },
            {
                "key": "ld_law",
                "kind": "option",
                "accepts": list(cls.LD_LAWS),
                "required": False,
                "doc": (
                    "Limb-darkening law. Default 'quadratic' (Kipping "
                    "q1/q2, deriving u1/u2); 'linear' samples u1 directly. "
                    "Bands may declare different laws: a linear band has no "
                    "Kipping coordinates and no u2 (its second coefficient "
                    "is exactly 0). An unrecognized value raises."
                ),
            },
            {
                "key": "ld_source",
                "kind": "option",
                "accepts": list(cls.LD_SOURCES),
                "required": False,
                "doc": (
                    "Which limb-darkening tables star_constrains_ld reads. "
                    "'claret' (default): Claret & Bloemen 2011 / Claret "
                    "2017 (ATLAS, least squares; Teff 3500-10000 K, logg "
                    "2-5). 'phoenix': EXOZIPPy's own tables from the "
                    "PHOENIX-ACES specific intensities (Husser et al. 2013; "
                    "quasi-spherical, flux-conserving fits through the same "
                    "filter profiles, weighting and extinction law as the "
                    "bolometric corrections), on (Teff, logg, [Fe/H], A_V): "
                    "reach 2300 K and logg 6, and follow the star's A_V "
                    "when it has one (no SED: evaluated at A_V = 0)."
                ),
            },
            {
                "key": "claret_filter",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Read the Claret table of THIS filter for the limb-"
                    "darkening tie, as an approximation, when the band's "
                    "own filter has none (a Roman, Gaia or MOA-Red band): "
                    "any filter label with a Claret table, or a table's own "
                    "name ('I', 'J', 'Sloanz', ...). The band's filter: "
                    "stays its true bandpass for everything else (the SED, "
                    "the zeropoint tie). The fit warns, and the modeling "
                    "draft says, that the band's limb darkening was "
                    "approximated. Only with ld_source: claret."
                ),
            },
            {
                "key": "star_constrains_ld",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Tie this band's limb darkening to the Claret tables "
                    "(Claret & Bloemen 2011; Claret 2017 for TESS) at the "
                    "star's Teff, logg and [Fe/H]: a Gaussian of width 0.05 "
                    "(band.du1/du2 sigma) on each coefficient's offset from "
                    "the table, once per band. ON BY DEFAULT, as in "
                    "EXOFASTv2; false turns it off (EXOFASTv2's /NOCLARET). "
                    "A band whose limb darkening something reads but whose "
                    "filter has no table RAISES, even left unset, naming "
                    "the remedies: ld_source: phoenix, claret_filter: (the "
                    "nearest Claret band, as an approximation), or false. "
                    "Left unset, a light curve over several hosts with no "
                    "star_ndx is skipped with a warning; an explicit true "
                    "raises instead. With it on, the star is "
                    "held inside the tables' range (Teff 3500-10000 K, logg "
                    "2.0-5.0, [Fe/H] -2.0 to +1.0), and a star that STARTS "
                    "outside it raises: set false on its bands. The star "
                    "is whichever star the band's limb darkening describes "
                    "(a transit host, the RM star, a microlensing source), "
                    "whatever reads it."
                ),
            },
            {
                "key": "fitthermal",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Fit a constant secondary-eclipse thermal-emission "
                    "depth (ppm) for this band. Default False, which pins "
                    "thermal at 0 (transit-only model, unchanged). "
                    "Phase-curve variation (BEER) is not modeled by this "
                    "flag; see fitreflect/fitellip (PR 1.b)."
                ),
            },
            {
                "key": "fitreflect",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Fit a reflected-light phase-curve amplitude (ppm) for "
                    "this band, peaking at secondary eclipse and zero at "
                    "primary transit. Default False, which pins reflect at "
                    "0. Set alongside fitthermal only with real full-orbit "
                    "phase coverage -- with eclipse-only data the two are "
                    "degenerate and only their sum is measurable."
                ),
            },
            {
                "key": "fitellip",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Fit an ellipsoidal-variation amplitude (ppm) for this "
                    "band: a half-orbital-period brightness modulation from "
                    "the star's tidal distortion, dimmest at both "
                    "conjunctions and brightest at both quadratures. "
                    "Default False, which pins ellipsoidal at 0."
                ),
            },
            {
                "key": "mag_system",
                "kind": "option",
                "accepts": ["Vega", "AB"],
                "required": False,
                "doc": (
                    "The filter's NATIVE magnitude system, case-sensitive. "
                    "Needed only when the published NextGen BC tables have "
                    "no column for this filter and a component reads the "
                    "band's SED flux (a stated microlensing zeropoint, a "
                    "transit seddeblend, an astrometric flux fraction): the "
                    "column is then synthesized from the full-resolution "
                    "spectra, and its m_AB - m_Vega record needs the system. "
                    "Raises if missing there, never guessed. Elsewhere it "
                    "must match the system recorded for the column."
                ),
            },
        ]

    def load_data(self, system):
        self.filter_names = [c.get("filter", "") for c in self.config]
        # What the USER declared, or None where the key is absent.  The
        # resolved answer (declaration validated against, or derived from,
        # the LD consumers) is written by _resolve_ld_stars at stage 3; this
        # is the provisional value anything reading earlier would see.
        # Index or name (as the schema advertises), resolved through the one
        # shared translator; None where the key is absent.
        self.star_ndx_declared = [
            None
            if c.get("star_ndx") is None
            else self.resolve_star_ndx(
                c["star_ndx"],
                f"[{self.prefix}] band '{c.get('name', i)}' star_ndx",
            )
            for i, c in enumerate(self.config)
        ]
        self.star_indices = [
            0 if d is None else int(d) for d in self.star_ndx_declared
        ]
        self.ld_laws = self._parse_ld_laws()
        self.ld_sources = self._parse_ld_sources()
        self.claret_filters = self._parse_claret_filters()
        self.fitthermal = [
            bool(c.get("fitthermal", False)) for c in self.config
        ]
        self.fitreflect = [
            bool(c.get("fitreflect", False)) for c in self.config
        ]
        self.fitellip = [bool(c.get("fitellip", False)) for c in self.config]
        self.star_constrains_ld = self._parse_star_constrains_ld()

        # Canonical filter identities via the SED alias table. An
        # unknown name passes through unchanged (the user may already be
        # supplying a canonical column name), but gets a warning so
        # typos surface early.
        alias_df = _load_alias_table()
        self.filter_mist = []
        self.filter_svo = []
        for band_name, filt in zip(self.names, self.filter_names):
            self.filter_mist.append(
                resolve_filter_name(filt, alias_df, alias="MIST")
                if filt
                else None
            )
            self.filter_svo.append(
                resolve_filter_name(filt, alias_df, alias="SVO")
                if filt
                else None
            )
            if (
                filt
                and alias_df is not None
                and not alias_df.eq(filt).any(axis=1).any()
            ):
                logger.debug(
                    f"[{self.prefix} {band_name}] filter '{filt}' is not in the "
                    f"filter alias table (exozippy/filters/"
                    f"filternames.txt); assuming it is already a canonical "
                    f"BC-table/SVO name."
                )
            elif alias_df is not None and filt in AMBIGUOUS_FILTER_ALIASES:
                # INFO, not a warning, and deliberately so.  The label names
                # two rows of the alias table, so SOMETHING has to choose --
                # but the choice is now a documented project convention
                # (AMBIGUOUS_FILTER_ALIASES) rather than the row order it
                # used to be, and "I" is how essentially every ground-based
                # microlensing survey spells its band.  A warning on every
                # such fit would be noise on a config that is doing nothing
                # wrong, and the standing lesson from the FFP logmass bound
                # is that warnings people cannot act on teach them to ignore
                # warnings.  Stating the resolution once per band is enough
                # for a user who meant the other one to notice.
                logger.info(
                    f"[{self.prefix} {band_name}] filter '{filt}' names more than "
                    f"one row of the filter alias table; resolving it to "
                    f"'{self.filter_svo[-1]}' by the project convention "
                    f"that a bare '{filt}' is the Cousins band. Write the "
                    f"filter out (e.g. 'Generic/Bessell.{filt}' or "
                    f"'Generic/Cousins.{filt}') to say so explicitly."
                )

    def _parse_ld_laws(self):
        """Per-band ``ld_law:``, validated.  Bands may differ.

        An unrecognized law is a hard error rather than a default:
        ``ld_law: quadratik`` used to satisfy ``law != "linear"`` and be
        modelled as quadratic -- a typo silently selecting a different sampled
        parameter set.

        A MIX of laws across bands used to be an error too, because
        ``Parameter.build_pymc`` derived ``is_derived`` for a whole vector, so
        one Band could not hold a Kipping-derived ``u1`` for some elements and a
        sampled ``u1`` for others; the workaround was quadratic everywhere with
        the linear bands' ``q2`` pinned at 0.5 (``u2 = sqrt(q1)(1 - 2 q2) = 0``),
        at the cost of a prior uniform in ``q1`` rather than in ``u1``.  Roles
        are per element now (see the manifest vocabulary), so ``register_
        parameters`` expresses the mix directly and this only validates.
        """
        laws = []
        for i, c in enumerate(self.config):
            law = c.get("ld_law", "quadratic")
            norm = str(law).strip().lower()
            if norm not in self.LD_LAWS:
                raise ValueError(
                    f"{self.prefix}.{self.names[i]}: unknown ld_law "
                    f"{law!r}. Accepted: {', '.join(self.LD_LAWS)} "
                    f"('quadratic' = Kipping q1/q2, the default; 'linear' = "
                    f"sample u1 directly)."
                )
            laws.append(norm)
        return laws

    def _parse_ld_sources(self):
        """Per-band ``ld_source:``, validated: which tables the tie reads.

        Default ``claret``, the shipped behaviour.  ``phoenix`` reads the
        tables generated from the PHOENIX-ACES specific intensities
        (models/PHOENIX/, band/ldgrid.py), which add A_V as a fourth axis
        and reach 2300 K and logg 6.  Like ``ld_law``, a typo is an error,
        never a silent default.
        """
        sources = []
        for i, c in enumerate(self.config):
            src = c.get("ld_source", "claret")
            norm = str(src).strip().lower()
            if norm not in self.LD_SOURCES:
                raise ValueError(
                    f"{self.prefix}.{self.names[i]}: unknown ld_source "
                    f"{src!r}. Accepted: {', '.join(self.LD_SOURCES)} "
                    f"('claret' = the Claret & Bloemen 2011 / Claret 2017 "
                    f"tables, the default; 'phoenix' = EXOZIPPy's tables "
                    f"from the PHOENIX specific intensities)."
                )
            sources.append(norm)
        return sources

    def _parse_claret_filters(self):
        """Per-band ``claret_filter:`` (None when unset): the filter whose
        Claret table the tie reads in place of the band's own.  It names a
        Claret table, so it means nothing to the PHOENIX tables, which are
        built through the band's own profile: with ``ld_source: phoenix`` it
        raises rather than being ignored."""
        out = []
        for i, c in enumerate(self.config):
            label = c.get("claret_filter")
            if label is not None:
                if not isinstance(label, str):
                    raise ValueError(
                        f"{self.prefix}.{self.names[i]}.claret_filter: "
                        f"expected a filter label, got {label!r}"
                    )
                if self.ld_sources[i] != "claret":
                    raise ValueError(
                        f"{self.prefix}.{self.names[i]}: claret_filter: "
                        f"{label!r} names a Claret table, but this band's "
                        f"ld_source is {self.ld_sources[i]!r}, whose tables "
                        f"are built through the band's own filter. Drop one."
                    )
            out.append(label)
        return out

    def _no_table_remedies(self, i):
        """The ways out for band ``i``, whose filter has no limb-darkening
        table under its ``ld_source``: the other table source, the nearest
        Claret table as a stated approximation, or no tie."""
        law = self.ld_laws[i]
        if self.ld_sources[i] == "phoenix":
            return (
                "set ld_source: claret (with claret_filter: to approximate "
                "the band by a Claret table if its own filter has none), or "
                "star_constrains_ld: false to fit the limb darkening from "
                "the data alone"
            )
        nearest = nearest_claret_band(self.filter_names[i], TABLE_BANDS[law])
        return (
            "set ld_source: phoenix (EXOZIPPy's PHOENIX tables, built "
            "through the filter's own profile: every filter the BC tables "
            "carry between 500 and 26000 A, the Roman WFI set among them); "
            "or claret_filter: <a Claret band> to read that band's table as "
            f"an approximation ({nearest}); or star_constrains_ld: false to "
            "fit the limb darkening from the data alone"
        )

    def _parse_star_constrains_ld(self):
        """Per-band ``star_constrains_ld``: True, False, or None when unset.

        Unset means ON wherever the tie can apply (EXOFASTv2's default,
        ``_claret_tie_plan``); the distinction from an explicit True is what
        happens where it cannot -- a skip with a warning, not a raise.  A
        YAML boolean or absent; anything else raises.  ``bool()`` of the
        string "false" is True, so a quoted value would otherwise turn the
        tie ON -- and with it bounds on the star -- for a user who asked for
        the opposite.
        """
        out = []
        for i, c in enumerate(self.config):
            v = c.get("star_constrains_ld")
            if v is not None and not isinstance(v, bool):
                raise ValueError(
                    f"{self.prefix}.{self.names[i]}: star_constrains_ld must "
                    f"be true or false (a YAML boolean, unquoted), not {v!r}."
                )
            out.append(v)
        return out

    def _claret_tie_plan(self, system):
        """``(tied, skipped)``: which bands carry the Claret tie -- a PURE
        query, so ``Star.structure_consumers`` (which may run before Band's
        stage 3) and Band itself cannot disagree.

        ``tied`` is a list of ``(band index, Claret table name)``;
        ``skipped`` a list of ``(band index, reason, level)`` for the UNSET
        bands the default could not apply to, ``level`` being the logging
        level ``_register_claret_tie`` reports it at.  An explicit ``true``
        that cannot be honored RAISES here, naming the band: the user asked
        for it, so dropping it would be a modeling choice the fit never
        reports.  A star that STARTS outside the tables is not judged here
        (it needs a probed start, ``_check_and_seed_claret_starts``) and
        raises for an unset band too: the tables cannot describe that star.
        """
        tied, skipped = [], []
        candidates = [
            i
            for i, on in enumerate(self.star_constrains_ld)
            if on is not False
        ]
        if not candidates:
            return tied, skipped
        consumers = self.ld_consumers(system)
        _stars, unnamed = self._ld_star_resolution(system)
        unnamed_bands = {i for i, _labels in unnamed}

        for i in candidates:
            explicit = self.star_constrains_ld[i] is True
            where = f"{self.prefix}.{self.names[i]}.star_constrains_ld"
            reason, level = None, logging.WARNING
            # The tie is a property of the BAND -- its filter and its star --
            # never of what reads it: a transit, an RM block, a Doppler
            # tomography dataset and a finite-source microlensing light curve
            # all read the same (u1, u2).  The one consumer question is
            # whether ANYTHING reads them.
            if not any(c.band == i for c in consumers):
                # For an unset band that is simply not a case for it: DEBUG,
                # a decision that follows from the topology (docs/logging.md).
                level = logging.DEBUG
                reason = (
                    "nothing in this topology reads this band's limb "
                    "darkening, so there is nothing to tie"
                )
            elif i in unnamed_bands and self.star_ndx_declared[i] is None:
                reason = (
                    "this band's light curve covers planets around more than "
                    "one star, so whose atmosphere its limb darkening "
                    "describes is ambiguous -- and the tie would predict one "
                    "host's coefficients from another's temperature (set "
                    "star_ndx: on the band to name the host)"
                )
            else:
                law = self.ld_laws[i]
                approx = self.claret_filters[i]
                if self.ld_sources[i] == "phoenix":
                    name, reason = ldgrid.ld_table_lookup(
                        self.filter_names[i], law
                    )
                else:
                    name, reason = claret_band_lookup(
                        self.filter_names[i] if approx is None else approx
                    )
                    if reason is not None and approx is not None:
                        # The user named the table: it must exist.
                        raise ValueError(
                            f"{self.prefix}.{self.names[i]}.claret_filter: "
                            f"{reason}"
                        )
                    if name is not None and name not in TABLE_BANDS[law]:
                        reason = (
                            f"there is no {law} Claret table for {name} "
                            f"(this band's ld_law is {law}); {law} tables "
                            f"exist for {', '.join(TABLE_BANDS[law])} (use "
                            f"ld_law: quadratic to tie it, or ld_source: "
                            f"phoenix)"
                        )
                if reason is None:
                    tied.append((i, name))
                    continue
                # Something reads this band's limb darkening and no table
                # describes its filter.  Never a quiet skip, set or unset
                # (JDE 2026-11-06): how to treat that band is a modeling
                # choice, and the error names the three.
                raise ValueError(
                    f"{self.prefix}.{self.names[i]}: the limb-darkening tie "
                    f"(star_constrains_ld, on by default) cannot read a "
                    f"table for this band: {reason}.  To proceed, "
                    f"{self._no_table_remedies(i)}."
                )
            if explicit:
                raise ValueError(
                    f"{where}: {reason}.  Set star_constrains_ld: false on "
                    f"this band."
                )
            skipped.append((i, reason, level))
        return tied, skipped

    def build_maps(self):
        self.star_map = np.array(self.star_indices, dtype=int)

    # Every place in the codebase that reads a Band's limb darkening, and the
    # condition under which it does.  Keep this list in sync with the grep for
    # `band.u1` / `band.u2` -- a new consumer that is not represented here
    # would have its band's LD silently pinned.
    #
    #   transit/transit.py       band.u1/u2[obs_band_map]  -- unconditional
    #   mulensing/mulensinstrument.py  band.u1/u2[band_idx] -- finite_source
    #                            only; u2 reaches the magnification only on
    #                            a backend that can carry a quadratic profile
    #                            (Lens._resolve_quadratic_ld)
    #   rm.py (via rvinstrument `rm:`)  band.u1/u2[band_idx]
    #
    # astrometryinstrument's optional `band:` is deliberately absent: it uses
    # the band only for its filter identity (the SED photocenter fluxfrac),
    # never its limb darkening.
    def ld_consumers(self, system):
        """Every LD consumer in this topology, as ``LDConsumer`` records.

        THE single consumer predicate.  Two questions are asked of it and
        they used to be answered separately: *which* bands are read (the
        unread-LD autopin) and *whose* limb darkening each read is
        (``_resolve_ld_stars``).  Answering them apart is how a new consumer
        gets remembered in one place and forgotten in the other.

        ``star`` is the star index that consumer's limb darkening describes,
        or ``None`` where the consumer genuinely cannot say:

        * **transit** -- the host stars of the planets it models
          (``planet.star_ndx``).  A light curve models every planet, so with
          planets around more than one star its limb darkening is
          intrinsically ambiguous and it registers ``None`` (see
          ``_resolve_ld_stars``, which warns rather than raising: a second
          band with the same filter cannot fix that one, because the band is
          per light curve and not per planet).
        * **mulensinstrument** -- the SOURCE star, ``source.star_map[0]``,
          and only when the source is resolved (``finite_source``); a point
          source takes no limb darkening at all.
        * **rvinstrument** ``rm:`` -- the primary star of the RM orbit.

        Read from each consumer's raw ``config`` rather than from its parsed
        band map: ``MulensInstrument.band_map`` is built in *stage 3*
        (``register_parameters``), so whether it exists yet depends on
        component ordering, while ``Component.config`` is set in ``__init__``
        and is always available here.
        """
        name_to_idx = {name: i for i, name in enumerate(self.names)}
        out = []

        def _mark(label, idx, star):
            if idx is not None and 0 <= idx < self.n_elements:
                out.append(LDConsumer(label, int(idx), star))

        def _cfg(comp_name):
            comp = getattr(system, comp_name, None)
            return list(getattr(comp, "config", None) or [])

        # Transit: the occultation model cannot be computed without limb
        # darkening, so any transit referencing a band reads it.
        # The planets' hosts: Planet's star_map, derived at stage 2 from the
        # orbit blocks' groups (a planet carries no host key of its own).
        planet = getattr(system, "planet", None)
        hosts = (
            {int(h) for h in planet.star_map} if planet is not None else set()
        )
        transit_host = hosts.pop() if len(hosts) == 1 else None
        for i, c in enumerate(_cfg("transit")):
            name = c.get("name", i)
            _mark(
                f"transit[{name}]",
                name_to_idx.get(c.get("band")),
                transit_host,
            )

        # Microlensing: the magnification only takes u1 when the source is
        # resolved.  The flag lives on the mulensevent block (8.6.17 split).
        finite_source = any(
            bool(c.get("finite_source", False)) for c in _cfg("mulensevent")
        )
        if finite_source:
            # The source whose surface is resolved.  build_likelihood passes
            # the primary source down, so that is the star the u1 it
            # consumes belongs to.  star_map when built (stage 2), the
            # source component's bodies (set in __init__) otherwise -- a
            # partial harness may call this before build_maps.
            source_comp = getattr(system, "source", None)
            smap = getattr(source_comp, "star_map", None)
            if smap is None:
                smap = [
                    ndx
                    for (_, ndx) in getattr(source_comp, "bodies", None) or []
                ]
            smap = list(smap)
            src = int(smap[0]) if len(smap) else None
            # Every band a light curve references is marked, not just the
            # lowest-indexed one build_likelihood actually passes down (it
            # warns and uses the first).  Pinning on that tie-break would make
            # the pin an artifact of an acknowledged limitation.
            for i, c in enumerate(_cfg("mulensinstrument")):
                name = c.get("name", i)
                _mark(
                    f"mulensinstrument[{name}]",
                    name_to_idx.get(c.get("band")),
                    src,
                )

        # Rossiter-McLaughlin: rvinstrument `rm:` reads the `rm_band` band, or
        # band 0 when unset (see rm.resolve_rm_indices).
        for i, c in enumerate(_cfg("rvinstrument")):
            if not c.get("rm"):
                continue
            name = c.get("name", i)
            rm_band = c.get("rm_band")
            idx = 0 if rm_band is None else name_to_idx.get(rm_band)
            _mark(
                f"rvinstrument[{name}].rm",
                idx,
                self._rm_host_star(system, c.get("rm")),
            )

        # Doppler tomography: the shadow amplitude is the blocked
        # limb-darkened flux, so every dopptom dataset reads its `band:`
        # (or band 0 when unset -- the same resolve_rm_indices default
        # the RM path takes), for its orbit's primary star.  Without
        # this a DT-only topology had no LD consumer at all (u1/u2 never
        # declared, AttributeError at build) and a DT band alongside a
        # consumed one was silently pinned at the frozen defaults.
        for i, c in enumerate(_cfg("dopptom")):
            name = c.get("name", i)
            dt_band = c.get("band")
            idx = 0 if dt_band is None else name_to_idx.get(dt_band)
            _mark(
                f"dopptom[{name}]",
                idx,
                self._rm_host_star(system, c.get("orbit")),
            )

        return out

    @staticmethod
    def _rm_host_star(system, orbit_name):
        """Primary star of the RM orbit, or None if it cannot be resolved.

        Never raises: an unknown ``rm:`` orbit is ``rm.resolve_rm_indices``'s
        error to report (with its own message), not this predicate's, and a
        star resolution is not worth failing a fit over.
        """
        orbit = getattr(system, "orbit", None)
        groups = getattr(orbit, "primary_bodies", None)
        if groups is None:
            return None
        names = list(getattr(orbit, "names", []))
        if orbit_name not in names:
            return None
        for comp_type, idx in groups[names.index(orbit_name)]:
            if comp_type == "star":
                return int(idx)
        return None

    def _ld_consumer_indices(self, system):
        """Band indices whose limb darkening something in this topology reads."""
        return {c.band for c in self.ld_consumers(system)}

    def _resolve_ld_stars(self, system):
        """Settle, per band instance, WHOSE limb darkening it carries.

        Limb darkening is physically a property of a (star, band) pair, but
        the parameters live on the band instance alone, so two hosts sharing
        one band instance silently share their limb darkening.  The LOCKED
        design (components/sed/sed.md) keeps the parameters per band
        INSTANCE -- named blocks referencing a filter string are already
        legal, ``band: {I_A: {filter: I}, I_B: {filter: I}}`` -- and makes
        the pairing explicit instead: every consumer registers the star it
        reads the limb darkening of, and a disagreement is refused.

        ``star_ndx:`` on the band block stays the single source of truth (it
        is what ``transit._build_dilution`` reads for the SED deblending
        host).  What changes is that it is now VALIDATED against the
        consumers when the user declares it, and DERIVED from them when the
        user does not -- so the historical default of 0 no longer silently
        stands in for a source star that is really star 1.

        Two outcomes, and the difference is whether the user can act on it:

        * A consumer needing a star the band does not carry, or two
          consumers of one band needing different stars, RAISES -- naming
          the consumers and pointing at a second band with the same filter.
        * A single consumer that cannot name its own star (a transit light
          curve covering planets of several hosts) WARNS.  One light curve
          models every planet, so its limb darkening is ambiguous no matter
          how many band blocks exist; refusing would gate a configuration
          with no legal spelling.

        It is what the Claret limb-darkening tie (``star_constrains_ld``)
        predicts a band's coefficients from: whose (teff, logg, feh) they
        are.  The resolution itself is ``_ld_star_resolution``, a pure query
        ``Star.structure_consumers`` asks too; this logs its warnings and
        stores the answer.
        """
        star_names = list(getattr(getattr(system, "star", None), "names", []))
        stars, unnamed = self._ld_star_resolution(system)
        for i, labels in unnamed:
            logger.warning(
                f"[{self.prefix}] band '{self.names[i]}': no consumer "
                f"could name the star its limb darkening belongs to "
                f"({', '.join(labels)}); using star "
                f"{self._star_label(star_names, stars[i])}.  A transit light "
                f"curve models every planet, so with planets around more "
                f"than one star ONE band cannot carry both hosts' limb "
                f"darkening -- set star_ndx: on the band to say which "
                f"host is meant."
            )
        self.star_indices = list(stars)
        self.star_map = np.array(self.star_indices, dtype=int)

    def _ld_star_resolution(self, system):
        """``(stars, unnamed)``: each band's star, and the bands whose
        consumers could not name one -- computed, never stored or logged.

        A PURE query so ``Star.structure_consumers`` can ask whose Teff a
        tied band reads at any stage: it reads only the consumers' raw
        configs and attributes set by ``__init__`` (``ld_consumers``), never
        anything a component builds at stage 2 or 3, whose order is not
        guaranteed.  The contradictions ``_resolve_ld_stars`` documents
        RAISE here, so they raise for every caller.  ``unnamed`` lists
        ``(band index, consumer labels)`` for the warning case.
        """
        consumers = self.ld_consumers(system)
        star_names = list(getattr(getattr(system, "star", None), "names", []))
        stars = []
        unnamed = []

        for i in range(self.n_elements):
            mine = [c for c in consumers if c.band == i]
            declared = self.star_ndx_declared[i]
            wanted = sorted({c.star for c in mine if c.star is not None})

            if len(wanted) > 1:
                who = ", ".join(
                    f"{c.label} -> star {self._star_label(star_names, c.star)}"
                    for c in mine
                    if c.star is not None
                )
                raise ValueError(
                    f"[{self.prefix}] band '{self.names[i]}' carries the limb "
                    f"darkening of more than one star: {who}.  Limb darkening "
                    f"is a property of a (star, band) pair, so define one "
                    f"band block per star with the same filter "
                    f"(e.g. band: [{{name: {self.names[i]}_A, filter: "
                    f"{self.filter_names[i]}}}, {{name: {self.names[i]}_B, "
                    f"filter: {self.filter_names[i]}}}]) and point each "
                    f"consumer at its own."
                )

            if declared is not None:
                star = int(declared)
                if wanted and wanted[0] != star:
                    who = ", ".join(
                        c.label for c in mine if c.star is not None
                    )
                    raise ValueError(
                        f"[{self.prefix}] band '{self.names[i]}' declares "
                        f"star_ndx: {declared} "
                        f"({self._star_label(star_names, star)}), but {who} "
                        f"reads its limb darkening for star "
                        f"{self._star_label(star_names, wanted[0])}.  Either "
                        f"correct star_ndx or give that consumer its own band "
                        f"block with the same filter."
                    )
            elif wanted:
                star = wanted[0]
            else:
                star = 0

            if mine and not wanted:
                unnamed.append((i, [c.label for c in mine]))
            stars.append(int(star))

        return stars, unnamed

    @staticmethod
    def _star_label(star_names, idx):
        """``"1 ('B')"`` when the names are known, ``"1"`` otherwise."""
        if idx is None:
            return "?"
        if 0 <= idx < len(star_names):
            return f"{idx} ('{star_names[idx]}')"
        return str(idx)

    # ------------------------------------------------------------------
    # The Claret limb-darkening tie (star_constrains_ld)
    #
    # components/sed/sed.md, "The Claret limb-darkening tie", has the
    # rulings.  In one paragraph: a tied band (every band the tie can
    # apply to, unless star_constrains_ld: false) gets the derived offsets
    # du1 = u1 - u1_Claret (and du2 on a quadratic band), whose defaults.yaml
    # Gaussian N(0, 0.05) is the tie -- the mulensinstrument.zeropoint
    # pattern, so the width is an ordinary params-file field.  The table
    # prediction is a context node interpolated at the band's star's (teff,
    # logg, feh), counted ONCE per band: 0.05 is the tables' systematic
    # floor, which more data cannot shrink (EXOFASTv2 counting it once per
    # transit FILE is a bug, jdeast/EXOFASTv2#9).  The star is held
    # inside the tables' box: hard bounds on its sampled teff/feh, a soft
    # barrier on its derived logg -- the SED's and the MIST grid's ruling.
    # ------------------------------------------------------------------
    def claret_tie_stars(self, system):
        """``{band index: star index}`` for every tied band -- a PURE query.

        What ``Star.structure_consumers`` marks as read for the tie (teff,
        feh, and radius through logg).  Computed through
        ``_ld_star_resolution`` rather than read from ``star_indices``, which
        ``_resolve_ld_stars`` writes during Band's own stage 3 -- possibly
        after Star has asked.
        """
        tied, _skipped = self._claret_tie_plan(system)
        if not tied:
            return {}
        stars, _unnamed = self._ld_star_resolution(system)
        return {i: stars[i] for i, _name in tied}

    def _register_claret_tie(self, system):
        """Stage 3: settle which bands carry the tie (``_claret_tie_plan``),
        report the unset bands it skipped, load each tied band's table,
        declare the offsets, bound the star, check and seed the start.

        Called after ``_resolve_ld_stars``, so ``star_indices`` is final.
        """
        plan, skipped = self._claret_tie_plan(system)
        for i, reason, level in skipped:
            logger.log(
                level,
                f"{self.log_tag(i)} the Claret limb-darkening "
                f"tie (star_constrains_ld, on by default) is OFF for this "
                f"band: {reason}.  Set star_constrains_ld: false on it to "
                f"say so explicitly.",
            )
        tied = [i for i, _name in plan]
        self._claret_tied = tied
        if not tied:
            return
        for i, name in plan:
            if self.claret_filters[i] is not None:
                logger.warning(
                    f"{self.log_tag(i)} limb darkening tied "
                    f"to Claret's {name} table as an APPROXIMATION for "
                    f"filter {self.filter_names[i]!r} (claret_filter: "
                    f"{self.claret_filters[i]!r}); the modeling draft says "
                    f"so.  Set star_constrains_ld: false on the band to fit its limb "
                    f"darkening freely instead."
                )
        for i, name in plan:
            if self.ld_sources[i] == "phoenix":
                self._claret_tables[i] = ldgrid.load_ld_table(
                    self.filter_names[i], self.ld_laws[i]
                )
            else:
                self._claret_tables[i] = load_table(name, self.ld_laws[i])
        # A PHOENIX table's fourth axis is the star's A_V, which exists only
        # with an sed: block in the topology; without one the tables are
        # read at A_V = 0 (nothing in the fit knows the reddening) and no
        # A_V bound is placed.  Decided once here, read at build time.
        self._ld_av_available = "av" in getattr(system.star, "manifest", {})

        self._declare_claret_offsets(tied)
        self._bound_tied_stars(tied)
        self._check_and_seed_claret_starts(system, tied)
        self._warn_unconstrained_tie_stars(system, tied)

    def _declare_claret_offsets(self, tied):
        """Manifest entries for du1 (every tied band) and du2 (tied
        quadratic bands), DERIVED there and INACTIVE elsewhere -- written the
        way mulensinstrument writes its zeropoint, so an all-tied system gets
        the plain whole-vector entry."""
        tied_mask = np.zeros(self.n_elements, dtype=bool)
        tied_mask[tied] = True
        quadratic = np.array([law == "quadratic" for law in self.ld_laws])

        def entry(mask):
            if mask.all():
                return {"expr_key": "default"}
            return {
                "expr_key": {"default": mask.copy()},
                "mask": mask.copy(),
                "inactive_value": 0.0,
            }

        self.manifest["du1"] = entry(tied_mask)
        if (tied_mask & quadratic).any():
            self.manifest["du2"] = entry(tied_mask & quadratic)

    @staticmethod
    def _table_axes(table):
        """The axes a table is interpolated on: Claret's three, or the
        PHOENIX tables' four (``axis_order``)."""
        return tuple(getattr(table, "axis_order", AXIS_ORDER))

    @staticmethod
    def _table_box(table):
        """``{axis: (lo, hi)}`` of a table: Claret's fixed BOX, or the
        complete box the PHOENIX table was loaded on."""
        return dict(getattr(table, "box", BOX))

    @staticmethod
    def _table_source(table):
        return getattr(table, "source", "Claret")

    def _star_axes(self, i):
        """The star axes band ``i``'s table reads, minus an A_V the star
        does not have."""
        axes = self._table_axes(self._claret_tables[i])
        if not self._ld_av_available:
            axes = tuple(ax for ax in axes if ax != "av")
        return axes

    def _bound_tied_stars(self, tied):
        """Hold each tied band's star inside its tables' box.

        A validity limit, so through ``ConfigManager.add_override`` (it
        combines with the user's and other components' bounds as
        max(lower)/min(upper), and warns when it clips a user's) -- the
        SED's and the MIST grid's channel.  Index paths, so an override by
        another component on the broadcast ``star.feh`` (the SED's) is a
        different entry and both apply.  teff, feh and av are sampled, so
        the box is their exact support (EXOFASTv2's out-of-table rejection,
        with a gradient); logg is derived, so its bound is a soft barrier.
        A star read by two tables with different boxes gets their
        intersection.
        """
        boxes = {}
        for i in tied:
            s_idx = self.star_indices[i]
            table = self._claret_tables[i]
            box = self._table_box(table)
            for ax in self._star_axes(i):
                lo, hi = box[ax]
                cur = boxes.setdefault((s_idx, ax), [lo, hi, set()])
                cur[0] = max(cur[0], lo)
                cur[1] = min(cur[1], hi)
                cur[2].add(self._table_source(table))
        self._grid_bound_paths = {}
        for (s_idx, ax), (lo, hi, sources) in sorted(boxes.items()):
            self.config_manager.add_override(
                f"star.{s_idx}.{ax}", lower=lo, upper=hi
            )
            # Per tied star (index keys): a wall on an UNtied star is not
            # the tables running out (diagnostics.grid_bounded_paths).
            self._grid_bound_paths[f"star.{s_idx}.{ax}"] = {
                "lower": lo,
                "upper": hi,
                "source": " / ".join(
                    f"{src} limb-darkening table" for src in sorted(sources)
                ),
            }

    def grid_bound_paths(self):
        """{parameter label: {lower, upper, source}} for the tie's bounds.

        The hook ``diagnostics.grid_bounded_paths`` duck-types for, so a
        posterior against the box is reported as the tables running out
        rather than as a bound to revisit.  Empty with no tie.
        """
        return dict(self._grid_bound_paths)

    def _check_and_seed_claret_starts(self, system, tied):
        """Refuse a star that starts outside the box, and seed each tied
        band's limb darkening at the table value for the star's start.

        One ``probe_start`` for every tied star's (teff, logg, feh) --
        config.md's reader for a start before stage 4.  A teff or feh start
        outside the box RAISES here, ahead of ``build_pymc``'s generic
        out-of-bounds refusal, with the remedy; a logg start outside it only
        WARNS (logg is derived and its bound a soft barrier, so the fit can
        run and will be pulled back).  The seed is a hint (``add_hint``), so
        a user initval on q1/q2 or u1 still wins, and it is pushed only when
        all three inputs trace back to the user or a component (``informed``):
        a table value at a defaults.yaml star describes no star.
        """
        star_axes = {}
        for i in tied:
            star_axes.setdefault(self.star_indices[i], set()).update(
                self._star_axes(i)
            )
        stars = sorted(star_axes)
        paths = [
            f"star.{s}.{ax}" for s in stars for ax in sorted(star_axes[s])
        ]
        probed = self.config_manager.probe_start(paths)
        star_names = list(system.star.names)

        for s in stars:
            label = self._star_label(star_names, s)
            box = {}
            for i in tied:
                if self.star_indices[i] != s:
                    continue
                for ax, (lo, hi) in self._table_box(
                    self._claret_tables[i]
                ).items():
                    cur = box.setdefault(ax, [lo, hi])
                    cur[0], cur[1] = max(cur[0], lo), min(cur[1], hi)
            for ax in sorted(star_axes[s]):
                p = probed[f"star.{s}.{ax}"]
                if p.value is None:
                    if ax != "logg":
                        # teff and feh are SAMPLED with defaults.yaml starts,
                        # so the engine always answers for them; None is a
                        # bookkeeping bug upstream, not a star to skip.
                        raise RuntimeError(
                            f"[{self.prefix}] probe_start returned no start "
                            f"for star.{s}.{ax} (star {label}), a star a "
                            f"Claret-tied band reads; its box check cannot "
                            f"be made."
                        )
                    # logg is DERIVED (logmass, radius); "not derivable" is a
                    # documented probe_start answer when nothing before
                    # stage 4 reaches it (no mass/radius information yet).
                    # Its bound is a soft barrier in the model either way.
                    logger.debug(
                        f"[{self.prefix}] star {label}: its logg start is "
                        f"not derivable before stage 4, so the Claret "
                        f"tables' logg range is not checked at the start; "
                        f"the soft barrier still holds it in the model."
                    )
                    continue
                lo, hi = box[ax]
                if lo <= p.value <= hi:
                    continue
                msg = (
                    f"[{self.prefix}] star {label} starts at {ax} = "
                    f"{p.value:.4g}, outside the limb-darkening tables' "
                    f"range [{lo:g}, {hi:g}], and a band tied to them "
                    f"(star_constrains_ld) reads this star."
                )
                if ax == "logg":
                    logger.warning(
                        msg + "  logg is derived, so this is a soft barrier: "
                        "the fit runs, extrapolating the tables until the "
                        "barrier pulls the star back inside."
                    )
                    continue
                raise ValueError(
                    msg + "  The tables cannot predict this star's limb "
                    "darkening.  The tie is on by default; set "
                    "star_constrains_ld: false on the bands that read this "
                    "star (EXOFASTv2's /NOCLARET), or correct the start."
                )

        for i in tied:
            s = self.star_indices[i]
            axes = self._star_axes(i)
            starts = {ax: probed[f"star.{s}.{ax}"] for ax in axes}
            if not all(p.informed for p in starts.values()):
                logger.debug(
                    f"{self.log_tag(i)} not seeding the limb "
                    f"darkening from the "
                    f"{self._table_source(self._claret_tables[i])} table -- "
                    f"star {self._star_label(star_names, s)}'s start "
                    f"{'/'.join(axes)} is not informed by the params file "
                    f"or the data."
                )
                continue
            coeffs = self._interpolate_numpy(
                i, {ax: starts[ax].value for ax in axes}
            )
            for param, value in self._claret_seed(i, coeffs).items():
                self.config_manager.add_hint(
                    f"{self.prefix}.{i}.{param}", value
                )

    def _interpolate_numpy(self, i, values):
        """Band ``i``'s table coefficients at a dict of star values (numpy;
        start seeding).  A PHOENIX table missing its A_V value (no sed:
        block) is read at A_V = 0."""
        table = self._claret_tables[i]
        axes = self._table_axes(table)
        if "av" in axes:
            point = [values.get(ax, 0.0) for ax in axes]
            return ldgrid.interpolate(table, *point)
        return interpolate(table, *(values[ax] for ax in axes))

    def _interpolate_node(self, i, nodes):
        """Band ``i``'s table coefficients as a PyTensor vector at a dict of
        scalar star tensors (the model)."""
        table = self._claret_tables[i]
        axes = self._table_axes(table)
        if "av" in axes:
            zero = pt.as_tensor_variable(np.float64(0.0))
            point = [nodes.get(ax, zero) for ax in axes]
            return ldgrid.interpolate_node(table, *point)
        return interpolate_node(table, *(nodes[ax] for ax in axes))

    def _claret_seed(self, i, coeffs):
        """The sampled limb-darkening coordinates of band ``i`` at the table
        coefficients ``coeffs``: Kipping (q1, q2) on a quadratic band, u1 on
        a linear one -- projected inside [0, 1] when the table's center lies
        outside the physical region (logged), since a start on an edge has
        no raw coordinate."""
        lo, hi = _SEED_EDGE, 1.0 - _SEED_EDGE
        if self.ld_laws[i] == "quadratic":
            a, b = float(coeffs[0]), float(coeffs[1])
            q1, q2 = kipping_from_quadratic(a, b) if a + b > 0 else (0.0, 0.5)
            seed = {"q1": q1, "q2": q2}
        else:
            seed = {"u1": float(coeffs[0])}
        clipped = {k: float(np.clip(v, lo, hi)) for k, v in seed.items()}
        if clipped != seed:
            logger.debug(
                f"{self.log_tag(i)} the Claret table value "
                f"({', '.join(f'{c:.4f}' for c in coeffs)}) lies outside the "
                f"physical limb-darkening region; its start is projected "
                f"inside it ({', '.join(f'{k}={v:.4f}' for k, v in clipped.items())}). "
                f"The prior is still centered on the table value."
            )
        return clipped

    def _warn_unconstrained_tie_stars(self, system, tied):
        """Warn when the tie is the ONLY thing reading a star's Teff.

        Then the star's teff and feh are free parameters held by nothing but
        their wide defaults and the table prior, whose center follows them:
        the tie constrains the limb darkening little and the light curve's
        shape pulls the star's temperature instead.  A warning, not a raise
        -- the user asked for the tie, and a deliberately weak constraint is
        a legitimate choice.
        """
        from exozippy.components.rm import RM_TEFF_CONSUMER_LABEL

        # The RM line width reads teff only in combination with vmicro, so it
        # is not an independent temperature constraint either.
        weak = {self.CLARET_CONSUMER_LABEL, RM_TEFF_CONSUMER_LABEL}
        consumers = system.star.structure_consumers(system)
        star_names = list(system.star.names)
        for s in sorted({self.star_indices[i] for i in tied}):
            others = [
                c
                for c in consumers
                if c.param == "teff" and c.star == s and c.label not in weak
            ]
            if others:
                continue
            logger.warning(
                f"[{self.prefix}] star {self._star_label(star_names, s)}: "
                f"its Teff is read by nothing but the Claret limb-darkening "
                f"tie (star_constrains_ld), so the tie predicts limb "
                f"darkening from a temperature only the light curve "
                f"constrains.  Add a Teff prior (star.teff mu/sigma), an "
                f"SED, or an evolutionary model for this star."
            )

    def add_parameter(self, model, param_name, system, context_nodes=None):
        """Inject the Claret table prediction the derived du1/du2 need."""
        if param_name in ("du1", "du2") and not context_nodes:
            context_nodes = self._claret_context(model, system)
        return super().add_parameter(model, param_name, system, context_nodes)

    def _claret_context(self, model, system):
        """``{"u1_claret", "u2_claret"}``: the table coefficients at each
        tied band's star, one entry per band (aligned).

        Built once per model -- du1 and du2 read the same interpolation.
        The star's teff/logg/feh are resolved as ``star.<x>[star_map]``, the
        same lazy cross-component build a declared dep gets.  An untied
        band's entry, and u2 on a linear band, is a constant 0.0 the sliced
        expression never reads (the zeropoint convention).
        """
        cached = self._claret_context_cache
        if cached is not None and cached[0]() is model:
            return cached[1]

        where = f"{self.prefix}.star_constrains_ld"
        axes = set()
        for i, table in self._claret_tables.items():
            axes.update(self._star_axes(i))
        star_nodes = {}
        for ax in sorted(axes):
            _d, node, _aligned = self._resolve_dep_node(
                model, system, {}, f"star.{ax}[star_map]", where
            )
            star_nodes[ax] = node

        zero = pt.as_tensor_variable(np.float64(0.0))
        u1c, u2c = [], []
        for i in range(self.n_elements):
            table = self._claret_tables.get(i)
            if table is None:
                u1c.append(zero)
                u2c.append(zero)
                continue
            coeffs = self._interpolate_node(
                i, {ax: node[i] for ax, node in star_nodes.items()}
            )
            u1c.append(coeffs[0])
            u2c.append(coeffs[1] if self.ld_laws[i] == "quadratic" else zero)

        context = {"u1_claret": pt.stack(u1c), "u2_claret": pt.stack(u2c)}
        self._claret_context_cache = (weakref.ref(model), context)
        return context

    def _declare_claret_tie(self, system, tied):
        """Stage 7: how the tie reports itself.

        The du1/du2 Gaussians report themselves (a derived parameter's own
        sigma).  What is declared here is the soft barrier on the star's
        derived logg, which ``_own_prior_str`` would otherwise report as
        "U(2, 5)" -- the SED's loggsed ruling (parameter.md, "Reporting
        component-added priors") -- and the modeling-draft sentence.
        """
        from ...outputs.prose import get_collector, join_names
        from ...outputs.texutils import latex_escape

        stars = sorted({self.star_indices[i] for i in tied})
        sources = sorted(
            {self._table_source(self._claret_tables[i]) for i in tied}
        )
        which = " / ".join(sources)
        system.star.logg.add_prior_contribution(
            latex=rf"soft bound to the {which} limb-darkening tables",
            text=f"soft bound to the {which} limb-darkening tables",
            elements=stars,
            supersedes_bounds=True,
            # A barrier at the interval's edges, not a density over it.
            support_phrase="whose logg support is",
        )

        widths = sorted(
            {
                float(w)
                for name in ("du1", "du2")
                if name in self.manifest
                for w in self._tied_sigmas(name, tied)
            }
        )
        width = (
            f"of width {widths[0]:g}"
            if len(widths) == 1
            else "with the per-band widths listed in the table"
        )
        claret = [
            i
            for i in tied
            if self._table_source(self._claret_tables[i]) == "Claret"
        ]
        phoenix = [i for i in tied if i not in claret]
        if claret:
            tess = any(self._claret_tables[i].band == "TESS" for i in claret)
            cite = r"\citet{Claret:2011}" + (
                r" and, for TESS, \citet{Claret:2017}" if tess else ""
            )
            names = join_names([latex_escape(self.names[i]) for i in claret])
            get_collector(system).add(
                rf"The limb-darkening coefficients in the {names} "
                rf"band{'s' if len(claret) > 1 else ''} were each given a "
                rf"Gaussian prior {width} on their offset from the tables of "
                rf"{cite} (ATLAS models, least-squares fits, a microturbulent "
                rf"velocity of 2\,km\,s$^{{-1}}$), interpolated at the host "
                rf"star's effective temperature, surface gravity and "
                rf"metallicity, once per band.  Each such star was held "
                rf"inside the tables' range: hard bounds on its effective "
                rf"temperature and metallicity, and a soft barrier on its "
                rf"surface gravity, which is derived from its mass and radius.",
                section="priors",
                key=f"{self.prefix}.claret_tie",
                rank=30,
            )
            approx = [i for i in claret if self.claret_filters[i] is not None]
            if approx:
                parts = join_names(
                    [
                        rf"the {latex_escape(self._claret_tables[i].band)} "
                        rf"table for the {latex_escape(self.names[i])} band "
                        rf"({latex_escape(self.filter_names[i])})"
                        for i in approx
                    ]
                )
                get_collector(system).add(
                    rf"No such table exists for every filter, so {parts} "
                    rf"stood in as an approximation: the nearest tabulated "
                    rf"band, not the band observed.",
                    section="priors",
                    key=f"{self.prefix}.claret_tie_approx",
                    rank=31,
                )
        if phoenix:
            names = join_names([latex_escape(self.names[i]) for i in phoenix])
            av_clause = (
                " and $A_V$"
                if self._ld_av_available
                else " (at $A_V = 0$, the fit having no extinction)"
            )
            get_collector(system).add(
                rf"The limb-darkening coefficients in the {names} "
                rf"band{'s' if len(phoenix) > 1 else ''} were each given a "
                rf"Gaussian prior {width} on their offset from tables we "
                rf"computed \\citep{{Eastman:2026ld}} from the PHOENIX-ACES specific intensities of "
                rf"\citet{{Husser:2013}}: each band-integrated profile "
                rf"$I(\mu)$, formed through the same filter profiles, "
                rf"detector weighting and extinction law as the bolometric "
                rf"corrections, has its limb placed at the point of steepest "
                rf"descent and is fitted conserving its flux exactly "
                rf"\citep[the quasi-spherical method of][]{{Claret:2012}}, "
                rf"interpolated at the host star's effective temperature, "
                rf"surface gravity, metallicity{av_clause}, once per band.  "
                rf"Each such star was held inside the tables' range: hard "
                rf"bounds on its sampled coordinates and a soft barrier on "
                rf"its surface gravity, which is derived from its mass and "
                rf"radius.",
                section="priors",
                key=f"{self.prefix}.phoenix_ld_tie",
                rank=30,
            )

    def _tied_sigmas(self, name, tied):
        """The resolved sigma of each tied element of du1/du2 that has the
        parameter.  ``Parameter.sigma`` is one number for the whole vector
        or one per element; any other length is a bookkeeping error."""
        param = getattr(self, name)
        sig = np.atleast_1d(np.asarray(param.sigma, dtype=float))
        if sig.size == 1:
            sig = np.full(self.n_elements, sig[0])
        elif sig.size != self.n_elements:
            raise ValueError(
                f"{self.prefix}.{name}: {sig.size} sigma values for "
                f"{self.n_elements} bands."
            )
        quadratic_only = name == "du2"
        return [
            sig[i]
            for i in tied
            if not quadratic_only or self.ld_laws[i] == "quadratic"
        ]

    def _pin_unread_limb_darkening(self, system, consumers=None):
        """Pin the LD parameters of the bands nothing in the topology reads.

        Only reached when SOME band is consumed: with no consumer at all
        the LD parameters are omitted from the manifest entirely
        (register_parameters), so a filter-identity-only band contributes
        no table rows.  This pin covers the mixed case -- the manifest is
        per parameter, so one consumed band forces the whole vector to
        exist, and the unread elements are fixed here.  It also applies the
        linear law's u1 <= 1 validity cap, which is NOT conditional on an
        unread band existing -- see the comment at the cap.

        Which coordinate gets pinned is PER BAND, because which coordinate a
        band samples is: a quadratic band samples the Kipping pair (its u1/u2
        are derived from it, and a sigma on a derived element is a silent
        no-op), while a linear band samples u1 itself.  A single pin list would
        therefore either miss a linear band's only free parameter or write a
        no-op onto a quadratic band's derived one.

        The pin goes through the manifest "overrides" channel, which layers
        UNDER the params file (`sigma` takes apply_value's last-writer-wins
        `else` branch, and user params are applied after internal_overrides),
        so an explicit `band.<name>.q1: {sigma: 0.1}` still frees it -- someone
        may deliberately want a free LD to put a prior on.
        """
        if consumers is None:
            consumers = self._ld_consumer_indices(system)
        unread = [i for i in range(self.n_elements) if i not in consumers]

        # A LINEAR law caps u1 at 1: the profile is
        # I(mu)/I(1) = 1 - u1*(1 - mu), so u1 > 1 puts NEGATIVE surface
        # brightness at the limb (mu = 0).  defaults.yaml's upper bound is 2,
        # which is right for the QUADRATIC law (u1 can exceed 1 there against
        # a negative u2) and unphysical for this one -- and the sampler does
        # go there: on examples/DC2018 event 128 two runs reported
        # u1 = 1.45 and 1.87, both impossible, both trading against the
        # source size through the finite-source profile.
        #
        # Through "overrides" rather than "options" so it combines as
        # min(user_upper, 1.0) and cannot RAISE a bound the user tightened
        # (the "overrides" vs "options" channel note in
        # src/exozippy/config.md).  This is a validity limit -- past
        # it the intensity is negative -- which is exactly what that channel
        # is for.  NaN leaves quadratic bands alone.
        #
        # This block sits ABOVE the `if not unread: return` below on
        # purpose.  The cap depends only on each band's law, not on whether
        # anything reads it, and its motivating configuration -- event 128's
        # one linear band, consumed by its finite-source light curve -- is
        # exactly the all-consumed case that early return covers.  Until
        # 2026-09 the cap sat after the return, so it applied only to a
        # topology that ALSO carried an unread band, and the shipped fits
        # that needed it never got it (review 1.5.4).
        if "u1" in self.manifest:
            cap = np.full(self.n_elements, np.nan)
            for i, law in enumerate(self.ld_laws):
                if law == "linear":
                    cap[i] = 1.0
            if np.isfinite(cap).any():
                self.manifest["u1"] = merge_overrides(
                    self.manifest.get("u1"), {"upper": cap.tolist()}
                )

        if not unread:
            return

        # Per parameter, the elements that BOTH sample it and are unread; the
        # same opt-in pin the BEER terms and Instrument's GP/robust
        # registrations use (components/parameterization.py), merged into
        # whatever options the entry already carries.
        for param_name in ("q1", "q2", "u1", "u2"):
            if param_name not in self.manifest:
                continue
            samplers = [
                i
                for i in range(self.n_elements)
                if param_name in self.LD_SAMPLED_PARAMS[self.ld_laws[i]]
            ]
            keep = [i for i in samplers if i in consumers]
            if len(keep) == len(samplers):
                continue  # every band that samples this one is read
            pin = pin_unselected(self.n_elements, keep)
            # merge_overrides reads the entry through the manifest interpreter,
            # so adding an option cannot drop a bare-string expr_key and turn a
            # derived parameter into a sampled one (review 4.5.3).
            self.manifest[param_name] = merge_overrides(
                self.manifest.get(param_name), pin.get("overrides", {})
            )

        for i in unread:
            joined = "/".join(self.LD_SAMPLED_PARAMS[self.ld_laws[i]])
            first = self.LD_SAMPLED_PARAMS[self.ld_laws[i]][0]
            logger.debug(
                f"[{self.prefix}] pinning {self.prefix}.{self.names[i]}."
                f"{joined} (sigma=0): nothing in this topology reads this "
                f"band's limb darkening. Only a transit, a finite-source "
                f"microlensing light curve, or an rvinstrument 'rm:' block "
                f"does; astrometry's 'band:' uses the filter identity only. "
                f"Give {self.prefix}.{self.names[i]}.{first} an entry "
                f"in the params file to sample it anyway."
            )

    def register_parameters(self, system):
        self.manifest = {}
        # {parameter label: {lower, upper, source}} of the bounds the Claret
        # tie injects on the star (grid_bound_paths); empty with no tie.
        self._grid_bound_paths = {}
        # The tie's tables, {band index: ClaretTable} for the tied bands, the
        # tied band indices themselves (_register_claret_tie), and its
        # per-model context-node cache (_claret_context).
        self._claret_tables = {}
        self._claret_tied = []
        self._claret_context_cache = None

        # Settle whose limb darkening each band carries before anything reads
        # star_indices (transit's SED deblending host) -- stage 3, because the
        # consumers' own maps (source.star_map, orbit.primary_bodies) are
        # built in stage 2.
        self._resolve_ld_stars(system)

        # Limb darkening enters the manifest ONLY when something in the
        # topology reads it (a transit, a finite-source microlensing light
        # curve, or an rvinstrument rm: block).  A band on a point-source
        # microlensing fit declares filter identity and nothing else --
        # such a fit used to carry pinned-Fixed LD rows in every table.
        # With SOME bands consumed, the whole vector must exist (the
        # manifest is per parameter); the unread elements are pinned by
        # _pin_unread_limb_darkening.
        consumers = self._ld_consumer_indices(system)
        if consumers:
            # Per band: a quadratic band samples the Kipping pair and derives
            # (u1, u2) from it; a linear band samples u1 directly and has no
            # Kipping coordinates and no u2 at all.  mode_manifest turns the
            # per-band laws into the masks that says so -- and for a system
            # that made ONE choice it returns exactly the manifest this code
            # used to write by hand, so those systems build an identical graph.
            self.manifest.update(
                mode_manifest(
                    self.ld_laws,
                    self.LD_MODE_TABLE,
                    n_elements=self.n_elements,
                    # A linear law's second coefficient is exactly zero, not
                    # "whatever the quadratic default was".
                    options={"u2": {"inactive_value": 0.0}},
                    where=f"{self.prefix}.ld_law",
                )
            )
            self._pin_unread_limb_darkening(system, consumers=consumers)
        else:
            logger.debug(
                f"[{self.prefix}] no limb-darkening parameters: nothing in "
                f"this topology reads any band's limb darkening (only a "
                f"transit, a finite-source microlensing light curve, or an "
                f"rvinstrument 'rm:' block does)."
            )

        # The Claret limb-darkening tie: on by default wherever it applies.
        self._register_claret_tie(system)

        # thermal/reflect/ellipsoidal (all ppm, opt-in per band via
        # fitthermal/fitreflect/fitellip) enter the manifest ONLY when some
        # band opts in; in a mixed set the opted-out bands are pinned at
        # sigma=0 (the "overrides" pattern Instrument._register_gp uses),
        # so their value is exactly 0 and the transit model is unchanged.
        # With no opt-in anywhere the parameter does not exist at all --
        # no table row, and <x>_may_be_nonzero() is False by construction.
        # A params-file entry on band.<name>.<x> therefore requires the
        # fit<x> flag on that band (the entry alone used to free it).
        for name, flags in (
            ("thermal", self.fitthermal),
            ("reflect", self.fitreflect),
            ("ellipsoidal", self.fitellip),
        ):
            if any(flags):
                # pin_unselected is the ONE opt-in pin (see
                # components/parameterization.py); Instrument's GP and robust
                # registrations are the other two callers, and this was the
                # third line-for-line copy of it.  Routing through it also
                # retires the hand-written manifest read this used to do as a
                # WRITER (review 4.5.3): only reached when some band opts in,
                # so the entry it replaces is always a plain options dict.
                self.manifest[name] = pin_unselected(
                    self.n_elements, [i for i, on in enumerate(flags) if on]
                )

    def _may_be_nonzero(self, name):
        """True unless every element of parameter ``name`` is pinned
        (sigma == 0) at exactly 0 -- the RESOLVED state, after user params.

        Consumers (transit) use this to skip building an expensive graph
        (thermal: a second quad_solution_vector per planet; reflect: a
        planetvisible evaluation -- both as expensive as the transit
        itself) entirely when it can only ever evaluate to zero.
        With no fit<x> anywhere the parameter is not even in the manifest
        (register_parameters) and this is False outright; with a mixed set
        it is deliberately not `any(self.fit<x>)`: the manifest
        "overrides" pin is layered UNDER user params, so params.yaml can
        free an opted-out band's element (sigma > 0) or fix it at a
        nonzero value, and the gate must stay open for those. Anything
        non-numeric (a linked expression, no sigma at all -> uniform
        prior) counts as active.
        """
        if name not in self.manifest:
            return False
        param = getattr(self, name)

        def _vec(value, fill):
            arr = np.atleast_1d(value if value is not None else fill)
            out = np.full(self.n_elements, np.nan)
            for i in range(self.n_elements):
                v = arr[i % len(arr)] if len(arr) else fill
                try:
                    out[i] = fill if v is None else float(v)
                except (TypeError, ValueError):
                    return None  # non-numeric (e.g. link) -> active
            return out

        sigmas = _vec(param.sigma, np.nan)
        inits = _vec(param.initval, 0.0)
        if sigmas is None or inits is None:
            return True
        pinned_at_zero = (sigmas == 0.0) & (inits == 0.0)
        return not bool(np.all(pinned_at_zero))

    def thermal_may_be_nonzero(self):
        """True unless every band's thermal is pinned at exactly 0 -- see
        _may_be_nonzero."""
        return self._may_be_nonzero("thermal")

    def reflect_may_be_nonzero(self):
        """True unless every band's reflect is pinned at exactly 0 -- see
        _may_be_nonzero."""
        return self._may_be_nonzero("reflect")

    def ellipsoidal_may_be_nonzero(self):
        """True unless every band's ellipsoidal is pinned at exactly 0 --
        see _may_be_nonzero."""
        return self._may_be_nonzero("ellipsoidal")

    def build_likelihood(self, model, system):
        # The tie's Gaussian is the derived du1/du2's own (build_pymc);
        # what is declared here is how it reports itself.
        if self._claret_tied:
            self._declare_claret_tie(system, self._claret_tied)

    def compile_plotters(self, model, system):
        pass

    def plot(self, system, points, filename_prefix="debug"):
        pass
