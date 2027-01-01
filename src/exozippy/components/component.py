import logging
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pytensor.tensor as pt

from ..config import NUMERIC_KEYS, user_entry
from ..logger import bullets, wrap_message
from ..manifest import interpret_manifest_entry
from ..physics_registry import PHYSICS_REGISTRY
from .parameter import ElementExpression, OwnPrePatchRef, Parameter

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SEDFluxSource:
    """One SED flux source a component provides (``Component.sed_flux_sources``).

    The SED evaluates it exactly as it evaluates a star -- one bolometric
    correction per filter from (teffsed, loggsed, feh, av[, rv_dust]) and a
    flux scale from (radiussed, distance) -- reading each input from the
    parameter PATH ``paths`` names (``"comp.<i>.param"``), so the provider
    writes no SED code (components/sed/sed.md, "SED flux sources").

    ``name``             the spelling an SED row's photType uses for it; it
                         must not be a star's name.
    ``paths``            SED input -> parameter path, covering
                         ``SED.SOURCE_INPUTS`` (plus ``rv_dust`` under
                         ``sed.fit_rv_dust``).
    ``photometric_dof``  its free photometric coordinates, counted toward the
                         SED's errscale pin when a row reads it (a star's
                         count is ``len(SED.PHOTOMETRIC_DOF)``).
    ``extinction_anchor`` the source's distance is where the SED's sight-line
                         dust profile is anchored (the red clump: its
                         extinction is the measured one; sed.md, "The
                         sight-line dust profile").  At most one source may
                         claim it.
    """

    name: str
    paths: dict
    photometric_dof: int
    extinction_anchor: bool = False


def layer_options(cfg, options):
    """``{**cfg, **options}`` with NaN meaning "keep the resolved element".

    Manifest options are merged OVER the resolved config and win outright
    (the "overrides" vs "options" note in config.md).  For a per-element
    numeric option that is the wrong grain: a component that derives a bound
    for SOME elements -- `Instrument._register_robust`'s out_scale cap, which
    must stand down on the elements the user bounded -- cannot supply the
    other elements' values, because it cannot see the resolved config.  So a
    NaN in a per-element list of a NUMERIC_KEYS field keeps that element's
    resolved value, the same convention the "overrides" channel already has
    for its per-element lists.  A scalar option, a non-numeric option, a
    list with no NaN or a field the config did not resolve are passed
    through untouched, so every existing manifest option behaves as before.
    """
    merged = dict(cfg)
    for key, val in options.items():
        if (
            key in NUMERIC_KEYS
            and isinstance(val, (list, tuple, np.ndarray))
            and cfg.get(key) is not None
        ):
            arr = np.asarray(val, dtype=float)
            base = np.asarray(cfg[key], dtype=float)
            if arr.shape == base.shape and np.isnan(arr).any():
                val = np.where(np.isnan(arr), base, arr).tolist()
        merged[key] = val
    return merged


def in_topology(system, name):
    """Is component ``name`` part of this system?  Returns instance or config.

    THE answer to "is component X in the topology?", which was re-derived
    four ways -- three in ``star.py`` and two in ``orbit.py``, each with a
    different holder chain (review 4.8.1).  They were not equivalent, and the
    disagreements were exactly where a partial construction lives:

    * ``Star.register_parameters``' local ``in_topology`` read ``system.config``
      OR ``config_manager.system_config`` as an ``elif``, so a system carrying
      both but whose ``config`` lacked the key never consulted the second.
    * ``Orbit._topology`` and ``Orbit.register_parameters``' inline check
      consulted ``config_manager.system_config`` not at all.
    * Only ``Star._galactic_imf`` (now ``_has_galacticmodel``) looked at
      ``active_components`` first, which
      is the sole holder that carries the BUILT instance.

    The chain here is the union, in the order of decreasing authority:

    1. ``system.active_components[name]`` -- the built instance, populated in
       ``System.__init__``, so it is available from stage 1 onward.
    2. ``getattr(system, name)`` -- the same instance under its attribute,
       which is what the mock systems in the test suite provide.
    3. the raw config block, from ``system.config`` then
       ``system.config_manager.system_config`` -- for a component whose
       instance does not exist yet or at all (a premature
       ``evolutionarymodel:`` block that no component backs still counts as
       topology, deliberately: see ``Star.register_parameters``).

    Returns the first hit, or ``None``.  Truthiness is the common use
    (``if in_topology(system, "sed")``), and the value is there for the
    caller that wants the instance.  **An empty config block is a real answer** -- ``sed: {}`` is
    a system WITH an SED -- so this returns the block itself and callers must
    test ``is not None``, not truthiness, when an empty block matters.  The
    two shipped callers that care (``_has_galacticmodel``,
    ``structure_consumers``) only need the boolean or read a key off it, so
    both are safe with either.

    A module function rather than only a ``System`` method because every
    caller is a component holding a ``system`` that may be a test double;
    ``System.in_topology`` delegates here so there is still exactly one
    implementation.
    """
    components = getattr(system, "active_components", None)
    if isinstance(components, dict) and name in components:
        return components[name]

    inst = getattr(system, name, None)
    if inst is not None:
        return inst

    for holder in (
        getattr(system, "config", None),
        getattr(
            getattr(system, "config_manager", None), "system_config", None
        ),
    ):
        if isinstance(holder, dict) and name in holder:
            return holder[name]
    return None


def resolve_star_ref(ref, star_names, where):
    """Star INDEX from a name, a ``star.<name>``/``star.<i>`` path, or an index.

    The one translator behind every user-facing "index or name" star
    reference: an instrument's or a band's ``star_ndx:``, an SED
    ``photType`` entry, a relation component's ``star:`` key.  It existed
    three times with three messages and, worse, was simply absent from the
    two schemas that advertised it -- ``rvinstrument`` and ``band`` both
    documented ``star_ndx`` as "Index or name" while every consumer called
    ``int()`` on it, so a name crashed with a raw ValueError (review 3.5.1).

    ``where`` names the offending config location in the error, since only
    the caller knows it ("band 'I' star_ndx", "photType", "mann 'B'").
    ``star_names`` may be empty, in which case only integers and digit
    strings resolve -- a caller running before the star instances are known
    still gets the historical behaviour rather than a spurious failure.
    """
    names = list(star_names or [])
    n = len(names)

    def _bad(reason):
        known = f" Known stars: {names}." if names else ""
        return ValueError(
            f"{where}: {reason}.{known}"
            + (f" Valid indices are 0..{n - 1}." if n else "")
        )

    # bool is an int in Python; `star_ndx: true` is a typo, not star 1.
    if isinstance(ref, bool):
        raise _bad(f"invalid star reference {ref!r}")
    if isinstance(ref, (int, np.integer)):
        idx = int(ref)
    elif isinstance(ref, str):
        # A path spelling ("star.B", "star.1") names the same element as the
        # bare one; only the last segment selects.
        key = ref.split(".")[-1]
        if key in names:
            idx = names.index(key)
        else:
            try:
                idx = int(key)
            except ValueError:
                raise _bad(f"unknown star '{ref}'") from None
    else:
        raise _bad(f"invalid star reference {ref!r}")

    if n and not 0 <= idx < n:
        raise _bad(f"star index {idx} is out of range")
    return idx


class Component(ABC):
    """
    Base class for all physical and instrumental components in the system.

    This framework utilizes a "Lazy DAG" (Directed Acyclic Graph) architecture to
    safely construct complex PyMC models without deadlocks. The orchestration
    happens in the following distinct lifecycle stages:

    Stage 1: load_data()           - Ingests CSVs and calculates data-driven parameter estimates.
    Stage 2: build_maps()          - Generates Numpy integer arrays linking children to parents.
    Stage 3: register_parameters() - Declares the component's mathematical manifest.
    Stage 4: [System-Level]        - The ConfigManager symbolically solves the universe.
    Stage 5: build_tensor_maps()   - Auto-converts Numpy maps to PyTensor variables.
    Stage 6: add_parameter()       - Materializes PyMC nodes safely, one at a time.
    Stage 7: build_likelihood()    - Defines observational Likelihoods and Potentials.
    """

    # Does this component's parameter space routinely carry posterior-
    # SUPPRESSED but physically plausible alternative solutions -- distinct
    # basins with near-zero T=1 occupancy that a referee will still ask
    # about?  Declared per component and read only in aggregate ("does any
    # active component say yes"), so the sampler layer can default hot-rung
    # retention (samplers._common.resolve_store_hot_chains) ON for the
    # topologies where the suppressed-mode search earns its trace size and
    # off for the ones where it does not.
    #
    # A flag here rather than a component-name test up in run.py for the
    # same reason `supports_gp` is one: the higher-level code is
    # component-agnostic by design, and a future component with degenerate
    # solutions must be able to opt in without anyone editing the sampler.
    expects_suppressed_modes = False

    # Which of this component's injected context deps (see `context_dep_names`)
    # carry ONE ENTRY PER ELEMENT of the parameter they feed.  Only consulted
    # when an expression supplies a subset of a vector's elements and its deps
    # must therefore be sliced (see `_element_expression`): a context node is an
    # arbitrary tensor the component built, so nothing outside the component can
    # prove its alignment, and guessing wrong pairs the wrong instances
    # silently.  Declaring one here is a promise, so declare only what is true:
    # `orbit`'s per-orbit group masses are aligned; a per-observation vector is
    # not.
    aligned_context_deps = frozenset()

    # Topic section this component owns in the modeling-draft prose
    # (outputs/prose.py).  None -- the default -- means it writes only into
    # the shared sections (data, noise, priors, ...).
    #
    # Declared here rather than inferred, for the same reason `label` is: the
    # prose vocabulary used to be a CLOSED astronomy list, so a component from
    # another field had nowhere of its own to stand and had to file its "what
    # we fitted" sentence under `data`.  A topic groups sentences by subject
    # ACROSS components (rvinstrument writes into orbits, transit into
    # planetary), so it cannot be derived from the component list -- but its
    # POSITION can be, and System registers topics in build-graph order so
    # dependency order becomes the editorial order.
    prose_topic = None

    # Human-readable heading for this component's block of the results table
    # (outputs/latex.py's \sidehead).  DECLARED here, rather than only being
    # assigned in ten component __init__s, so a generic consumer can read
    # `comp.label` without a getattr guard -- that guard was the tell that
    # the attribute was not part of the contract (review 4.2.3).  A component
    # that sets none gets its class name, filled in by __init__ below;
    # setting it as a CLASS attribute also works and is not overwritten.
    label = None

    @classmethod
    def normalize_config_block(cls, block):
        """Normalize this component's raw config block BEFORE ConfigManager.

        Called by ``System.__init__`` on every registered component's block,
        in place, while the ONLY thing that exists is the parsed YAML -- no
        ConfigManager, no component instances.  Default: do nothing.

        It exists for one reason, and the reason is the standing rule that
        internal syntax carries exactly ONE spelling: a user's
        ``comp.<Name>.param`` can only be folded into ``comp.<i>.param`` if
        the instance NAMES are known when ``standardize_param_names`` runs.
        A component that DERIVES a name rather than reading it from ``name:``
        -- Mann and Torres name each instance after the star it constrains --
        used to do so in its own ``__init__``, which runs AFTER ConfigManager
        was built.  So the fold could not happen and the name form survived
        forever (review 2d-1 / 3.14.15).

        Override this, not ``__init__``, for anything the KEY TRANSLATION
        depends on.  Keep it to config normalization: there is no
        ConfigManager to talk to and no data has been read.
        """
        return block

    def __init__(self, component_config, config_manager):
        """Standardized constructor for ALL components."""
        self.config = component_config
        self.config_manager = config_manager
        if type(self).label is None:
            self.label = type(self).__name__

        # Determine how many of this thing we are building
        self.n_elements = len(self.config)

        # Grab names for labeling PyMC nodes
        self.names = [c.get("name", f"{i}") for i, c in enumerate(self.config)]

        # Enforce unique names
        if len(set(self.names)) != len(self.names):
            raise ValueError(
                f"Duplicate names found in {self.__class__.__name__} configuration: {self.names}. "
                f"All component names must be unique."
            )

    @property
    @abstractmethod
    def prefix(self):
        """Naming prefix for the model (e.g., 'star', 'planet', 'inst')."""
        pass

    def log_tag(self, i=None):
        """The prefix of a log message from this component (docs/logging.md).

        ``[<component>]`` for a message about the component as a whole,
        ``[<component> <instance name>]`` for one about element ``i`` -- the
        name the user wrote in the config (or its index when unnamed), so a
        warning points at the block to edit.
        """
        if i is None:
            return f"[{self.prefix}]"
        return f"[{self.prefix} {self.names[int(i)]}]"

    def user_wrote_field(self, param_name, field):
        """Per element: did the USER write ``field`` for this parameter?

        Read from the params-file entries the ConfigManager forwarded
        (``user_params``), never from a resolved vector -- every parameter
        has bounds from defaults.yaml, so a resolved value says nothing about
        who asked for it (the same reasoning as
        ``Parameter._user_constraint_fields``, whose three spellings this
        checks: the 2-part broadcast, the index form and the instance-name
        form, since a user may write any of them and
        ``standardize_param_names`` may or may not have run).  READ-ONLY:
        a component must never write into ``user_params`` (CLAUDE.md).

        This is what lets a component derive a per-element default that
        goes through the manifest OPTIONS channel yet still yields to the
        params file: it leaves NaN on the elements that return True here
        (``layer_options``).  Compare ``Orbit._user_seeded_initval``, the
        same question asked of ``initval`` before this helper existed.
        """
        user = getattr(self.config_manager, "user_params", None) or {}
        wrote = np.zeros(self.n_elements, dtype=bool)
        if not user:
            return wrote

        def _has(key):
            entry = user_entry(user, key)
            return entry is not None and entry.get(field) is not None

        if _has(f"{self.prefix}.{param_name}"):
            wrote[:] = True
        for i in range(self.n_elements):
            if _has(f"{self.prefix}.{i}.{param_name}") or _has(
                f"{self.prefix}.{self.names[i]}.{param_name}"
            ):
                wrote[i] = True
        return wrote

    # The fields that state a posterior term or a support, exactly as
    # Parameter._user_constraint_fields defines them -- and deliberately NOT
    # `initval`, which is a start value and cannot move a posterior.  A star
    # whose params file carries only an initval for its radius has said where
    # the number is, not that anything should fit it.
    USER_CONSTRAINT_FIELDS = ("mu", "sigma", "lower", "upper")

    def user_constrained_elements(self, param):
        """Elements whose ``param`` the USER constrained in the params file.

        The user-prior half of a readership predicate: a parameter the user
        put a prior or a support on is READ, whatever the topology says.
        Written for ``Star.structure_consumers`` (review 3.8.1) and shared
        with ``Planet.radius_consumers`` (review 2.8.17), so the two cannot
        disagree about what counts as a user constraint.

        A ``mu``/``sigma`` is a term in the logp -- the user asserting a
        spectroscopic measurement -- so it makes the parameter read by
        definition, and the element has to stay free for it to apply to.
        Five shipped examples do exactly this (kelt17's 7454 +/- 75 K and
        [Fe/H] 0.21 +/- 0.08, hd80606, GaiaBH1, HIP1349, kelt4):
        deactivating those would DROP a real constraint and stop reporting a
        quantity the user measured, which is the opposite of the point.  It
        is also why readership cannot be answered from the component topology
        alone.

        ``lower``/``upper`` count too, and that is a deliberate widening
        rather than an oversight.  It is arguable that a bound on a quantity
        nothing reads restrains nothing -- but the user has stated an opinion
        about this parameter, and the cost of ignoring it is concrete:
        ``solve_api._bounds_diagnostics`` skips inactive elements, so a bound
        that excludes its own initval stopped being reported to the GUI at
        all (caught by
        ``test_solve_api.py::test_bounds_excluding_initval_yields_diagnostic``,
        which sets exactly ``star.0.teff: {initval: 6207, lower: 7000}``).
        Silently dropping a user's input is the failure mode this whole item
        is about; do not narrow this back.

        ``sigma: 0`` is the ONE exception, and it overrides the rest of the
        entry.  That is a pin, and the inactive role subsumes it exactly --
        the value is held, nothing is sampled, no prior applies -- so
        honoring it here would make review 3.8.1's fix a no-op on the very
        files it exists for (ob08092 and DC2018_128 pinned all six that way
        by hand).  Those entries become redundant, and ``build_pymc`` says so
        per element.

        Read from ``user_params`` (standardized to the index spelling at
        ConfigManager construction, i.e. before this runs) and never from the
        resolved vectors -- every parameter has bounds and many have a sigma
        from defaults.yaml, so a resolved value says nothing about who asked
        for it.  Most specific spelling wins, as everywhere else: the index
        and name forms are checked before the broadcast.  Any lookup fault
        degrades to "the user wrote nothing", which is the conservative
        direction here only in the sense that it matches the old behavior;
        it cannot happen for a well-formed params file.
        """

        def is_constrained(entry):
            sigma = entry.get("sigma")
            if isinstance(sigma, (int, float)) and float(sigma) == 0.0:
                return False  # an explicit pin, which inactive subsumes
            return any(f in entry for f in self.USER_CONSTRAINT_FIELDS)

        return self.user_entry_elements(param, is_constrained)

    def user_entry_elements(self, param, predicate):
        """Elements whose most specific params-file entry satisfies
        ``predicate``.

        The one lookup behind ``user_constrained_elements`` and
        ``Star.user_pinned_stars``, so the two cannot disagree about which entry
        they are reading.  Most specific spelling wins, as everywhere else,
        which is why this stops at the first hit rather than unioning the
        three (contrast ``Parameter._user_constraint_fields``, whose union is
        a warning heuristic and does not have to adjudicate).
        """
        params = getattr(self.config_manager, "user_params", None) or {}
        if not params:
            return []
        out = []
        for i in range(self.n_elements):
            keys = [f"{self.prefix}.{i}.{param}"]
            if i < len(self.names):
                keys.append(f"{self.prefix}.{self.names[i]}.{param}")
            keys.append(f"{self.prefix}.{param}")
            for key in keys:
                entry = user_entry(params, key)
                if entry is None:
                    continue
                if predicate(entry):
                    out.append(i)
                break  # most specific spelling wins
        return out

    def direct_angle_requests(self, angle):
        """``(flag, per-element request)`` for an angle with direction latents.

        The user's override of the automatic coordinate choice in
        ``exozippy.angles``: ``fit<angle>: true`` on an instance's block
        samples the angle directly, ``false`` keeps its latents, absent lets
        the code decide.  One boolean, tri-state at the config layer exactly
        as ``fitvcve`` is (components.md, "Config flag vocabulary": a
        coordinate choice is ``fit<coord>``).  Read here, once, from the
        per-instance config blocks; a component whose elements are not one
        per block overrides this.  A non-boolean value raises.
        """
        flag = f"fit{angle}"
        requests = []
        for i, block in enumerate(self.config):
            value = (block or {}).get(flag)
            if value is not None and not isinstance(value, bool):
                raise ValueError(
                    f"[{self.prefix}.{self.names[i]}] '{flag}' must be true "
                    f"or false (absent lets the code choose); got {value!r}."
                )
            requests.append(value)
        return flag, requests

    def direct_angle_halfwidth(self, angle):
        """Per element: the half-width (rad) of a DIRECT angle's window.

        A full turn by default (pi), so the only seam is opposite the start.
        A component whose angle is exactly degenerate with angle + pi on some
        elements returns pi/2 there (``Orbit``: an ascending node no radial
        datum identifies), so the window holds one label.
        """
        return np.full(self.n_elements, np.pi)

    @classmethod
    def config_schema(cls):
        """Describe component-LEVEL config keys that are not parameters.

        These are the keys a user may set on a component's YAML block that
        are not sampled/derived parameters: data-file references, references
        to other components (bands, orbits, star indices), and free-form
        options. They are consumed by the introspection layer (see
        ``exozippy.introspect``) to drive documentation and a GUI without
        building a System.

        Returns a JSON-serializable list of dicts, each with keys:
          key      : the YAML key name
          kind     : "datafile" | "ref" | "option"
          refers_to: on an "option" whose value also names instances (a
                     boolean or a list of star names), the component
                     yaml_keys those are; the GUI's rename and delete
                     rewrite them as they do a "ref"
          accepts  : for "ref", the list of component yaml_keys it may point
                     at; for "datafile", a glob pattern (string); for
                     "option", a list of allowed values or None (free-form)
          required : bool, whether the key must be present
          doc      : human-readable description

        The base implementation returns an empty schema; components with
        such keys override this.
        """
        return []

    @classmethod
    def validate_config_keys(cls, yaml_key, block):
        """Raise for a key in this component's config block it does not read.

        The vocabulary is ``config_schema()`` plus ``name``.  An unknown key
        is a typo or a setting in the wrong file, and ignoring it would fit
        something other than what the user wrote with no message (CLAUDE.md,
        no fallbacks; docs/logging.md, "User input is never silently
        ignored") -- a ``zero_point: {mu: 0, sigma: 0.05}`` in a
        ``mulensinstrument`` block left f_source untied from the SED for a
        whole fit.  The message names the key and the instance, and suggests
        the right spelling where there is an obvious one: a parameter of this
        component (which belongs in the params file), or a near-miss of a
        known key.  Case is never folded: a case variant is reported as
        unknown, with the right spelling suggested.

        Called by ``System.__init__`` after the component is constructed, so
        a component's own, more specific refusal of a RETIRED key (e.g.
        ``Instrument``'s ``exptime``) is raised first.
        """
        import difflib

        if isinstance(block, dict):
            block = [block]
        if not isinstance(block, list):
            return
        known = {e["key"] for e in (cls.config_schema() or [])} | {"name"}
        params = cls._parameter_names_for_suggestion(yaml_key)
        squashed = {p.replace("_", ""): p for p in params}
        for i, entry in enumerate(block):
            if not isinstance(entry, dict):
                continue
            unknown = [k for k in entry if k not in known]
            if not unknown:
                continue
            label = entry.get("name", i)
            hints = []
            for key in unknown:
                skey = str(key)
                param = (
                    skey
                    if skey in params
                    else squashed.get(skey.replace("_", ""))
                )
                if param is not None:
                    hints.append(
                        f"'{skey}': {param} is a PARAMETER of {yaml_key}, "
                        f"set in the params file, not the config -- e.g. "
                        f"`{yaml_key}.{label}.{param}: {{mu: ..., sigma: "
                        f"...}}` for a prior, or `{{initval: ...}}` for a "
                        f"start."
                    )
                    continue
                close = difflib.get_close_matches(
                    skey, sorted(known), n=1, cutoff=0.75
                )
                if close:
                    hints.append(f"'{skey}': did you mean '{close[0]}'?")
            msg = (
                f"[{yaml_key} {label}] unknown config key(s) "
                f"{', '.join(repr(str(k)) for k in sorted(map(str, unknown)))}"
                f": {yaml_key} does not read them, so they would be "
                f"silently ignored."
            )
            if hints:
                msg += "\n" + bullets(hints)
            msg += (
                f"\nRemove or correct them.  Config keys {yaml_key} reads: "
                f"{', '.join(sorted(known))}."
            )
            raise ValueError(wrap_message(msg))

    @classmethod
    def _parameter_names_for_suggestion(cls, yaml_key):
        """The parameter names in this component's defaults.yaml block, for
        `validate_config_keys`'s "this belongs in the params file" hint."""
        from exozippy.introspect import _merged_param_block

        return set(_merged_param_block(cls, yaml_key))

    @classmethod
    def shared_parameter_names(cls):
        """Names of root-level parameters this component may register.

        Most parameters are declared in the component's own ``defaults.yaml``
        block and need no announcement.  A few live at the root level of
        ``components/defaults.yaml`` because several components share the
        blueprint (Instrument's optional GP hyperparameters are the current
        case), and a component's own block then overrides only what differs.
        Static consumers -- ``introspect``, and through it the GUI -- cannot
        infer those from the component's block alone, so this classmethod
        names them.

        The base implementation returns an empty list; mirrors
        ``config_schema()`` and ``get_utilities()``.
        """
        return []

    @classmethod
    def get_utilities(cls):
        """Declare the user-facing utility programs this component surfaces.

        A "utility" is a helper CLI that logically belongs to this component
        (downloading light curves, building an SED file, converting an
        external fit to a params file, ...). Returns a list of
        ``exozippy.utilities.registry.UtilitySpec``; the introspection layer
        (and a GUI) discover them generically, so no component names are ever
        hardcoded outside component-owned code.

        The base implementation returns an empty list; components with
        utilities override this. Mirrors ``config_schema()``.
        """
        return []

    def load_data(self, system):
        """
        Stage 1: Data Ingestion.
        Override this to load CSV files and push data-driven parameter guesses (like RV offsets)
        to the ConfigManager.
        """
        pass

    def build_maps(self):
        """
        Stage 2: Logical Mapping.
        Override this to define Numpy integer arrays (ending in '_map') that establish
        vectorized relationships between this component and its parents.
        """
        pass

    @abstractmethod
    def register_parameters(self, system):
        """
        Stage 3: The Blueprint.
        Define `self.manifest` (a dictionary) mapping parameter names to their physics
        dependencies, and push those symbols to the ConfigManager.
        """
        pass

    def revise_after_starts(self, system):
        """After stage 4: revise the topology once the starts are known.

        A few decisions depend on a START VALUE that exists only after the
        relaxation engine has run -- the SED cannot know whether a star's
        data-derived temperature lies inside its bolometric-correction grid
        until the engine has solved it (review 2.9.15).  Such a component
        overrides this to make the decision, record it on itself, and return
        one ``(message, param_paths)`` pair per revision.  ``System.prepare``
        then runs stage 3 and stage 4 ONCE more for every component, so
        every reader of the decision (manifests, masks, hints) sees it, and
        reports each revision loudly and as a solve diagnostic.

        Called exactly once per ``prepare()``; a component that revised must
        return ``[]`` if asked again.  The default revises nothing.
        """
        return []

    def reread_after_starts(self, system):
        """After stage 4: redo an estimate that read a start too early.

        A data-derived estimate that needs a START (MulensInstrument's flux
        bootstrap needs the event geometry) runs at stage 1 on
        ``ConfigManager.probe_start``, which sees only the hints pushed so
        far; a stage-3 hint can still move the start.  Such a component
        overrides this to compare what it read with
        ``ConfigManager.solved_start``, recompute the estimate at the solved
        start where they differ, and return one ``(message, param_paths)``
        per recomputation.  ``System.prepare`` then runs stages 3 and 4 once
        more (shared with ``revise_after_starts``), logs each message at
        INFO and records it as a solve diagnostic -- and asks AGAIN: a
        component that still finds its reading moved raises there, because
        its estimate and the start depend on each other.  It must return
        ``[]`` when what it read agrees with the solved start.  The default
        reads nothing.
        """
        return []

    def epochs_constraining(self, system, orbit):
        """Stage 3: the observation epochs this component's data put on an
        orbit, and how much each tells about its conjunction time.

        Returns ``{orbit element index: [(times, information, kind), ...]}``
        -- one triple per dataset: times in the orbit's time system (BJD_TDB
        days), each epoch's Fisher information on the orbit's conjunction
        time, ``(d model / d tc)^2 / sigma^2`` in 1/day^2, and what that
        information is about (``Orbit.TIMING_KINDS``): ``"conjunction"`` for
        an eclipse, which times the conjunction itself, ``"phase"`` for a
        Keplerian curve, which on an eccentric orbit reaches the
        conjunction only through e cos(omega).  Being one unit for
        every observable is the point: a transit, an RV and an astrometric
        epoch are weighed against each other directly, so a long RV
        baseline can outweigh a short cluster of transits when it carries
        more information, and an eclipse needs no rank to beat a smooth
        curve.  An orbit no dataset of this component constrains is simply
        absent.

        The consumer is ``Orbit``'s sampled-epoch choice (``orbit.md``, "tc
        is SAMPLED near the data"): the information-weighted mean epoch is
        where ``tc`` and the period decorrelate.  It runs before the
        relaxation engine, so the information comes from the data and the
        stage-3 seeds alone (``orbit.timing_seed``, set just before this is
        called; the estimators are in ``components/orbit/timing.py``), and
        it only has to be right to within a factor of a few.  Which orbit a
        dataset constrains is read from the same membership maps
        ``orbit.amplitude_constrained_orbits`` uses.  The default -- a
        component with no time-stamped data on any orbit -- returns ``{}``.
        """
        return {}

    def epoch_offset_data(self, system):
        """Stage 3: the observations whose model reads the planets'
        per-epoch transit offsets (``planet`` ``ttv``/``tiv``/``tdeltav``,
        review 8.5.1; ``components/planet/ttv.md``).

        Returns ``[(times, half_exposure_days), ...]``, one pair per
        dataset: its times in BJD_TDB days, as its model evaluates them, and
        half its exposure time (0 for an instantaneous one).  The planet asks
        every component at ITS stage 3 which epochs carry in-transit data:
        only those get a parameter.  The answer must come from stage-1 state
        (the data are read by then).  A component that declares data here
        must apply the offsets in its model (``Planet.epoch_offset_lookups``
        is the structural map; the transit light curve is the one consumer,
        ``Transit._epoch_offsets``) -- RVs are deliberately NOT shifted
        (JDE 2026-12-04).  The default -- data no offset applies to --
        returns ``[]``.
        """
        return []

    def write_reports(self, system, prefix):
        """Wrap-up: write this component's OWN result files, beside the
        main table and ``<prefix>_results.csv``, once
        ``System.distribute_posterior`` has given every Parameter its draws.

        For results that do not belong in the one-row-per-element parameter
        table -- the planet's per-epoch transit offsets are one row per
        observed EPOCH, with the transit time each implies
        (``<prefix>_epochs.csv``/``.tex``, ``components/planet/ttv.md``).
        ``prefix`` is the run's output prefix (a ``Path``).  Called from
        ``outputs.report_pipeline.build_mode_reports`` for every active
        component; a failure there is caught, logged and named, like the
        other reports the pipeline writes after the trace is saved.  The
        default writes nothing.
        """
        return None

    def sed_flux_bands(self, system):
        """The ``band:`` blocks whose SED-predicted flux this component reads.

        Returns a set of band NAMES (as the band blocks spell them).  A band
        is named here when some likelihood term or derived quantity of this
        component reads the SED's predicted magnitude or flux IN THAT BAND
        (a microlensing zeropoint tie, a transit dilution, a photocenter flux
        fraction) -- not when the band is used only for its filter identity
        or its limb darkening.

        The SED asks every component at its stage 1 (``SED.load_data``),
        before any other component's stage 1 may have run, so an override
        must answer from what exists at CONSTRUCTION: its raw config, its
        ``__init__`` bookkeeping and the params file (``user_wrote_field``,
        ``config_manager.links``) -- never a stage-2 map.  The answer decides
        which band filters must have a bolometric-correction column: a read
        band without one is synthesized from the full-resolution spectra
        (``components/sed/sed.md``, "Which band filters need a BC column"),
        an unread one is simply left out of the grid.  Over-declaring costs a
        synthesis; under-declaring would drop a constraint, so an override
        that cannot tell answers conservatively.  The default reads nothing.
        """
        return set()

    def sed_flux_sources(self, system):
        """The SED flux sources this component provides: a list of
        ``SEDFluxSource``, default empty.

        A flux source is something the SED evaluates the way it evaluates a
        star -- an SED row may name it in its photType, and its predicted
        magnitudes come out of the same bolometric-correction evaluation as
        the stars' -- without being a Star (the red clump's centroid,
        ``components/redclump``).  The SED asks every component at ITS
        stage 1 (``SED.load_data``), so the answer must come from
        construction-time state: raw config and ``__init__`` bookkeeping.
        The paths are read lazily, at stage 3 (bounds) and stage 6 (nodes).
        """
        return []

    def sed_flux_filters(self, system):
        """FILTER labels (any alias-table spelling) whose bolometric
        correction this component reads directly from the SED's grid
        (``SED.bc_node``), default empty.  Asked at the SED's stage 1, like
        ``sed_flux_bands``, and for the same reason: the grid is built there,
        and a filter nobody declared has no column in it.  A label must
        have a published column (no synthesis, which is for band filters)."""
        return set()

    def initial_logmass(self, system):
        """Stage 7: the BIRTH mass of each star whose mass loss this
        component models, ``{star index: log10(M_ini / solMass) tensor}``.

        ``star.logmass`` is the mass a star has NOW -- every consumer (an RV
        semi-amplitude, a transit density, a lens mass) wants that one. A
        mass FUNCTION is a density in the mass at birth, so the component
        applying one (galacticmodel's IMF) evaluates it at the initial mass
        wherever a component supplies one here. A component that does must
        also add the Jacobian ``log |d log M_ini / d log M|`` of that change
        of coordinate itself, so the prior is a density in the initial mass
        whether or not anything applies a mass function. Callable any time
        after stage 6 (every Parameter exists by then), in any component
        order. The evolutionary model is the one implementation
        (``components/evolutionarymodel/evolutionarymodel.md``); the default
        models no mass loss and returns ``{}``.
        """
        return {}

    def selected_sources(self, system):
        """From stage 3 on (an implementation answers from its stage-2
        maps): the indices of the stars this component OBSERVED through a
        flux-limited selection (a survey's source stars), as a list.  The
        galactic prior asks at stage 7, the red clump's source-extinction
        tie at stage 3.  A population prior that models the selection (galacticmodel's
        genulens port weights a source by its main-sequence count and the
        survey's detection fraction, as genulens does) applies it to these
        stars only; every other star is a field object.  The default
        selects nothing; the microlensing event returns its source."""
        return []

    def unresolved_binary_lenses(self, system):
        """Stage 7: ``{lens star index: source star index}`` for each star
        this component treats as ONE lens whose mass may be an unresolved
        binary's (a single-lens microlensing event).  A population prior
        that models binaries (galacticmodel's genulens port, ``binaries:
        true``: genulens's BINARY 1) replaces that star's luminous mass
        function by the effective lens mass a binary system presents at
        the event's Einstein-radius scale.  The default names none."""
        return {}

    def prepare_likelihood(self, model, system):
        """Stage 6b, called by ``System.build_model`` for every component
        after stage 6 (every parameter exists) and before stage 7 (no
        likelihood yet): a choice that needs the model AT THE START but
        shapes the likelihood graph is made here, so it costs no rebuild
        (the Instrument base chooses its automatic ``ninterp`` here,
        components/instrument.md).  Nothing by default."""

    def checks_at_point(self):
        """Whether ``check_at_point`` has anything to check (so a caller can
        skip finding a point for it).  False by default."""
        return False

    def check_at_point(self, model, system, point, where):
        """Re-check a build-time choice at ``point`` (raw, keyed like
        ``System.get_raw_start``); ``where`` is "polished" (after the seed
        polish, before sampling) or "median" (the posterior median, at
        wrap-up).  Returns True when the model must be rebuilt to honor a
        revised choice (only ever after the polish).  Nothing by default."""
        return False

    def build_choices(self):
        """The data-dependent build choices this component settled (a dict,
        JSON-serializable), stamped on the trace so a reuse rebuilds the
        model that was sampled (``trace_meta.BUILD_CHOICES_ATTR``).  None
        by default."""
        return {}

    def restore_build_choices(self, choices):
        """Apply ``build_choices`` read back from a trace, before the build.
        Nothing by default."""

    # Attribute names holding something that BELONGS TO ONE BUILD: a
    # pytensor node the component stashed, or a function compiled against
    # one.  ``System.build_model`` clears every one of them before stage 5,
    # so a second build on a live System cannot be handed the first model's
    # graph (reviews 1.5.2, 3.14.12).  Declare the name here rather than
    # writing another ad-hoc reset: a stage-6 cache (the SED's predicted
    # apparent magnitudes, read while parameters are still being
    # materialized) cannot be cleared at the top of stage 7, which is where
    # the first round of these resets landed.
    per_build_caches = ()

    def reset_build_caches(self):
        """Drop this component's per-build node caches.  See ``per_build_caches``."""
        for name in self.per_build_caches:
            setattr(self, name, None)

    def build_tensor_maps(self):
        """
        Stage 5: Automatic PyTensor Conversion.
        Scans the component's attributes. Any numpy array ending in '_map'
        is automatically converted to a PyTensor variable ending in '_map_tensor'.
        """
        for attr_name in list(self.__dict__.keys()):
            if attr_name.endswith("_map"):
                logical_array = getattr(self, attr_name)
                # Only convert if it's actually an array/list (safeguard)
                if isinstance(logical_array, (np.ndarray, list)):
                    tensor_name = attr_name + "_tensor"
                    tensor_var = pt.as_tensor_variable(logical_array).astype(
                        "int32"
                    )
                    setattr(self, tensor_name, tensor_var)

    def finalize_reported(self, model, system, context_nodes=None):
        """Wire and apply this component's REPORTED elements.

        The second phase of the two-phase build, called by
        ``System.build_model`` after stage 7 for every component, inside the
        model context.  Every parameter exists by now, so the dependency of a
        reported expression resolves to an already-built node instead of
        recursing back into the parameter being built (see add_parameter).

        Returns the number of parameters finalized; zero -- and no work at all
        -- for a component with no reported elements, which is every component
        that does not flip a parameterization.
        """
        pending = getattr(self, "_pending_reported", None)
        if not pending:
            return 0

        context_nodes = context_nodes or {}
        finalized = 0
        for param_name, items in list(pending.items()):
            param = getattr(self, param_name, None)
            if not isinstance(param, Parameter):
                continue
            specs = [
                self._element_expression(
                    model, system, context_nodes, entry, sel, where
                )
                for (entry, sel, where) in items
            ]
            param.finalize_deferred(specs)
            finalized += 1
        self._pending_reported = {}
        return finalized

    @staticmethod
    def _has_built_parameter(comp, name):
        """Has ``comp`` already materialized ``name`` as a Parameter?

        The one predicate for "this node exists, do not build it again".  It
        must test the TYPE, not merely the attribute's presence: a component
        class attribute or method sharing a manifest parameter's name would
        otherwise be mistaken for the built node and either crash on
        ``.value`` or wire the wrong thing into the graph (review 2.2.2).
        Three of the four call sites already tested the type; the
        external-dependency one asked ``hasattr`` alone.  There are no
        collisions in the tree today -- which is exactly why the odd one out
        never showed.
        """
        return isinstance(getattr(comp, name, None), Parameter)

    @staticmethod
    def _parameter_is_current(comp, name, model):
        """Is ``comp.name`` a Parameter built for **this** ``model``?

        The build-time predicate, and the one every "do not build it again"
        site asks.  ``_has_built_parameter`` answers the narrower question
        "is there a Parameter here at all", which was the whole predicate
        until review 3.14.12: a component persists on the System, so a SECOND
        ``system.build_model()`` found every parameter still holding the FIRST
        model's node and handed it straight back -- the second model then
        contained the first model's random variables and its logp compile
        raised "Random variables detected in the logp graph".  The guard that
        makes a recursive dependency resolve once per build was also the thing
        that made a rebuild impossible.

        The stamp is a weakref, so a discarded model is not kept alive by the
        component that outlived it.

        Absent provenance counts as CURRENT, deliberately: a component that
        never went through ``add_parameter`` (a test double, or a Parameter
        set by hand) has no stamp registry and no name in it, and the only
        behaviour that may change here is the rebuild one.  A stamp naming a
        DIFFERENT model is the sole stale verdict.
        """
        if not Component._has_built_parameter(comp, name):
            return False
        stamps = getattr(comp, "_built_for_model", None)
        if not stamps:
            return True
        ref = stamps.get(name)
        if ref is None:
            return True
        return ref() is model

    def declared_star_names(self):
        """Star instance names from the raw system config, or ``[]``.

        Read from ``config_manager.system_config`` rather than from
        ``system.star``, so a NAME resolves at construction and at stage 1 --
        before the Star component exists.  Empty when the config manager has
        no system config (a test stub), which ``resolve_star_ref`` treats as
        "indices only".
        """
        cfg = getattr(self.config_manager, "system_config", None) or {}
        entries = cfg.get("star")
        if not isinstance(entries, list):
            return []
        return [
            str(e.get("name", i))
            for i, e in enumerate(entries)
            if isinstance(e, dict)
        ]

    def resolve_star_ndx(self, ref, where, default=0):
        """This component's ``star_ndx``-style reference as a star index.

        ``None`` (the key absent) takes ``default``; anything else goes
        through :func:`resolve_star_ref`, so the name form the schemas
        advertise actually works.
        """
        if ref is None:
            return int(default)
        return resolve_star_ref(ref, self.declared_star_names(), where)

    def add_parameter(self, model, param_name, system, context_nodes=None):
        context_nodes = context_nodes or {}
        # Reported selections park here until finalize_reported; keyed
        # per parameter name, so a second build_model on one System starts clean
        # (the GUI builds more than once).
        if not hasattr(self, "_pending_reported"):
            self._pending_reported = {}

        # 0. Prevent double-building nodes -- within THIS build.  A node
        # stamped for an earlier model is stale and must be rebuilt; see
        # _parameter_is_current (review 3.14.12).
        if self._parameter_is_current(self, param_name, model):
            return getattr(self, param_name).value

        if not hasattr(self, "manifest"):
            raise ValueError(
                f"[{self.prefix}] has no manifest. Did register_parameters run?"
            )
        if param_name not in self.manifest:
            raise KeyError(
                f"[{self.prefix}] System requested '{param_name}', but it is not in the manifest."
            )

        # manifest.py is the single interpreter of the manifest vocabulary --
        # the same one graph.determine_pymc_build_order (the build order) and
        # System.derived_params read, so the build order can never disagree
        # with what gets built.  `entry.options` is already a copy, so the
        # pops below cannot mutate the live manifest.
        entry = interpret_manifest_entry(self.manifest[param_name])
        options = dict(entry.options)

        # Manifest entries may override the shape for parameters that are not
        # one-per-element (e.g. one (s, alpha) per lens companion), and the
        # per-element names used for user-param resolution and display labels
        # (e.g. per-source lens params named after the source stars).
        shape = tuple(options.pop("shape", None) or (self.n_elements,))
        names = options.pop("names", None) or getattr(self, "names", None)

        # Component-computed per-element defaults ("overrides") are layered in
        # BELOW the user's params file, unlike the remaining manifest options,
        # which are merged over the resolved config and so win outright.  Use
        # this whenever a component derives a value from its own configuration
        # or data but the user must still be able to override it (see
        # Instrument._register_gp, which pins the GP hyperparameters of files
        # that did not request a GP).  Per-element arrays may carry NaN for
        # "leave this element alone".
        overrides = options.pop("overrides", None)

        # 1. Grab configuration properties agnostically
        cfg = self.config_manager.resolve(
            self.prefix,
            param_name,
            shape=shape,
            names=names,
            internal_overrides=overrides,
        )

        expressions_dict = cfg.pop("expressions", {})
        where = f"{self.prefix}.{param_name}"
        n_elements = int(np.prod(shape)) if shape else 1
        selections = entry.expression_configs(
            expressions_dict, n_elements=n_elements, where=where
        )
        expression = None
        element_expressions = None

        # --- AGNOSTIC CONDITIONAL WIRE-UP ---
        # Only parse dependencies if an expression block actively exists for
        # this parameter role.  One selection covering every element is the
        # historical whole-vector case and keeps its own path; several
        # selections (or one covering a subset) mean the instances chose
        # different parameterizations, and each gets its own closure.
        if selections:
            options.pop("deps", None)
            uniform = (
                len(selections) == 1
                and selections[0].mask is None
                and not selections[0].output_only
            )
            built = []
            for sel in selections:
                if sel.output_only:
                    # REPORTED elements defer their WHOLE wiring, not
                    # just the patch.  Resolving their dependencies here would
                    # recurse: the dep is a parameter that, on other elements,
                    # is derived from this one, and this parameter is not yet
                    # bound on the component (`setattr` happens below), so
                    # add_parameter's already-built guard could not stop it.
                    # Only the MASK is needed now, so build_pymc can mark the
                    # role and hold back the Deterministic; the expression is
                    # wired in finalize_reported, once every parameter exists.
                    built.append(
                        ElementExpression(
                            mask=sel.mask, expr=None, output_only=True
                        )
                    )
                    self._pending_reported.setdefault(param_name, []).append(
                        (entry, sel, where)
                    )
                    continue
                built.append(
                    self._element_expression(
                        model, system, context_nodes, entry, sel, where
                    )
                )
            if uniform:
                expression = built[0].expr
            else:
                element_expressions = built

        # 2b. Wire up user-defined parameter links (initval/mu/lower/upper
        # expressions from the params file referencing other parameters).
        element_links = self._wire_user_links(
            model, param_name, system, cfg, expression
        )

        # 3. Create Parameter Node
        full_params = layer_options(cfg, options)
        param_obj = Parameter(
            label=f"{self.prefix}.{param_name}",
            names=names,
            expression=expression,
            element_expressions=element_expressions,
            element_links=element_links,
            user_params=self.config_manager.user_params,
            source_file=getattr(self.config_manager, "param_file", None),
            # Bound method: (component, param, element=i) -> "user" | "data" |
            # "solved" | "default".  build_pymc quotes it when it refuses an
            # out-of-bounds start, so the message blames the right input.
            initval_source=getattr(
                self.config_manager, "initval_source", None
            ),
            **full_params,
        )

        setattr(self, param_name, param_obj)
        # Stamp which model this node belongs to, so the guard above can tell
        # "already built in this build" from "left over from the last one".
        if model is not None:
            if not hasattr(self, "_built_for_model"):
                self._built_for_model = {}
            self._built_for_model[param_name] = weakref.ref(model)
        self._wire_periodic_sibling(model, param_obj, param_name, system)
        node = param_obj.build_pymc()
        self._inherit_inactivity(param_obj, entry, selections, n_elements)
        return node

    def _wire_periodic_sibling(self, model, param_obj, param_name, system):
        """Give a `periodic: {param: ...}` parameter its period's node.

        Only where something is stated about the parameter: its period is
        then part of what that prior or bound means.
        """
        sibling = (param_obj.periodic or {}).get("param")
        links = param_obj.element_links or {}
        stated = (
            any(
                v is not None and np.any(np.isfinite(np.asarray(v, float)))
                for v in (param_obj.sigma, param_obj.lower, param_obj.upper)
            )
            or "mu" in links
        )
        if sibling is None or not stated:
            return
        if not self._parameter_is_current(self, sibling, model):
            self.add_parameter(model, sibling, system)
        param_obj.periodic_node = getattr(self, sibling).value

    def _inherit_inactivity(self, param_obj, entry, selections, n_elements):
        """A derived element built from an INACTIVE local dependency is
        inactive too: a function of a bookkeeping value is a bookkeeping
        value, not a result.

        The structural inactive tier holds an element nothing reads at a
        bookkeeping pin (``star.radius`` on a lens nobody photometers), and
        the reporting layer suppresses it -- but ``star.logg``, ``density``,
        ``luminosity`` and ``fbol`` kept computing from that pin and
        reaching every table as if measured (a 0.11 Msun lens at logg 3.48
        and one solar luminosity, examples/KMT-2021-BLG-1122L).  The manifest
        cannot say it: a derived element is never masked out (the mask
        means "not built", and the value is still needed by whatever reads
        it), so the role is inherited HERE, after the build, by clearing
        ``is_active`` on the elements whose dependency element is inactive.
        The Deterministic is built as before; only the reports change.

        Inheritance runs only through dependencies whose alignment is
        provable the way ``_element_expression``'s slicing requires: a bare
        LOCAL parameter name with the same element count.  A
        cross-component path, a mapped dependency and a context node are
        skipped -- "entry i belongs to element i" is not known there, and
        guessing would hide live rows.  Dependencies are built before their
        dependents (``graph.py``), so a chain (radius -> luminosity -> fbol)
        inherits level by level.
        """
        if not selections or not param_obj._built_roles():
            return
        active = np.array(param_obj.is_active, dtype=bool).reshape(-1)
        if active.size != n_elements:
            return
        every = np.ones(n_elements, dtype=bool)
        inherited = []
        for sel in selections:
            if sel.output_only:
                continue
            covered = (
                every
                if sel.mask is None
                else np.asarray(sel.mask, dtype=bool).reshape(-1)
            )
            for d in entry.dep_names(sel.config):
                if "." in d or "[" in d:
                    continue  # cross-component or mapped: not provably aligned
                dep = getattr(self, d, None)
                if not isinstance(dep, Parameter) or not dep._built_roles():
                    continue
                dep_active = np.array(dep.is_active, dtype=bool).reshape(-1)
                if dep_active.size != n_elements:
                    continue
                off = covered & ~dep_active & active
                if off.any():
                    active &= ~off
                    inherited.append((d, np.nonzero(off)[0].tolist()))
        if inherited:
            param_obj.is_active = active
            logger.debug(
                "%s: element(s) inactive because a dependency is: %s",
                param_obj.label,
                "; ".join(f"{d} -> {idx}" for d, idx in inherited),
            )

    def _element_expression(
        self, model, system, context_nodes, entry, sel, where
    ):
        """Wire ONE ``expressions:`` block into an :class:`ElementExpression`.

        The whole-vector case (``sel.mask is None``, or a mask covering every
        element) builds exactly the closure this method's predecessor built:
        ``lambda: func(*dep_nodes)`` over the full dependency vectors.

        A mask covering a SUBSET slices the dependencies down to those elements
        first, so the instances that did not choose this parameterization never
        enter the expression at all.  That is not an optimization: their values
        are bookkeeping pins that the other parameterization's physics makes no
        promise about, and an expression evaluated there can legitimately be
        NaN (sqrt of a negative eccentricity).  Keeping them out is the only way
        the mixed vector's gradient is guaranteed clean, since a NaN sitting in
        a discarded slot still reaches the input's gradient as 0*NaN.

        Slicing is only safe where the dependency is element-ALIGNED, so an
        unproven alignment raises rather than guessing -- see
        ``_resolve_dep_node``.  Whether the sliced expression really equals the
        full one on those elements (i.e. whether the physics is elementwise at
        all) is verified numerically at the start point, once the model exists:
        ``System.verify_element_slices``.
        """
        func_name = sel.config.get("func_name")
        if func_name not in PHYSICS_REGISTRY:
            raise NotImplementedError(
                f"[{where}] Function '{func_name}' not in PHYSICS_REGISTRY."
            )
        func = PHYSICS_REGISTRY[func_name]

        n_elements = np.size(sel.mask) if sel.mask is not None else None
        deps = [
            self._resolve_dep_node(
                model, system, context_nodes, d, where, n_elements
            )
            for d in entry.dep_names(sel.config)
        ]
        nodes = [node for _d, node, _aligned in deps]
        own_refs = [n for n in nodes if isinstance(n, OwnPrePatchRef)]

        def full_expr(nodes=nodes, prepatch=None):
            resolved = [
                prepatch[pt.as_tensor_variable(n.idx.astype("int32"))]
                if isinstance(n, OwnPrePatchRef)
                else n
                for n in nodes
            ]
            return func(*resolved)

        if own_refs:
            full_expr._own_ref_idx = np.concatenate([r.idx for r in own_refs])

        if sel.mask is None or bool(np.all(sel.mask)):
            return ElementExpression(
                mask=True if sel.mask is None else sel.mask,
                expr=full_expr,
                output_only=sel.output_only,
            )

        idx = np.nonzero(sel.mask)[0]
        sliced = []
        for d, node, aligned in deps:
            if isinstance(node, OwnPrePatchRef):
                # The sentinel's map has one entry per element of THIS
                # parameter (enforced below via `aligned`); slice the
                # INDEX ARRAY to the selected elements -- the tensor it
                # points into does not exist yet.
                if not aligned:
                    raise ValueError(
                        f"[{where}] same-parameter dep '{d}' must carry "
                        f"an index map with one entry per element of "
                        f"this parameter."
                    )
                sliced.append(OwnPrePatchRef(node.idx[idx]))
                continue
            if getattr(node, "ndim", 0) == 0:
                sliced.append(node)  # a scalar applies to every element
                continue
            if not aligned:
                raise ValueError(
                    f"[{where}] the expression '{func_name}' supplies only "
                    f"element(s) {idx.tolist()} of this parameter, so its "
                    f"dependencies are sliced to those elements -- but "
                    f"dependency '{d}' cannot be PROVEN to be element-aligned, "
                    f"and slicing a vector that is indexed by something else "
                    f"pairs the wrong instances silently (a different star's "
                    f"mass into this orbit's Kepler relation). Fix: give the "
                    f"dep an explicit index map ('{d}[<map_name>]', built in "
                    f"build_maps with one entry per element of this "
                    f"parameter), or -- for a dep injected as a context node "
                    f"-- name it in the component's 'aligned_context_deps' to "
                    f"declare that it already has one entry per element."
                )
            sliced.append(node[pt.as_tensor_variable(idx.astype("int32"))])

        own_sliced = [s for s in sliced if isinstance(s, OwnPrePatchRef)]

        def sliced_expr(sliced=sliced, prepatch=None):
            resolved = [
                prepatch[pt.as_tensor_variable(s.idx.astype("int32"))]
                if isinstance(s, OwnPrePatchRef)
                else s
                for s in sliced
            ]
            return func(*resolved)

        if own_sliced:
            sliced_expr._own_ref_idx = np.concatenate(
                [s.idx for s in own_sliced]
            )

        register = getattr(system, "register_element_slice_check", None)
        if callable(register) and not own_refs:
            # An own-ref expression cannot be evaluated without the
            # parameter's own pre-patch tensor, which the slice checker
            # does not have; correctness there is covered by the
            # sampled-elements-only guard in build_pymc instead.
            register(where, func_name, idx, sliced_expr, full_expr)
        return ElementExpression(
            mask=sel.mask,
            expr=sliced_expr,
            output_only=sel.output_only,
            sliced=True,
        )

    def _resolve_dep_node(
        self, model, system, context_nodes, d, where, n_elements=None
    ):
        """``(dep name, node, is_element_aligned)`` for one dependency string.

        The dependency vocabulary is unchanged: a context node injected by the
        component, a cross-component path with an optional index map
        (``star.mass[lens_map]``), or a bare local parameter name.

        ``is_element_aligned`` answers "does entry i of this node belong to
        element i of the parameter being built?" and is only ever True when the
        answer can be PROVEN from how the dep resolved -- a local parameter of
        the same length, a map with one entry per element, or a context node the
        component declared aligned.  It is False for a bare cross-component
        vector, whose entries are indexed by the OTHER component's elements and
        line up only by coincidence.  Only the per-element slicing path consults
        it; the whole-vector path never slices and so never cares.
        """
        if d in context_nodes:
            return (
                d,
                context_nodes[d],
                d in getattr(self, "aligned_context_deps", frozenset()),
            )

        if "." not in d:
            # Local tracking recursive lookup
            if not self._parameter_is_current(self, d, model):
                self.add_parameter(model, d, system, context_nodes)
            local = getattr(self, d)
            aligned = n_elements is not None and local._n_elements() == int(
                n_elements
            )
            return d, local.value, aligned

        # Parse universal cross-component strings: "star.density[star_map]"
        custom_slice = None
        if "[" in d and d.endswith("]"):
            path_part, slice_part = d.split("[", 1)
            custom_slice = slice_part.rstrip("]")
            d_lookup = path_part
        else:
            d_lookup = d

        ext_comp_name, ext_param_name = d_lookup.split(".", 1)
        ext_comp = getattr(system, ext_comp_name, None)
        if not ext_comp:
            raise ValueError(
                f"[{where}] Component '{ext_comp_name}' is not active."
            )

        # A dep naming the parameter BEING BUILT (fitmurel's
        # pm[lens] <- pm[source] + mu_rel) cannot recurse into
        # add_parameter -- the tensor does not exist yet.  Return an
        # OwnPrePatchRef sentinel; _patch_elements substitutes the
        # pre-patch tensor's elements at patch time, and build_pymc
        # refuses any referenced element that is DERIVED, REPORTED or
        # INACTIVE (sampled elements and active `sigma: 0` pins are the
        # ones already final pre-patch -- see OwnPrePatchRef).  `where` is
        # f"{prefix}.{param_name}" at both call sites, which is what
        # identifies the parameter under construction.
        building = None
        prefix_dot = f"{self.prefix}."
        if where.startswith(prefix_dot):
            building = where[len(prefix_dot) :]
        if ext_comp is self and ext_param_name == building:
            if custom_slice is None:
                raise ValueError(
                    f"[{where}] same-parameter element dep '{d}' needs "
                    f"an explicit index map ('{d}[<map_name>]', one "
                    f"entry per element of this parameter): without "
                    f"one there is no way to say WHICH of its own "
                    f"elements the expression reads."
                )
            idx = np.asarray(getattr(self, custom_slice), dtype=int)
            aligned = n_elements is not None and idx.size == int(n_elements)
            return d, OwnPrePatchRef(idx), aligned

        # Ensure the dependency node is built lazily on demand
        if not self._parameter_is_current(ext_comp, ext_param_name, model):
            ext_comp.add_parameter(
                model, ext_param_name, system, context_nodes
            )

        ext_param = getattr(ext_comp, ext_param_name)

        # Dynamically slice via requested map name or component fallback name
        map_name = custom_slice or f"{ext_comp_name}_map"
        map_attr = f"{map_name}_tensor"
        if hasattr(self, map_attr):
            map_tensor = getattr(self, map_attr)
            raw_map = getattr(self, map_name, None)
            aligned = (
                n_elements is not None
                and raw_map is not None
                and np.size(raw_map) == int(n_elements)
            )
            return d, ext_param.value[map_tensor], aligned
        if custom_slice:
            # A dep that NAMES its map ("star.mass[lens_map]")
            # asked for specific elements.  Falling back to the
            # unsliced vector does not mean "no slice" -- where
            # the lengths happen to match it broadcasts silently
            # and pairs the wrong bodies (a different star's mass
            # into a lens's theta_E).  The unnamed
            # "{comp}_map_tensor" convenience path keeps its
            # fallback.
            raise AttributeError(
                f"[{where}] dependency '{d}' "
                f"names the index map '{custom_slice}', but "
                f"{self.prefix} has no '{map_attr}'.  Build it in "
                f"build_maps() (build_tensor_maps converts "
                f"'{custom_slice}' automatically) or drop the "
                f"[...] from the dep."
            )
        return d, ext_param.value, False

    def _wire_user_links(self, model, param_name, system, cfg, expression):
        """
        Translate the ConfigManager's user-defined links targeting this
        parameter into per-element PyTensor closures for Parameter.build_pymc.

        Each closure receives this parameter's own physical vector (internal
        units) so same-parameter references (star.A.age -> star.B.age) resolve
        without leaving the node; external references are materialized lazily
        through add_parameter, exactly like physics expression dependencies.
        Unit convention: referenced parameters contribute their values in
        their own user units; the result is taken in the target's user unit.
        """
        cm = self.config_manager
        get_links = getattr(cm, "get_element_links", None)
        if get_links is None:
            return None
        links = get_links(self.prefix, param_name)
        if not links:
            return None

        from ..linking import sympy_to_pytensor

        sigma_arr = cfg.get("sigma")
        out = {}
        for fld, per_elem in links.items():
            for idx, plink in per_elem.items():
                # Classify the runtime role of this link.
                if fld == "initval":
                    s = sigma_arr[idx] if sigma_arr is not None else np.nan
                    if s == 0:
                        key = "hard"  # derived element: tracks the expression exactly
                    elif s > 0:
                        key = "mu"  # soft link: Gaussian penalty on the difference
                    else:
                        continue  # initialization-only; solver already applied it
                elif fld == "mu":
                    key = "mu"
                elif fld in ("lower", "upper"):
                    key = fld
                else:
                    continue  # sigma / init_scale: static snapshots

                if expression is not None and key != "mu":
                    raise ValueError(
                        f"[{self.prefix}.{param_name}] link '{plink.expr_str}' targets "
                        f"field '{fld}', but this parameter is derived from a physics "
                        f"expression; only soft (mu) links are supported there."
                    )

                ext_vals = {}  # dep path -> tensor in the dep's USER units
                self_refs = {}  # dep path -> (element index, user->internal factor)
                for dep in plink.dep_paths:
                    dparts = dep.split(".")
                    dcomp, didx, dparam = dparts[0], int(dparts[1]), dparts[2]
                    dfactor = cm.get_conversion_factor(
                        dcomp, dparam, full_path=dep
                    )
                    if dcomp == self.prefix and dparam == param_name:
                        self_refs[dep] = (didx, dfactor)
                        continue
                    comp = (
                        self
                        if dcomp == self.prefix
                        else getattr(system, dcomp, None)
                    )
                    if comp is None:
                        raise ValueError(
                            f"[{self.prefix}.{param_name}] link '{plink.expr_str}' "
                            f"references component '{dcomp}', which is not active."
                        )
                    if not self._parameter_is_current(comp, dparam, model):
                        comp.add_parameter(model, dparam, system)
                    node = getattr(comp, dparam).value
                    if getattr(node, "ndim", 0) >= 1:
                        node = node[didx]
                    elif didx != 0:
                        raise ValueError(
                            f"[{self.prefix}.{param_name}] link '{plink.expr_str}': "
                            f"'{dep}' indexes element {didx} of a scalar parameter."
                        )
                    ext_vals[dep] = node / dfactor if dfactor != 1.0 else node

                tfactor = cm.get_conversion_factor(
                    self.prefix,
                    param_name,
                    full_path=f"{self.prefix}.{idx}.{param_name}",
                )

                def make_fn(
                    plink=plink,
                    ext_vals=ext_vals,
                    self_refs=self_refs,
                    tfactor=tfactor,
                ):
                    def fn(phys_internal):
                        vals = dict(ext_vals)
                        for dep, (j, f) in self_refs.items():
                            v = phys_internal[j]
                            vals[dep] = v / f if f != 1.0 else v
                        user_val = sympy_to_pytensor(plink.expr, vals)
                        return (
                            user_val * tfactor if tfactor != 1.0 else user_val
                        )

                    return fn

                out.setdefault(key, {})[idx] = {
                    "fn": make_fn(),
                    "intra_deps": {j for (j, _) in self_refs.values()},
                    # Every path the expression reads (standardized index
                    # form), so a consumer can tell "tied to exactly one
                    # other element of this parameter" from a link that
                    # also reads something else -- galacticmodel's
                    # linked-star rule (star.md) keys on that.
                    "dep_paths": tuple(plink.dep_paths),
                }

        return out or None

    @abstractmethod
    def build_likelihood(self, model, system):
        """
        Stage 7: The Objective Function.
        Construct the PyMC Likelihoods (`pm.Normal`, etc.) or custom `pm.Potential`
        penalties that constrain the model against data.
        """
        pass

    def compile_plotters(self, model, system):
        """
        Compile fast PyTensor functions for plotting.
        Translates PyTensor graphs into numpy functions to ensure consistency
        between the likelihood calculation and the final figures.
        """
        pass

    def plot(self, system, points, filename_prefix="debug"):
        """
        Plot the model and data. Called twice:
          - Pre-flight: To visually verify the initialization logic.
          - Post-flight: To generate publication-quality posterior models.
        """
        pass

    def plot_data(self, system, point=None):
        """
        Stage: GUI plot description (the data behind plot()).

        Return a list of exozippy.chart.Chart objects -- the arrays
        and labels a browser GUI needs to draw pan/zoomable charts and
        re-render model curves when parameter sliders move. This is the
        data-only counterpart to plot(), which renders matplotlib figures.

        Semantics
        ---------
        point is None
            Return data-only specs (observations, no model curves). These
            are usable right after load_data()/prepare(), BEFORE any PyMC
            model or compiled plotter exists -- a raw file preview.
        point is a start/posterior point dict
            Include model traces evaluated at that point, reusing the
            functions compiled by compile_plotters() (no physics is
            duplicated here). Requires build_model() to have run.

        The default returns []; components that own observational data
        override it. See chart.Chart for the payload contract.

        A chart joins the one-page summary figure
        (``outputs/summary_plot.py``) by declaring ``meta["summary"]``: the
        layout it is drawn in and the display hints that go with it.  The
        vocabulary is in ``src/exozippy/outputs/outputs.md``, "The system
        summary figure"; a chart without the key is not on the page.
        """
        return []

    def summary_header(self, system):
        """Lines for the summary figure's header, from the distributed
        posterior: mathtext strings, one line each (the planet's P, R_P,
        M_P and e, say).  Called after ``System.distribute_posterior``.
        The default -- a component with nothing to headline -- returns [].
        """
        return []

    def archive_objects(self, system):
        """The objects this component contributes to an archive delivery
        (``outputs/nea.py``, the NASA Exoplanet Archive template), one dict
        per object::

            {"kind": "planet", "name": "b",
             "elements": {"planet": 0, "orbit": 0}, "host": "A"}

        ``kind`` is a section of ``outputs/nea_map.yaml``; ``elements`` maps
        a Parameter label prefix to the element of that vector that belongs
        to this object; ``host`` (planets only) names the host star's
        object.  The default -- a component that is no such object --
        returns [].
        """
        return []

    def posterior_warnings(self, system):
        """Plain-text warnings about the distributed posterior that only this
        component can judge -- a model resolved for one region of parameter
        space whose posterior went outside it, say.  Called after
        ``System.distribute_posterior``; ``System.posterior_warnings``
        logs each at WARNING and run.py's results header prints them, so a
        result read without the log still carries them.  The default
        returns [].
        """
        return []

    def summary_posterior(self, system):
        """Posterior overlays for this component's summary charts, keyed by
        chart id: ``{chart id: {"contours": [(label, x, y), ...], "marker":
        ((x, minus, plus), (y, minus, plus))}}``, either key optional.

        ``plot_data`` draws ONE point; this is what only the whole
        posterior has -- the draws a 2-D contour is built from (each
        ``(label, x, y)`` one sample set, drawn in order), and the reported
        median and credible interval of the quantity the chart plots.
        Called after ``System.distribute_posterior``.  The default returns
        {}.
        """
        return {}

    def _point_to_plot_params(self, point, system):
        """
        Marshal a point dict into the positional argument list the
        compiled plotter functions expect (one entry per
        system.plot_params, scalars squeezed, vectors kept 1-D).

        This is the single source of truth shared by the matplotlib
        plot() path and the GUI plot_data() path, so both feed the
        compiled functions the exact same values.
        """
        values = []
        for p in system.plot_params:
            val = np.asarray(point.get(p.label, p.initval), dtype=np.float64)
            if getattr(p.value, "ndim", 0) == 0:
                values.append(float(np.squeeze(val)))
                continue
            val = np.atleast_1d(val)
            # No broadcasting or other repair here.  A vector input whose
            # value does not match the shape the compiled function declared
            # is a bookkeeping bug upstream -- a parameter listed in
            # system.plot_params that is neither in the point nor fully
            # described by its initval (examples/ob09020's orbit-derived
            # `lens.s`, 2026-09) -- and the fix belongs there.  This only
            # turns pytensor's anonymous "argument at index 11" into the
            # parameter's name.
            shape = getattr(getattr(p.value, "type", None), "shape", None)
            if (
                shape is not None
                and all(n is not None for n in shape)
                and tuple(val.shape) != tuple(shape)
            ):
                where = "the point" if p.label in point else "its initval"
                raise ValueError(
                    f"Plotter input '{p.label}' has declared shape "
                    f"{tuple(shape)} but {where} supplies shape "
                    f"{tuple(val.shape)}: it is listed in system.plot_params "
                    f"without a value that fully describes it.  A vector with "
                    f"derived elements is an input only when a sampled element "
                    f"puts its Deterministic in the point "
                    f"(System.compile_plotter_functions)."
                )
            values.append(val)
        return values

    def _model_trace_param_deps(self, node, system):
        """
        Sampled-parameter labels (a subset of system.plot_params) that a
        symbolic model-trace node depends on, found by walking the
        pytensor graph. Used to populate Chart.param_deps so a GUI can
        highlight the charts a moved slider affects. Returns [] when the
        node or plot_params are unavailable (e.g. data-only mode).
        """
        if node is None or not hasattr(system, "plot_params"):
            return []
        try:
            # Moved from pytensor.graph.basic in newer pytensor releases.
            from pytensor.graph.traversal import ancestors
        except ImportError:
            try:
                from pytensor.graph.basic import ancestors
            except Exception:
                return []
        wanted = {id(p.value): p.label for p in system.plot_params}
        deps = []
        for anc in ancestors([node]):
            label = wanted.get(id(anc))
            if label is not None and label not in deps:
                deps.append(label)
        return deps

    def plot_corner(self, idata, filename_prefix="debug"):
        """Optional: draw a component-specific posterior corner plot.

        Called once, after sampling, when the full posterior (idata) is
        available -- unlike plot(), which also runs pre-flight on a single
        point where a corner plot would be meaningless. Default: no-op;
        override in components that want one (see mulensing.Lens).
        """
        pass

    def sampler_requirements(self):
        """Return sampler constraints imposed by this component.

        Returns a dict with optional keys:
          'incompatible' : set of method names that cannot be used
          'recommended'  : preferred method name (str)
          'reason'       : human-readable explanation for warnings (str)

        The default implementation returns no constraints.  Override when a
        component uses non-differentiable Ops (e.g. MulensModel) that are
        incompatible with gradient-based samplers.
        """
        return {}
