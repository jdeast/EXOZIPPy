import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


class _RepeatedRecords(logging.Filter):
    """Records the package's log lines, then drops exact repeats of them.

    ``System.prepare`` may run stages 3 and 4 a second time (after a
    topology revision or a start re-read).  Every component's
    ``register_parameters`` then says again what it said the first time --
    the same skipped Claret tie, the same orbit-group links -- and the user
    reads each line twice.  Installed on every ``exozippy`` logger, it
    remembers the first pass's (logger, level, message) and, once
    ``dropping`` is set, swallows a record identical to one of them.  A
    message whose text the second pass changes is NEW and still prints.
    """

    def __init__(self):
        super().__init__()
        self.seen = set()
        self.dropping = False
        self._installed = []

    def filter(self, record):
        key = (record.name, record.levelno, record.getMessage())
        if self.dropping:
            return key not in self.seen
        self.seen.add(key)
        return True

    def install(self):
        # A logger-level filter sees only the records that logger itself
        # creates, so it goes on each package logger, not on the parent.
        self._installed = [
            lg
            for name, lg in logging.root.manager.loggerDict.items()
            if isinstance(lg, logging.Logger)
            and (name == "exozippy" or name.startswith("exozippy."))
        ]
        for lg in self._installed:
            lg.addFilter(self)

    def remove(self):
        for lg in self._installed:
            lg.removeFilter(self)
        self._installed = []


import arviz as az
import pymc as pm
import pytensor
import pytensor.tensor as pt

try:
    # Moved from pytensor.graph.basic in newer pytensor releases (the old
    # location warns and is scheduled for removal).  Same fallback as
    # Component._model_trace_param_deps.
    from pytensor.graph.traversal import ancestors
except ImportError:  # pragma: no cover - older pytensor
    from pytensor.graph.basic import ancestors

from exozippy import reporting
from exozippy.angles import apply_forced as apply_forced_angles
from exozippy.components.component import Component
from exozippy.components.factory import discover_components, import_failures
from exozippy.components.parameter import Parameter, SeedBoundViolation, to_vec
from exozippy.config import ConfigManager
from exozippy.evaluator import structural_hash, structural_payload
from exozippy.graph import determine_pymc_build_order
from exozippy.logger import bullets, reset_first_time, wrap_message
from exozippy.manifest import interpret_manifest_entry, normalize_selector
from exozippy.outputs.prose import ProseCollector
from exozippy.yamlio import load_yaml

"""
The System Class builds an entire system to model from its components.
Critically, it contains no component-specific logic, so it
can generally construct any model containing arbitrary components.
"""

# Top-level config keys that are NOT component blocks. Every other top-level
# key is looked up in the component registry and, failing that, warned about
# as "will be ignored" -- so a key that some part of the codebase honors but
# that is missing here produces a warning which is actively false, training
# users to disbelieve the warning system. Each entry names its consumer:
#
#   run            -- documentation/bookkeeping block; deliberately inert.
#                     evaluator._NON_STRUCTURAL_CONFIG_KEYS excludes it from
#                     the structural hash, which is its only mention in code.
#   name           -- System.name (below), read back by e.g.
#                     astrometryinstrument's sky-plot title.
#   parameter_file -- System.__init__, mkparam.write_param_file, gui.document.
#   prefix         -- run.py, cli_modes.py, mkparam.py, gui/status.py,
#                     gui/runner.py.
#   logger_level   -- run.py, cli.py, cli_modes.py.
#   sampler        -- run.py (see run.KNOWN_SAMPLER_KEYS for its own block).
#   modes          -- run.py.
#   mkparam        -- mkparam.write_param_file.  Its `force` is deliberately
#                     NOT `modes: {force: true}`: that one authorizes
#                     forensic REPORTING off a known-bad trace, this one
#                     authorizes seeding the NEXT fit from one.  See
#                     mkparam._refuse_invalid_seed_draws.
#   gui            -- gui.status.gui_enabled.
#   modeling       -- run.py: the generated paper-draft scaffold
#                     (<prefix>_paper.tex).  Output-only, so
#                     evaluator._NON_STRUCTURAL_CONFIG_KEYS excludes it
#                     from the structural hash: adding the block or
#                     flipping `compile` must not stale a finished trace.
#
# The SUB-key vocabulary of each of those blocks is KNOWN_BLOCK_KEYS below.
#
# tests/test_known_keys.py cross-checks this set against the top-level-config
# accesses in the source, in both directions, so it cannot silently drift.
RESERVED_CONFIG_KEYS = frozenset(
    {
        "run",
        "parameter_file",
        "prefix",
        "sampler",
        "name",
        "logger_level",
        "modes",
        "mkparam",
        "gui",
        "modeling",
        "reporting",
    }
)

# The sub-key vocabulary of each reserved BLOCK, and the ONE owner of it.
#
# A typo inside one of these blocks used to be silent (review 2.3.10):
# `modes: {ledgr: false}` left the seed ledger on, `mkparam: {forse: true}`
# left the invalid-seed refusal armed, and `gui: {snapshto: true}` wrote no
# status files -- in each case the user had stated an intention and got the
# opposite with no message.  `modeling:` alone warned, through an inline loop
# of its own.  run.warn_unknown_block_keys now reports all four, from this
# table.
#
# `sampler` is NOT here: it is run.KNOWN_SAMPLER_KEYS, which run.py must own
# because it is the module that consumes every one of those keys, and which
# carries its own method-only table besides.  Keeping these four here instead
# is what makes them one vocabulary rather than four: run.py, mkparam.py and
# gui/status.py each consume a different block, and introspect.py publishes
# all of them to the GUI -- which it used to do from a second literal copy.
#
# tests/test_known_keys.py cross-checks each entry against the reads in the
# module that consumes it, in both directions, exactly as it already does for
# KNOWN_SAMPLER_KEYS and RESERVED_CONFIG_KEYS.  Add a key here in the same
# edit that consumes it.
KNOWN_BLOCK_KEYS = {
    "modes": frozenset(
        {"ledger", "max_invalid_frac", "force", "weights", "rerun_hot_search"}
    ),
    "mkparam": frozenset({"n_seeds", "force"}),
    "gui": frozenset({"snapshot"}),
    "modeling": frozenset({"compile"}),
    # `reporting:` predates this table (it arrived with the credible-interval
    # width) and was the block the typo check had no entry for -- caught by
    # tests/test_known_keys.py on merge, which is exactly what that test is
    # for.  One key today; `reporting.CONFIG_KEY` is its owner.
    "reporting": frozenset({reporting.CONFIG_KEY}),
}


def _parameter_for_raw_key(key, lookup):
    """The Parameter owning raw variable ``key`` (``<label>_raw``).

    ``lookup`` maps label -> Parameter.  Every free variable in a built
    model is a Parameter's ``<label>_raw`` (components add only observed
    likelihood terms and potentials), so a key with no Parameter is a
    label / raw-name mismatch: raise naming it rather than skip it.
    """
    name = key[: -len("_raw")] if key.endswith("_raw") else key
    if name not in lookup:
        raise KeyError(
            f"raw variable '{key}' has no Parameter labelled '{name}': "
            f"every free variable in the model must be a Parameter's "
            f"'<label>_raw'"
        )
    return lookup[name]


class System(Component):
    def __init__(self, config, user_params=None):
        self.config = config
        self.name = self.config.get("name", "system")

        if user_params is not None:
            self.user_params = user_params
        else:
            user_params_file = self.config.get("parameter_file", None)
            if user_params_file is None:
                # An OMITTED key is legal, and says "I have no overrides".
                # A params file may already be EMPTY -- defaults.yaml, the
                # component hints and the relaxation engine between them can
                # start a fit on their own, and since the global search
                # (8.3.1) a blind fit seeds its own period and epoch from
                # BLS/Lomb-Scargle -- so requiring the KEY while the FILE it
                # names may be empty is a distinction with no content, and
                # exactly the friction a blind fit should not have to pay.
                # An INFO line, not a warning: this is a supported way to
                # write a config, not a mistake to apologize for.  A key that
                # IS present still has to name a file that exists, which is
                # the real typo (below) and stays fatal.
                logger.debug(
                    "No 'parameter_file' in the config; proceeding with no "
                    "user parameter overrides. Start values come from each "
                    "component's defaults.yaml, its data-derived hints and "
                    "the relaxation engine. Add "
                    "'parameter_file: myfit.params.yaml' to override any of "
                    "them."
                )
                self.user_params = {}
            else:
                if not os.path.exists(user_params_file):
                    raise FileNotFoundError(
                        f"parameter_file '{user_params_file}' not found. "
                        f"This path is resolved relative to the directory from which you "
                        f"run exozippy (currently: {os.getcwd()}). "
                        f"Check that the file exists and the path in your config YAML is correct."
                    )
                # `or {}`: yaml.safe_load returns None for an EMPTY file, and
                # an empty params file has to mean exactly what an omitted
                # key does -- "no overrides" -- rather than a third state
                # every consumer has to spell `user_params or {}` for.
                # mkparam's own loader has always normalized it this way.
                self.user_params = load_yaml(str(user_params_file)) or {}

        # NORMALIZE COMPONENT CONFIG BLOCKS BEFORE THE ConfigManager EXISTS.
        # `standardize_param_names` folds a user's `comp.<Name>.param` into
        # the canonical `comp.<i>.param`, and it can only do that for names
        # that exist when it runs.  A component that DERIVES a name (Mann and
        # Torres name each instance after the star it constrains) used to do
        # so in its own __init__, i.e. after this line -- so its users' keys
        # were never folded and survived name-form forever (review 2d-1).
        # The registry is discovered here rather than below for the same
        # reason: the hook lives on the component classes.
        # A new model: every once-per-run warning may be said again.
        reset_first_time()
        self.registry = discover_components()
        for key, block in self.config.items():
            CompClass = self.registry.get(key)
            if CompClass is not None and isinstance(block, list):
                CompClass.normalize_config_block(block)

        self.config_manager = ConfigManager(
            self.user_params, system_config=self.config
        )
        # A stage 1-3 probe reads the roles of the components that have
        # already declared a manifest (see _declared_engine_roles).
        self.config_manager.role_provider = self._declared_engine_roles
        # The modeling-prose collector (outputs/prose.py): components add
        # sentences at the code sites that implement each feature (stages
        # 1-6), run.py adds the sampling/results sentences, and
        # outputs/modeling.py regenerates <prefix>_paper.tex from it at
        # each checkpoint.  add() is idempotent, so a second build_model()
        # on one System (the GUI) cannot accumulate copies.
        self.prose = ProseCollector()
        # Sliced per-element expressions awaiting their start-point check
        # (see register_element_slice_check / verify_element_slices).  Rebuilt
        # per build_model, so a second build on one System cannot accumulate.
        self._element_slice_checks = []
        # (message, param_paths) per topology revision a component made once
        # the starts were known (Component.revise_after_starts); filled by
        # prepare().  Read by the startup table.
        self.topology_revisions = []
        # Many-to-one parameterizations' alternative branches, declared during
        # stage 7 and marginalized over at the end of it (see
        # register_branch_alternative / _add_branch_mixtures).  Rebuilt per
        # build_model for the same reason.
        self._branch_alternatives = []
        # Per-combination terms and substitution sequences, set by
        # _add_branch_mixtures and read by exozippy.branches at wrap-up.
        self._branch_combination_terms = []
        self._branch_combination_replacements = []
        # Exact logit coordinates of polished seeds k > 0, written by
        # apply_polished_starts and read by get_raw_starts:
        # {(seed k, label, element i): (physical value, lq)}.  See
        # apply_polished_starts for why the physical value alone does not
        # round-trip.
        self._polished_seed_logits = {}
        # Record the params file ONLY when one was really read: an in-memory
        # user_params dict must not be blamed on a parameter_file the config
        # happens to name but System never opened -- and neither must a config
        # that names none at all, whose (empty) overrides come from nowhere on
        # disk and so have no file for an error message to point at.
        if user_params is None and user_params_file is not None:
            self.config_manager.param_file = str(user_params_file)
        # self.registry was discovered above, before the ConfigManager, so
        # normalize_config_block could run first.
        self.active_components = {}

        # 0. Every top-level key is a component or a reserved block, checked
        # BEFORE any component is built so a typo costs nothing.  An unknown
        # key RAISES, like an unknown key inside a component block (JDE
        # 2026-11-08; docs/logging.md, "User input is never silently
        # ignored"): it used to warn "will be ignored" and fit a model missing
        # whatever the user meant by it.
        self._check_top_level_keys()

        # 1. AGNOSTIC INSTANTIATION
        for key in self.config.keys():
            if key not in self.registry:
                continue  # a reserved block; _check_top_level_keys vetted it
            CompClass = self.registry[key]
            # The keys the USER wrote, taken before construction: a
            # component may normalize its own block in __init__.
            user_block = [
                dict(e) if isinstance(e, dict) else e
                for e in (
                    self.config[key]
                    if isinstance(self.config[key], list)
                    else [self.config[key]]
                )
            ]
            inst = CompClass(self.config[key], self.config_manager)
            # After construction, so a component's own refusal of a
            # retired key comes first; then every key nobody reads
            # raises (docs/logging.md).
            CompClass.validate_config_keys(key, user_block)
            self.active_components[key] = inst
            setattr(self, key, inst)

        # ONE line for the model (docs/logging.md): "Model: star (3), lens
        # (2), ...", in config order, the count being the instances.
        logger.info(
            "Model: "
            + ", ".join(
                f"{key} ({comp.n_elements})"
                for key, comp in self.active_components.items()
            )
        )

        # Prose topic vocabulary: HERE, once every component exists, because a
        # component may add a sentence as early as stage 1 and add() validates
        # the section name.  The ORDER is refined in build_model(), when the
        # real build graph is available.
        self._register_prose_topics()

        # Structural fingerprint of the inputs, snapshotted HERE: after the
        # components have normalized their own config blocks (Mann/Torres
        # derive `name:` from their `star:` key in __init__), and before
        # prepare() runs.  Both halves of that placement were measured, not
        # assumed -- see the note on the recomputation in
        # mkparam.write_param_file.  Taking it any earlier fingerprints a
        # config spelling that exists only for the first few lines of
        # __init__, so a fingerprint recomputed later would never match;
        # taking it later would fold in whatever stages 1-7 might one day
        # write.  The params half is safe at either point: ConfigManager
        # deepcopies before it standardizes keys, strips links and injects
        # solved initvals, so self.user_params stays exactly the file that
        # was read.
        self._structural_payload = structural_payload(
            self.config, self.user_params
        )
        self._structural_hash = structural_hash(self.config, self.user_params)

    def _check_top_level_keys(self):
        """Raise on a top-level config key that is neither a registered
        component nor one of RESERVED_CONFIG_KEYS.

        A key naming a component module that failed to import raises that
        ImportError instead ("you typo'd a key" and "the component you asked
        for failed to import" are different fixes).  Otherwise the message
        names every unknown key, suggests a near miss among the components
        and reserved blocks (never case-folded: a case variant is a near miss
        to suggest, not a spelling to accept), and lists what is valid.
        """
        import difflib

        known = set(self.registry) | set(RESERVED_CONFIG_KEYS)
        unknown = [str(k) for k in self.config.keys() if k not in known]
        if not unknown:
            return
        failures = import_failures()
        for key in unknown:
            failed = failures.get(key)
            if failed is not None:
                module_path, exc = failed
                raise ImportError(
                    f"YAML key '{key}' names the component module "
                    f"{module_path}, which failed to import: "
                    f"{type(exc).__name__}: {exc}.  A missing optional "
                    f"dependency is the usual cause.  Fix the import or "
                    f"remove the '{key}' block -- continuing would fit a "
                    f"model without it."
                ) from exc
        hints = []
        for key in unknown:
            close = difflib.get_close_matches(
                key, sorted(known), n=1, cutoff=0.75
            )
            if close:
                hints.append(f"'{key}': did you mean '{close[0]}'?")
        raise ValueError(
            wrap_message(
                f"Unknown top-level config key(s) "
                f"{', '.join(repr(k) for k in unknown)}: neither a component "
                f"nor a reserved block, so nothing would read them."
                + ("\n" + bullets(hints) if hints else "")
                + "\nCorrect the spelling or delete the block.  Components: "
                f"{', '.join(sorted(self.registry))}.  Reserved blocks: "
                f"{', '.join(sorted(RESERVED_CONFIG_KEYS))}."
            )
        )

    def structural_fingerprint(self):
        """``(hash, payload)`` of the config + params this System was built from.

        The hash is ``evaluator.structural_hash``; the payload is the dict it
        was taken over, kept so a mismatch can name what changed.  Both are
        snapshotted at the END of ``__init__`` -- after the components have
        normalized their own config blocks, before ``prepare()`` -- so that a
        fingerprint recomputed from the same inputs later in the run
        (mkparam.write_param_file) reproduces it exactly.
        """
        return self._structural_hash, self._structural_payload

    def _register_prose_topics(self):
        """Register each component's ``prose_topic``, in build-graph order.

        The ORDER is the point: a topic sits where the component that declared
        it sits in the dependency graph, so inputs are described before what
        is derived from them.  Measured on examples/kelt4, that reproduces the
        hand-chosen stellar -> planetary -> orbits exactly.

        Falls back to component declaration order when the graph is not
        available yet -- the manifests only exist after stage 3, and this runs
        at construction so that a sentence added during stages 1-7 already
        validates against the extended vocabulary.  The fallback only affects
        ORDER, never whether a section is accepted, and `build_model` calls
        this again once the real order is known.
        """
        components = getattr(self, "active_components", None) or {}
        order = list(components)
        try:
            from .graph import determine_pymc_build_order

            built = determine_pymc_build_order(components, self.config_manager)
            seen = []
            for key in built:
                name = str(key).split(".")[0]
                if name in components and name not in seen:
                    seen.append(name)
            # Components with no manifest entry never appear in the graph.
            order = seen + [c for c in components if c not in seen]
        except Exception:  # noqa: BLE001 - order only; never fail a fit for it
            pass

        for name in order:
            topic = getattr(components[name], "prose_topic", None)
            if topic:
                self.prose.register_topic(topic)

    @property
    def overdisperse(self):
        """The params file's ``overdisperse:`` declaration (absent -> True).

        Forwarded from the ConfigManager so the samplers have one attribute to
        read on the object they are already handed, and so a minimal test
        System that has no ConfigManager at all falls back to the same default
        an absent key gives.  See ``ConfigManager.overdisperse``.
        """
        cm = getattr(self, "config_manager", None)
        return True if cm is None else cm.overdisperse

    def prepare(self):
        # ==========================================================
        # PRE-FLIGHT SEQUENCE
        # ==========================================================
        # Stages 1-2: DATA & LOGICAL MAPS
        #
        # Called unconditionally: `load_data` and `build_maps` are concrete on
        # Component and `register_parameters` is abstract, so every component
        # has all three (review 4.2.2). The `hasattr` guards these replace
        # were always true, and would have SKIPPED a stage in silence for a
        # component whose method was misnamed -- a guard that can only hide a
        # bug is worse than no guard.
        for comp in self.active_components.values():
            comp.load_data(self)
            comp.build_maps()

        # Stages 3 and 4, remembering what they log so that a second pass
        # below does not print it all again (_RepeatedRecords).
        first_pass_log = _RepeatedRecords()
        first_pass_log.install()
        try:
            # Stage 3: REGISTRATION (The Blueprint)
            for comp in self.active_components.values():
                comp.register_parameters(self)

            # After stage 3: the REPORTED-element invariant, checked before
            # anything is built (see _validate_reported_not_consumed).
            self._validate_reported_not_consumed()
            self._adopt_element_owners()

            # Stage 4: RECONCILIATION (The Solver).  The snapshot is what a
            # second solve must start from: finalize_user_params injects its
            # solved starts back into user_params, so it is not re-entrant
            # (ConfigManager.snapshot_solve_inputs).
            solve_inputs = self.config_manager.snapshot_solve_inputs()
            self.config_manager.set_engine_roles(self._engine_roles())
            self.config_manager.finalize_user_params()
        finally:
            first_pass_log.remove()

        # After stage 4: TOPOLOGY REVISIONS that depend on a solved start
        # (Component.revise_after_starts; today only the SED's no-grid
        # fallback, review 2.9.15).  Every component is asked -- a list, not
        # a short-circuiting any(), so none is skipped -- and if any revised,
        # stages 3 and 4 run once more against the revised topology, from
        # the pre-solve inputs, so every manifest, mask and hint that read
        # the decision agrees with it.  A revision is never silent: each one
        # is logged as a warning and recorded as a solve diagnostic.
        self.topology_revisions = [
            rev
            for comp in self.active_components.values()
            for rev in comp.revise_after_starts(self)
        ]
        # And the estimates a component made at stage 1 from a start it could
        # only PROBE (Component.reread_after_starts; today MulensInstrument's
        # flux bootstrap, which reads the event geometry -- review 8.6.23):
        # recomputed at the solved start where it moved, and the same one
        # extra pass of stages 3 and 4 picks them up.
        start_rereads = [
            rr
            for comp in self.active_components.values()
            for rr in comp.reread_after_starts(self)
        ]
        if self.topology_revisions or start_rereads:
            self.config_manager.restore_solve_inputs(solve_inputs)
            first_pass_log.dropping = True
            first_pass_log.install()
            try:
                for comp in self.active_components.values():
                    comp.register_parameters(self)
                self._validate_reported_not_consumed()
                self._adopt_element_owners()
                self.config_manager.set_engine_roles(self._engine_roles())
                self.config_manager.finalize_user_params()
            finally:
                first_pass_log.remove()
            # Asked again: an estimate the extra pass moved once more depends
            # on the start it seeds.  One pass is the contract; raise rather
            # than iterate to a fixed point nobody has shown exists.
            unsettled = [
                rr
                for comp in self.active_components.values()
                for rr in comp.reread_after_starts(self)
            ]
            if unsettled:
                raise RuntimeError(
                    "A stage-1 estimate still disagrees with the solved start "
                    "after it was recomputed there once, so the estimate and "
                    "the start it seeds depend on each other: "
                    + "; ".join(m for m, _ in unsettled)
                )
            for message, paths in start_rereads:
                logger.debug(message)
                self.config_manager.record_diagnostic("info", message, paths)
            for message, paths in self.topology_revisions:
                logger.warning(
                    f"TOPOLOGY REVISED after the start solve: {message}"
                )
                self.config_manager.record_diagnostic(
                    "warning", message, paths
                )

        # After stage 4: a user's `fit<angle>: true` samples that angle
        # directly instead of through its direction latents, on a window
        # centered on the SOLVED start -- which is why it cannot happen at
        # stage 3 (exozippy.angles; the automatic switch happens later, after
        # the seed polish, in run.py).  Here and not in run.py so every
        # caller of build_model -- the GUI included -- builds what was asked.
        apply_forced_angles(self)

    def _adopt_element_owners(self):
        """Hand every OWNED vector's element owners to the ConfigManager.

        A manifest entry with ``element_owners`` (Parameter.element_owners;
        ``detrend_coeffs``, one element per detrend column over every file)
        is spelled ``comp.<owner>.param_<k>`` in a params file (``<k>`` its
        ``element_suffixes`` label where the entry declares one: a planet's
        per-epoch offsets), and
        ``ConfigManager.adopt_element_owners`` validates and translates that
        into the internal element-index form.  Runs after stage 3 -- the
        owners come from the data files, so they exist only once the
        manifests do -- and before the stage-4 solve reads ``user_params``.
        """
        for comp in self.active_components.values():
            for name, raw in getattr(comp, "manifest", {}).items():
                options = interpret_manifest_entry(raw).options
                owners = options.get("element_owners")
                if owners is not None:
                    self.config_manager.adopt_element_owners(
                        comp.prefix,
                        name,
                        comp.names,
                        owners,
                        options.get("element_suffixes"),
                    )

    def _validate_reported_not_consumed(self):
        """Refuse a manifest where something CONSUMES a reported element.

        The REPORTED role rests on one property: such an element is consumed by
        nothing.  That is what lets its expression be applied in a second phase
        (Parameter.finalize_deferred) after the parameter it reads has been
        built, and what makes the per-parameter cycle such a pair would
        otherwise form dissolve.  Break it, and the consumer silently reads the
        PRE-PATCH placeholder: a plausible number that is not the quantity it
        claims to be, with no error anywhere.

        That is not hypothetical -- it is how ``orbit.tp`` behaved the first
        time the V_c/V_e parameterization was wired, because `calc_tp` consumes
        `secosw`/`sesinw`, which a V_c/V_e orbit reports rather than samples.
        The fix was to give `tp` its own (e, omega) expression on those orbits;
        the check is here so the next such pairing is a startup error rather
        than a wrong posterior.

        Checked per ELEMENT, because that is the real condition: in a system
        with one orbit of each kind, `ecc`'s sqrt(e)cos/sin expression legally
        reads `secosw` for the hk orbit's elements, which are exactly the
        elements the other orbit does not report.  Only an overlap is an error.
        """
        reported = {}
        selections = {}
        for comp in self.active_components.values():
            manifest = getattr(comp, "manifest", {}) or {}
            for name, raw in manifest.items():
                entry = interpret_manifest_entry(raw)
                n_elements = comp.n_elements
                if entry.shape:
                    shape = entry.shape
                    n_elements = int(
                        np.prod(shape)
                        if isinstance(shape, tuple)
                        else int(shape)
                    )
                out_sel = entry.output_expr_selectors or {}
                if entry.output_expr_key is not None:
                    out_sel = {entry.output_expr_key: None}
                if out_sel:
                    mask = np.zeros(n_elements, dtype=bool)
                    for sel in out_sel.values():
                        mask |= normalize_selector(sel, n_elements)
                    reported[(comp.prefix, name)] = mask
                selections[(comp.prefix, name)] = (comp, entry, n_elements)

        if not reported:
            return

        for (prefix, name), (comp, entry, n_elements) in selections.items():
            cfg = self.config_manager.resolve(
                comp.prefix, name, shape=(comp.n_elements,)
            )
            try:
                sels = entry.expression_configs(
                    cfg.get("expressions", {}),
                    n_elements=n_elements,
                    where=f"{prefix}.{name}",
                )
            except Exception:  # a broken manifest is another check's error
                continue
            for sel in sels:
                if sel.output_only:
                    continue
                consumer_mask = (
                    np.ones(n_elements, dtype=bool)
                    if sel.mask is None
                    else sel.mask
                )
                for dep in entry.dep_names(sel.config):
                    dep_key = self._dep_parameter_key(comp, dep)
                    if dep_key is None or dep_key not in reported:
                        continue
                    dep_mask = reported[dep_key]
                    # Element-for-element only where the two vectors are the
                    # same length; a mapped dep (a different length) is
                    # compared conservatively, as any overlap at all.
                    if dep_mask.size == consumer_mask.size:
                        clash = np.nonzero(dep_mask & consumer_mask)[0]
                    else:
                        clash = np.nonzero(dep_mask)[0]
                    if clash.size:
                        raise ValueError(
                            f"[{prefix}.{name}] its '{sel.key}' expression "
                            f"consumes '{dep}', whose element(s) "
                            f"{clash.tolist()} are REPORTED "
                            f"({dep_key[0]}.{dep_key[1]}, a REPORTED element). A "
                            f"reported element is applied in a second build "
                            f"phase, after every parameter exists, so a "
                            f"consumer would read its pre-patch placeholder -- "
                            f"a number that looks fine and is not the quantity "
                            f"it names. Give this parameter an expression in "
                            f"coordinates the instance actually has (as "
                            f"orbit.tp does with its 'from_ecc' block), or stop "
                            f"reporting that element."
                        )

    @staticmethod
    def _dep_parameter_key(comp, dep):
        """``(prefix, param)`` a dependency string names, or None."""
        name = dep.split("[", 1)[0]
        if "." not in name:
            return (comp.prefix, name)
        parts = name.split(".")
        return (parts[0], parts[-1])

    def in_topology(self, name):
        """The component named, as an instance or a raw config block, or None.

        Delegates to ``components.component.in_topology`` -- the one
        implementation (review 4.8.1).  It lives there rather than here
        because every caller is a component holding a ``system`` that may be
        a test double, and a method they cannot rely on is a method they
        would re-derive.
        """
        from exozippy.components.component import in_topology

        return in_topology(self, name)

    def derived_params(self):
        """`(component_prefix, param_name)` pairs the manifests actually derive.

        The static `expressions:` block in a defaults.yaml is not the answer:
        a component may declare the same parameter free in one topology and
        derived in another (planet.mass is sampled linearly when RV or
        astrometry measures it, and derived from log_q otherwise). The rule
        is `manifest.interpret_manifest_entry`'s, shared with
        `Component.add_parameter` (stage 6) and
        `graph.determine_pymc_build_order` (the build order) -- a manifest value that
        is a string, or a dict carrying an "expr_key", names an expression; a
        bare None is a free parameter.  Valid after stage 3.

        The question is asked through `expression_config` against the
        resolved config, exactly as the two build-time consumers ask it, and
        NOT through the structural `names_expression`.  The two can only
        differ when an entry names a block the config does not define, which
        `expression_config` raises on -- but only the build path would ever
        reach that raise, and this method's callers (`solve_api`, the GUI's
        Tune tab) never build a model.  Answering structurally there would
        keep exactly the silence this raise exists to remove: a parameter
        reported "derived" is excused from `solve_api._bounds_diagnostics`,
        so a broken expr_key would go on hiding an out-of-bounds start in
        the one tool whose job is to find them.  That is not hypothetical --
        it is what `rvinstrument.gamma` did until 2026-08.
        """
        return {
            key
            for key, mask in self.derived_elements().items()
            if bool(np.all(mask))
        }

    def derived_elements(self):
        """``(component_prefix, param_name) -> boolean mask`` of derived elements.

        The per-element form of :meth:`derived_params`, and the one every
        reporting consumer should ask: a vector whose instances chose different
        parameterizations is derived for SOME elements and sampled for others,
        and answering per parameter forces a choice between excusing a sampled
        element from the checks a sampled element needs (``derived_params``'s
        consumers skip derived parameters) and subjecting a derived one to them.

        ``derived_params`` keeps its historical meaning -- every element derived
        -- so a partially derived vector no longer counts as derived there.
        That is the conservative direction: its consumers treat "derived" as
        "exempt", and a mixed vector has sampled elements that must not be
        exempt.  Valid after stage 3.
        """
        out = {}
        for comp in self.active_components.values():
            for name, raw in getattr(comp, "manifest", {}).items():
                entry = interpret_manifest_entry(raw)
                if not entry.names_expression:
                    continue
                n_elements = comp.n_elements
                if entry.shape:
                    shape = entry.shape
                    n_elements = int(
                        np.prod(shape)
                        if isinstance(shape, tuple)
                        else int(shape)
                    )
                cfg = self.config_manager.resolve(
                    comp.prefix, name, shape=(comp.n_elements,)
                )
                mask = np.zeros(n_elements, dtype=bool)
                for sel in entry.expression_configs(
                    cfg.get("expressions", {}),
                    n_elements=n_elements,
                    where=f"{comp.prefix}.{name}",
                ):
                    mask |= (
                        np.ones(n_elements, dtype=bool)
                        if sel.mask is None
                        else sel.mask
                    )
                if mask.any():
                    out[(comp.prefix, name)] = mask
        return out

    def _declared_engine_roles(self):
        """What a stage 1-3 ``probe_start`` can know about roles: the roles
        of the elements of components that have DECLARED a manifest, as
        ``(roles, registered_prefixes, unknown_paths)``.

        Before stage 4 the relaxation engine runs without roles
        (``ConfigManager.engine_roles`` is None) and guesses each path's role
        from defaults.yaml.  The guess cannot tell a parameterization's
        sampled coordinates from its alternatives: orbit.vcve, secosw and
        sesinw all declare bounds and an init_scale, so all three read as
        sampled, their defaults.yaml starts (0.99, 0.01, 0.01) disagree, and
        the probe settles the disagreement by moving them -- e to 1.000006
        on examples/kelt4 under the init_scale noise test, past the e < 1
        no single bound expresses.  A component registered at stage 3 has
        said which it samples; this hands that to the probe.

        A registered DERIVED element whose expression reads a component
        that has NOT registered yet is left UNKNOWN (the probe guesses it):
        its role says where its value comes from, and the producer's role
        is still a guess -- a fitmurel lens proper motion is derived from
        the event's mu_rel, which the guess would read as derived too,
        leaving the chain with no seed at all.
        """
        registered = {
            comp.prefix
            for comp in self.active_components.values()
            if getattr(comp, "manifest", None)
        }
        roles = self._engine_roles()
        prefixes = {c.prefix for c in self.active_components.values()}
        unknown = set()
        for comp in self.active_components.values():
            if comp.prefix not in registered:
                continue
            for name, raw in comp.manifest.items():
                entry = interpret_manifest_entry(raw)
                if not entry.names_expression:
                    continue
                n_elements = comp.n_elements
                if entry.shape:
                    shape = entry.shape
                    n_elements = int(
                        np.prod(shape)
                        if isinstance(shape, tuple)
                        else int(shape)
                    )
                cfg = self.config_manager.resolve(
                    comp.prefix, name, shape=(comp.n_elements,)
                )
                for sel in entry.expression_configs(
                    cfg.get("expressions", {}),
                    n_elements=n_elements,
                    where=f"{comp.prefix}.{name}",
                ):
                    reads = {
                        str(dep).split(".")[0]
                        for dep in sel.config.get("deps", [])
                        if "." in str(dep)
                    }
                    if not (reads & (prefixes - registered)):
                        continue
                    for i in range(n_elements):
                        if sel.mask is None or bool(
                            np.atleast_1d(sel.mask)[i]
                        ):
                            unknown.add(f"{comp.prefix}.{i}.{name}")
        return roles, registered, unknown

    def _engine_roles(self):
        """``{internal_path: "sampled" | "derived" | "inactive"}`` for every
        element a manifest declares -- what the relaxation engine needs to
        tell a SEED from a value that cannot reach the model (review
        3.14.22).  Valid after stage 3.

        Derived means any expression element, reported ones included
        (``derived_elements``); inactive the ``mask`` complement
        (``active_elements``); everything else declared is sampled, a pinned
        (``sigma: 0``) element included -- its start IS its model value.
        Paths use the engine's spelling, ``comp.<i>.param``.
        """
        derived = self.derived_elements()
        active = self.active_elements()
        roles = {}
        system_config = self.config_manager.system_config
        for comp in self.active_components.values():
            listed = isinstance(system_config.get(comp.prefix), list)
            for name, raw in getattr(comp, "manifest", {}).items():
                entry = interpret_manifest_entry(raw)
                n_elements = comp.n_elements
                if entry.shape:
                    shape = entry.shape
                    n_elements = int(
                        np.prod(shape)
                        if isinstance(shape, tuple)
                        else int(shape)
                    )
                d_mask = derived.get((comp.prefix, name))
                a_mask = active.get((comp.prefix, name))
                for i in range(n_elements):
                    if d_mask is not None and bool(np.atleast_1d(d_mask)[i]):
                        role = "derived"
                    elif a_mask is not None and not bool(
                        np.atleast_1d(a_mask)[i]
                    ):
                        role = "inactive"
                    else:
                        role = "sampled"
                    roles[f"{comp.prefix}.{i}.{name}"] = role
                    if not listed and n_elements == 1:
                        # A flat-dict component's hints are 2-part
                        # (_assert_canonical_engine_paths), while its
                        # relation symbols are instantiated at index 0.
                        roles[f"{comp.prefix}.{name}"] = role
        return roles

    def active_elements(self):
        """``(component_prefix, param_name) -> boolean mask`` of ACTIVE elements.

        The complement is the INACTIVE role: elements that are not parameters of
        their instance's parameterization (a non-MIST star's EEP).  Only entries
        that actually mask something appear, so a caller can treat a missing key
        as "every element active".  Valid after stage 3, and the reporting
        layer's authority for what to leave out of a table.
        """
        out = {}
        for comp in self.active_components.values():
            for name, raw in getattr(comp, "manifest", {}).items():
                entry = interpret_manifest_entry(raw)
                if entry.options.get("mask") is None:
                    continue
                n_elements = comp.n_elements
                if entry.shape:
                    shape = entry.shape
                    n_elements = int(
                        np.prod(shape)
                        if isinstance(shape, tuple)
                        else int(shape)
                    )
                out[(comp.prefix, name)] = entry.activity_mask(
                    n_elements, where=f"{comp.prefix}.{name}"
                )
        return out

    def manifest_overrides(self):
        """``(component_prefix, param_name) -> the manifest "overrides" dict``.

        The third of the after-prepare() tables a reporting consumer needs
        (with :meth:`derived_elements` and :meth:`active_elements`), and for
        the same reason: what the BUILD does is decided by the manifest, and a
        report that re-derives it from the config alone disagrees.
        ``"overrides"`` is how a component supplies per-element defaults the
        user may still beat -- including the ``sigma: 0`` pin on a GP
        hyperparameter of a file that asked for no GP, a robust-likelihood
        parameter of a file with no ``likelihood:``, or an unread
        limb-darkening coefficient.  ``ConfigManager.resolve`` applies them
        only when handed them (``Component.add_parameter`` does), so
        ``export_solution`` reported every such element as free until it was
        given this.  Only entries that carry overrides appear.  Valid after
        stage 2.
        """
        out = {}
        for comp in self.active_components.values():
            for name, raw in getattr(comp, "manifest", {}).items():
                overrides = interpret_manifest_entry(raw).options.get(
                    "overrides"
                )
                if overrides:
                    out[(comp.prefix, name)] = overrides
        return out

    def build_likelihood(self, model, system):
        pass

    @property
    def prefix(self) -> str:
        return "system"

    def register_parameters(self, system):
        pass

    def register_element_slice_check(
        self, where, func_name, idx, sliced_expr, full_expr
    ):
        """Record a sliced per-element expression for start-point verification.

        Called by ``Component._element_expression`` when an expression supplies
        a SUBSET of a parameter's elements and its dependencies were therefore
        sliced.  Slicing is only sound if the physics is elementwise in those
        deps; the alignment of the deps themselves is proven statically, but
        "elementwise" is a property of the function, and a function that sums or
        contracts over the element axis would return something else entirely
        from sliced inputs.  So both graphs are kept and compared numerically at
        the start point (``verify_element_slices``), where real values exist --
        dummy inputs could agree by accident, and evaluating a random variable
        would draw from its prior instead of reading the start.
        """
        self._element_slice_checks.append(
            {
                "where": where,
                "func_name": func_name,
                "idx": np.asarray(idx, dtype=int),
                "sliced": sliced_expr,
                "full": full_expr,
            }
        )

    def verify_element_slices(self, model, rtol=1e-9, atol=1e-12):
        """Check every sliced per-element expression against the full one.

        One compiled function over all the checks, evaluated at the start point.
        A mismatch RAISES, naming the parameter and the physics function: it
        means the function is not elementwise in its dependencies, so the
        elements one instance's parameterization computed were derived from
        another instance's numbers -- wrong values with no other symptom.

        NaN is treated as agreement ONLY when both sides are NaN at the same
        entry; a NaN that appears in just one of them is a real disagreement.
        """
        checks = self._element_slice_checks
        if not checks:
            return 0
        outputs = []
        for chk in checks:
            full = pt.as_tensor_variable(chk["full"]())
            sliced = pt.as_tensor_variable(chk["sliced"]())
            take = pt.as_tensor_variable(chk["idx"].astype("int32"))
            outputs.append(full[take] if full.ndim else full)
            outputs.append(sliced if sliced.ndim else sliced)
        # The expressions were built against the model's random variables, but
        # a point maps the VALUE variables; without this substitution the
        # compiled function asks for an unnamed RV input the point cannot fill.
        outputs = model.replace_rvs_by_values(outputs)
        # inputs=model.value_vars, not the default (whatever the outputs need):
        # a point carries EVERY value variable, and a function compiled for a
        # subset rejects the rest ("Too many parameter passed").
        fn = model.compile_fn(
            outputs,
            inputs=model.value_vars,
            point_fn=True,
            on_unused_input="ignore",
        )
        values = fn(self.get_raw_start(model))
        for k, chk in enumerate(checks):
            a = np.atleast_1d(np.asarray(values[2 * k], dtype=float))
            b = np.atleast_1d(np.asarray(values[2 * k + 1], dtype=float))
            both_nan = np.isnan(a) & np.isnan(b)
            if a.shape != b.shape or not np.allclose(
                np.where(both_nan, 0.0, a),
                np.where(both_nan, 0.0, b),
                rtol=rtol,
                atol=atol,
                equal_nan=False,
            ):
                raise ValueError(
                    f"[{chk['where']}] the physics function "
                    f"'{chk['func_name']}' is not elementwise in its "
                    f"dependencies: evaluated on the dependencies sliced to "
                    f"element(s) {chk['idx'].tolist()} it gives {b.tolist()}, "
                    f"but evaluated on the full vectors and then indexed it "
                    f"gives {a.tolist()}. A per-element parameterization "
                    f"switch slices the dependencies so an instance that did "
                    f"not choose this parameterization cannot poison the "
                    f"result, which is only valid for an elementwise "
                    f"function. Give the expression a form that treats each "
                    f"element independently."
                )
        return len(checks)

    def register_branch_alternative(self, label, replacements, weight=0.5):
        """Declare one alternative value of a many-to-one parameterization.

        A component calls this when the coordinate it samples does not determine
        its physical quantity uniquely -- today only the V_c/V_e eccentricity,
        whose inversion is a quadratic with two roots (Eastman 2024 eq 5).
        ``replacements`` maps the node the model was BUILT with to the node the
        alternative branch would have used; ``label`` names the branch for logs.

        Two branches may name the SAME node -- two V_c/V_e orbits are two
        elements of one ``ecc`` vector, so they do -- and the mixture then has to
        apply both at once.  That works only if each replacement is written
        RELATIVE to the node it replaces (``set_subtensor(ecc[i], ...)``, not a
        node built from scratch), which is what lets ``_add_branch_mixtures``
        compose them by substituting one after the other.  It checks, because
        the failure is silent: merging the two into one dict, as the first
        version did, kept whichever was declared last and quietly marginalized
        over 3 of the 4 combinations.

        ``_add_branch_mixtures`` then marginalizes the likelihood over the
        branches instead of letting the component choose one.  That is the whole
        point: the paper picks a root with a discrete sign parameter, which for a
        gradient sampler means a piecewise-constant coordinate and a logp that
        jumps -- and picking the "physical" root instead means a choice that
        depends on the current parameters, i.e. the same discontinuity wearing a
        different hat.  Marginalizing is smooth, and it is also the honest
        statement: the data do not say which root is real.
        """
        replacements = dict(replacements)
        claimed = {
            key
            for branch in self._branch_alternatives
            for key in branch["replacements"]
        }
        for key, value in replacements.items():
            if key in claimed and key not in ancestors([value]):
                raise ValueError(
                    f"[system] branch '{label}' replaces node "
                    f"'{key.name or key}', which another branch also replaces, "
                    f"with an expression that does not read it. Two branches "
                    f"can only be applied together when each is written "
                    f"relative to the node it replaces (e.g. "
                    f"set_subtensor(node[i], ...)); as written, one of the two "
                    f"substitutions would be lost and the mixture would cover "
                    f"fewer than 2^k combinations."
                )
        self._branch_alternatives.append(
            {
                "label": label,
                "replacements": replacements,
                "weight": weight,
            }
        )

    @staticmethod
    def _check_branch_replacements_reach_the_model(model, branches, l_ref):
        """Raise unless every declared branch can actually move this logp.

        A replaced node that no logp term reads is LEGAL -- substituting a
        node into a graph that does not contain it is the identity -- and it
        is not rare: a V_c/V_e orbit with no data replaces its clipped `ecc`,
        which only a likelihood consumes, alongside the unclipped root and the
        Jacobian, which its own prior potentials always read (review 2.8.15).
        The mixture then marginalizes the PRIOR over both roots, which is what
        a prior-only fit must sample, and the report (exozippy/branches.py)
        still substitutes `ecc` into the Deterministics that read it.

        Two shapes of "unused" are NOT legal, because each is a bookkeeping
        bug that would otherwise turn the mixture into a silent no-op:

        * a replaced node that does not descend from any free variable of
          this model -- one left over from a previous build (3.14.12) or never
          wired to a parameter -- so the substitution reaches nothing;
        * a branch NONE of whose replaced nodes any term reads: its
          combinations would duplicate their complements, i.e. no branch.
        """
        present = set(ancestors([l_ref]))
        free = set(model.free_RVs)
        for branch in branches:
            keys = list(branch["replacements"])
            for key in keys:
                if key not in present and not (set(ancestors([key])) & free):
                    raise ValueError(
                        f"[system] branch '{branch['label']}' replaces node "
                        f"'{key.name or key}', which does not descend from "
                        f"any free variable of this model -- a node from a "
                        f"previous build, or one never wired to a parameter. "
                        f"The substitution would reach nothing."
                    )
            if not any(key in present for key in keys):
                raise ValueError(
                    f"[system] branch '{branch['label']}' replaces "
                    f"{sorted(k.name or str(k) for k in keys)}, none of which "
                    f"any likelihood term or potential reads, so the branch "
                    f"cannot change the logp: it was declared against nodes "
                    f"the model does not consume."
                )

    def _add_branch_mixtures(self, model):
        """Marginalize the likelihood over every declared branch alternative.

        For k declared branches this adds ONE potential covering all 2^k
        combinations::

            total = logsumexp_over_combinations(log w_c + L_c)

        where ``L_c`` is the sum of every model term with that combination's
        nodes substituted, and ``w_c`` the product of the branch weights.  It is
        built as ``logsumexp(...) - L_ref``, because PyMC has already added
        ``L_ref`` (the as-built terms): the difference cancels it exactly, so no
        component has to know this is happening and no term is counted twice.

        Two properties fall out of substituting into the WHOLE term sum, and
        both are wanted:

        * Any term that does not depend on the substituted nodes appears in
          every branch identically and factors straight out of the logsumexp --
          so the mixture is over exactly the terms that care.
        * Any PRIOR term that does depend on them (the V_c/V_e Jacobian, the
          eccentricity collision bound, and a future orbit-crossing penalty
          coupling two orbits) is replicated per branch, which makes each
          branch's weight ``log w + log|J| + barriers`` -- the form review 8.4.4
          specifies for folded likelihoods, for free.

        Cost is 2^k evaluations of the whole logp, so it is logged, and a
        warning names the multiplier past two branches.
        """
        from pytensor.graph.replace import graph_replace

        branches = list(self._branch_alternatives)
        if not branches:
            return 0

        # RV-level terms, deliberately not model.logp(): that graph has already
        # had the random variables rewritten into value variables, so the nodes
        # a component handed us are no longer in it and graph_replace would find
        # nothing to replace.  Potentials and observed logps are stored
        # RV-level, and PyMC converts them consistently at logp time.
        terms = [
            pm.logp(rv, model.rvs_to_values[rv]).sum()
            for rv in model.observed_RVs
        ]
        terms += [pt.sum(p) for p in model.potentials]
        if not terms:
            logger.warning(
                "[system] branch alternatives were declared (%s) but the model "
                "has no likelihood terms to marginalize; skipping the mixture.",
                ", ".join(b["label"] for b in branches),
            )
            return 0
        l_ref = terms[0] if len(terms) == 1 else pt.add(*terms)
        self._check_branch_replacements_reach_the_model(model, branches, l_ref)

        n_comb = 2 ** len(branches)
        labels = ", ".join(b["label"] for b in branches)
        if len(branches) > 2:
            logger.warning(
                "[system] %d branch alternatives (%s) means the likelihood is "
                "evaluated %d times per step (2^%d) -- every combination of "
                "roots. Set 'fitvcve: false' on the orbits that do not need it "
                "to bring that down.",
                len(branches),
                labels,
                n_comb,
                len(branches),
            )
        else:
            logger.debug(
                "[system] marginalizing the likelihood over %d branch "
                "combination(s) (%s).",
                n_comb,
                labels,
            )

        pieces = []
        combos = []
        for combo in range(n_comb):
            term = l_ref
            log_w = 0.0
            applied = []
            for bit, branch in enumerate(branches):
                if combo & (1 << bit):
                    applied.append(branch["replacements"])
                    # One substitution at a time, NOT one merged dict: two
                    # branches routinely name the same node (two V_c/V_e orbits
                    # are two elements of one `ecc` vector), and merging kept
                    # only the last, silently marginalizing over 3 of the 4
                    # combinations.  Applied in sequence, the second pass
                    # rewrites the first's `set_subtensor` base too, so both
                    # elements land -- which is why register_branch_alternative
                    # requires a replacement to read the node it replaces.
                    #
                    # Only the keys this term still READS are passed: a node no
                    # term consumes cannot change it, so dropping it is exactly
                    # the identity (graph_replace refuses an unused key).  That
                    # is a prior-only V_c/V_e orbit's `ecc`, which only a
                    # likelihood reads (review 2.8.15); the check above has
                    # proven every such key is a live node of this model.
                    present = set(ancestors([term]))
                    term = graph_replace(
                        term,
                        {
                            key: value
                            for key, value in branch["replacements"].items()
                            if key in present
                        },
                    )
                    log_w += float(np.log(branch["weight"]))
                else:
                    log_w += float(np.log1p(-branch["weight"]))
            pieces.append(term + log_w)
            combos.append(applied)

        # Kept for the REPORT (exozippy/branches.py): each draw's branch
        # combination is drawn from exactly these per-combination terms --
        # the ones the logaddexp below combines -- and every branch-dependent
        # quantity is then re-evaluated under that combination's substitution
        # sequence.  The same objects, so the report cannot drift from the
        # likelihood it reports on.
        self._branch_combination_terms = pieces
        self._branch_combination_replacements = combos

        total = pieces[0]
        for piece in pieces[1:]:
            total = pt.logaddexp(total, piece)
        pm.Potential("branch_mixture", total - l_ref)
        return n_comb

    def build_model(self):
        """Constructs the PyMC probabilistic model for the entire system."""
        self._element_slice_checks = []
        self._branch_alternatives = []
        self._branch_combination_terms = []
        self._branch_combination_replacements = []
        with pm.Model() as model:
            # Stage 5: Automatic PyTensor Map Conversion
            # Convert logical numpy arrays into PyTensor variables for the graph
            for comp in self.active_components.values():
                # Every node a component stashed belongs to the PREVIOUS
                # model; drop them before anything can read one (3.14.12).
                comp.reset_build_caches()
                comp.build_tensor_maps()

            # Build order for stage 6: topological sort
            # Fetch the dynamic, component-agnostic build order driven by the physics dependency graph
            pymc_build_order = determine_pymc_build_order(
                self.active_components, self.config_manager
            )

            # Stage 6: Linearly materialize the nodes node-by-node
            for param_path in pymc_build_order:
                comp_name, param_name = param_path.split(".", 1)
                if comp_name in self.active_components:
                    comp = self.active_components[comp_name]
                    if param_name in getattr(comp, "manifest", {}):
                        comp.add_parameter(model, param_name, self)

            # Warn about user-defined parameter links whose target was never
            # materialized (e.g. star.A.age linked in the params file, but the
            # current model configuration does not build 'age').
            for target in getattr(self.config_manager, "links", {}):
                t_comp, t_param = target.split(".")[0], target.split(".")[-1]
                comp = self.active_components.get(t_comp)
                if comp is None or not isinstance(
                    getattr(comp, t_param, None), Parameter
                ):
                    logger.warning(
                        f"Parameter link on '{target}' had no effect: "
                        f"'{t_comp}.{t_param}' is not built by the current model "
                        f"configuration."
                    )

            # Stage 6b: choices that need the model AT THE START but shape
            # the likelihood graph (Component.prepare_likelihood; the
            # automatic exposure ninterp, components/instrument.md), made
            # before any likelihood exists so they cost no rebuild.
            for comp in self.active_components.values():
                comp.prepare_likelihood(model, self)

            # Stage 7: LIKELIHOOD
            for comp in self.active_components.values():
                comp.build_likelihood(model, system=self)

            # After stage 7: REPORTED elements.  Deliberately
            # after stage 7: a reported element is consumed by nothing, so
            # every consumer in stages 6-7 has already read the phase-1 tensor
            # -- which is what makes the per-parameter cycle these expressions
            # would otherwise create dissolve.  See
            # Component.finalize_reported and Parameter.finalize_deferred.
            for comp in self.active_components.values():
                finalize = getattr(comp, "finalize_reported", None)
                if callable(finalize):
                    finalize(model, system=self)

            # After stage 7: BRANCH MIXTURES.  A component whose parameterization is
            # many-to-one (today: the V_c/V_e eccentricity, whose inversion is
            # quadratic) declares its alternative nodes and the likelihood is
            # marginalized over them here.  Must come last: it snapshots every
            # term the model has, so every term has to exist first.
            self._add_branch_mixtures(model)

        # A params key that matched NO parameter is reported HERE, because
        # this is the first point at which every caller can be told
        # (review 2.3.16).  See _warn_unmatched_user_params.
        self._warn_unmatched_user_params(model)

        # Mixed-parameterization vectors only: verify that each sliced
        # expression agrees with the unsliced one on the elements it supplies,
        # at the start point.  No-op (and no compile) for a model without one.
        self.verify_element_slices(model)

        self.compile_plotter_functions(model)
        return model

    def check_at_point(self, model, point, where):
        """Re-check every component's build-time choices at ``point`` (raw)
        -- ``where`` "polished" or "median" (``Component.check_at_point``).
        Returns True when some component revised a choice and the model must
        be rebuilt (``rebuild_carrying_start``) before sampling."""
        changed = False
        for comp in self.active_components.values():
            changed |= bool(comp.check_at_point(model, self, point, where))
        return changed

    def checks_at_point(self):
        """Whether any component re-checks a build choice at a point."""
        return any(
            c.checks_at_point() for c in self.active_components.values()
        )

    def build_choices(self):
        """``{component prefix: choices}`` for every component that settled
        a data-dependent build choice (``Component.build_choices``)."""
        out = {}
        for comp in self.active_components.values():
            ch = comp.build_choices()
            if ch:
                out[comp.prefix] = ch
        return out

    def restore_build_choices(self, choices):
        """Apply ``build_choices`` read back from a trace, before the build;
        a prefix this System has no component for RAISES."""
        by_prefix = {c.prefix: c for c in self.active_components.values()}
        for prefix, ch in (choices or {}).items():
            if prefix not in by_prefix:
                raise ValueError(
                    f"The trace records build choices for component "
                    f"{prefix!r}, which this config does not build."
                )
            by_prefix[prefix].restore_build_choices(ch)

    def rebuild_carrying_start(self, raw_start):
        """Rebuild the model with the SAME sampled parameters and carry
        ``raw_start`` (seed 0, the old model's raw coordinates) across as a
        PHYSICAL point, through the new model's own transforms
        (``apply_polished_starts``) -- what a revised build choice that
        changes no coordinate (an exposure node count) needs after the seed
        polish.  The caller must have LEFT the old model's context.
        Returns the new model."""
        old = {}
        for par in self.get_all_parameters():
            key = f"{par.label}_raw"
            if key in raw_start:
                old[par.label] = par.phys_from_raw(
                    np.asarray(raw_start[key], dtype=float)
                )
        model = self.build_model()
        new_raw = {}
        for par in self.get_all_parameters():
            if getattr(par, "_raw_transform", None) is None:
                continue
            if par.label not in old:
                raise ValueError(
                    f"[{par.label}] is sampled in the rebuilt model but not "
                    f"in the model it replaces: a rebuild that carries the "
                    f"start must not change the sampled parameters."
                )
            new_raw[f"{par.label}_raw"] = par.raw_from_initval(old[par.label])
        self.apply_polished_starts([new_raw], [0])
        return model

    def _warn_unmatched_user_params(self, model):
        """Report params-file keys that matched no parameter of this model.

        ONE AUTHORITY, MOVED -- not a new check.
        ``diagnostics.ModelAuditor.check_unused_yaml`` already owns the
        question ("check_unused_yaml owns unmatched keys" is written into
        ``check_user_starts``' own skip), carries the
        ``relation_symbol_paths`` exemption for a seed the relaxation engine
        consumes without building a parameter, and audits the per-entry
        sub-keys besides.  What was wrong was WHERE it was reported: from
        ``run.inspect_start``, i.e. run.py's startup reporting, so it fired
        for ``exozippy <config>`` and for nothing else.

        MEASURED, and it cost a run.  DC2018_128_tightpriors.params.yaml
        keyed a bound as ``lens.DC2018_128.t_0`` -- the RUN name, where the
        config declares ``lens: - name: "Lens"``.  The key matched nothing,
        the t_0 tightening (5.76 of that file's ~27.6 nats) was absent, and
        a nested-sampling job ran over an hour before the mistake was found
        by READING THE CONFIG.  ``examples/DC2018/dc18_fullns_pilot.py``
        drives the sampler directly, so run.py's warning never executed.  A
        params file is exactly where a silent no-op is most expensive: the
        whole point of the file is to constrain something.

        WHY THE STRICT NAMING CHECK DID NOT CATCH IT, since it looks like it
        should have: ``config.standardize_param_names`` DOES refuse a 3-part
        key naming an undeclared instance, but its accepted set is every
        ``name:`` declared by ANY list component, deliberately -- a
        component's per-element names may borrow another's (``source.<star
        name>.rho``).  The tightpriors config declares
        ``galacticmodel: - name: "DC2018_128"``, so the mis-keyed name was
        "declared" and passed.  Widening that check cannot fix this without
        breaking the borrowed-name spellings; reporting the residue here
        can.

        WHY HERE AND NOT ``finalize_user_params``, which the item proposed:
        ``Parameter`` objects are created in stage 6, so after ``prepare()``
        alone ``get_all_parameters()`` is EMPTY (measured) and the check has
        nothing to compare keys against.  ``build_model`` is the first place
        the answer exists, and every caller that samples passes through it.

        Once per System: a live System can legitimately be rebuilt (reviews
        1.5.2, 3.14.12) and the params file does not change between builds,
        so a second identical warning would be noise -- the GUI rebuilds on
        interaction.
        """
        if getattr(self, "_warned_unmatched_user_params", False):
            return []
        from .diagnostics import ModelAuditor

        try:
            unmatched = ModelAuditor(model, self, {}).check_unused_yaml()
        except Exception:
            # A diagnostic must never be the reason a model does not build.
            logger.debug("unmatched params-key audit failed", exc_info=True)
            return []
        self._warned_unmatched_user_params = True
        if unmatched:
            where = self.config_manager.param_file or "the params"
            logger.warning(
                f"{len(unmatched)} key(s) in {where} did not match any model "
                f"parameter and were NOT applied: "
                f"{', '.join(map(str, unmatched))}.\n"
                "Check their spelling against the startup table, or remove "
                "the ones for a component this config does not include."
            )
        return unmatched

    def get_all_parameters(self):
        """
        Extracts a flat list of all Parameter objects, respecting
        both Component and Parameter insertion order.
        """
        params = []
        for comp in self.get_all_components():
            # Use __dict__.values() to preserve the definition order from __init__/build_parameters
            for attr in comp.__dict__.values():
                if isinstance(attr, Parameter):
                    params.append(attr)
        return params

    def evidence_log_norm(self, breakdown=False):
        """Constant (nats) that normalizes the model logp's prior terms.

        The sum of every Parameter's ``evidence_log_norm_terms`` at the
        CURRENT whitening -- call it once the whitening the trace was
        sampled under is in place (it is, at report time).  Adding it to a
        bridge-sampling lnZ computed from ``model.compile_logp`` turns that
        lnZ into the normalized log evidence, comparable across runs (whose
        whitening scales differ) and across model architectures.  The
        model's sampled logp is left unnormalized on purpose: the constant
        moves nothing a sampler sees.  See
        ``Parameter.evidence_log_norm_terms`` for the terms and parameter.md
        for what is not covered.

        With ``breakdown=True`` returns ``(total, rows)``, rows being
        ``(label, element, kind, value)``.
        """
        total = 0.0
        rows = []
        for par in self.get_all_parameters():
            for i, kind, value in par.evidence_log_norm_terms():
                total += value
                rows.append((par.label, i, kind, value))
        return (total, rows) if breakdown else total

    def get_raw_start(self, model):
        """
        Build the raw-space starting point explicitly from each Parameter's
        stored raw_initval (set in build_pymc): 0 for logit-transformed
        elements (raw=0 maps to initval by construction) and
        (initval - mu)/sigma for Gaussian-path elements, so the physical
        starting value is always initval even when an explicit prior mean
        mu != initval.

        This used to OVERRIDE ``model.initial_point()`` -- the model's own
        start was frozen at RV creation and a seed polish never reached it,
        so every sampler branch had to be handed this dict by hand and the
        default NUTS branch forgot to (review 1.3.6).  It does not any more:
        ``recenter_whitening_anchor`` makes ``model.initial_point()`` equal
        to what this returns, ELEMENT FOR ELEMENT, by construction -- see
        that method for the two mechanisms.  So this is now the canonical
        ACCESSOR rather than a correction, kept because the whitening probe,
        PTDE, the seed ledger and the jitter all want the start keyed by raw
        variable and want it without a model context.  A mismatch between
        the two is a bug, and ``tests/test_nuts_start.py`` pins the equality.

        Every key of ``model.initial_point()`` is a ``<label>_raw`` variable
        ``Parameter.build_pymc`` created in the same call that set that
        Parameter's ``raw_initval``, one entry per sampled element.  So a key
        with no Parameter raises KeyError and a missing or mis-sized
        ``raw_initval`` raises ValueError (``Parameter.check_raw_size``,
        review 2.14.15).  Both used to become ``raw = 0`` silently, and every
        consumer of the start then agreed on the wrong start (review 2.3.22).
        """
        raw_start = model.initial_point()
        lookup = {p.label: p for p in self.get_all_parameters()}
        for key in raw_start:
            par = _parameter_for_raw_key(key, lookup)
            where = f"System.get_raw_start[{key}]"
            par.check_raw_size(raw_start[key], f"{where} model variable")
            raw_init = par.check_raw_size(
                par.raw_initval, f"{where} raw_initval"
            )
            raw_start[key] = raw_init.reshape(np.shape(raw_start[key]))
        return raw_start

    def jitter_raw_start(self, center, raw_scales, factor, rng):
        """One over-dispersed start, drawn in PHYSICAL space, returned as raw.

        Jittering directly in raw space -- center + factor*scale*N(0,1) -- looks
        natural but saturates the logit transform.  A raw element reaches its
        bound through `lower + span*sigmoid(lq)`, so what governs saturation is
        the jitter's width in lq (= factor * scale * init_scale_logit), not its
        width in raw.  Once that approaches ~3 the sigmoid folds both tails onto
        the bounds instead of spreading across them: measured on a [0,1]
        parameter, pileup within 1% of a bound goes 0.0000 -> 0.105 -> 0.276 as
        sigma/span goes 0.1 -> 0.3 -> 1.0, and a parameter whose logp is flat out
        to its bounds starts 31.5% of its chains within 1% of a bound where
        uniform wants 2.0%.  The flat case cannot be fixed by correcting the
        scale: its jitter width in lq is factor * 1.41 regardless of init_scale.

        Drawing in physical space from a Gaussian TRUNCATED to [lower, upper]
        reproduces what rejecting out-of-bounds draws would give, in closed form
        and with no rejection loop, and self-adapts across the whole range:
          - scale << span: truncation never bites -> plain factor-x
            over-dispersed Gaussian, unchanged.
          - scale ~ span:  truncated Gaussian, no pileup.
          - flat:          a Gaussian far wider than the interval, truncated,
                           IS uniform -- which is max entropy on a bounded
                           range, so over-dispersion correctly runs out there
                           rather than folding onto the bounds.
        Pileup never exceeds uniform's at any scale (worst measured 0.0196 vs
        uniform's 0.0200) because a truncated normal's density is monotone
        toward each bound.

        `raw_scales` holds the probe's per-element 0.5-nat step
        (whitening.probe_scales) in raw units; it is converted to a physical
        half-width through this parameter's own transform.  The probe scale
        measures the ACTUAL local posterior width including the likelihood --
        for a flat parameter it lands at 0.304*span independent of the
        whitening scale, which is exactly what makes the flat case come out
        uniform.  (After the startup whitening rescale these steps are ~1 by
        construction, but PTDE re-probes rather than assuming it.)

        Elements without a finite [lower, upper] pair are not logit-transformed
        (their raw -> physical map is linear and unbounded), so they keep plain
        Gaussian jitter; build_pymc's soft barriers handle any one-sided bound.
        """
        from scipy.stats import truncnorm

        lookup = {p.label: p for p in self.get_all_parameters()}
        out = {}
        for key, cval in center.items():
            name = key[: -len("_raw")] if key.endswith("_raw") else key
            par = lookup.get(name)
            tf = (
                getattr(par, "_raw_transform", None)
                if par is not None
                else None
            )
            shape = np.shape(cval)
            c = np.asarray(cval, dtype=float).reshape(-1)
            sc = np.asarray(raw_scales[key], dtype=float).reshape(-1)

            if tf is None or len(tf["sampled_idx"]) != c.size:
                # No frozen transform (or a shape we cannot line up): fall back
                # to the historical raw-space jitter.
                out[key] = np.asarray(cval, dtype=float) + (
                    factor
                    * np.asarray(raw_scales[key], dtype=float)
                    * rng.standard_normal(shape)
                )
                continue

            idx = tf["sampled_idx"]
            # Physical center, and the physical half-width spanned by one probe
            # scale either side of it -- measured through the real transform
            # rather than linearized, since the point is that it is nonlinear.
            p0 = par.phys_from_raw(c)
            p_hi = par.phys_from_raw(c + sc)
            p_lo = par.phys_from_raw(c - sc)

            new_phys = np.array(p0, dtype=float, copy=True)
            for j, i in enumerate(idx):
                half = 0.5 * abs(p_hi[i] - p_lo[i])
                s = factor * half
                if not np.isfinite(s) or s <= 0:
                    continue  # degenerate scale: start at the seed
                if not tf["use_logit"][i]:
                    new_phys[i] = p0[i] + s * rng.standard_normal()
                    continue
                lower, upper = tf["lowers"][i], tf["uppers"][i]
                a, b = (lower - p0[i]) / s, (upper - p0[i]) / s
                new_phys[i] = truncnorm.rvs(
                    a, b, loc=p0[i], scale=s, random_state=rng
                )

            raw_vec = par.raw_from_initval(new_phys)
            out[key] = np.asarray(raw_vec, dtype=float).reshape(shape)
        return out

    def get_raw_starts(self, model):
        """Multi-seed variant of get_raw_start (P4).

        Returns (starts, seed_indices): a list of raw-space start dicts (one per
        usable seed) and the parallel list of the original seed indices they
        came from.  seed 0 is always the canonical single start (identical to
        get_raw_start); additional seeds are built from the relaxation engine's
        per-seed solutions (config_manager.seed_resolved) by re-mapping each
        parameter's solved physical initval through its frozen forward transform
        (Parameter.raw_from_initval), so bounds/scale stay fixed at seed 0 and
        only the start position moves.

        A seed whose solved start violates a hard bound is logged and skipped
        entirely (a clipped start would sit in no posterior basin).  Falls back
        to a single-element list when no multi-seed solutions exist.
        """
        base = self.get_raw_start(model)
        seed_resolved = getattr(self.config_manager, "seed_resolved", None)
        if not seed_resolved or len(seed_resolved) <= 1:
            return [base], [0]

        lookup = {p.label: p for p in self.get_all_parameters()}
        starts, seed_indices = (
            [base],
            [0],
        )  # seed 0 == the canonical base start

        for k in range(1, len(seed_resolved)):
            resolved = seed_resolved[k]
            raw = {
                key: np.array(v, dtype=float, copy=True)
                for key, v in base.items()
            }
            violated = False
            for key in base:
                name = key[: -len("_raw")] if key.endswith("_raw") else key
                par = lookup.get(name)
                if par is None:
                    continue
                iv = self._seed_initvals_for(par, resolved)
                if iv is None:
                    continue  # not seeded: keep the seed-0 raw start
                try:
                    raw_vec = par.raw_from_initval(
                        iv, exact_logits=self._exact_logits_for(k, par, iv)
                    )
                except SeedBoundViolation as e:
                    logger.warning(
                        f"Multi-seed: seed {k} start violates a bound ({e}); "
                        f"skipping this seed (a clipped start is in no basin)."
                    )
                    violated = True
                    break
                if np.size(raw_vec) == np.size(base[key]):
                    raw[key] = raw_vec.reshape(np.shape(base[key]))
            if not violated:
                starts.append(raw)
                seed_indices.append(k)

        logger.debug(
            f"Multi-seed starts: {len(starts)}/{len(seed_resolved)} seeds "
            f"usable (seed indices {seed_indices})."
        )
        return starts, seed_indices

    def apply_polished_starts(self, polished_raws, seed_indices):
        """Adopt polished raw starts (polish.polish_raw_starts) as the
        canonical starts.

        Seed 0 is written into each Parameter's ``raw_initval`` -- which
        get_raw_start, get_mcmc_init, and the sampler initvals all read --
        and its physical values into ``Parameter.initval`` so the startup
        table and diagnostics report the polished start.  set_whitening
        keeps a nonzero raw_initval pinned to the same physical point
        through later rescales.  Seeds k > 0 are written back into
        config_manager.seed_resolved as physical (internal-unit) values, so
        get_raw_starts re-derives them through the frozen transform in
        whatever raw coordinates are current.

        ``polished_raws`` come from ``polish_raw_starts`` over the dicts
        ``get_raw_starts`` just built -- same keys, same sizes -- and
        ``seed_resolved`` holds an entry for every seed index it emitted.
        So a raw key with no Parameter (KeyError), a Parameter with no raw
        transform or a mis-sized polished vector (ValueError, through
        ``Parameter.check_raw_size``), and a seed k > 0 with no
        ``seed_resolved`` entry (ValueError) are upstream bugs and raise,
        naming the key, the seed and the sizes.  Each used to ``continue``,
        so the log reported the polish's lp gain while the sampled start
        and the startup table kept the UNPOLISHED value (review 2.3.23).
        """
        lookup = {p.label: p for p in self.get_all_parameters()}
        seed_resolved = self.config_manager.seed_resolved

        for s, raw in enumerate(polished_raws):
            k = seed_indices[s]
            for key, vec in raw.items():
                par = _parameter_for_raw_key(key, lookup)
                new_raw = par.check_raw_size(
                    vec,
                    f"System.apply_polished_starts[{key}, seed {k}] "
                    f"polished start",
                )
                tf = par._raw_transform
                phys = np.asarray(par.phys_from_raw(new_raw), dtype=float)

                if s == 0:
                    par.raw_initval = new_raw.copy()
                    n_elements = (
                        int(np.prod(par.shape))
                        if par.shape not in ((), None)
                        else 1
                    )
                    iv = np.asarray(
                        to_vec(
                            par.initval,
                            n_elements,
                            fill=np.nan,
                            where=f"{par.label}.initval",
                        ),
                        dtype=float,
                    )
                    for i in tf["sampled_idx"]:
                        iv[i] = phys[i]
                    par.initval = (
                        float(iv[0]) if par.shape in ((), None) else iv
                    )
                else:
                    n_resolved = (
                        0 if seed_resolved is None else len(seed_resolved)
                    )
                    if k >= n_resolved or seed_resolved[k] is None:
                        raise ValueError(
                            f"System.apply_polished_starts[{key}, seed {k}]: "
                            f"polished start for seed {k} has no "
                            f"config_manager.seed_resolved entry to write "
                            f"into ({n_resolved} seed solutions held); "
                            f"get_raw_starts only emits seeds that have one"
                        )
                    comp_type = par.label.split(".")[0]
                    param_name = par.label.split(".", 1)[1]
                    lqs = par.logits_from_raw(new_raw)
                    for i in tf["sampled_idx"]:
                        seed_resolved[k][f"{comp_type}.{i}.{param_name}"] = (
                            float(phys[i])
                        )
                        if tf["use_logit"][i]:
                            self._polished_seed_logits[(k, par.label, i)] = (
                                float(phys[i]),
                                float(lqs[i]),
                            )

    def _exact_logits_for(self, k, par, iv):
        """{element i: lq} for seed ``k``'s polished logit elements of ``par``.

        The physical value apply_polished_starts writes into seed_resolved
        does not round-trip through raw_from_initval near a wall: that path
        nudges q inward to q_floor (right for a start the engine or a user
        supplied, wrong for a point an optimizer reached) and loses digits of
        q = (v - lower)/span.  A polished seed whose element sat within
        q_floor of a bound came back several nats away (KMT-2019-BLG-0253,
        seed 1: +30 nats, caught by polish._check_round_boundary).  The logit
        coordinate lq is unchanged by re-centering and re-whitening, so it is
        carried instead.  It is used only while seed_resolved still holds the
        exact physical value it was stored with; any other value there is a
        writer this bookkeeping does not know about, and raises.
        """
        out = {}
        for i in par._raw_transform["sampled_idx"]:
            stored = self._polished_seed_logits.get((k, par.label, i))
            if stored is None:
                continue  # never polished: an engine or user start
            phys, lq = stored
            if float(iv[i]) != phys:
                raise RuntimeError(
                    f"System.get_raw_starts: seed {k} {par.label}[{i}] is "
                    f"{float(iv[i])!r} in config_manager.seed_resolved, but "
                    f"apply_polished_starts wrote {phys!r} there; something "
                    f"else rewrote a polished seed"
                )
            out[int(i)] = lq
        return out

    def recenter_whitening_anchor(self, model):
        """Make ``model.initial_point()`` the canonical start, structurally.

        Review 4.3.1.  Called once per fresh run, AFTER the seed polish and
        BEFORE the whitening probe, so the probe measures its contours around
        the start it is about to condition (`run.py`'s polish comment is the
        reason that ordering exists).  Idempotent, and a no-op on an
        unpolished run, where the two points already agree.

        ``raw`` means two different things on the two element paths, so one
        mechanism cannot serve both:

        1. LOGIT elements -- ``Parameter.recenter_on_start`` folds the
           displacement into the ANCHOR and zeroes ``raw_initval``.  Free:
           a logit element's raw coordinate is flat and section C's Jacobian
           alone makes its prior uniform, so the anchor is pure
           parameterization and moving it changes no density.
           ``raw = 0`` then IS the polished start.
        2. GAUSSIAN-PATH elements -- the center is NOT touched.  There
           ``raw ~ N(0,1)`` IS the prior and ``gaussian_mus`` is the prior
           mean whenever the user gave a ``mu``, so folding a start
           displacement into it would move the PRIOR: a change to the model,
           not to the coordinates.  Their nonzero ``raw_initval`` stays, and
           ``Model.set_initval`` is what carries it into the model's own
           initial point.

        With both in place ``model.initial_point()`` is correct by
        construction on every path, which is why no sampler branch has to be
        handed a start any more and why no future one can forget to: there is
        nothing to pass.  ``Model.set_initval`` is given the WHOLE raw vector
        (the logit entries are 0 by then), so a mixed vector needs no
        per-element plumbing.

        The RV is looked up from the model rather than held on the Parameter
        on purpose: a Parameter is pickled out to PTDE's worker pools, and a
        graph reference on it would travel with it.

        Returns ``{label: [element indices whose anchor moved]}`` for the
        parameters that moved, which is what the caller logs.
        """
        raw_rvs = {rv.name: rv for rv in model.free_RVs}
        moved = {}
        for par in self.get_all_parameters():
            recenter = getattr(par, "recenter_on_start", None)
            if recenter is not None:
                elements = recenter()
                if elements:
                    moved[par.label] = elements
            raw_init = getattr(par, "raw_initval", None)
            if raw_init is None:
                continue
            rv = raw_rvs.get(f"{par.label}_raw")
            if rv is None:
                continue
            model.set_initval(
                rv, np.asarray(raw_init, dtype=float).reshape(rv.shape.eval())
            )
        if moved:
            n = sum(len(v) for v in moved.values())
            logger.debug(
                f"Whitening anchor re-centered on the polished start: "
                f"{n} logit element(s) across {len(moved)} parameter(s) now "
                f"have raw = 0 at the start."
            )
        return moved

    def _seed_initvals_for(self, par, resolved):
        """Internal-unit initval vector for one Parameter under one seed's solved
        state, or None if that seed does not touch any of its elements."""
        comp_type = par.label.split(".")[0]
        param_name = par.label.split(".", 1)[1]
        n_elements = (
            int(np.prod(par.shape)) if par.shape not in ((), None) else 1
        )
        base_iv = to_vec(
            par.initval, n_elements, fill=np.nan, where=f"{par.label}.initval"
        )
        vals = np.array(base_iv, dtype=float).reshape(-1).copy()
        found = False
        for i in range(n_elements):
            path = f"{comp_type}.{i}.{param_name}"
            if path in resolved:
                vals[i] = resolved[path]
                found = True
        return vals if found else None

    def get_internal_point(self, model, raw_point):
        """Evaluates graph deterministics for plotting/physics without user-unit conversion."""
        output_vars = model.free_RVs + model.deterministics

        eval_fn = pytensor.function(
            inputs=model.free_RVs,
            outputs=output_vars,
            on_unused_input="ignore",
        )

        # Pull the values in the exact order the function expects them
        input_values = [raw_point[v.name] for v in model.free_RVs]

        physical_values = eval_fn(*input_values)

        return {
            var.name: val for var, val in zip(output_vars, physical_values)
        }

    def fold_degenerate_draws(self, idata, model):
        """Collapse exact label degeneracies in a posterior, in place.

        The one place a component gets to say "these two labels are the same
        physical solution" (review 1.8.3, whose case is the ascending node:
        with astrometry and no RVs, `(bigomega, omega, tc)` and
        `(bigomega+180, omega+180, tc')` are exactly degenerate).  Called
        ONCE, from `run.py`, at the seam between sampling and
        post-processing, so the convergence check, the mode reporter, the
        seed ledger, the tables and the plots all see the same folded draws
        -- folding per consumer is how they come to disagree, and a
        diagnostic computed on the unfolded coordinate lies in the direction
        of reporting non-convergence for chains that agree exactly.

        Component-agnostic, like every other hook here: a component opts in
        by defining `fold_node_degeneracy(posterior)` (returning True when
        anything moved) and nothing in `System` or `run.py` learns its name.

        A component rewrites only the RAW sampled coordinates; every
        Deterministic is regenerated from them here, in one pass.  That is
        the point of the split -- the alternative, flipping each derived
        variable by hand, needs a list of everything that moves, and such a
        list goes stale silently the next time one is added.

        Returns the NAMES it regenerated, which the caller needs because
        they come back in INTERNAL units while the posterior around them is
        already in the user's.  Empty when nothing moved.

        `sample_stats["lp"]` is deliberately left alone.  The two labels have
        the same PHYSICAL posterior density -- the observation term is
        identical and every prior term is symmetric under the reflection, both
        asserted in tests/test_node_degeneracy.py -- so a folded draw's stored
        lp is still its lp.  The RAW-space lp of the two labels differs only
        by tc's logit Jacobian (~1 nat on the test system: the moved tc sits
        at a different q), an artifact of the sampled coordinate rather than
        a density, and re-deriving lp from the folded raws would record the
        artifact instead of removing it.  (Before review 1.2.9 the artifact
        was the raw-cancellation clip's wall at |raw| = 1e4 -- tc's excursion
        reaches ~1e5 -- worth ~1e10 nats; the logit raw coordinate is flat
        now and that clip is gone.)

        Nothing here is caught (review 1.3.11).  A fold or a regeneration
        that fails is a code bug, and the wrap-up runs AFTER the trace is
        saved, so raising costs a `recompute_trace: false` rerun; logging
        and continuing instead reported both labels' draws, or folded raws
        beside unfolded derived columns, in every table and plot.

        Every variable that changes is REPLACED through the xarray API with
        a new array, never written through ``.values``: the buffer behind a
        sampler's posterior may be read-only (a JAX sampler's is), which is
        exactly how the swallowed crash happened.
        """
        posterior = idata.posterior
        moved = False
        for comp in self.active_components.values():
            fold = getattr(comp, "fold_node_degeneracy", None)
            if fold is None:
                continue
            moved = bool(fold(posterior)) or moved
        if not moved:
            return set()
        regenerated = pm.compute_deterministics(
            posterior,
            model=model,
            merge_dataset=False,
            progressbar=False,
        )
        for name in regenerated.data_vars:
            if name in posterior:
                posterior[name] = posterior[name].copy(
                    data=np.array(regenerated[name].values)
                )
        logger.debug(
            "degeneracy fold applied; %d deterministics regenerated.",
            len(regenerated.data_vars),
        )
        return {n for n in regenerated.data_vars if n in posterior}

    def distribute_posterior(self, idata):
        """Maps the traces from idata back to the individual Parameter objects."""
        posterior = az.extract(idata, keep_dataset=True)
        param_lookup = self.get_parameter_lookup()

        # Mode labels (outputs.modes.identify_modes) ride along in the
        # posterior group; keep them sample-aligned with every Parameter's
        # posterior so per-mode summaries can be computed downstream.
        # Draws labeled -1 are invalid (runaway/stuck chains rejected by
        # identify_modes) and must not contaminate any reported summary, so
        # they are dropped from the distributed posterior entirely.
        if "mode" in posterior:
            labels = np.asarray(posterior["mode"].values, dtype=int)
            if (labels < 0).any():
                keep = labels >= 0
                posterior = posterior.isel(sample=keep)
                labels = labels[keep]
                logger.debug(
                    f"distribute_posterior: dropped {int((~keep).sum())} "
                    f"invalid/unassigned draws flagged by mode identification"
                )
            self.mode_labels = labels
            self.n_modes = int(
                posterior["mode"].attrs.get("n_modes", labels.max() + 1)
            )
        else:
            self.mode_labels = None
            self.n_modes = 1

        # Dynamically discover all components (Stars, Planets, Orbits, Instruments, etc.)
        for attr_name, comp in self.__dict__.items():
            if isinstance(comp, Component) and comp is not self:
                self._set_comp_posterior(comp, posterior, param_lookup)

        # Periodic parameters (defaults.yaml `periodic:`) are recentered
        # about their mode by whole periods, so a posterior the branch cut
        # split in two -- omega at +/-180, tp at either end of the period --
        # is reported as the one distribution it is (EXOFASTv2's
        # exofast_recenter).  A SECOND pass, after every Parameter has its
        # draws, because an epoch's period is a sibling parameter's
        # posterior median and dir() order does not put `period` first.
        for param in param_lookup.values():
            if param.periodic is not None:
                param.recenter_posterior(param_lookup)

        # Epochs reported at the epoch least correlated with their period
        # (defaults.yaml `optimal_epoch:`; orbit.t0, EXOFASTv2's T_0).  After
        # every Parameter has its draws for the same reason as the pass
        # above: the period is a sibling's posterior.
        for param in param_lookup.values():
            if param.optimal_epoch is not None:
                param.shift_to_optimal_epoch(param_lookup)

    def _set_comp_posterior(self, component, posterior, param_lookup):
        for attr_name in dir(component):
            attr = getattr(component, attr_name)

            if isinstance(attr, Parameter):
                if attr.label in posterior:
                    # Case A: Named Deterministic in the trace (user units).
                    attr.posterior = posterior[attr.label]
                elif attr.expression is not None or attr.element_expressions:
                    # Case B: Not in the trace; evaluate the PyTensor expression.
                    # Pass param_lookup so generate_posterior converts user-unit
                    # inputs → internal → evaluates → back to user units.
                    #
                    # element_expressions belongs in this test as much as the
                    # whole-vector expression does: a vector every element of
                    # which is derived one element at a time has NEITHER a
                    # Deterministic in the trace (build_pymc only tracks a node
                    # when something is sampled) nor an `expression`, so it fell
                    # through both cases and the reporting layer showed its
                    # initval with blank errors (review 1.10.9).
                    # Parameter._element_expression_value decides what is
                    # actually evaluable; this test only has to let it be asked.
                    attr.posterior = attr.generate_posterior(
                        posterior, param_lookup=param_lookup
                    )

            # Recurse to children (Stars, Planets, etc.)
            elif isinstance(attr, Component) and attr is not component:
                self._set_comp_posterior(attr, posterior, param_lookup)

    def report_only_labels(self):
        """Labels of the Deterministics that exist only for trace durability.

        ``Parameter.report_only_node`` (review 2.6.14): a reported derived
        quantity is a node so the trace written before wrap-up carries it,
        but the consumers that enumerate the trace -- the burn-in/convergence
        scan, the global corner, the trace plots, the summary, the plotting
        draws -- leave these out and so see the variable set they always
        did.  Sorted, so the stamp written into the trace is deterministic.
        """
        return sorted(
            label
            for label, p in self.get_parameter_lookup().items()
            if p.report_only_node
        )

    def inactive_element_masks(self):
        """``{label: boolean ACTIVE mask}`` for every built Parameter that
        has an INACTIVE element.

        The answer is ``Parameter.element_is_active`` -- the predicate the
        startup table, the LaTeX table and ``<prefix>_results.csv`` already
        filter on, inherited inactivity included
        (``Component._inherit_inactivity``) -- asked once per element, so
        the consumers that enumerate the TRACE (the summary, the corners,
        the detailed trace plots; ``run.without_inactive``) leave out exactly
        the elements the tables leave out.  An inactive element is a
        bookkeeping pin, not a parameter of its instance, and reporting it
        as "constant at 0" was review 2.11.26.  A Parameter every element of
        which is active is absent.  Valid after ``build_model()``.
        """
        out = {}
        for label, p in self.get_parameter_lookup().items():
            mask = np.array(
                [p.element_is_active(i) for i in range(p._n_elements())],
                dtype=bool,
            )
            if not mask.all():
                out[label] = mask
        return out

    def restart_aliases(self):
        """``{sampled label: derived label}`` for every built Parameter whose
        defaults.yaml declares ``restart_as:`` (``orbit.tc_sampled`` ->
        ``orbit.tc``).  Stamped on the trace (``trace_meta.RESTART_AS_ATTR``)
        for mkparam, which writes the restart file's start value under the
        derived name -- what a user writes, and what the next fit re-reads to
        choose the same sampled epoch (run.md).  Sorted for a deterministic
        stamp.
        """
        out = {}
        for label, p in sorted(self.get_parameter_lookup().items()):
            if p.restart_as is not None:
                prefix = label.rsplit(".", 1)[0]
                out[label] = f"{prefix}.{p.restart_as}"
        return out

    def get_parameter_lookup(self):
        """
        Recursively finds all Parameter objects in the system and
        returns a flat dictionary mapped by their labels.
        """
        lookup = {}

        def walk(obj):
            # 1. Check if the object itself is a Parameter
            if isinstance(obj, Parameter):
                lookup[obj.label] = obj

            # 2. If it's a list (like self.planets), walk each item
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

            # 3. If it's a Component, look at all its attributes
            elif isinstance(obj, Component):
                # We use __dict__.values() to see everything inside the component
                for attr in obj.__dict__.values():
                    walk(attr)

        # Start the walk from the system itself
        walk(self)
        return lookup

    def get_all_components(self):
        """
        Yields each component in the system exactly once.
        This maintains the Star -> Orbit -> Planet -> Instrument order.
        """
        seen_components = set()

        def crawl(obj):
            # We only want to crawl the top-level attributes of the System
            # or the internal structure of a Component.

            # Use __dict__ to respect insertion order instead of dir() (alphabetical)
            for attr_name, attr in obj.__dict__.items():
                if attr_name.startswith("_"):
                    continue

                # 1. If it's a Component, yield it and its children
                if isinstance(attr, Component):
                    if id(attr) not in seen_components:
                        seen_components.add(id(attr))
                        yield attr
                        yield from crawl(attr)

                # 2. If it's a list of components (future-proofing)
                elif isinstance(attr, (list, tuple)):
                    for item in attr:
                        if (
                            isinstance(item, Component)
                            and id(item) not in seen_components
                        ):
                            seen_components.add(id(item))
                            yield item
                            yield from crawl(item)

        yield from crawl(self)

    def get_mcmc_init(self, model):
        """The sampler's start point, keyed by PyMC value-variable name.

        The whitened start is 0.0 for every logit element and
        ``(initval - mu)/sigma`` for a Gaussian-path one (see
        ``get_raw_start``); this forwards it through each RV's transform, so
        it is comparable to -- and after ``recenter_whitening_anchor``, equal
        to -- ``Model.initial_point()``.  Nothing passes it to a sampler as
        an ``initvals`` dict any more (review 4.3.1): the model's own initial
        point is the start.  Its consumer is the startup audit table, which
        reports the point the sampler will actually begin from.

        Returns only that dict.  It used to return three more things -- a
        vector of 1.0s sized by the total transformed dimension (for a NUTS
        ``scaling`` argument nothing has passed since PTDE replaced
        DEMetropolis), plus ``{label: initval}`` and ``{label: init_scale}``
        maps -- and the two physical maps were dead by construction: the one
        caller handed them straight to ``inspect_start``, which reads
        ``p.initval`` / ``p.init_scale`` off the Parameters itself.
        """
        transformed_inits = {}

        # 1. Map Unity Space (the sampler's world) to PyMC transformed values.
        # Only iterate free_RVs — observed RVs also appear in rvs_to_values but
        # are not sampled, and their (potentially large) shapes would corrupt
        # total_dims and the Metropolis proposal covariance.
        raw_start = self.get_raw_start(model)
        free_rvs = set(model.free_RVs)
        for rv, value_var in model.rvs_to_values.items():
            if rv not in free_rvs:
                continue
            # The unity start is 0.0 for logit params, (initval-mu)/sigma for
            # Gaussian-path params (see get_raw_start).
            unity_start = raw_start.get(
                value_var.name, np.zeros(rv.shape.eval(), dtype=float)
            )
            transform = model.rvs_to_transforms.get(rv)

            if transform is not None:
                # Forward the 0.0 through the interval/log math
                t_node = transform.forward(
                    pt.as_tensor_variable(unity_start), *rv.owner.inputs
                )
                transformed_inits[value_var.name] = t_node.eval()
            else:
                # No transform, raw == value
                transformed_inits[value_var.name] = unity_start

        return transformed_inits

    def compile_plotter_functions(self, model):
        """
        Gathers the global sampling parameters so components know
        the exact input signature required for their compiled functions,
        then tells each component to compile its own plotters.
        """
        all_params = self.get_all_parameters()
        # The compiled plotters take as inputs every parameter whose value is
        # NOT computable from the other inputs.  A vector whose instances chose
        # different parameterizations is derived on only some elements, and it
        # belongs here when it has a SAMPLED element: that element has no other
        # input, and the derived ones are read from the point, which carries
        # the whole Deterministic vector (build_pymc registers one exactly when
        # an element is sampled).  A vector with derived elements and NO
        # sampled one -- an inactive primary next to an orbit-derived
        # companion, as the lens component's `s`/`alpha`/`q` are in keplerian
        # mode -- has no Deterministic and is not in the point, so it must be
        # left in the graph and computed there.  Listing it as an input used to
        # feed it `p.initval` instead: a stale seed for the derived element
        # (the plotted q was the user's seed, not the model's), and for a
        # scalar initval a shape (1,) argument for a shape (n,) input, i.e. a
        # TypeError from the first start-point plot (examples/ob09020).
        # (Read from the build's own role masks, not from `expression is None`:
        # a fully derived vector may be declared per element too, and then its
        # `expression` field is None while every element is derived.)
        self.plot_params = [
            p
            for p in all_params
            if bool(np.any(np.atleast_1d(p.is_sampled)))
            or not bool(np.any(np.atleast_1d(p.is_derived)))
        ]
        # A node a branch alternative REPLACES (the V_c/V_e orbit's `ecc`) is
        # an input too, read from the point: computed in the plot graph it is
        # always the PRIMARY branch, while a posterior draw's value is the
        # branch that draw was assigned (exozippy/branches.py).  A point that
        # lacks it is refused in Component._point_to_plot_params rather than
        # silently fed the initval.
        branch_keys = {
            key
            for branch in self._branch_alternatives
            for key in branch["replacements"]
        }
        self.plot_branch_labels = set()
        for p in all_params:
            if p.value in branch_keys:
                self.plot_branch_labels.add(p.label)
                if p not in self.plot_params:
                    self.plot_params.append(p)

        # Delegate the actual compilation to the components
        for comp in self.active_components.values():
            comp.compile_plotters(model, system=self)
