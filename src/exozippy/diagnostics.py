import logging
from typing import Dict

import numpy as np
import pytensor
import pytensor.graph.basic
import pytensor.graph.traversal

from .components.parameter import derived_constraint_message
from .config import RESERVED_PARAM_KEYS, USER_PARAM_KEYS

logger = logging.getLogger(__name__)

# check_user_starts' noise floor.  A derived quantity reassembled through a
# different float path than the seed differs in the last bits; reporting
# that on every run would train people to skip the block that matters.
USER_START_RTOL = 1e-4
USER_START_ATOL = 1e-12
# Below this magnitude a start counts as zero for `polish_moves`, whose
# relative change is then the absolute one.
USER_START_ZERO = 1e-9

# Sub-keys that resolve() does NOT read but that legitimately appear in a
# params file, so warning about them would be a false positive:
#
#   derived -- ConfigManager.finalize_user_params injects it into its OWN
#   deepcopy of the entries when it writes a solved initval back.  The
#   auditor reads system.user_params, the file as written, so this normally
#   never appears there; it is accepted for the case where a caller of
#   run_fit(config, user_params=...) round-trips an exported dict.
_INERT_SUBKEYS = ("derived",)

# What check_unused_yaml accepts.  Derived from config.py's own vocabulary,
# never restated -- the two used to drift (see USER_PARAM_KEYS' comment).
VALID_SUBKEYS = frozenset(USER_PARAM_KEYS) | frozenset(_INERT_SUBKEYS)

# The pile-at-cap rule (review 8.6.3): an element whose upper bound is a
# flagged modelling cap (``Parameter.cap_alarm``) is reported when MORE than
# CAP_PILE_FRAC of its draws lie within the top CAP_TOP_FRAC of its
# [lower, upper] range.  Half the posterior in the top twentieth of the
# support is not a bounded parameter being sampled, it is a parameter that
# would leave if it could.
CAP_PILE_FRAC = 0.5
CAP_TOP_FRAC = 0.05


def cap_alarm_findings(system, pile_frac=CAP_PILE_FRAC, top_frac=CAP_TOP_FRAC):
    """Every sampled element whose posterior piles against a flagged cap.

    Component-agnostic and manifest-driven: the check reads nothing but
    ``Parameter.cap_alarm`` (set by the owning component through a manifest
    option) and the distributed posterior, so it never names a component
    or a parameter.  Call after ``System.distribute_posterior``.  Returns a
    list of dicts -- ``display`` (the user path, e.g.
    ``mulensinstrument.Roman_W149.out_scale``), ``label``, ``index``,
    ``cap`` and ``lower`` (USER units), ``unit`` and ``frac`` -- sorted by
    label then element, for ``log_cap_alarms`` and the modeling prose.
    """
    findings = []
    for p in system.get_all_parameters():
        n = int(np.prod(p.shape)) if getattr(p, "shape", ()) else 1
        n = max(
            n,
            int(np.atleast_1d(p.cap_alarm).size)
            if p.cap_alarm is not None
            else 1,
        )
        for i in range(n):
            if not p.element_cap_alarm(i):
                continue
            # A pinned or derived element cannot pile anywhere; only ask
            # once the build has written the roles (pre-build, assume free
            # so a synthetic posterior can be audited).
            if p._built_roles() and not p.element_is_sampled(i):
                continue
            frac = p.cap_saturation(i, top_frac=top_frac)
            if frac is None or frac <= pile_frac:
                continue
            findings.append(
                {
                    "display": p.get_display_label(i),
                    "label": p.label,
                    "index": i,
                    "cap": float(
                        p.from_internal(np.atleast_1d(p.upper)[i], index=i)
                    ),
                    "lower": float(
                        p.from_internal(np.atleast_1d(p.lower)[i], index=i)
                    ),
                    "unit": str(p.unit) if p.unit is not None else "",
                    "frac": frac,
                    "top_frac": top_frac,
                }
            )
    return findings


def log_cap_alarms(findings, log, top_frac=CAP_TOP_FRAC):
    """One WARNING per finding, naming the parameter, cap and remedy."""
    for f in findings:
        unit = f" {f['unit']}" if f.get("unit") else ""
        log.warning(
            "PILED AT CAP: %s has %.0f%% of its posterior draws within the "
            "top %.0f%% of its allowed range [%.4g, %.4g%s] -- the noise "
            "model wants more freedom than the cap allows.  Inspect the "
            "residuals of that data set; loosen `%s: {upper: ...}` in the "
            "params file only if the excess is NOT a real signal the model "
            "is missing (review 8.6.3: on DC2018 event 128 the uncapped "
            "mixture absorbed the caustic crossing).",
            f["display"],
            100.0 * f["frac"],
            100.0 * f.get("top_frac", top_frac),
            f["lower"],
            f["cap"],
            unit,
            f["display"],
        )


# A bound-pileup draw's physical value counts as AT a bound when it lies
# within this fraction of the element's [lower, upper] span of it.
BOUND_PILE_TOL_FRAC = 0.01


def _split_feature_dim(name):
    """``'a.b_raw[3]'`` -> ``('a.b_raw', 3)``; ``'a.b_raw'`` -> ``(.., 0)``."""
    if name.endswith("]") and "[" in name:
        base, _, j = name[:-1].rpartition("[")
        try:
            return base, int(j)
        except ValueError:
            pass
    return name, 0


def bound_pileup_findings(system, mode_report, tol_frac=BOUND_PILE_TOL_FRAC):
    """Resolve a mode report's bound-pileup dimensions to Parameters.

    ``identify_modes`` keeps a raw-z outlier whose lp is inside the bulk's
    lp range as VALID and records, per feature dimension, how many such
    draws were beyond raw-z there (``ModeReport.pileup_dims``).  It works
    from the trace alone, so it cannot name a bound; this does, from the
    System.  For each dimension it maps the ``<label>_raw[j]`` feature to
    its Parameter and element (through the build's ``sampled_idx``, since a
    raw vector holds only the FREE elements) and measures the fraction of
    the distributed posterior within ``tol_frac`` of the span of the lower
    and of the upper bound, in USER units (``from_internal``).  Call after
    ``System.distribute_posterior``.  Component-agnostic, like
    ``cap_alarm_findings``.  Returns a list of dicts -- ``dim``,
    ``display``, ``n_draws`` (pileup draws beyond raw-z there), ``lower``,
    ``upper``, ``unit``, ``frac_lower``, ``frac_upper`` (None when not
    measurable: no Parameter, no posterior, or an unbounded side).
    """
    dims = dict(getattr(mode_report, "pileup_dims", None) or {})
    if not dims:
        return []
    lookup = system.get_parameter_lookup()
    findings = []
    for dim, n in sorted(dims.items(), key=lambda kv: (-kv[1], kv[0])):
        raw_name, j = _split_feature_dim(dim)
        label = raw_name[: -len("_raw")] if raw_name.endswith("_raw") else None
        p = lookup.get(label) if label else None
        f = {
            "dim": dim,
            "display": dim,
            "n_draws": int(n),
            "lower": None,
            "upper": None,
            "unit": "",
            "frac_lower": None,
            "frac_upper": None,
        }
        if p is not None:
            transform = getattr(p, "_raw_transform", None) or {}
            sampled = transform.get("sampled_idx")
            i = (
                int(sampled[j])
                if sampled is not None and j < len(sampled)
                else j
            )
            f["display"] = p.get_display_label(i)
            f["unit"] = str(p.unit) if p.unit is not None else ""
            post = p.posterior
            if post is not None:
                arr = np.asarray(getattr(post, "values", post), dtype=float)
                draws = arr[i] if arr.ndim > 1 else arr
                draws = draws[np.isfinite(draws)]
            else:
                draws = np.array([])
            lo = hi = None
            if p.lower is not None:
                lo = float(p.from_internal(np.atleast_1d(p.lower)[i], index=i))
            if p.upper is not None:
                hi = float(p.from_internal(np.atleast_1d(p.upper)[i], index=i))
            f["lower"] = lo if lo is not None and np.isfinite(lo) else None
            f["upper"] = hi if hi is not None and np.isfinite(hi) else None
            if (
                draws.size
                and f["lower"] is not None
                and f["upper"] is not None
            ):
                tol = tol_frac * (f["upper"] - f["lower"])
                f["frac_lower"] = float(np.mean(draws <= f["lower"] + tol))
                f["frac_upper"] = float(np.mean(draws >= f["upper"] - tol))
        findings.append(f)
    return findings


def log_bound_pileups(findings, log, tol_frac=BOUND_PILE_TOL_FRAC):
    """One WARNING per bound-pileup dimension, naming the bound if known.

    An element whose posterior is measurably NOT at either bound (both
    fractions zero) is said so in its own words rather than as "PILED AT
    BOUND": on DC2018 event 217 the star proper motions (bounds +/-1e5
    mas/yr) were raw-z outliers with an ordinary lp but nowhere near a wall.
    """
    for f in findings:
        unit = f" {f['unit']}" if f.get("unit") else ""
        measured = f["frac_lower"] is not None and f["frac_upper"] is not None
        if not measured:
            head = "FAR IN THE SAMPLED COORDINATE"
            where = (
                "no finite [lower, upper] to compare against, so the "
                "excursion is in the sampled coordinate only"
            )
        else:
            at_bound = max(f["frac_lower"], f["frac_upper"]) > 0
            head = (
                "PILED AT BOUND"
                if at_bound
                else "FAR IN THE SAMPLED COORDINATE"
            )
            where = (
                f"{100 * f['frac_lower']:.1f}% of its posterior draws lie "
                f"within {100 * tol_frac:g}% of the span of its lower bound "
                f"{f['lower']:.4g}{unit} and {100 * f['frac_upper']:.1f}% "
                f"of its upper bound {f['upper']:.4g}{unit}"
            )
        log.warning(
            "%s: %s carried %d draws beyond the raw-z threshold with an "
            "ordinary lp, kept as valid posterior draws; %s.  A posterior "
            "against a bound is real mass there: if the bound is a "
            "modelling choice rather than a physical limit, widen it in the "
            "params file; if the run is short, these may be chains that "
            "have not yet equilibrated.",
            head,
            f["display"],
            f["n_draws"],
            where,
        )


class ModelAuditor:
    def __init__(self, model, system, transformed_inits):
        self.model = model
        self.system = system
        self.transformed_inits = transformed_inits
        self.param_lookup = system.get_parameter_lookup()
        self.user_params = system.user_params
        self.all_params = system.get_all_parameters()

        # Internal Filter Suffixes
        self.hidden_suffixes = [
            "_raw",
            "_raw_n",
            "_raw_u",
            "_interval__",
            "_log__",
            "__",
        ]

    def get_aggregated_logps(
        self,
    ) -> tuple[Dict[str, float], Dict[str, float]]:
        model_input_names = [v.name for v in self.model.value_vars]
        filtered_point = {
            k: v
            for k, v in self.transformed_inits.items()
            if k in model_input_names
        }
        raw_logps = self.model.point_logps(filtered_point)

        param_logps = {}
        other_nodes = {}

        # ONLY group logps for parameters that are actively being sampled.
        # Read per element (a vector whose instances chose different
        # parameterizations is derived on some elements and sampled on others,
        # and it does have a _raw node), from the build's own role masks rather
        # than from `expression is None` -- a fully derived vector declared per
        # element leaves that field None.
        sampled_labels = [
            p.label
            for p in self.all_params
            if not bool(np.all(np.atleast_1d(p.is_derived)))
        ]

        for node_name, lp in raw_logps.items():
            if any(node_name.endswith(s) for s in self.hidden_suffixes):
                continue

            clean_name = node_name
            for prefix in ["low_bound.", "up_bound.", "prior.", "user_prior."]:
                clean_name = clean_name.replace(prefix, "")

            if "." in clean_name and not clean_name.replace(".", "").isdigit():
                clean_name = ".".join(
                    [p for p in clean_name.split(".") if not p.isdigit()]
                )

            # If it's a bound/prior on a SAMPLED parameter, group it
            if clean_name in sampled_labels:
                param_logps[clean_name] = param_logps.get(clean_name, 0.0) + lp
            else:
                # Derived bounds, Likelihoods, and System constraints fall through to the bottom table
                other_nodes[node_name] = lp

        return param_logps, other_nodes

    def _engine_consumed(self, key):
        """True when a params key names a quantity the relaxation engine's
        relations know, even though no built Parameter carries the label.

        The concrete case (pre-existing, surfaced by the mulensevent split's
        stage-3 gate): a `source.<star>.rho` seed on a point-source event.
        finite_source is off so rho is not a model parameter -- but the
        symbolic map wires rho = theta_star/theta_E unconditionally, so the
        seed back-solves into the stellar chain and moves the starting
        theta_E (measured on DC2018_128: dropping the seed moved the start's
        data logp by 1.3 nats through the flux decomposition).  Reporting it
        "unused" invites deleting a load-bearing seed, which is worse than
        the noise it saves.

        Membership is tested against `relation_symbol_paths` -- the subset
        of the symbol map built from the components' get_symbol_map
        discovery.  NOT against `master_symbol_map`: finalize_user_params'
        fallback registers every unmapped user key there as a leaf symbol,
        so full-map membership is vacuously true for any typo and would
        destroy the check (measured: two injected typos both reported
        "consumed" through the full map).
        """
        cm = getattr(self.system, "config_manager", None)
        symbol_paths = getattr(cm, "relation_symbol_paths", None) or set()
        if key in symbol_paths:
            return True
        # Fold the name spelling (source.Source.rho) to the index form the
        # symbol map stores (source.0.rho).
        parts = str(key).split(".")
        if len(parts) != 3 or parts[1].isdigit():
            return False
        comp, inst, par = parts
        entries = (getattr(self.system, "config", None) or {}).get(comp)
        if not isinstance(entries, list):
            return False
        names = [
            e.get("name") if isinstance(e, dict) else None for e in entries
        ]
        if inst not in names:
            return False
        return f"{comp}.{names.index(inst)}.{par}" in symbol_paths

    def check_unused_yaml(self):
        """Returns keys in YAML that didn't match any built Parameter."""
        used_keys = set()
        for p in self.all_params:
            used_keys.add(p.label)
            n = np.prod(p.shape).astype(int) if p.shape != () else 1
            for i in range(n):
                used_keys.add(p.get_display_label(i))
                # Add index fallback (star.0.radius)
                used_keys.add(p.index_key(i))

        unused_items = []

        # 1. Top-Level Unused Keys (e.g., misspelled component names: "inst.HIRES.gama")
        #
        # RESERVED_PARAM_KEYS is exempt for the same reason "run" is, and the
        # exemption has to be HERE rather than upstream: this auditor reads
        # `system.user_params` -- the file exactly as written -- while
        # `ConfigManager` reads its own copy with the reserved keys already
        # split off.  Without this, `overdisperse:` (which mkparam writes into
        # every restart file) would be reported as a key that matched no
        # parameter, on every restart, forever.
        for k in self.user_params.keys():
            if (
                k not in used_keys
                and k != "run"
                and k not in RESERVED_PARAM_KEYS
                and not self._engine_consumed(k)
                and k not in self.system.config_manager.stale_owned_keys
            ):
                unused_items.append(k)

        # 2. Ignored Sub-Keys (e.g., spelled 'intival' instead of 'initval')
        # VALID_SUBKEYS is config.py's own vocabulary, not a second copy.
        for k, ov in self.user_params.items():
            if k in used_keys and isinstance(ov, dict):
                for sub_k in ov.keys():
                    if sub_k not in VALID_SUBKEYS:
                        unused_items.append(f"{k} -> '{sub_k}'")

        return unused_items

    def values_at_start(self, params):
        """What the model PRODUCES for each Parameter at the start point.

        ``{id(parameter): 1-D array in INTERNAL units}``, empty when the
        graph cannot be evaluated -- a diagnostic must never be the reason
        a fit does not start.

        This is the one place allowed to answer "what value does this node
        actually have at the start", and the reason it is a method rather
        than two copies of ten lines is that the obvious spellings are both
        wrong in the silent direction: ``p.value.eval()`` DRAWS FROM THE
        PRIOR (it evaluates the graph with its RVs still in place) and
        ``p.initval`` is the ledger, which is exactly the thing a caller
        here is usually checking the graph against.  Read at the start
        point means: replace the RVs by their value variables and feed
        ``transformed_inits``.

        ONE compiled function over the distinct nodes, because compiling
        per parameter would add a PyTensor compile to startup for every
        parameter asked about.  ``id()`` keys rather than labels: two
        parameters can share a label across models, and the caller already
        holds the objects.
        """
        distinct, nodes = [], []
        for p in params:
            node = getattr(p, "value", None)
            if node is None or any(q is p for q in distinct):
                continue
            distinct.append(p)
            nodes.append(node)
        if not nodes:
            return {}
        try:
            fn = pytensor.function(
                self.model.value_vars,
                self.model.replace_rvs_by_values(nodes),
                on_unused_input="ignore",
            )
            point = [
                self.transformed_inits[v.name] for v in self.model.value_vars
            ]
            produced = fn(*point)
        except Exception:
            return {}
        return {
            id(p): np.atleast_1d(np.asarray(v, dtype=float))
            for p, v in zip(distinct, produced)
        }

    def _derived_sources(self, p):
        """The SAMPLED parameters a derived value is computed FROM.

        Read off the GRAPH, like every other answer in
        ``check_user_starts``: the tensor ``build_pymc`` assembled is what
        the value actually consumes, so the names it reaches are the ones
        that can move it.  A manifest ``deps`` list would be the other
        candidate and is the wrong one -- it is what a component DECLARED,
        which is a statement about the build order rather than about this
        vector's value.

        Scope is the WHOLE VECTOR, deliberately.  A mixed vector (some
        instances derived, some sampled) has one built tensor, so a
        per-element answer would mean calling each ``ElementExpression``'s
        closure again outside the model context -- a rebuild, for a
        diagnostic, on a graph that may not be reconstructible there.  The
        superset is honest advice ("fix the sampled parameter(s) it is
        derived from") and costs one graph walk.

        Returns [] on anything unexpected: with no names the message falls
        back to naming the CLASS, which is what the ``sigma: 0`` warning
        this shares its wording with has always done.
        """
        try:
            node = getattr(p, "value", None)
            if not isinstance(node, pytensor.graph.basic.Variable):
                return []
            sampled = set()
            for q in self.all_params:
                if q is p:
                    continue
                n = int(np.prod(q.shape)) if q.shape != () else 1
                if any(q.element_is_sampled(i) for i in range(n)):
                    sampled.add(q.label)
            found = set()
            for anc in pytensor.graph.traversal.ancestors([node]):
                name = getattr(anc, "name", None)
                if not name:
                    continue
                # A sampled parameter reaches the graph as its own
                # Deterministic (named for the label) or, one step lower, as
                # the `<label>_raw` coordinate; the same suffix list the
                # logp grouping strips.
                for suffix in self.hidden_suffixes:
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                        break
                if name in sampled:
                    found.add(name)
            return sorted(found)
        except Exception:
            # A diagnostic must never be the reason a fit does not start.
            return []

    @staticmethod
    def _wrap_if_angle(diff, unit):
        """Degrees are periodic: 352.57 and -7.43 are the SAME start.

        Without this the report cried wolf on four shipped examples --
        bigomega and alpha pairs differing by exactly 360 -- and a warning
        block with false positives in it is one nobody reads.
        """
        if "deg" in str(unit or ""):
            return (diff + 180.0) % 360.0 - 180.0
        return diff

    def _user_start_targets(self):
        """The user-set initvals the start checks judge: [(key, param,
        element, requested_user_units)] for every numeric ``initval`` in the
        params file that names an ACTIVE element of a built parameter.

        Shared by ``check_user_starts`` (the contract) and
        ``user_start_values`` / ``polish_moves`` (the polish's own account),
        so the two reports agree on which keys are under test.
        """
        # Invert get_display_label -- the SAME mapping check_unused_yaml
        # builds, so the two checks agree on which key names which element
        # and all three user spellings (star.L1.mass / star.0.mass /
        # star.mass) land on one parameter.
        index = {}
        for p in self.all_params:
            n = int(np.prod(p.shape)) if p.shape != () else 1
            for i in range(n):
                index.setdefault(p.get_display_label(i), (p, i))
                index.setdefault(p.index_key(i), (p, i))
            index.setdefault(p.label, (p, 0))

        targets = []
        for key, entry in (self.user_params or {}).items():
            if not isinstance(entry, dict) or "initval" not in entry:
                continue
            requested = entry["initval"]
            if not isinstance(
                requested, (int, float, np.floating, np.integer)
            ) or isinstance(requested, bool):
                continue
            hit = index.get(key)
            if hit is None:
                continue  # check_unused_yaml owns unmatched keys
            p, i = hit
            # An inactive element is not built, so a mismatch there is a
            # statement about a parameterization the user did not choose.
            # The accessor, not the raw mask: the masks start as SCALAR and
            # only become vectors once build_pymc writes them.
            if not p.element_is_active(i):
                continue
            targets.append((key, p, i, float(requested)))
        return targets

    def user_start_values(self):
        """{params-file key: value the model PRODUCES at this auditor's
        start, in USER units} for every user-set initval -- the same
        targets ``check_user_starts`` judges, read off the compiled graph
        the same way.  Taken once at the BUILD start and once at the
        polished start, the two dicts are what ``polish_moves`` compares.
        Empty when the compile fails, like ``values_at_start``."""
        targets = self._user_start_targets()
        if not targets:
            return {}
        produced = self.values_at_start([p for _key, p, _i, _req in targets])
        out = {}
        for key, p, i, _requested in targets:
            arr = produced.get(id(p))
            if arr is None:
                continue
            j = min(i, arr.size - 1)
            out[key] = float(p.from_internal(arr[j], index=j))
        return out

    def polish_moves(self, build_values):
        """User-set starts the SEED POLISH moved: this auditor's (polished)
        start against ``build_values`` (``user_start_values`` taken at the
        build start), for every key the user set.

        Kept apart from ``check_user_starts`` on purpose.  That check is the
        user-start CONTRACT -- "the derivation produces your value or says
        why not" -- and it is judged at the build start, where the
        relaxation engine's output is what is under test.  The polish is a
        different actor: an optimizer that promotes the start to its basin
        optimum and is ENTITLED to leave a seed the derivation delivered
        exactly.  Until 2026-09-25 the contract check ran after the polish,
        so every seed the polish moved was reported as "your value was
        kept, but the derivation reproduces it only approximately" -- false
        on both counts (examples/ob09020: nine err_scale/q_source seeds the
        engine had delivered, reported as derivation misses after a DE
        polish moved them by up to +8800%).  A move is a fact about the
        seed's distance from THIS model's optimum, and is reported as one.

        Returns [{key, requested, build, polished, rel, absolute, n_sigma}]
        sorted worst-first by ``n_sigma`` (the move in units of the element's
        1-sigma width at the start, ``Parameter.start_width``; None for an
        element the sampler does not move), ``rel`` relative to the build
        value, skipping moves inside the same tolerance the contract check
        uses.
        """
        targets = self._user_start_targets()
        if not targets or not build_values:
            return []
        polished = self.user_start_values()
        moves = []
        for key, p, i, requested in targets:
            before = build_values.get(key)
            after = polished.get(key)
            if before is None or after is None:
                continue
            unit = getattr(p, "unit", "")
            diff = self._wrap_if_angle(after - before, unit)
            # A start at (or within rounding of) zero has no relative scale:
            # the move is then reported as an ABSOLUTE change ("rel" holds
            # the difference itself).  Dividing by a 1e-18 build value is
            # what printed "-707346329155310.38%" for a seed of 0.
            absolute = abs(before) <= USER_START_ZERO
            denom = 1.0 if absolute else abs(before)
            rel = diff / denom
            if abs(diff) <= USER_START_ATOL or abs(rel) <= USER_START_RTOL:
                continue
            # The move in units of the element's own 1-sigma width at the
            # start (Parameter.start_width, internal units -> user units the
            # way the startup table converts its Scale column), or None for
            # an element the sampler does not move (derived, pinned): its
            # move follows from the elements it is computed from.
            width = p.start_width(i)
            n_sigma = None
            if width is not None:
                width_user = abs(float(p.from_internal(width, index=i)))
                n_sigma = abs(diff) / width_user
            moves.append(
                {
                    "key": key,
                    "requested": requested,
                    "build": before,
                    "polished": after,
                    "rel": rel,
                    "absolute": absolute,
                    "n_sigma": n_sigma,
                }
            )
        moves.sort(
            key=lambda m: (
                -(m["n_sigma"] if m["n_sigma"] is not None else -1.0),
                -abs(m["rel"]),
            )
        )
        return moves

    def check_user_starts(self):
        """Every user-set initval, against what the built model PRODUCES.

        THE CONTRACT: when a user sets a value, the model produces that
        value or says why it cannot.  Nothing enforced that, so the failure
        was silent -- ob09020 pins t_E = 76.9 and starts at 74.48, and the
        only way to find out was to compile the graph by hand.

        Three reasons, and the ROLE plus the ledger separate them without
        guessing:

          the element is DERIVED -> its value is an expression, so no
              channel `initval` has can hold it; the remedy is to set the
              SAMPLED parameter(s) it is derived from, which is
              `parameter.py`'s own sentence for the `sigma: 0` twin of
              this mistake (review 2.3.17).

          ledger == user, built != user -> the DERIVATION cannot preserve
              it.  The pin was recorded at rank 100 and never touched; the
              graph still computes something else because the seed path
              approximates the chain.  (The historical worked example,
              mulensevent.t_E seeded through mu_rel_HELIO while the graph
              evaluated mu_rel_GEO, is gone: the engine's relations are
              geocentric since review 8.6.23.)

          ledger != user -> OVERSPECIFIED; something had to give, and
              _last_solved_by names the equation that overwrote it.

        Read off the COMPILED GRAPH.  Not ``p.value`` (a draw from the
        prior) and not ``p.initval`` (the ledger, which is half of what is
        under test) -- both look right while the model starts elsewhere.

        Returns a list of dicts sorted worst-first, empty when the model
        delivers everything asked of it.  Each carries ``remedy``: the
        component's own seeding sentence for that parameter
        (``Parameter.seed_remedy``, review 8.6.15), "" when it declared none.
        """
        cm = getattr(self.system, "config_manager", None)
        ledger = dict(getattr(cm, "_last_resolved", None) or {})
        solved_by = dict(getattr(cm, "_last_solved_by", None) or {})

        # THE ENGINE ALREADY KNOWS about two whole classes of these, and it
        # names the relation (review 3.14.22, relaxation.py):
        #
        #   * a CONTRADICTION -- a relation the user's values on SAMPLED
        #     elements break among themselves, which no start can satisfy;
        #   * a DROPPED value -- a user value on a DERIVED element that could
        #     not hold together with the values kept before it (shallowest
        #     derivation first, then params-file order), and was re-derived
        #     from them instead.
        #
        # Without reading them, such a miss reports as "the derivation cannot
        # preserve your value", which is true of the mechanism and useless as
        # advice -- the fix is to drop one of two pins, and the user has to be
        # told WHICH.  Measured on examples/galactic_model, which pinned
        # mass = 0.5 and logmass = -0.3 (log10(0.5) = -0.30103) and started at
        # 10**-0.3: the derived mass is now the value dropped, by name.
        # This reads what the engine recorded; it does not re-derive either
        # class.
        contradiction_of = {}
        dropped_of = {}
        for entry in getattr(cm, "diagnostics", None) or []:
            paths = list(entry.get("param_paths") or [])
            if entry.get("kind") == "dropped" and paths:
                dropped_of.setdefault(
                    str(paths[0]), (entry.get("message", ""), paths[1:])
                )
                continue
            if entry.get("severity") != "error":
                continue
            for p in paths:
                contradiction_of.setdefault(
                    str(p), (entry.get("message", ""), paths)
                )

        targets = self._user_start_targets()
        if not targets:
            return []

        produced = self.values_at_start([p for _key, p, _i, _req in targets])
        if not produced:
            return []

        findings = []
        for key, p, i, requested in targets:
            arr = produced.get(id(p))
            if arr is None:
                continue
            j = min(i, arr.size - 1)
            unit = getattr(p, "unit", "")
            got = float(p.from_internal(arr[j], index=j))

            diff = self._wrap_if_angle(got - requested, unit)
            denom = abs(requested) if requested else 1.0
            rel = diff / denom
            if abs(diff) <= USER_START_ATOL or abs(rel) <= USER_START_RTOL:
                continue

            held = ledger.get(key)
            who = solved_by.get(key)
            parts = key.split(".")
            idx_key = f"{parts[0]}.{i}.{parts[-1]}" if len(parts) == 3 else key
            if held is None and idx_key != key:
                held = ledger.get(idx_key)
                who = who or solved_by.get(idx_key)

            # An engine-recorded drop or contradiction outranks every other
            # reading: it already knows the relation and the other pins.
            drop = dropped_of.get(key) or dropped_of.get(idx_key)
            if drop is not None:
                message, kept = drop
                findings.append(
                    {
                        "key": key,
                        "requested": requested,
                        "produced": got,
                        "rel": rel,
                        "reason": "dropped",
                        "detail": (
                            "your value could not hold together with "
                            + (
                                ", ".join(kept)
                                if kept
                                else "the sampled starts"
                            )
                            + ", kept before it, so it was dropped and the "
                            "model starts at the value they imply; drop one "
                            "of them to keep this one. " + message
                        ),
                    }
                )
                continue
            clash = contradiction_of.get(key) or contradiction_of.get(idx_key)
            if clash is not None:
                message, paths = clash
                others = [q for q in paths if q not in (key, idx_key)]
                findings.append(
                    {
                        "key": key,
                        "requested": requested,
                        "produced": got,
                        "rel": rel,
                        "reason": "overspecified",
                        "detail": (
                            "you also set "
                            + (
                                ", ".join(others)
                                if others
                                else "a linked parameter"
                            )
                            + ", which the same relation fixes; both cannot "
                            "hold, so drop one. " + message
                        ),
                    }
                )
                continue

            # THE LEDGER IS IN INTERNAL UNITS (config.py:890,
            # "internal_path -> internal value") and `requested` came from
            # the file, in USER units.  Comparing them raw reports every
            # unit-converted parameter as overwritten -- star.ra would read
            # 4.6095 against 264.105.  Convert through the Parameter, which
            # is the only thing allowed to know the factor, and let the
            # method name carry the direction.
            held_user = (
                None if held is None else float(p.from_internal(held, index=j))
            )
            kept = held_user is not None and abs(
                self._wrap_if_angle(held_user - requested, unit)
            ) <= max(USER_START_ATOL, denom * USER_START_RTOL)

            # A DERIVED element outranks both readings below, and the
            # codebase already knows what to say about it: its value IS an
            # expression, so `initval` has no channel that can hold it (the
            # engine can only back-solve the request into whatever is
            # sampled, and here that did not deliver it).  "your value was
            # kept, but the derivation reproduces it only approximately"
            # understated exactly this case by three orders of magnitude --
            # a derived planet.mass came back at 1/1047 of the request
            # (review 2.3.17) -- and pointed the user nowhere.  The
            # sentence is `parameter.py`'s own, shared rather than
            # paraphrased.
            #
            # An engine-recorded contradiction still wins (above): there the
            # user wrote a second pin, and naming THAT is better advice than
            # naming the class of the first.
            if p.element_is_derived(i):
                detail = derived_constraint_message(
                    "initval", self._derived_sources(p)
                ) + (
                    " A value written here reaches the model only by "
                    "back-solving into those, and here that did not "
                    "reproduce it"
                )
                if held_user is not None and not kept:
                    detail += (
                        f" (the relaxation engine resolved it to "
                        f"{held_user:.6g} via "
                        f"{who or 'the relaxation engine'})"
                    )
                findings.append(
                    {
                        "key": key,
                        "requested": requested,
                        "produced": got,
                        "rel": rel,
                        "reason": "derived",
                        "detail": detail,
                    }
                )
                continue

            if held_user is not None and not kept:
                findings.append(
                    {
                        "key": key,
                        "requested": requested,
                        "produced": got,
                        "rel": rel,
                        "reason": "overspecified",
                        "detail": (
                            f"the system is overspecified and this value "
                            f"had to give; it resolved to {held_user:.6g} "
                            f"via {who or 'the relaxation engine'}"
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "key": key,
                        "requested": requested,
                        "produced": got,
                        "rel": rel,
                        "reason": "approximate",
                        "detail": (
                            "your value was kept, but the derivation "
                            "reproduces it only approximately"
                        ),
                    }
                )

        # THE COMPONENT'S OWN SEEDING ADVICE (review 8.6.15).  Everything
        # above is generic and can only say WHAT moved and which class of
        # reason; for some parameters the component knows the recipe that
        # works, and the generic remedy is actively misleading there.  The
        # worked example: re-seeding mulensevent.t_E / pi_E_* alongside the
        # proper-motion, mass and distance seeds of examples/ob170114 with
        # the source proper motion left unseeded builds the model at
        # t_E = 202.65 (seed 173) and phi_pi = 1.1 deg (37.25): the engine
        # reconciled the over-determined chain by moving the unseeded source
        # pm, and "fix the sampled parameter(s) it is derived from" lists
        # five parameters without saying that the fix is to seed ALL the
        # leaves and drop these seeds.  Appended to every reason, since the
        # recipe is the same whichever way the miss arose.  Carried as its
        # own field rather than glued onto `detail`: one recipe typically
        # answers several keys (t_E, pi_E_N and pi_E_E miss together), and
        # run.inspect_start prints each distinct one ONCE under the list
        # instead of three copies of a paragraph.
        param_of = {key: p for key, p, _i, _req in targets}
        for f in findings:
            f["remedy"] = param_of[f["key"]].seed_remedy_suffix().strip()

        findings.sort(key=lambda f: -abs(f["rel"]))
        return findings


# ---------------------------------------------------------------------------
# Posterior against a wall (review 8.2.2)
# ---------------------------------------------------------------------------

# "Against the wall" is measured in units of the POSTERIOR's own width, not
# of the bound-to-bound range.  The range rule (a median within 2% of the
# span) was meaningless wherever one bound is effectively unbounded: every
# signed jitter variance -- [-0.95 min(err)^2, 1e8] -- sat "0.00000002% of the
# way across" and was reported against its floor on every fit (examples/
# GaiaBH3's astrometric jitter, 0.0138 mas^2 with a 0.0013 spread, twelve
# widths clear of a -0.0015 floor).  Positions are still measured in LOG
# space when both bounds are positive (a scale: err_scale on [0.01, 100]) and
# linearly otherwise; the widths below are ratios in that same space, so the
# normalization of the range cancels.
#
# The MEDIAN trigger: the median is closer to a bound than NEAR_BOUND_WIDTHS
# times the posterior's NARROWER half-width (the smaller of median - 16th
# and 84th - median percentile).  Either half-width alone can be stretched
# by mass piled on a wall on its own side -- 20% of the draws on the lower
# wall pulls the 16th percentile onto it -- and the stretched one would make
# a median well clear of the OTHER wall read as against it; the narrower one
# is the posterior's own scale.  A posterior the wall has shaped sits inside
# the threshold -- a half-normal hugging the wall gives 1.43, an exponential
# 1.34, a uniform starting at the wall 1.47 -- while a Gaussian whose centre
# is k sigma clear gives k.
NEAR_BOUND_WIDTHS = 2.0

# The MASS trigger catches a posterior that is sculpted by a wall without
# being centred on it: DC2018 event 152's source teffsed had its whole lower
# tail on the 2600 K edge of the bolometric-correction grid with a median at
# 3163 K, so the median rule alone said nothing, and the reported temperature
# was a distribution the grid had cut in half.  An element is therefore ALSO
# reported when EDGE_MASS_FRAC of its draws lie within EDGE_WIDTH_FRAC of the
# posterior's 68% width (84th - 16th percentile) of either bound.  The
# fraction is looser than the cap rule's 50% (CAP_PILE_FRAC) on purpose: that
# rule asks "would this parameter leave if it could", which wants a
# majority, while this one asks "is the answer shaped by the edge", which a
# tenth of the mass already does.
#
# A posterior with NO width (every draw equal) has no scale to measure a
# distance in; it is reported only when it sits exactly on a bound.
EDGE_WIDTH_FRAC = 0.1
EDGE_MASS_FRAC = 0.10


def near_bound_position(value, lower, upper):
    """Where ``value`` sits in [lower, upper]: 0.0 at lower, 1.0 at upper.

    Log space when both bounds are positive (a scale), linear otherwise.
    NaN when the interval is degenerate or the value is not finite, so a
    caller comparing against a margin gets False rather than an exception.
    """
    value, lower, upper = float(value), float(lower), float(upper)
    if not (np.isfinite(value) and np.isfinite(lower) and np.isfinite(upper)):
        return np.nan
    if upper <= lower:
        return np.nan
    if lower > 0.0 and upper > 0.0 and value > 0.0:
        return (np.log(value) - np.log(lower)) / (
            np.log(upper) - np.log(lower)
        )
    return (value - lower) / (upper - lower)


def _positions(values, lower, upper):
    """``near_bound_position`` over an array, same log/linear rule."""
    v = np.asarray(values, dtype=float)
    lower, upper = float(lower), float(upper)
    if not (np.isfinite(lower) and np.isfinite(upper)) or upper <= lower:
        return np.full(v.shape, np.nan)
    if lower > 0.0 and upper > 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = (np.log(v) - np.log(lower)) / (np.log(upper) - np.log(lower))
        return np.where(v > 0.0, out, np.nan)
    return (v - lower) / (upper - lower)


def grid_bounded_paths(system):
    """{parameter path: info} for bounds that ARE a model grid's extent.

    Component-agnostic by duck typing, the same way ``cap_alarm_findings``
    stays component-agnostic through a Parameter field: any component that
    bounds someone else's parameter by the reach of an interpolation grid
    may declare it with a ``grid_bound_paths()`` method, and nothing here
    knows which component that is or what the grid interpolates.

    It matters because the two kinds of wall mean opposite things.  A
    physical bound (an error scale of 100x, a negative flux) is a statement
    about what is possible, and a posterior against it is usually the fit
    telling you something.  A grid extent is a statement about what the
    MODEL can evaluate: past it the interpolator has no data, and a
    posterior against it is reporting that the grid ran out.

    A key is a parameter LABEL (``star.feh``: the claim covers every
    element) or one element's INDEX key (``star.0.feh``: that element only,
    ``Parameter.index_key``) -- the Claret tie bounds only the stars its
    bands read, and claiming the label would blame the tables for another
    star's wall.  ``check_near_bounds`` reads both for each element.
    """
    out = {}
    # active_components is a {name: component} DICT (System.__init__).
    # Iterating the dict itself yielded the NAMES, none of which has the
    # hook, so this returned {} on every real run and the grid-extent
    # wording below never fired (review 1.3.8).  A hook that raises is a
    # bug in that component and propagates: swallowing it would silently
    # turn a grid wall back into "revisit the bound".
    for comp in system.active_components.values():
        fn = getattr(comp, "grid_bound_paths", None)
        if fn is None:
            continue
        # Two grids may bound one parameter (the SED's BC grid and the
        # Claret limb-darkening tables both bound star.feh).  A plain update
        # would silently keep only the later component's claim; merge
        # instead -- the binding bounds are the intersection, and the message
        # names both grids.
        for path, info in fn().items():
            prev = out.get(path)
            if prev is None:
                out[path] = dict(info)
                continue
            out[path] = {
                "lower": max(prev["lower"], info["lower"]),
                "upper": min(prev["upper"], info["upper"]),
                "source": f"{prev['source']} and {info['source']}",
            }
    return out


def _widths_from_wall(distance, half_width):
    """``distance`` to a bound in units of the posterior's narrower
    ``half_width`` (both in the same position space).  A posterior with no
    width is infinitely far unless it sits on the bound."""
    if distance <= 0.0:
        return 0.0
    if half_width <= 0.0:
        return np.inf
    return distance / half_width


def warn_posterior_near_bounds(
    system,
    widths=NEAR_BOUND_WIDTHS,
    log=None,
    mass_frac=EDGE_MASS_FRAC,
    edge_width=EDGE_WIDTH_FRAC,
):
    """Warn, per sampled element, when the posterior median sits against a
    hard bound -- and say what the component thinks that means.

    Runs after ``System.distribute_posterior`` so every Parameter carries its
    posterior (user units, sample axis last).  Only elements on the logit
    transform have two finite bounds to be near; the frozen transform
    (``_raw_transform``) is the one owner of which elements those are and of
    their bounds in internal units, so nothing here re-derives a bound.

    The generic half of the message is the same sentence the post-polish
    wall warning uses (a value on a wall usually means the BOUND is the
    thing to revisit); the component-specific half is
    ``Parameter.near_bound_remedy``, declared in defaults.yaml, because for
    a nuisance scale the generic advice is wrong -- err_scale at its upper
    bound means the data are being rescaled instead of fitted, and the
    remedy is the errors or the starting model, not a wider bound (review
    8.2.2, measured on DC2018-226 where both bands sat at 300-460x).

    Two triggers, because a wall shapes an answer in two different ways,
    both measured in units of the posterior's own width (NEAR_BOUND_WIDTHS,
    above): the posterior MEDIAN closer to a bound than ``widths`` of its
    narrower half-width (review 8.2.2), or at least ``mass_frac`` of the
    DRAWS within ``edge_width`` of the 68% width of either bound
    (``EDGE_MASS_FRAC``, review 2.9.16).  A bound that is a model grid's
    extent (``grid_bounded_paths``) says so in the message, because there
    the values on the wall are extrapolation rather than measurement.

    Returns the list of hits (dicts) so a caller or a test can read them.
    """
    log = log or logger
    hits = []
    grid_paths = grid_bounded_paths(system)
    for par in system.get_all_parameters():
        tf = getattr(par, "_raw_transform", None)
        post = getattr(par, "posterior", None)
        if not tf or post is None:
            continue
        arr = np.asarray(getattr(post, "values", post), dtype=float)
        if arr.ndim == 0 or arr.size == 0:
            continue
        with np.errstate(all="ignore"):
            med = np.atleast_1d(np.nanmedian(arr, axis=-1))
        for i in tf["sampled_idx"]:
            if not tf["use_logit"][i] or i >= med.size:
                continue
            lower, upper = tf["lowers"][i], tf["uppers"][i]
            try:
                # `med` is taken over the LAST axis, so the element axis
                # is the first one -- and a scalar parameter's posterior is
                # 1-D, where arr[i] would be one draw rather than the
                # element's draws.
                draws_u = arr if arr.ndim == 1 else arr[i]
                draws_int = np.asarray(
                    par.to_internal(np.asarray(draws_u, dtype=float), index=i),
                    dtype=float,
                )
            except Exception:  # noqa: BLE001 -- a conversion that fails is not a wall
                continue
            dpos = _positions(draws_int, lower, upper)
            dpos = dpos[np.isfinite(dpos)]
            if dpos.size == 0:
                continue
            pos = float(np.median(dpos))
            p16, p84 = (float(x) for x in np.percentile(dpos, [16.0, 84.0]))
            # each distance over the NARROWER half-width (above)
            half = min(pos - p16, p84 - pos)
            w_lo = _widths_from_wall(pos, half)
            w_hi = _widths_from_wall(1.0 - pos, half)
            delta = edge_width * (p84 - p16)
            frac_low = float(np.mean(dpos <= delta))
            frac_high = float(np.mean(dpos >= 1.0 - delta))
            med_hit = min(w_lo, w_hi) < widths
            mass_hit = max(frac_low, frac_high) >= mass_frac
            if not (med_hit or mass_hit):
                continue
            if med_hit:
                side = "lower" if w_lo <= w_hi else "upper"
            else:
                side = "lower" if frac_low >= frac_high else "upper"
            n_widths = w_lo if side == "lower" else w_hi
            lo_u = float(np.atleast_1d(par.from_internal(lower, index=i))[0])
            hi_u = float(np.atleast_1d(par.from_internal(upper, index=i))[0])
            # `unit` is an astropy Unit (or a per-element list of them) after
            # __post_init__; rendered for the message only, never compared.
            u = par.unit
            if isinstance(u, (list, tuple)):
                u = u[i] if i < len(u) else None
            unit = "" if u is None else str(u).strip()
            # A claim on the whole parameter and one on this element both
            # apply (grid_bounded_paths: the SED bounds every star's feh,
            # the Claret tie only its tied stars').
            claims = [
                c
                for c in (
                    grid_paths.get(par.label),
                    grid_paths.get(par.index_key(i)),
                )
                if c is not None
            ]
            grid_source = (
                " and ".join(c["source"] for c in claims) if claims else None
            )
            frac = frac_low if side == "lower" else frac_high
            hit = {
                "label": par.get_display_label(i),
                "median": float(med[i]),
                "side": side,
                "position": float(pos),
                "widths": float(n_widths),
                "lower": lo_u,
                "upper": hi_u,
                "frac": frac,
                "trigger": "median" if med_hit else "mass",
                "grid": grid_source,
            }
            hits.append(hit)
            if med_hit:
                how_far = (
                    "on it"
                    if n_widths == 0.0
                    else f"{n_widths:.2f} posterior half-widths from it"
                )
                where = (
                    f"posterior median {med[i]:.4g}"
                    f"{(' ' + unit) if unit else ''} sits against its {side} "
                    f"bound [{lo_u:.4g}, {hi_u:.4g}] ({how_far}; a posterior "
                    f"the bound does not shape sits more than {widths:g})"
                )
            else:
                where = (
                    f"{frac:.0%} of its posterior draws sit within "
                    f"{edge_width:g} of the posterior's 68% width of its "
                    f"{side} bound [{lo_u:.4g}, {hi_u:.4g}], though the "
                    f"median ({med[i]:.4g}{(' ' + unit) if unit else ''}) "
                    f"does not"
                )
            if hit["grid"]:
                why = (
                    f" That bound IS the {hit['grid']}'s extent, so this is "
                    f"the MODEL running out, not the data preferring the "
                    f"edge: values there are the edge cell carried outward, "
                    f"and the reported interval is cut off rather than "
                    f"measured."
                )
            else:
                why = (
                    " A posterior piled on a wall usually means the bound, "
                    "not the fit, is the thing to revisit."
                )
            log.warning(
                f"Parameter '{hit['label']}': {where}.{why}"
                + par.remedy_suffix()
            )
    return hits
