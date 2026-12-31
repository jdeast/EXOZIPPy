"""mkparam - Seed a params.yaml from the MAP of a previous trace.

This is EXOFASTv2's restart-file writer in spirit, and deliberately not in
name.  What it writes is overwhelmingly START VALUES: an ``initval`` says
where the next fit's chains begin and cannot move that fit's posterior.  A
prior is a term in the logp, and only ``mu``/``sigma`` are that.  Conflating
the two costs something real -- re-reading a start value that came from a
previous fit's MAP as though it were an independent constraint double-counts
the data (``config.validate_sigma_has_center`` refuses one spelling of
exactly that mistake) -- so nothing here calls a start value a prior.

Priors ARE written, when the previous params file carried them: an existing
entry's ``mu``/``sigma``/``lower``/``upper`` are copied across verbatim and
never allowed to drift toward the new MAP.  Those are genuine priors and
bounds, and are named as such.
"""

import copy
import json
import logging
import numbers
import re
from pathlib import Path

import arviz as az
import numpy as np
import yaml
from astropy import units as u

from exozippy.config import validate_sigma_has_center
from exozippy.outputs.modes import (
    MODE_NO_VALID_DRAWS,
    MODE_OK,
    NoValidDrawsError,
)
from exozippy.samplers import convergence
from exozippy.trace_meta import (
    ROLES_ATTR,
    check_trace_freshness,
    report_only_vars,
    restart_aliases,
    trace_element_owners,
    trace_element_suffixes,
)
from exozippy.yamlio import load_yaml

logger = logging.getLogger(__name__)


def _load_yaml(path):
    return load_yaml(path) or {}


def _trace_element_roles(idata):
    """Per-element role masks stamped on the trace, or ``{}``.

    Written by ``trace_meta.element_roles`` for the parameters whose vectors are
    not uniform in a role.  A missing or unreadable attr means "every element of
    a sampled variable is sampled", which is what every trace written before
    per-element parameterizations meant -- so a fault here degrades to the
    historical behavior rather than dropping entries.
    """
    attrs = getattr(idata, "attrs", None) or {}
    blob = attrs.get(ROLES_ATTR)
    if not blob:
        return {}
    try:
        roles = json.loads(blob)
    except (TypeError, ValueError):
        logger.warning(
            "mkparam: the trace's element-role metadata is unreadable; "
            "treating every element of every sampled parameter as sampled."
        )
        return {}
    return roles if isinstance(roles, dict) else {}


def _get_instance_names(config, comp_key):
    entries = config.get(comp_key, [])
    if not isinstance(entries, list):
        return []
    return [str(e.get("name", i)) for i, e in enumerate(entries)]


def _find_existing(existing_params, comp_key, idx, name, param):
    for key in (
        f"{comp_key}.{name}.{param}",
        f"{comp_key}.{idx}.{param}",
        f"{comp_key}.{param}",
    ):
        if key in existing_params:
            return key, existing_params[key]
    return None, None


def _sigma_is_nonzero_number(sigma):
    """True when ``sigma`` is a number other than zero -- i.e. a live prior.

    The mu promotion below only makes sense for a NUMERIC sigma, and the
    reason this is a predicate rather than ``float(sigma) != 0`` is that a
    sigma need not be a number at all: ``linking.LINKABLE_FIELDS`` includes
    it, so ``{sigma: "star.B.av_sigma"}`` is a legal params entry and
    ``float()`` on it raises ValueError.  Under ``run_fit`` the broad catch
    around the mkparam call turned that into a silently missing restart file
    at the end of a multi-day fit; the standalone CLI died raw.

    A linked sigma answers False and so skips the promotion, which is the
    right answer and not merely the safe one: the link is resolved against a
    live model, and there is nothing here that could evaluate it to decide
    whether it is zero.  The entry itself is still copied across verbatim by
    the constraint loop, exactly as any other stated constraint is.  ``None``
    (no sigma) and a bool both answer False -- a bool is an int in Python,
    but ``sigma: true`` is not a width.
    """
    if isinstance(sigma, bool) or not isinstance(sigma, numbers.Real):
        return False
    return float(sigma) != 0


def _promoted_prior_center(initval):
    """The mu an implicit prior center is promoted to, from ``initval``.

    A prior center is one number.  A list-valued ``initval`` is a length-K
    set of PER-SEED STARTS (P4 multi-seed), which is a statement about where
    K chains begin and not about a prior width's center -- promoting the
    whole list would install a list as ``mu`` and hand the next fit a
    Gaussian potential with a vector center nobody wrote.  Take seed 0,
    which is the canonical element everywhere else: ``run._user_initval``
    reads a list-valued initval as ``v[0]``, and this writer's own bounds
    already come from seed 0.

    The list can only be there because a previous mkparam run emitted one
    and the user then hand-added a sigma to that entry -- the very round
    trip ``_apply_existing_constraints`` exists to keep honest.  An empty
    list has no seed 0 and so nothing to promote; return None and let the
    caller skip, rather than inventing a center.
    """
    if isinstance(initval, (list, tuple)):
        return initval[0] if len(initval) else None
    return initval


def _start_value(value):
    """A seed value as written to the restart file: 15 significant digits.

    Significant, not decimal: 8 decimals (1 ms) are right for a BJD but
    erase a photometric jitter variance of 1e-9, or round it outside its
    bounds, so the next fit refuses to start.
    """
    return float(f"{float(value):.15g}")


def _apply_existing_constraints(entry, existing_entry):
    """Layer an existing params entry's constraint fields onto a fresh entry.

    ``entry`` already carries the new ``initval`` -- the trace MAP, or the
    length-K seed list -- which is a START VALUE and nothing more.  The
    existing entry's mu/sigma (a real Gaussian prior) and lower/upper (real
    bounds) are copied over unchanged: mu is the prior CENTER, not a starting
    point, so it must never drift toward the MAP.  That asymmetry is the
    whole job of this function.

    If the original carried a Gaussian prior (numeric sigma > 0) but no
    explicit mu, its initval WAS the prior center (``Parameter.build_pymc``
    centers the potential on initval whenever mu is absent, for sampled and
    derived parameters alike), so promote it to mu -- seed 0 of it if it is a
    multi-seed list, see ``_promoted_prior_center``. Without the promotion
    the prior would silently follow the MAP on every successive mkparam run.

    Returns ``entry`` (mutated in place) for convenience.
    """
    if not isinstance(existing_entry, dict):
        return entry
    # Not "prior" keys: mu/sigma are a prior, lower/upper are hard bounds,
    # bound_scale is a soft bound's transition width.  All three are
    # constraints the user stated, all three change the posterior
    # (config.PHYSICS_KEYS is exactly this list plus initval's absence),
    # and none is a start value -- which is the only property that matters
    # here.  bound_scale earns its place for the same reason lower/upper
    # do: dropping it silently re-stiffens a barrier the user deliberately
    # widened.  NOTE this only reaches parameters mkparam emits at all; a
    # DERIVED parameter (star.loggsed, the one place bound_scale is
    # load-bearing today) is not one of them, and gets its constraints
    # carried by the pass-through loop at the end of `write_param_file`
    # instead -- see `_CONSTRAINT_FIELDS` there, and review 2.3.13.
    # `citation` is not a constraint, but it is what JUSTIFIES one (a
    # catalog, or "email from XX 9/9/2026"), so it travels with them: a
    # restart file that kept the prior and dropped its source would leave
    # the next fit's table unable to say where the prior came from.
    # `unit` is what every number above is IN, and the trace's draws too:
    # without it `star.A.distance: {mu: 0.5, sigma: 0.01, unit: kpc}` restarts
    # as a prior of 0.5 +/- 0.01 pc.
    for constraint_key in (
        "mu",
        "sigma",
        "lower",
        "upper",
        "bound_scale",
        "citation",
        "unit",
    ):
        if constraint_key in existing_entry:
            entry[constraint_key] = existing_entry[constraint_key]
    if (
        _sigma_is_nonzero_number(existing_entry.get("sigma"))
        and "mu" not in existing_entry
        and "initval" in existing_entry
    ):
        center = _promoted_prior_center(existing_entry["initval"])
        if center is not None:
            entry["mu"] = center
    return entry


def _normalize_key(key, config):
    """Rewrite comp.0.param index notation to comp.Name.param for readability."""
    parts = key.split(".", 2)
    if len(parts) == 3:
        comp_key, idx_or_name, param = parts
        try:
            idx = int(idx_or_name)
            instance_names = _get_instance_names(config, comp_key)
            if idx < len(instance_names):
                return f"{comp_key}.{instance_names[idx]}.{param}"
        except ValueError:
            pass
    return key


def _bump_version(param_path):
    """Return the path with its version suffix incremented by one.

    foo.params.yaml      -> foo.params.2.yaml
    foo.params.2.yaml    -> foo.params.3.yaml
    foo.params.12.yaml   -> foo.params.13.yaml
    """
    p = Path(param_path)
    suffix = p.suffix  # ".yaml"
    # Strip the last extension to expose possible version number
    stem = p.name[
        : p.name.rfind(suffix)
    ]  # e.g. "foo.params" or "foo.params.2"
    m = re.search(r"^(.*?)\.(\d+)$", stem)
    if m:
        base, n = m.group(1), int(m.group(2))
    else:
        base, n = stem, 1
    return p.parent / f"{base}.{n + 1}{suffix}"


def _next_versioned_path(param_path):
    """The first UNUSED version of ``param_path``.

    Auto-versioning is what makes the input file safe -- it is never written
    over, which is why there is no backup step.  But bumping the version
    ONCE only protects the input: two fits started from the same
    ``foo.params.yaml`` both resolve to ``foo.params.2.yaml``, and the second
    silently destroys the first's restart file.  That happened in practice
    (2026-08).  The old ``backup_params`` this replaced looped; keep looping.

    The loop is bounded by the filesystem rather than a counter on purpose:
    the exit condition is "nothing is there", so a directory holding
    versions 2..40 lands on 41 rather than refusing at some arbitrary cap.
    It is not atomic against a second process claiming the same name between
    the check and the write, and deliberately is not -- the realistic
    collision is sequential runs, and a lock file would be a heavier promise
    than the guarantee here (never destroy an existing restart file) needs.
    """
    candidate = _bump_version(param_path)
    while candidate.exists():
        candidate = _bump_version(candidate)
    return candidate


def _mode_seed_quotas(weights, n):
    """Allocate ``n`` seeds across modes: every mode gets at least one seed
    (a restart must never erase a discovered mode), the rest go by weight
    (largest remainder). With more modes than seeds, the top-n by weight
    get one each."""
    order = np.argsort(weights)[::-1]
    if n <= len(weights):
        quotas = np.zeros(len(weights), dtype=int)
        quotas[order[:n]] = 1
        return quotas
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    remaining = n - len(w)
    ideal = w * remaining
    quotas = np.ones(len(w), dtype=int) + np.floor(ideal).astype(int)
    shortfall = n - int(quotas.sum())
    if shortfall > 0:
        frac_order = np.argsort(ideal - np.floor(ideal))[::-1]
        quotas[frac_order[:shortfall]] += 1
    return quotas


# Sentinel for "run the mode pass yourself" -- distinct from a genuine
# ``None`` report, which means "the mode pass ran and produced nothing".
_UNSET = object()


def _identify_modes(idata, mode_status):
    """Run the mode pass ONCE, recording its outcome in ``mode_status``.

    Returns the ``outputs.modes.ModeReport``, or None when there is none.

    ``mode_status`` is an in/out dict filled with a ``state`` from the
    outputs.modes MODE_* vocabulary plus the invalid-draw bookkeeping,
    exactly as ``report_pipeline.build_mode_reports`` fills it (which in
    turn follows ``outputs/ledger.py``'s HOT_* and ``outputs/evidence.py``'s
    EV_* status dicts).  A returned None is ambiguous on its own, and the
    distinction the status carries is the whole point here:

    * ``MODE_NO_VALID_DRAWS`` -- EVERY draw failed the numerical-validity
      filter.  That is a statement about the DRAWS, and mkparam's output
      seeds the NEXT fit, so it must not be turned into seed values.
    Any OTHER failure RAISES (review 2.3.34, ruled by 2.14.12).  The
    restart file is written after the trace is saved, so a mode-pass crash
    -- a bug in code that runs on a trace this code wrote -- is recovered by
    the fix plus a `recompute_trace: false` rerun.  It used to fall back to
    unstratified seeds and an UNMASKED MAP, which can launder a multimodal
    posterior into one basin and let a runaway-lp draw become seed 0
    (2.3.20).  There is deliberately no `mkparam: {force: true}` escape: a
    crash is a code bug, not a data condition.

    ``identify_modes`` itself is looked up per call rather than bound at
    import time: it keeps the function monkeypatchable in tests.
    """
    from exozippy.outputs.modes import identify_modes

    try:
        report = identify_modes(idata, attach=False)
    except NoValidDrawsError as exc:
        # The ONE mode-pass failure that is a statement about the DRAWS.
        # Catching it in the broad clause below is what let a 100%-invalid
        # trace emit a clean-looking restart file (this is the mkparam-side
        # sibling of report_pipeline's review-3.17 fix).
        mode_status.update(
            state=MODE_NO_VALID_DRAWS,
            n_draws=exc.n_draws,
            n_invalid=exc.n_invalid,
            invalid_frac=exc.invalid_frac,
            reasons=exc.reason_counts,
            per_chain_invalid=exc.per_chain_invalid,
            detail=str(exc),
        )
        return None

    mode_status.update(
        state=MODE_OK,
        n_draws=int(report.labels.size),
        n_invalid=int(report.n_invalid),
        invalid_frac=float(report.invalid_frac),
        reasons=dict(report.invalid_reason_counts or {}),
    )
    return report


def _all_draws_invalid(mode_status):
    """True when the mode pass rejected EVERY draw (MODE_NO_VALID_DRAWS)."""
    return bool(mode_status) and (
        mode_status.get("state") == MODE_NO_VALID_DRAWS
    )


def _refuse_invalid_seed_draws(mode_status, trace_path, force=False):
    """Refuse to emit restart seeds from a trace with NO valid draws.

    mkparam's output IS the next fit's start, so this is the same argument
    that makes a structurally stale trace a hard ``StaleTraceError`` a few
    lines below -- and sharper.  Seeds taken from draws the numerical-
    validity filter rejected in FULL are not a degraded starting point;
    they are arbitrary numbers wearing the costume of a converged
    posterior, and multi-seed emission then spreads them across the next
    fit's chains as its starting basins.  They read as perfectly
    reasonable: an all-NaN ``sample_stats['lp']`` over ordinary posterior
    draws emits a restart file whose every value looks healthy.

    Escape hatch: ``mkparam: {force: true}``, and deliberately NOT
    ``modes: {force: true}``.  The two are different decisions.  The modes
    key is documented as forensic RE-PROCESSING -- "emit the tables anyway
    so I can look at them" -- which reads the trace; writing a restart file
    writes into a fit that has not happened yet.  Honouring the modes key
    here would also make this whole check a no-op on the one live path that
    reaches it: under ``modes: {force: true}`` run.py sails past
    build_mode_reports' identical gate and calls mkparam at the end of
    wrap-up, so the same key that asks for forensic tables would silently
    authorize a corrupt restart file as a side effect.

    There is no ``max_invalid_frac`` counterpart, on purpose.  This gate is
    binary -- either the mode pass could build a report or every single draw
    was rejected -- so a fraction knob would have exactly two reachable
    settings and be a second, obscurer spelling of ``force``.  A PARTIALLY
    invalid trace is left alone here and is the reporting gate's business.
    """
    if not _all_draws_invalid(mode_status):
        return

    n_invalid = int(mode_status.get("n_invalid", 0))
    frac = float(mode_status.get("invalid_frac", 0.0))
    detail = (
        f"ALL {n_invalid} draws ({frac:.2%}) in {trace_path} were rejected "
        f"as numerically invalid (reasons={mode_status.get('reasons') or {}}, "
        f"per-chain invalid counts={mode_status.get('per_chain_invalid')})"
    )
    if force:
        logger.warning(
            "mkparam: %s, but `mkparam: {force: true}` was set -- writing a "
            "restart file whose seeds come from draws that were ALL "
            "rejected. The next fit will start from them.",
            detail,
        )
        return
    raise RuntimeError(
        f"mkparam: refusing to write a restart file. {detail}. "
        "This file IS the next fit's start, so seeds taken from draws that "
        "were all rejected would be spread across that fit's chains as its "
        "starting basins while reading as a converged posterior -- the "
        "values look perfectly reasonable. Fix the model or sampler bug "
        "that produced the invalid draws and re-sample "
        "(`sampler: {recompute_trace: true}`), or hand-write the restart "
        "file. To emit it anyway from this known-bad trace, set "
        "`mkparam: {force: true}` in the config (`modes: {force: true}` "
        "deliberately does NOT enable this: it authorizes forensic "
        "REPORTING, not seeding the next fit)."
    )


def _map_draw_from_lp(lp_values, mode_report, mode_status):
    """Pick the best VALID draw by lp, as ``(chain, draw, lp)`` or None.

    Two filters, both of which ``np.argmax`` got wrong in the direction that
    silently writes a bad restart seed:

    * **NaN is not a maximum.**  ``np.argmax`` returns the index of the first
      NaN it sees, so a single non-finite lp anywhere in the trace made that
      draw the "MAP".  ``np.nanargmax`` ranks the finite ones instead.
    * **A finite lp is not proof the draw is usable.**  The runaway-lp failure
      mode produces draws whose lp is finite and enormous -- ``outputs.modes``
      labels them -1 (numerically invalid) precisely because they win any
      ranking by construction.  So the mode pass's own per-draw labels mask
      the ranking here, exactly as ``_sample_seed_draws``' stratified path
      already excludes label -1.  The MAP path was the last leak.

    The ranking is NEVER unmasked (review 2.3.20).  ``mode_report`` is None
    only when every draw was rejected (``MODE_NO_VALID_DRAWS``), which
    ``_refuse_invalid_seed_draws`` refuses upstream unless ``mkparam: {force:
    true}`` -- and then there is no valid draw to rank, so this returns None
    and the caller takes the same honest "no rankable lp" fallback a trace
    with no lp at all gets, rather than ``argmax``'s silent index 0.  Any
    other None, a label grid whose shape differs from lp's (identify_modes
    labels the very (chain, draw) grid whose lp is ranked), or valid labels
    on no finite lp, is a bookkeeping bug and raises naming it.
    """
    ranked = np.asarray(lp_values, dtype=float)
    if mode_report is None:
        if mode_status.get("state") != MODE_NO_VALID_DRAWS:
            raise RuntimeError(
                f"mkparam: no mode report to mask the MAP ranking with, and "
                f"the mode pass did not report NO VALID DRAWS (state "
                f"{mode_status.get('state')!r})"
            )
        logger.warning(
            "mkparam: every draw was rejected as numerically invalid, so no "
            "draw is rankable for the MAP."
        )
        return None
    labels = np.asarray(mode_report.labels)
    if labels.shape != ranked.shape:
        raise ValueError(
            f"mkparam: mode labels of shape {labels.shape} do not match the "
            f"lp being ranked, of shape {ranked.shape}"
        )
    masked = np.where(labels < 0, np.nan, ranked)
    if not np.isfinite(masked).any():
        raise RuntimeError(
            f"mkparam: the mode pass labelled {int((labels >= 0).sum())} "
            f"draw(s) valid, but none of them has a finite lp"
        )
    n_dropped = int(np.isfinite(ranked).sum() - np.isfinite(masked).sum())
    if n_dropped:
        logger.debug(
            "mkparam: excluded %d numerically invalid draw(s) from the MAP "
            "ranking.",
            n_dropped,
        )
    ranked = masked
    flat = ranked.flatten()
    map_idx = int(np.nanargmax(flat))
    n_draws = ranked.shape[-1] if ranked.ndim > 1 else ranked.size
    return map_idx // n_draws, map_idx % n_draws, float(flat[map_idx])


def _overdisperse_block(n_seeds, diag):
    """The ``overdisperse:`` declaration, plus the ESS/Rhat record above it.

    THE WRITER DECLARES IT, because the reader cannot tell the two cases apart
    at run time (review 8.3.3): K seeds mean either "K modes I am trying",
    each of which still wants scattering, or "K posterior draws off a finished
    fit", which are already scattered by construction.  ``overdisperse: false``
    is a true statement about where THESE seeds came from -- they are joint
    draws from a sampled posterior -- and it makes every chain start exactly
    at its round-robin seed.

    It is written only for K > 1.  With a single seed the file carries the MAP
    draw and nothing else, every chain would start at the identical point, and
    ``_make_starts`` RAISES on exactly that: a lone MAP is not a dispersed
    population, so `true` is the true statement there.  (The ruling says
    "mkparam writes false"; this is that, narrowed by the ruling's own
    single-seed raise so the default restart file cannot be born unusable.)

    The min ESS / max Rhat of the fit these seeds came from go in a COMMENT,
    not in a machine-readable key: nothing reads them, the requirement is that
    they be RECORDED for the human, and a comment is the smaller change.  They
    are a RECORD and deliberately NOT the gate:

      * A "did it converge?" boolean would be the wrong gate, because nobody
        reruns a well-mixed fit.  The population of fits mkparam actually
        processes is selected for being unsatisfactory, so the flag would read
        False almost always and `overdisperse: false` would be dead code.
      * The two numbers gate different failures anyway.  CONVERGENCE (max
        Rhat) asks whether these seeds come from the right distribution at
        all.  MIXING (min ESS) asks how many EFFECTIVELY INDEPENDENT seeds
        there are: K draws off a chain with bulk-ESS n_eff are ~n_eff
        independent points, so the next fit's affine-hull argument applies
        with n_eff and not with K -- forty seeds off an ESS-5 chain span at
        most a 4-dimensional hull.

    And what no local test on the seed list can detect at all: seeds drawn
    from an unconverged or mode-stuck posterior are properly dispersed with
    respect to what was SAMPLED, and badly under-dispersed with respect to the
    TRUE posterior.  That is what these two numbers are here to let a human
    notice.
    """
    overdisperse = n_seeds <= 1

    def _num(key, fmt):
        val = (diag or {}).get(key)
        try:
            val = float(val)
        except (TypeError, ValueError):
            return "not measurable"
        if not np.isfinite(val):
            return "not measurable"
        return format(val, fmt)

    lines = [
        "#",
        "# Mixing of the fit these seeds came from, after its burn-in of "
        f"{(diag or {}).get('burnin', 0)} draws:",
        f"#   min bulk-ESS   = {_num('min_ess', '.0f')}  "
        f"({(diag or {}).get('worst_ess_var')})",
        f"#   max split-Rhat = {_num('max_rhat', '.4f')}  "
        f"({(diag or {}).get('worst_rhat_var')})",
        "# Recorded, not acted on: K seeds off a chain with bulk-ESS n_eff "
        "are only",
        "# ~n_eff independent points, and seeds from an unconverged or "
        "mode-stuck",
        "# posterior are dispersed with respect to what was SAMPLED rather "
        "than to",
        "# the true posterior. Nothing local to this file can detect either.",
        "#",
    ]
    if overdisperse:
        lines += [
            "# One seed only (the MAP), so the chains still have to be "
            "scattered around",
            "# it: every chain would otherwise start at the identical point. "
            "Raise",
            "# `mkparam: {n_seeds: N}` for a start set that does not need "
            "scattering.",
            "overdisperse: true",
        ]
    else:
        lines += [
            f"# These {n_seeds} seeds ARE posterior draws -- already spread "
            f"across the",
            "# posterior covariance -- so they are used exactly as written, "
            "with no",
            "# jitter. Set this to true to scatter the chains around them "
            "anyway",
            "# (an ABSENT key also means true). See samplers/samplers.md, "
            '"Chain starts".',
            "overdisperse: false",
        ]
    return "\n".join(lines) + "\n\n"


def _burnin_diag(idata):
    """``convergence.find_burnin`` on a trace, with mkparam's lp guard.

    One owner, because two callers need the same scan: the seed pool
    (``_sample_seed_draws`` wants its burn-in and good-chain mask) and the
    header record (``write_param_file`` quotes its ``min_ess``/``max_rhat``).
    It is the more expensive thing mkparam does, so it runs ONCE per call and
    is handed down, exactly as the mode report is.
    """
    post = idata["posterior"]
    # The same variable set run.py's wrap-up scan uses (review 2.6.14).
    var_names = convergence.default_var_names(
        post, exclude=report_only_vars(idata)
    )
    arrays = {v: post[v].values for v in var_names}
    lp = None
    ss = idata.get("sample_stats") if hasattr(idata, "get") else None
    if ss is not None and "lp" in ss.data_vars:
        lp = ss["lp"].values
        if not np.isfinite(lp).any():
            # An all-non-finite lp is a degenerate input, not a ranking:
            # good_chain_mask's np.nanargmax raises "All-NaN slice
            # encountered" on it, which used to abort mkparam with an
            # opaque numpy error naming nothing.  Only reachable under
            # `mkparam: {force: true}` (the validity gate refuses first);
            # treat it as "no lp", which is the same degenerate-input
            # answer find_burnin gives for a single chain.
            logger.warning(
                "mkparam: every lp in the trace is non-finite; treating it "
                "as absent for the burn-in/good-chain diagnostics."
            )
            lp = None
    return convergence.find_burnin(arrays, lp=lp, var_names=var_names)


def _sample_seed_draws(
    idata, n, exclude, rng_seed=0, mode_report=_UNSET, diag=None
):
    """Pick ``n`` random JOINT (chain, draw) index pairs for multi-seed starts.

    When the trace is multimodal (outputs.modes.identify_modes finds more
    than one mode), the draws are STRATIFIED BY MODE -- every mode gets at
    least one seed and the rest are allocated by mode weight -- so a restart
    can never launder a multimodal posterior into a single-basin start set.
    (The old good-chain pooling did exactly that: good_chain_mask is a
    stuck-chain detector, and against a multimodal trace it classifies mode
    membership as sickness -- on DC2018 event 128 it flagged the 52
    majority-branch chains as bad because the 2 true-branch chains' lp was
    582 nats higher.)

    Within a mode (and in the unimodal fall-back path) draws are taken from
    the POST-BURN-IN region of the good chains, so every seed is a real
    point in the equilibrated posterior. Whole draws are returned (a chain
    and draw index), never per-parameter marginals, so a downstream consumer
    that reads all parameters at (chain, draw) gets one self-consistent
    point.

    Returns (pairs, good_mask, burnin) where ``good_mask`` and ``burnin``
    also describe the pool used, so a caller can compute statistics over
    exactly the same post-burn-in good draws.

    ``mode_report`` lets the caller hand in an already-computed report so
    the mode pass runs once per mkparam call rather than twice; left unset,
    this runs it itself.
    ``diag`` is the same arrangement for ``_burnin_diag``.

    NOTE this pool is NOT validity-filtered: ``find_burnin``'s good-chain
    mask is a stuck-chain detector and its burn-in is an ESS knee, neither
    of which is the numerical-validity filter.  Draws are taken blindly
    from ``post``.  That is fine for a healthy trace and is precisely why
    the all-invalid case has to be refused by the caller before we get
    here: this path would otherwise emit rejected draws as seeds.
    """
    post = idata["posterior"]
    if diag is None:
        diag = _burnin_diag(idata)
    burnin, good_mask = diag["burnin"], diag["good_mask"]
    good_chains = np.nonzero(good_mask)[0]
    n_draws = int(post.sizes["draw"])
    rng = np.random.default_rng(rng_seed)
    draw_lo = min(burnin, max(0, n_draws - 1))

    # ---- mode-stratified path -------------------------------------------
    # A mode-pass crash raises (_identify_modes; review 2.3.34); the one
    # outcome that is not a crash but a broken trace -- every draw invalid --
    # is refused by the caller before this function is reached.
    if mode_report is _UNSET:
        mode_report = _identify_modes(idata, {})
    labels = None
    if mode_report is not None and mode_report.n_modes > 1:
        labels = mode_report.labels  # (chain, draw); -1 = invalid/unassigned
        weights = [m.weight for m in mode_report.modes]

    if labels is not None:
        quotas = _mode_seed_quotas(weights, n)
        logger.debug(
            "mkparam: multimodal trace -- stratifying %d seeds across %d "
            "modes (quotas %s, weights %s)",
            n,
            len(quotas),
            quotas.tolist(),
            [f"{w:.3f}" for w in weights],
        )
        pairs, seen = [], {tuple(exclude)}
        for m, quota in enumerate(quotas):
            cs, ds = np.nonzero(labels == m)
            post_burn = ds >= draw_lo
            if post_burn.sum() >= quota:  # prefer equilibrated draws
                cs, ds = cs[post_burn], ds[post_burn]
            idx = rng.permutation(len(cs))
            taken = 0
            for j in idx:
                if taken >= quota:
                    break
                pair = (int(cs[j]), int(ds[j]))
                if pair not in seen:
                    seen.add(pair)
                    pairs.append(pair)
                    taken += 1
        return pairs, good_mask, burnin

    # ---- unimodal / fallback path ---------------------------------------
    pairs, seen = [], {tuple(exclude)}
    attempts = 0
    while len(pairs) < n and attempts < 50 * max(n, 1):
        attempts += 1
        c = int(rng.choice(good_chains))
        d = int(rng.integers(draw_lo, n_draws))
        if (c, d) not in seen:
            seen.add((c, d))
            pairs.append((c, d))
    return pairs, good_mask, burnin


def _normalized_like_system(config, existing_params):
    """Normalize a config loaded from disk the way ``System.__init__`` does.

    ``run.py`` hands ``write_param_file`` the LIVE System's config, which
    ``System.__init__`` has already normalized: components rename themselves
    from their ``body:``/``star:`` keys, so a ``lens:`` entry becomes
    ``'Lens'``/``'Companion'`` and a ``mann:`` block takes its star's name.
    The structural hash is stamped on the trace AFTER that (run.md: "the
    snapshot is taken at the END of ``__init__``").

    Hashing the raw YAML therefore compares a normalized stamp against
    un-normalized names and raises ``StaleTraceError`` listing component
    changes that never happened.  Every DC2018 config renames, so
    ``scripts/mkparam.py`` could not write a restart file for any of them --
    the automatic call at the end of ``run.py`` worked, and only the
    standalone CLI was broken, which is why it went unnoticed.  run.md
    records the recompute/stamp agreement as verified on kelt4, ob08092 and
    ob140939; none of those rename a component.

    Constructing the System is what makes the two paths agree.  ``__init__``
    does no file I/O (that is ``prepare()``'s stage 1), so this is cheap, and
    a config it rejects would have failed the next fit anyway.
    """
    from .system import System

    return System(
        copy.deepcopy(config), user_params=copy.deepcopy(existing_params)
    ).config


def write_param_file(
    config,
    base_dir=None,
    trace_path=None,
    output_path=None,
    n_seeds=None,
    user_params=None,
):
    """
    Write a params.yaml seeded from a previous trace.

    What lands in that file is a START VALUE per sampled parameter (see the
    module docstring): the ``initval`` moves where the next fit begins, not
    what it converges to.  Any ``mu``/``sigma``/``lower``/``upper`` in the
    output was carried over verbatim from the previous params file -- those
    are the real priors and bounds, and nothing here recenters them on the
    MAP.

    With ``n_seeds == 1`` (default) every sampled parameter gets a scalar
    ``initval`` at the trace MAP. With ``n_seeds > 1`` the ``initval`` becomes
    a length-K list of mutually-consistent JOINT posterior draws (seed 0 = the
    MAP; seeds 1..K-1 = random post-burn-in draws from the good chains), which
    the next run consumes as P4 multi-seed starts so its walkers begin already
    spread across the posterior covariance. Bounds stay
    scalar (from seed 0), matching config._build_seed_overrides.  No
    ``init_scale`` is written: whitening scales are measured from the data at
    startup and the key would be warn-ignored.

    Raises ``RuntimeError`` if EVERY draw in the trace fails the numerical-
    validity filter -- see ``_refuse_invalid_seed_draws`` for why that is a
    refusal rather than a warning, and for the ``mkparam: {force: true}``
    escape hatch.  This check covers the DEFAULT single-seed path too, and
    has to: seed 0 is the MAP draw.  A PARTIALLY invalid trace passes that
    gate, and seed 0 is chosen from the valid draws only -- see
    ``_map_draw_from_lp``.

    Parameters
    ----------
    config : dict or str or Path
        Loaded config dict, or path to the config YAML file.
    base_dir : Path, optional
        Directory relative to which parameter_file and prefix are resolved.
        Defaults to config's parent when config is a path, else CWD.
    trace_path : str or Path, optional
        Trace file; defaults to ``<prefix>_trace.nc``.
    output_path : str or Path, optional
        Output file.  Defaults to the next version of the config's
        ``parameter_file`` (``foo.params.yaml`` -> ``foo.params.2.yaml``,
        ``foo.params.2.yaml`` -> ``foo.params.3.yaml``), or to
        ``<runname>.params.2.yaml`` when the config names no parameter_file.
        The input file is never written over, which is why there is no
        backup step.
    n_seeds : int, optional
        Number of multi-seed start points to emit. When None, read from
        ``config['mkparam']['n_seeds']`` (default 1 = legacy scalar behavior).
    user_params : dict, optional
        The parameter overrides the fit actually ran with, for the in-memory
        entry point ``run_fit(config, user_params=<dict>)``. When omitted,
        ``config['parameter_file']`` is read from disk -- which is right for a
        file-driven run and WRONG for a dict-driven one: the restart file
        merges the trace MAP into these entries, so priors and bounds would
        come from whatever stale file happened to sit at that path (or be
        silently dropped when no such file exists). It is also the fingerprint
        this function checks the trace against, so the mismatch surfaces as a
        StaleTraceError rather than a quietly wrong restart file.

    Returns
    -------
    Path
        The path of the written file.
    """
    config_from_disk = isinstance(config, (str, Path))
    if config_from_disk:
        base_dir = Path(config).parent
        config = _load_yaml(str(config))
    else:
        base_dir = Path(base_dir or ".")

    mkparam_cfg = config.get("mkparam") or {}
    if n_seeds is None:
        n_seeds = mkparam_cfg.get("n_seeds", 1)
    n_seeds = max(1, int(n_seeds))
    force_invalid = bool(mkparam_cfg.get("force", False))

    prefix = config.get("prefix", "fitresults/model")
    run_name = Path(prefix).stem  # e.g. "KELT-4A" from "fitresults/KELT-4A"
    if trace_path is None:
        trace_path = base_dir / f"{prefix}_trace.nc"
    if output_path is None:
        param_file = config.get("parameter_file")
        if param_file:
            output_path = _next_versioned_path(base_dir / param_file)
        else:
            # Same versioning, from the name the file WOULD have had.  A
            # config with no parameter_file (legal since 8.3.1: a blind fit
            # can seed itself) is exactly the case where several runs share
            # one directory, so it needs the collision loop most.
            output_path = _next_versioned_path(
                base_dir / f"{run_name}.params.yaml"
            )

    param_file = config.get("parameter_file")
    existing_params = {}
    if user_params is not None:
        # In-memory run: these ARE the fit's parameter overrides, and the file
        # at config['parameter_file'] (if any) is not.  Copied so nothing here
        # can write back into the caller's dict.
        existing_params = copy.deepcopy(user_params)
        validate_sigma_has_center(
            existing_params, source="the in-memory user_params"
        )
    elif param_file:
        param_path = base_dir / param_file
        if param_path.exists():
            existing_params = _load_yaml(str(param_path))
            # mkparam reads the params file directly, bypassing ConfigManager,
            # so the same check has to run here.  Every entry mkparam
            # synthesizes carries an initval, but the pass-through loop below
            # copies constraint-bearing entries verbatim -- a legacy
            # '{sigma: 0.5}' would be re-emitted into the restart file.  Fail
            # on the input: it is the actual source and the file to edit.
            validate_sigma_has_center(existing_params, source=str(param_path))

    if config_from_disk:
        config = _normalized_like_system(config, existing_params)

    idata = az.from_netcdf(str(trace_path))

    # The restart file this writes IS the next fit's start, so seeding it
    # from a trace sampled under a different model corrupts that fit
    # silently.  This load most often fires automatically at the end of a
    # run, where the trace was just written by the same System -- so the
    # mismatch case is genuinely exceptional and worth failing on rather
    # than papering over.  A trace with no fingerprint (written before this
    # metadata existed) only warns.
    #
    # The fingerprint is recomputed here from the same two inputs the output
    # file is built from -- this `config` and the parameter_file on disk --
    # rather than being handed down from the live System.  That is
    # deliberate and measured: across kelt4 (RV-only and rv+transit+sed),
    # ob08092 and ob140939, the config dict is mutated ZERO times by stages
    # 1-6, so the recomputation reproduces System's snapshot exactly.  (The
    # one mutation that does exist -- Mann/Torres deriving `name:` from
    # their `star:` key -- happens inside System.__init__, which is why the
    # snapshot is taken at the END of __init__.)  Should some future
    # component start writing into config during load_data, the raise here
    # would be CORRECT, not spurious: existing_params and config are what
    # this function merges the MAP into, so if they are not what was
    # fitted, the restart file is wrong no matter what the trace says.
    from .evaluator import structural_hash, structural_payload

    check_trace_freshness(
        idata,
        (
            structural_hash(config, existing_params),
            structural_payload(config, existing_params),
        ),
        trace_path,
    )

    # Same argument as the freshness check above, one step further in: a
    # trace whose draws are ALL numerically invalid cannot seed the next fit
    # either.  Run the mode pass ONCE here, before the MAP is chosen, and
    # hand the report down to _sample_seed_draws so multi-seed runs pay for
    # it exactly once.  It has to run before the MAP selection because the
    # MAP is seed 0 on EVERY path including the default single-seed one --
    # gating only inside _sample_seed_draws would leave the default
    # untouched -- and because an all-non-finite lp otherwise reaches
    # find_burnin's np.nanargmax and aborts with an opaque numpy error.
    #
    # Recomputed here rather than accepted from run.py's live mode pass, for
    # the same reason the structural fingerprint above is recomputed: what
    # this function is handed is what its output is built from, and the
    # standalone entry points have no live System to be handed anything by.
    mode_status = {}
    mode_report = _identify_modes(idata, mode_status)
    _refuse_invalid_seed_draws(mode_status, trace_path, force=force_invalid)

    # Find the MAP draw. lp is present for NUTS and for Metropolis traces saved
    # after the fix that persists it right after pm.sample(). Fall back to the
    # posterior median for old Metropolis trace files without lp.
    ss = idata.get("sample_stats")
    has_lp = ss is not None and "lp" in ss.data_vars
    map_pick = None
    if has_lp:
        map_pick = _map_draw_from_lp(ss["lp"].values, mode_report, mode_status)
    if map_pick is not None:
        map_chain, map_draw, map_lp = map_pick
        logger.debug(
            f"mkparam: MAP chain={map_chain} draw={map_draw} lp={map_lp:.4f}"
        )
    else:
        # No lp, or no draw with a rankable one -> use the last draw of chain 0
        # as a self-consistent fallback.  Per-parameter medians would be
        # inconsistent (the joint point may not exist in the posterior); any
        # real draw is always self-consistent.
        logger.warning(
            "mkparam: %s -- using last draw of chain 0 as fallback",
            "lp not in trace"
            if not has_lp
            else "no draw in the trace has a finite, valid lp",
        )
        map_chain, map_draw, map_lp = (
            0,
            idata.posterior.sizes["draw"] - 1,
            float("nan"),
        )

    posterior = idata["posterior"]
    # Only include physically sampled variables (those with a _raw counterpart).
    # Derived Deterministics (e.g. orbit.period from orbit.logP) must be excluded:
    # writing them to params.yaml creates redundant constraints that confuse the
    # relaxation engine.
    raw_var_names = {v[:-4] for v in posterior.data_vars if v.endswith("_raw")}
    sampled_vars = sorted(v for v in posterior.data_vars if v in raw_var_names)

    # Multi-seed (P4): seed 0 is the MAP; seeds 1..K-1 are random post-burn-in
    # draws from the good chains. All seeds are JOINT draws (a (chain, draw)
    # pair each), so reading every parameter at those indices yields K
    # mutually-consistent start points that span the posterior covariance.
    # The burn-in / Rhat / ESS scan, run ONCE (it is the most expensive thing
    # here) and used twice: to pick the seed pool, and to RECORD in the header
    # how well mixed the fit these seeds came from actually was.
    #
    # Guarded, because the second use is the one that made it unconditional: a
    # HEADER RECORD must never be able to break the file it annotates.  A
    # degenerate trace (a single draw, or a posterior holding only `*_raw`
    # vars) has no statistic to report, and before this the single-seed path
    # never asked for one.  On failure the header says "not measurable" and
    # `_sample_seed_draws` recomputes for itself, exactly as it always did --
    # so the multi-seed path fails where it used to fail, and not here.
    try:
        burnin_diag = _burnin_diag(idata)
    except Exception as exc:  # noqa: BLE001
        logger.debug("mkparam: no burn-in statistics for the header: %s", exc)
        burnin_diag = None

    seed_pairs = [(map_chain, map_draw)]
    if n_seeds > 1:
        extra, _pool_mask, _pool_burnin = _sample_seed_draws(
            idata,
            n_seeds - 1,
            exclude=(map_chain, map_draw),
            mode_report=mode_report,
            diag=burnin_diag,
        )
        seed_pairs += extra
        if len(seed_pairs) < n_seeds:
            logger.warning(
                "mkparam: requested %d seeds but only %d distinct draws were "
                "available; emitting %d.",
                n_seeds,
                len(seed_pairs),
                len(seed_pairs),
            )
    K = len(seed_pairs)
    logger.debug("mkparam: emitting %d seed(s) per parameter", K)

    output = {}
    consumed_existing = set()
    # out_key -> (comp_key, element index, instance name), so the direction-pair
    # -> angle pass below can look the angle's existing entry up the same way.
    key_context = {}

    # Per-element roles of the vectors that are not uniform in one (a component
    # whose instances chose different parameterizations).  The raw variable's
    # length says how MANY elements are sampled, never which, so without this
    # a partially derived vector would get a start value written for an element
    # whose value is an expression -- the redundant constraint the
    # "physically sampled variables" filter above exists to prevent.  Absent on
    # traces that predate the roles, and on every uniform model: then every
    # element of a sampled var is sampled, exactly as before.
    element_roles = _trace_element_roles(idata)

    # A sampled parameter whose start a restart file writes under a DERIVED
    # sibling's name (defaults.yaml `restart_as:`).  The one case is
    # orbit.tc_sampled, the conjunction sampled near the data when the
    # user's epoch is far from it: the file gets `tc` at the user's epoch --
    # what the user wrote -- so the next fit re-reads the same epoch,
    # chooses the same sampled one, and reports the same `tc` (run.md).  The
    # elements written are still the SAMPLED ones of the aliased variable.
    aliases = restart_aliases(idata)

    # Vectors whose elements are not one per instance (detrend_coeffs: one
    # per column, over every file).  Element i is written as
    # `comp.<owner>.param_<k>` -- its owning instance and its position among
    # that instance's elements -- the one spelling ConfigManager.resolve
    # accepts for it (#440; the old `comp.<name_i>.param` named instance i,
    # i.e. another file, and now raises).
    owners_map = trace_element_owners(idata)
    # ...and of those, the ones whose elements carry a label of their own in
    # place of the position k (a planet's per-epoch offsets: `ttv_<epoch>`).
    suffixes_map = trace_element_suffixes(idata)

    for var_name in sampled_vars:
        comp_key, param = var_name.rsplit(".", 1)
        source_name = aliases.get(var_name, var_name)
        if source_name != var_name:
            if source_name not in posterior.data_vars:
                raise ValueError(
                    f"mkparam: {var_name!r} is written to the restart file "
                    f"as {source_name!r} (trace attr restart_as), but the "
                    f"trace holds no {source_name!r}."
                )
            param = source_name.rsplit(".", 1)[1]
        da = posterior[source_name]
        # (K, n_elements) joint values across the seed draws.
        seed_vals = np.stack(
            [np.atleast_1d(da.values[c, d]) for (c, d) in seed_pairs]
        )
        n_elements = seed_vals.shape[1]

        instance_names = _get_instance_names(config, comp_key)
        roles = element_roles.get(var_name, {})
        writable = roles.get("sampled")
        # An aliased variable's elements are the SOURCE's (written under its
        # name), so the source's owners and labels name them: a planet's
        # per-epoch `ttv` is written for the sampled `ttv_coeff`, and the two
        # do not even have the same length.
        owned_name = source_name

        for i in range(n_elements):
            if writable is not None and not (
                i < len(writable) and writable[i]
            ):
                continue
            mv_list = [_start_value(seed_vals[k, i]) for k in range(K)]
            mv = mv_list[0]
            key_param = param
            key_idx = i
            if owned_name in owners_map:
                owners = owners_map[owned_name]
                if (
                    len(owners) != n_elements
                    or owners[i] not in instance_names
                ):
                    raise ValueError(
                        f"mkparam: the trace's element owners for "
                        f"{owned_name!r} ({owners}) do not match its "
                        f"{n_elements} elements and the config's "
                        f"'{comp_key}' instances {instance_names}"
                    )
                name = owners[i]
                key_idx = instance_names.index(name)
                if owned_name in suffixes_map:
                    labels = suffixes_map[owned_name]
                    if len(labels) != n_elements:
                        raise ValueError(
                            f"mkparam: the trace's element suffixes for "
                            f"{owned_name!r} ({labels}) do not match its "
                            f"{n_elements} elements"
                        )
                    key_param = f"{param}_{labels[i]}"
                else:
                    key_param = f"{param}_{owners[:i].count(name)}"
                out_key = f"{comp_key}.{name}.{key_param}"
            elif instance_names:
                name = instance_names[i] if i < len(instance_names) else str(i)
                out_key = f"{comp_key}.{name}.{param}"
            elif n_elements == 1:
                # Component uses a flat-dict config (no named instances).
                # Write the 2-part key to match the trace variable name so the
                # next run can find the entry without hitting a name-lookup crash.
                name = None
                out_key = f"{comp_key}.{param}"
            else:
                # Multiple unnamed instances — fall back to numeric index.
                name = str(i)
                out_key = f"{comp_key}.{i}.{param}"

            existing_key, existing_entry = _find_existing(
                existing_params, comp_key, key_idx, name, key_param
            )
            if existing_key:
                consumed_existing.add(existing_key)

            # Set initval to the seed value(s) so the next run starts there: a
            # scalar for single-seed, a length-K list for multi-seed (P4).
            # mu/sigma/bounds carry over from the existing entry unchanged.
            # No init_scale: whitening scales are measured from the data at
            # startup, and the key would be warn-ignored anyway.
            entry = _apply_existing_constraints(
                {"initval": mv if K == 1 else mv_list}, existing_entry
            )

            output[out_key] = entry
            key_context[out_key] = (comp_key, i, name)

    # Convert direction-vector pairs (x, y) → their angle (degrees).
    # These pairs (lens xalpha/yalpha, orbit xbigomega/ybigomega) are sampled
    # on wide bounds (±100) so that only the direction arctan2(y, x) matters;
    # their individual values are not meaningful cosine/sine values and must
    # not be written to params.yaml as-is.  The relaxation engine derives the
    # pair from the angle via cos/sin, so writing the angle is correct.
    for x_name, y_name, angle_name in [
        ("xalpha", "yalpha", "alpha"),
        ("xbigomega", "ybigomega", "bigomega"),
    ]:
        _x_keys = {
            k[: -len(f".{x_name}")]: k
            for k in list(output)
            if k.endswith(f".{x_name}")
        }
        _y_keys = {
            k[: -len(f".{y_name}")]: k
            for k in list(output)
            if k.endswith(f".{y_name}")
        }
        # Sorted: the body deletes the x/y entries and inserts the angle in
        # their place, so a hash-ordered set intersection would shuffle the
        # written params file's key order from run to run.
        #
        # `pair_prefix` is the PARAMETER-NAME stem the pair shares -- "lens",
        # "orbit.b" -- and is emphatically not the run `prefix` bound at the
        # top of this function from `config["prefix"]`.  It used to be spelled
        # `prefix` and so shadowed it (review 2.3.8); nothing below the loop
        # read the outer name, so the bug was latent rather than live, but any
        # future line down there would have silently got "lens" where it
        # wanted "fitresults/model".
        for pair_prefix in sorted(set(_x_keys) & set(_y_keys)):
            x_key, y_key = _x_keys[pair_prefix], _y_keys[pair_prefix]
            xv, yv = output[x_key]["initval"], output[y_key]["initval"]
            # initval may be a scalar (single-seed) or a length-K list
            # (multi-seed): convert every seed's (x, y) to its own angle.
            comp_key, idx, name = key_context.get(
                x_key, (pair_prefix.split(".", 1)[0], 0, None)
            )
            existing_key, existing_entry = _find_existing(
                existing_params, comp_key, idx, name, angle_name
            )
            # The angle is written in the unit its entry declares.
            angle_unit = "deg"
            if isinstance(existing_entry, dict):
                angle_unit = existing_entry.get("unit") or angle_unit
            per_rad = u.rad.to(u.Unit(angle_unit))
            xv_list = xv if isinstance(xv, list) else [xv]
            yv_list = yv if isinstance(yv, list) else [yv]
            angles = [
                _start_value(np.arctan2(y, x) * per_rad)
                for x, y in zip(xv_list, yv_list)
            ]
            del output[x_key]
            del output[y_key]
            angle_entry = {
                "initval": angles[0] if len(angles) == 1 else angles,
            }
            # The angle itself is never in ``sampled_vars`` (only the x/y pair
            # is), so its existing entry has NOT been consumed above.  Consume
            # it here and merge it: a user prior/bound on alpha (or bigomega)
            # survives, while the initval comes from the trace MAP.  Without
            # this the pass-through loop below would overwrite the fresh MAP
            # angle with the stale entry, breaking the restart contract.
            if existing_key:
                consumed_existing.add(existing_key)
            output[f"{pair_prefix}.{angle_name}"] = (
                _apply_existing_constraints(angle_entry, existing_entry)
            )

    # config.PHYSICS_KEYS minus `mu`: the fields whose presence makes an
    # entry worth keeping even though the trace says nothing about it.  `mu`
    # is left out deliberately -- a center with no width is not a prior, and
    # `config.validate_sigma_has_center` guards the reverse spelling -- so
    # this is not simply PHYSICS_KEYS and must not be replaced by it.
    #
    # `bound_scale` is here for the same reason `lower`/`upper` are: it is a
    # soft bound's transition width, a real posterior term the user stated,
    # and dropping it silently re-stiffens a barrier they deliberately
    # widened.  Review 2.3.13 is what its omission cost, and the reason it
    # cost anything is that a DERIVED parameter never appears in
    # `sampled_vars`: it is never consumed above, so this loop is its only
    # path into the output file -- and a derived element is exactly where
    # `Parameter.build_pymc` puts a barrier for `bound_scale` to tune.
    # `examples/gj1214`'s `star.A.loggsed: {bound_scale: 25.0}` (shipped
    # until #508) therefore had no path at all, and had to be re-added by
    # hand after every restart-file cycle.
    #
    # What this deliberately does NOT do is start writing derived parameters
    # a START VALUE.  Nothing here reads the trace: the entry is passed
    # through VERBATIM from the file the user wrote, so a derived parameter
    # gets a restart entry only for constraints it already carried, never a
    # MAP `initval` the model would silently override (review 2.3.17).
    _CONSTRAINT_FIELDS = {"sigma", "upper", "lower", "bound_scale"}

    # Pass through existing entries not touched by the trace only if they carry
    # a constraint (prior, bound, or fixed value).  Pure initval-only entries
    # on non-sampled parameters are stale guesses — discard them.
    # Normalize all keys to name notation (star.A.param) regardless of how the
    # existing file expressed them (star.0.param or star.param).
    for key, val in existing_params.items():
        if key not in consumed_existing:
            if not isinstance(val, dict):
                # A BARE value is an initval and nothing else: `star.teff:
                # 5800` (or a list of per-seed starts) states no constraint,
                # so the discard policy above applies to it exactly as it
                # does to `{initval: 5800}`.  Guarding the whole check with
                # `isinstance(val, dict)` made the policy spelling-dependent
                # -- the bare form fell through both branches and was
                # re-emitted into every successive restart file forever.
                continue
            if not (_CONSTRAINT_FIELDS & val.keys()):
                continue
            # For non-sampled constraint parameters (e.g. a Gaia parallax prior
            # applied as a potential on distance), promote initval->mu so the
            # prior center is explicit and cannot accidentally drift if initval
            # is ever edited.  Same logic as for sampled parameters above.
            if (
                _sigma_is_nonzero_number(val.get("sigma"))
                and "mu" not in val
                and "initval" in val
            ):
                center = _promoted_prior_center(val["initval"])
                if center is not None:
                    val = dict(val)
                    val["mu"] = center
            output[_normalize_key(key, config)] = val

    output_path = Path(output_path)
    with open(output_path, "w") as f:
        f.write(
            f"# Generated by mkparam from {Path(str(trace_path)).name}"
            f"  (MAP lp={map_lp:.4f})\n"
        )
        # The seed the fit actually ran with (run.py stamps it whether the
        # user named it or it was drawn), so the run is recoverable from its
        # own output -- the same reason this file carries start values at all.
        # It goes in a COMMENT, not as a key: this is a params file, and
        # `sampler:` belongs in the config, where a reader can paste it.
        _run_seed = getattr(idata, "posterior", None)
        _run_seed = (
            getattr(_run_seed, "attrs", {}).get("random_seed")
            if _run_seed is not None
            else None
        )
        if _run_seed is not None:
            f.write(
                f"# The fit this came from ran with sampler: "
                f"{{seed: {int(_run_seed)}}}  -- add that to the CONFIG "
                f"(not here) to\n"
                f"# reproduce it.  Bit-reproducible for nuts/numpyro/"
                f"blackjax/nutpie/ptde; ptde_async\n"
                f"# fixes the draws but not the arrival order (see "
                f"samplers/samplers.md).\n"
            )
        if K > 1:
            f.write(
                f"# Multi-seed: initval is a length-{K} list of joint posterior\n"
                f"# draws (seed 0 = MAP; 1..{K - 1} = random post-burn-in draws\n"
                f"# from the good chains). Bounds are scalar (seed 0).\n"
            )
        # Only reachable under `mkparam: {force: true}` -- otherwise the gate
        # above already refused.  The warning it logged scrolls away; this
        # file is the artifact that outlives it and gets fed to the next fit,
        # so the provenance has to travel with it.
        if _all_draws_invalid(mode_status):
            f.write(
                "#\n"
                "# *** WARNING: NO VALID DRAWS ***\n"
                f"# All {mode_status.get('n_invalid', 0)} draws "
                f"({100 * mode_status.get('invalid_frac', 0.0):.2f}%) in this "
                f"trace were rejected as\n"
                f"# numerically invalid "
                f"(reasons={mode_status.get('reasons') or {}}). These seeds\n"
                f"# were emitted only because `mkparam: {{force: true}}` was "
                f"set. They do NOT\n"
                f"# describe a posterior -- do not start a production fit "
                f"from this file.\n"
            )
        f.write(_overdisperse_block(K, burnin_diag))
        yaml.dump(output, f, default_flow_style=False, sort_keys=True)

    logger.info(f"mkparam: written {output_path}")
    return output_path
