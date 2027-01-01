import contextlib
import gc
import importlib
import itertools
import logging
import multiprocessing as mp
import os
import signal
import textwrap
import time
import traceback
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import pytensor
import xarray as xr
from matplotlib.backends.backend_pdf import PdfPages

from exozippy.config import user_entry
from exozippy.samplers import (
    convergence,
    de_metropolis,
    nuts_checkpoint,
    nuts_options,
)
from exozippy.samplers._common import (
    DEFAULT_TUNE_FORECAST,
    DEFAULT_TUNE_FORECAST_AFTER,
    IN_MEMORY_THINNED_GROUPS,
    NTHIN_IN_MEMORY_ATTR,
    default_cores,
    map_draws,
)
from exozippy.samplers.ptde import ptde_sample
from exozippy.samplers.ptde_async import ptde_async_sample
from exozippy.system import KNOWN_BLOCK_KEYS, System

from . import reporting
from .angles import (
    adopt_direct_angles,
    choose_direct_angles,
)
from .angles import (
    apply_choices as apply_direct_angle_choices,
)
from .angles import (
    choices_from_json as direct_angle_choices_from_json,
)
from .angles import (
    choices_to_json as direct_angle_choices_to_json,
)
from .angles import (
    has_auto_slots as has_auto_angle_slots,
)
from .angles import (
    restore_from_trace as restore_direct_angles,
)
from .corner_utils import (
    collect_corner_samples,
    histogram_grid_degenerate,
    save_corner_plot,
)
from .diagnostics import (
    ModelAuditor,
    bound_pileup_findings,
    cap_alarm_findings,
    log_bound_pileups,
    log_cap_alarms,
)
from .logger import bullets, fmt_duration, log_warning_recap, setup_logging
from .mkparam import write_param_file
from .outputs.ledger import (
    HOT_FAILED,
    HOT_NOT_SEARCHED,
    hot_search_from_json,
    hot_search_to_json,
    ledger_from_json,
    ledger_to_json,
)
from .outputs.modeling import build_modeling_output, compile_modeling_pdf
from .outputs.modes import DEFAULT_MAX_INVALID_FRAC, mode_suffix
from .outputs.report_pipeline import build_mode_reports
from .plotrender import plot_pool
from .polish import (
    DEFAULT_POLISH_TIMEOUT_S,
    polish_rounds,
    resolve_polish_steps,
    resolve_polish_timeout,
)
from .trace_meta import (
    HOT_SEARCH_ATTR,
    POSTERIOR_UNITS,
    POSTERIOR_UNITS_UNFINISHED,
    SEED_LEDGER_ATTR,
    UNITS_ATTR,
    apply_metadata,
    check_trace_coordinates,
    check_trace_freshness,
    restore_build_choices,
    stamp_trace_attr,
    structural_metadata,
)
from .whitening import prepare_whitening, restore_whitening_for_resume

logger = logging.getLogger(__name__)


def _blackjax_chain_method(chain_method, chains, n_devices):
    """
    The chain method blackjax can actually run with ``n_devices`` JAX devices.

    pymc's blackjax path maps ``chain_method: parallel`` onto ``jax.pmap``,
    one chain per device, with no check that the devices exist.  Importing
    ``pymc.sampling.jax`` forces 100 host devices through ``XLA_FLAGS``, but
    that only takes effect if the JAX backend has not started yet; once
    anything in the process has touched JAX (a notebook, a second fit, an
    earlier test on the same xdist worker) there is one CPU device and two
    chains crash inside ``pmap`` with an opaque "cannot select an axis to
    squeeze out" (#506).  Vectorized chains run the same NUTS kernel under
    ``jax.vmap`` on one device, so warn and switch.  numpyro is not routed
    through here: its MCMC already warns and runs the chains sequentially.
    """
    if chain_method != "parallel" or chains <= n_devices:
        return chain_method
    logger.warning(
        f"sampler.chain_method: parallel needs one JAX device per chain, but "
        f"{chains} chains were requested and JAX has {n_devices} device(s) "
        f"(the JAX backend started before pymc could raise the host device "
        f"count). Running the blackjax chains vectorized on one device "
        f"instead; set 'chain_method: vectorized' to silence this."
    )
    return "vectorized"


# Every key `_run_fit` reads off the `sampler:` block. Anything else is
# warned about and ignored, so this set must stay a superset of the keys the
# code actually consumes: a key missing here produces a warning saying it will
# be IGNORED about a key that is in fact HONORED, which is worse than no
# warning at all (that is how 'jitter' -- the very key the sample_jax_nuts
# comment tells users to opt back in with -- got flagged as unknown).
# tests/test_known_keys.py cross-checks this set against the `sampler_cfg`
# accesses in this module's own source, in both directions, so it cannot
# silently drift again. Add the key here in the same edit that consumes it.
KNOWN_SAMPLER_KEYS = {
    "tune",
    "draws",
    "chains",
    "cores",
    "target_accept",
    "method",
    "n_temps",
    "T_max",
    "n_chains",
    "adapt_ladder",
    "de_mode_hop",
    "nested_backend",
    "checkpoint_dir",
    "nlive",
    "dlogz",
    "walks",
    "recompute_trace",
    "nthin",
    "measure_scales",
    "profile",
    "min_ess",
    "max_rhat",
    "maxtime",
    "chain_method",
    "jitter",
    "checkpoint_every",
    "eval_timeout",
    "rung_thin_factor",
    "rung_thin_start",
    "rung_thin_after",
    "collect_rung_timing",
    "swap_schedule",
    "seed_polish",
    "polish_timeout",
    "seed",
    "store_hot_chains",
    "de_partner_snapshot",
    "start_dispersion",
    "tune_forecast",
    "tune_forecast_after",
    "nuts",
}


@contextlib.contextmanager
def sigterm_as_interrupt():
    """Map SIGTERM to Python's default SIGINT handler while sampling.

    A batch scheduler (`qsig -s SIGTERM <job_id>` / `kill -TERM <pid>`) can
    then interrupt sampling the same way a terminal Ctrl+C already does,
    instead of Python's default SIGTERM action (immediate termination with no
    partial trace saved). ``pm.sample`` already handles a KeyboardInterrupt
    raised mid-sampling gracefully -- that's exactly how the maxtime cutoffs
    work.

    Used by every branch that calls ``pm.sample`` directly: PyMC NUTS, the
    DE-Metropolis variants, and **nutpie**, which was missed until 2026-08
    and is the one that most needed saying out loud -- it reaches
    ``pm.sample`` through an EXTERNAL sampler, so whether the interrupt
    survives is nutpie's decision rather than PyMC's. It does:
    ``nutpie.sample`` catches ``KeyboardInterrupt`` and returns
    ``background_sampler.abort()``, i.e. the draws taken so far (verified
    against nutpie 0.16.11).

    The numpyro/blackjax branch is deliberately NOT wrapped, and that is not
    an oversight of the same kind: it goes through ``sample_jax_nuts``, whose
    chain runs inside one jitted scan with no Python frame to raise in --
    the same reason ``maxtime`` cannot be honored there (see
    ``warn_maxtime_unsupported``). The PTDE and async-PTDE samplers manage
    their own signal handling in ``samplers/_common.py``.
    """
    old_sigterm = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, old_sigterm)


class WrapupProgress:
    """Announce each wrap-up stage as it starts (review 2.3.5).

    Wrap-up used to be MUTE.  On examples/ob09020 the last three log lines
    were the sampler finishing, the hot-chain clustering, and the
    gradient-fallback notice -- then nothing at all for 38+ minutes while
    the serial polish ran (review 6.11.3), and from outside the process the
    only way to tell "computing" from "hung" was to sample
    /proc/<pid>/stat twice and see one core pinned.  A user should not need
    that, and neither should an agent: it cost a wrong diagnosis in the
    session that found it.

    So each stage says what it is starting and how many items it will chew
    through, stamped with elapsed time since wrap-up began.  One line per
    stage, not one per item: the fit log is already INFO-heavy and a stage
    boundary is the resolution a watcher actually needs -- within a stage,
    the long poles carry their own heartbeats (the DE polish's is
    ptde.POLISH_PROGRESS_S).

    No fixed denominator ("stage 3 of 9") on purpose: the stage list is
    conditional (per-mode outputs only for a multimodal fit, plots only for
    the components that have them), and a total that lies is worse than no
    total.
    """

    def __init__(self):
        self.t0 = time.time()
        # The stage running now: what a wrap-up failure is reported against
        # (_record_wrapup_failure), so "wrap-up failed" always says WHERE.
        self.current = "start of wrap-up"

    def stage(self, what):
        self.current = what
        logger.info(
            f"Wrap-up (t+{fmt_duration(time.time() - self.t0)}): {what}"
        )

    def done(self):
        logger.info(
            f"Wrap-up complete in {fmt_duration(time.time() - self.t0)}."
        )


def _wrapup_failure_note(stage, prefix, trace_path):
    """The one-paragraph statement a failed wrap-up leaves behind."""
    return (
        f"WRAP-UP FAILED at stage '{stage}'. The trace at {trace_path} was "
        f"saved before wrap-up started and is intact. Fix the cause (the "
        f"error above) and rerun this fit with 'sampler: {{recompute_trace: "
        f"false}}' to finish the whole wrap-up from the saved trace without "
        f"re-sampling. Outputs from the stages that did not run are MISSING "
        f"or from an EARLIER run, and this run wrote NO restart parameter "
        f"file: any *.params.N.yaml beside the config predates it."
    )


def _record_wrapup_failure(exc, stage, prefix, trace_path):
    """Mark a failed wrap-up in every artifact a user reads (review 2.14.12).

    Under the three-phase ruling (JDE 2026-09-25) a wrap-up failure RAISES
    -- the trace is on disk and `recompute_trace: false` resumes -- so the
    failure has to be stated where the user looks, not only in a traceback
    that scrolls past: the log (ERROR), ``<prefix>_summary.txt`` (the note
    goes on top, above any summary an earlier stage of this run or an
    earlier run wrote) and, through ``exc.add_note``, the traceback that
    ``run_fit`` records in the GUI's status.json.  The note also says that
    no restart file was written, because the newest ``*.params.N.yaml`` on
    disk would otherwise read as this run's.

    Never raises past the original: a failure while recording is logged and
    the ORIGINAL exception is what propagates (the caller re-raises it).
    """
    note = _wrapup_failure_note(stage, prefix, trace_path)
    exc.add_note(note)
    logger.error(note)
    summary_path = Path(str(prefix) + "_summary.txt")
    try:
        previous = (
            summary_path.read_text(encoding="utf-8")
            if summary_path.exists()
            else ""
        )
        banner = "!" * 70
        summary_path.write_text(
            f"{banner}\n{note}\nError: {type(exc).__name__}: {exc}\n"
            f"{banner}\n\n{previous}",
            encoding="utf-8",
        )
    except OSError:
        # The original failure is what the caller re-raises; a disk that
        # refuses this write must not replace it.
        logger.error(
            "could not record the wrap-up failure in %s",
            summary_path,
            exc_info=True,
        )


def _wrapup_interrupt_note(config):
    """What a Ctrl-C during wrap-up did and did not cost (review 2.3.5d).

    Sampling documents its own interrupt behavior ("finishing in-flight
    evaluations..."); wrap-up documented none, so an impatient Ctrl-C felt
    like it might throw away the multi-day trace.  It cannot: the trace is
    written to disk BEFORE any of this runs, and every remaining artifact is
    a report derived from it, regenerated by rerunning the fit with
    `recompute_trace: false` -- which is exactly what ``exozippy-modes``
    does (review 1.3.9).
    """
    prefix = Path(config.get("prefix", "fitresults/planet"))
    return (
        f"Interrupted during wrap-up. The trace at {prefix}_trace.nc was "
        f"saved before wrap-up started and is untouched; only the reports "
        f"not yet written are missing. Regenerate them without "
        f"re-sampling: exozippy-modes <this fit's config.yaml> (the same as "
        f"rerunning the fit with 'sampler: {{recompute_trace: false}}')"
    )


# Every `method:` value _run_fit dispatches on, in the order the dispatch
# tests them.  This is the universe METHOD_ONLY_SAMPLER_KEYS is scored
# against, so a new sampler branch belongs here in the same edit.
LARGE_POLISH_MOVE_SIGMA = 3.0
"""A seed-polish move of a user's start value larger than this many of the
element's own 1-sigma widths at the start (``Parameter.start_width``: the
startup probe's measured 0.5-nat step) is a WARNING after the startup table;
smaller moves are the polish doing its job and are logged at DEBUG
(docs/logging.md, JDE 2026-11-08).

Why a multiple of the uncertainty and not a percentage: a percentage is right
only by coincidence of units -- a 10% move of a noise variance is irrelevant
while a 1% move of a t_0 can be hundreds of sigma.  Why 3: the width is the
CONDITIONAL one (curvature along one axis, the others held), which is at most
the marginal width, so a seed fitted to the same data can sit a sigma or two
off in this unit through ordinary correlations alone; a move past 3 sigma
costs at least ~4.5 nats along that axis alone (k**2 / 2), which a seed from
the same model and data does not do -- it is stale, from a different model,
or a different solution."""

SAMPLER_METHODS = (
    "nuts",
    "numpyro",
    "blackjax",
    "nutpie",
    "nested",
    "ptde",
    "ptde_async",
    "demc",
    "demcz",
)

# The three families the dispatch really has.  Named once, because the
# method-only table below is mostly these three tuples and a per-family knob
# that silently grew a second consumer is the 2.4.2 defect arriving from the
# other direction.
_HMC_METHODS = ("nuts", "numpyro", "blackjax", "nutpie")
_JAX_METHODS = ("numpyro", "blackjax")
_PTDE_METHODS = ("ptde", "ptde_async")
_DE_METHODS = ("demc", "demcz")
# Every method that draws a fixed-length MCMC chain, i.e. everything but
# nested sampling, whose length is set by its own stopping rule.
_CHAIN_METHODS = tuple(m for m in SAMPLER_METHODS if m != "nested")


def _effective_sampler_branch(method):
    """The branch `_run_fit` will actually take for ``method``.

    An unrecognized `method:` value falls through to the nuts branch and
    always has (samplers.md), so it must be scored as `nuts` here: warning
    that `chains` is IGNORED under `method: nutts` would be FALSE, since the
    branch that runs does consume it.  A warning that cries wolf is the exact
    failure this whole mechanism exists to avoid.
    """
    return method if method in SAMPLER_METHODS else "nuts"


# Samplers that cannot honor `maxtime`, and why -- one reason each, because
# they are not the same reason.  The three external NUTS backends run their
# whole chain outside Python's per-draw loop (the JAX ones inside one jitted
# scan, nutpie inside Rust), so there is no point at which a wall-clock check
# could raise the KeyboardInterrupt that the maxtime mechanism turns into a
# graceful stop; PyMC agrees and says so out loud, since pm.sample RAISES for
# a `callback` with any `nuts_sampler` but its own.  `nested` is here for a
# different reason: nested_sample takes an iteration cap (`maxiter`) and no
# wall clock at all, and run.py forwards neither -- found while re-verifying
# review 2.3.6's consumer table, and silent until then.
_MAXTIME_UNSUPPORTED_REASONS = {
    # numpyro honors maxtime between the chunks of its checkpointed
    # sampler (samplers/nuts_checkpoint.py), so it is unsupported only with
    # checkpointing off.
    "numpyro": (
        "with checkpoint_every: 0 the chain runs in one jitted call with no "
        "point to stop at (set checkpoint_every > 0 to stop between chunks)"
    ),
    "blackjax": (
        "external NUTS samplers run the chain outside Python's per-draw "
        "loop and invoke no callback, so there is nothing to interrupt"
    ),
    "nutpie": (
        "external NUTS samplers run the chain outside Python's per-draw "
        "loop and invoke no callback, so there is nothing to interrupt"
    ),
    "nested": (
        "nested sampling stops on its own evidence criterion and takes no "
        "wall-clock cap (nested_sample has maxiter, which run.py does not "
        "forward)"
    ),
}
MAXTIME_UNSUPPORTED_METHODS = tuple(_MAXTIME_UNSUPPORTED_REASONS)


def warn_maxtime_unsupported(method, maxtime, checkpoint_every=0):
    """Say so when `maxtime:` cannot be honored by the selected sampler.

    A key that is silently ignored is worse than one that is refused: the
    whole point of `maxtime` is that a scheduler-bound job stops itself
    before the queue kills it, so a user who sets it and gets nothing has no
    partial trace AND no idea why.  demc already warns for exactly this
    reason (PyMC's population path discards per-draw callbacks); these were
    the remaining silent ones.

    Returns True when a warning was emitted, so the check is exercisable
    without running a fit -- same shape as ``warn_unknown_sampler_keys``.
    """
    reason = _MAXTIME_UNSUPPORTED_REASONS.get(method)
    if maxtime is None or reason is None:
        return False
    if method == "numpyro" and checkpoint_every > 0:
        return False
    logger.warning(
        f"{method}: maxtime={float(maxtime):.0f}s is IGNORED -- {reason}. "
        f"Use method: nuts, ptde_async or demcz for a wall-clock cap."
    )
    return True


# Sampler keys only SOME methods consume.  A key here is silently inert under
# every other method: it is in KNOWN_SAMPLER_KEYS, so warn_unknown_sampler_keys
# says nothing, and the branch that would read it is never taken.
#
# That is the whole defect (reviews 2.4.2 and 2.3.6).  2.4.2 landed the
# mechanism for the three keys it had traced.  store_hot_chains was one of
# them -- forwarded only to ptde_async, so under method: ptde the hot-chain
# mode discovery simply never ran and the user was told nothing.  That one is
# now FIXED AT THE SOURCE rather than described: both loops share
# samplers._common.HotChainRecorder, so the key is honored either way and no
# longer appears in the table below.  rung_thin_factor / rung_thin_start
# remain, ptde-only and correctly so.  2.3.6 is that finding on the full list: at least a dozen
# more keys are read by exactly one branch or family.
#
# THE HEADLINE IS `chains`.  It is forwarded to the HMC branches and to demc /
# demcz and to nothing else, so under method: ptde / ptde_async -- the
# recommended default for every microlensing fit -- a user's
# `sampler: {chains: 16}` was silently ignored, and those samplers size their
# population from the parameter count instead (_common.resolve_n_chains).
# Measured on examples/kelt4 RV-only, 2026-09-11: `chains: 5` gave 5 chains
# under method: nuts and 30 under method: ptde.  It is the single most likely
# spelling of "give me more chains", and the PTDE spelling is `n_chains`.
#
# Values are the methods that DO consume the key.  Deliberately NOT in this
# table, and each for the same reason -- the warning would be false:
#
#   * `cores` -- not passed to sample_jax_nuts, but it governs the seed
#     polish and the post-hoc lp fill on EVERY path, so it is never inert;
#   * `min_ess` / `max_rhat` -- the PTDE samplers' early stop, but also the
#     convergence-report thresholds every path prints;
#   * `maxtime` -- has its own channel (warn_maxtime_unsupported above),
#     which names the per-sampler reason rather than a consumer list;
#   * `seed`, `nthin`, `measure_scales`, `profile`, `recompute_trace`,
#     `seed_polish`, `polish_timeout`, `method` -- read on every path.
METHOD_ONLY_SAMPLER_KEYS = {
    # Chain geometry.  `chains` is the headline above; tune/draws are the
    # same shape against `nested`, whose length comes from its own stopping
    # rule and whose posterior group is a fixed-size equal-weight resample.
    "chains": _HMC_METHODS + _DE_METHODS,
    "tune": _CHAIN_METHODS,
    "draws": _CHAIN_METHODS,
    # Hamiltonian step size adaptation: no gradient-free sampler has a
    # target acceptance to aim at.
    "target_accept": _HMC_METHODS,
    # pymc.sampling.jax.sample_jax_nuts only.
    "chain_method": _JAX_METHODS,
    "jitter": _JAX_METHODS,
    # samplers/nuts_checkpoint.py: numpyro only.
    "checkpoint_every": ("numpyro",),
    # The NUTS options block (samplers/nuts_options.py, #623): every HMC
    # path translates it into its own backend's spelling.
    "nuts": _HMC_METHODS,
    # samplers/nested.py only.
    "nested_backend": ("nested",),
    "nlive": ("nested",),
    "dlogz": ("nested",),
    "walks": ("nested",),
    "checkpoint_dir": ("nested",),
    # The parallel-tempered DE family.
    "n_temps": _PTDE_METHODS,
    "T_max": _PTDE_METHODS,
    "n_chains": _PTDE_METHODS,
    "adapt_ladder": _PTDE_METHODS,
    "de_mode_hop": _PTDE_METHODS,
    # The SAMPLER half only: the seed polish (DE engine) and the startup
    # whitening probe honor it on every method (reviews 2.6.35, 2.6.41),
    # which is what METHOD_ONLY_KEYS_HONORED_ELSEWHERE says in the warning.
    "eval_timeout": _PTDE_METHODS,
    "swap_schedule": _PTDE_METHODS,
    "collect_rung_timing": _PTDE_METHODS,
    # Per-RUNG start dispersion (8.4.7): meaningless without a ladder, so it
    # is PTDE-only rather than an all-method key.
    "start_dispersion": _PTDE_METHODS,
    # The tune-phase finish forecast (samplers._common.TuneForecast): both
    # PTDE loops honor it; no other sampler has a tune it could shorten
    # under maxtime.
    "tune_forecast": _PTDE_METHODS,
    "tune_forecast_after": _PTDE_METHODS,
    # store_hot_chains USED to read ("ptde_async",) here; it is now honored
    # by BOTH PTDE loops, because retaining a thinned copy of the hot rungs
    # has nothing to do with how proposals are scheduled
    # (samplers._common.HotChainRecorder owns it and both call it).  It stays
    # in this table rather than moving to ALL_METHOD: an HMC or nested run
    # has no ladder, so there is still a method that ignores it, and the
    # partition test is what insists the distinction be spelled out.
    "store_hot_chains": _PTDE_METHODS,
    # ... and the documented asymmetry that IS real.  These two address the
    # blocking that async dispatch removes outright, so there is nothing for
    # ptde_async to honor.
    # ptde_async-only for a real reason, the mirror image of
    # rung_thin_factor's: ptde's population is synchronized by construction,
    # so there is no archive to take a snapshot OF.  See review 2.4.20.
    "de_partner_snapshot": ("ptde_async",),
    "rung_thin_factor": ("ptde",),
    "rung_thin_start": ("ptde",),
    "rung_thin_after": ("ptde",),
}

# The other half of the vocabulary: keys every path reads, whatever `method:`
# selects.  Together with METHOD_ONLY_SAMPLER_KEYS this PARTITIONS
# KNOWN_SAMPLER_KEYS, and tests/test_method_only_sampler_keys.py asserts the
# partition in both directions -- so a key cannot join the vocabulary without
# a ruling on whether some method silently ignores it, which is how a dozen
# came to be silent (2.3.6).  The four entries here whose honoring is PARTIAL
# rather than universal carry their reason in the comment above
# METHOD_ONLY_SAMPLER_KEYS; they are here because on no path are they inert.
ALL_METHOD_SAMPLER_KEYS = {
    "method",
    "cores",
    "seed",
    "seed_polish",
    "polish_timeout",
    "nthin",
    "measure_scales",
    "profile",
    "recompute_trace",
    "min_ess",
    "max_rhat",
    "maxtime",
}


# Method-only keys that a stage OUTSIDE the sampler also reads on every
# method.  The warning for these says the SAMPLER ignores the key and what
# still honors it -- "IGNORED ... Remove it" would be false (review 2.6.35's
# config-vocabulary ruling: `eval_timeout` reaches the seed polish and the
# whitening probe whatever `method:` is, because a slow or hung logp call can
# stall either of them on any method).
METHOD_ONLY_KEYS_HONORED_ELSEWHERE = {
    "eval_timeout": (
        "the seed polish's DE engine, the startup whitening probe and the "
        "wrap-up's per-draw evaluations (lp, branch weights, evidence, "
        "hot-chain midpoints) still bound every logp call by it"
    ),
}


def warn_method_only_sampler_keys(sampler_cfg, method):
    """Warn about keys the CHOSEN method does not consume.

    Only keys the user EXPLICITLY set are reported -- these all have defaults,
    and warning about a default nobody wrote would fire on every run and teach
    people to ignore the log.

    Must be called AFTER `method` is resolved and lowercased.  It deliberately
    does not live beside warn_unknown_sampler_keys, which runs early enough
    that `method` may still be None (auto-selection has not happened yet).

    The message names whichever side of the split is SHORTER -- the consumers
    for a key one family owns, the non-consumers for a key only `nested`
    ignores -- because "only nuts / numpyro / blackjax / nutpie / ptde /
    ptde_async / demc / demcz consume it" is a list a reader has to diff by
    hand to find the one method that matters.

    Returns the sorted list of (key, method) pairs warned about, so the check
    is exercisable without running a fit -- same shape as its two siblings.
    """
    branch = _effective_sampler_branch(method)
    warned = []
    for key, consumers in sorted(METHOD_ONLY_SAMPLER_KEYS.items()):
        if key not in sampler_cfg or branch in consumers:
            continue
        warned.append((key, method))
        ignored_by = tuple(m for m in SAMPLER_METHODS if m not in consumers)
        if len(consumers) <= len(ignored_by):
            detail = f"only {' / '.join(consumers)} consume(s) it"
            remedy = f"switch method to one of: {', '.join(consumers)}"
        else:
            detail = f"every method except {' / '.join(ignored_by)} reads it"
            remedy = f"switch method away from: {', '.join(ignored_by)}"
        elsewhere = METHOD_ONLY_KEYS_HONORED_ELSEWHERE.get(key)
        if elsewhere is not None:
            logger.warning(
                f"{method}: sampler key '{key}' is IGNORED by the sampler -- "
                f"{detail} while sampling -- but {elsewhere}, so it is not "
                f"inert.  For the sampler to honor it too, {remedy}."
            )
            continue
        logger.warning(
            f"{method}: sampler key '{key}' is IGNORED -- {detail}. "
            f"Remove it, or {remedy}."
        )
    return warned


# Sampler keys this project used to accept, and what happened to them.  A
# retired key is not a typo -- it is a line a working config once needed --
# so it gets its own sentence instead of "Did you mean 'method'?".
#
# `init` (review 5.3.3a): read and forwarded to pm.sample for as long as run.py
# has existed, and inert for just as long.  pymc's own pm.sample docstring says
# of it, verbatim, "This argument is ignored when manually passing the NUTS
# step method", and the plain-NUTS branch passes `step=pm.NUTS(...)`.  So a
# grep for an unused variable found nothing while the key did nothing, which
# is why it survived every refactor.  It is DELETED rather than made live, and
# that is JDE's ruling with a reason: `initvals`' own docstring entry reads
# "Initialization methods for NUTS (see ``init`` keyword) can overwrite the
# default", so dropping the explicit step to give `init` its effect back would
# let an adapt_diag jitter move the chain off the polished start -- the exact
# pathology seed_polish exists to prevent.  Keeping the step is what makes the
# start authoritative.
RETIRED_SAMPLER_KEYS = {
    "init": (
        "pm.sample ignores `init` whenever an explicit NUTS step is passed "
        "(pymc's own docstring), and run.py always passes one, so this key "
        "has never had an effect. Delete the line: the start values come "
        "from the relaxation engine and the seed polish, which is what "
        "keeping the explicit step protects."
    ),
}


def resolve_cores_setting(raw):
    """Turn a user's `sampler: cores:` value into an int, or None for AUTO.

    Review 5.3.3(e).  `cores: "auto"` used to reach a bare ``int()`` and die
    with ``invalid literal for int() with base 10: 'auto'`` raised from inside
    run.py -- a traceback naming neither the config key nor the remedy, for a
    spelling ``n_temps:`` accepts -- while the SAME value handed to the seed
    polish warned by name and took the default grant.

    Failing fast is right HERE and warn-and-continue is right THERE, and the
    difference is positional rather than a disagreement: this parse runs
    before any work exists to lose, whereas ``_resolve_polish_cores`` can be
    reached from a wrap-up stage and sanitizes the same user spelling there
    (a user-input quality-of-life translation, not an internal fallback).
    What the two must not do is disagree about what
    the key MEANS -- that is how one rule came to have two behaviors (review
    6.11.3) -- so both messages say that an ABSENT cores is the automatic
    grant and that ``cores: 1`` is how to ask for serial.

    ``cores: 0`` -- and any negative value -- is the AUTOMATIC grant, and it
    is normalized to the ``None`` sentinel HERE, at the parse boundary, so
    the three resolvers downstream cannot disagree about it (review 2.4.8).
    They used to: ``create_pool`` took ``min(0, total_proposals)`` and ran
    SERIAL, ``_resolve_polish_cores`` read ``n <= 1`` and ran SERIAL, and
    ``nested.py``'s ``cores or default_cores()`` read 0 as falsy and took the
    AUTO grant -- one written number, three behaviors, in the three stages of
    a single run.  JDE's ruling is that ``<= 0`` means AUTO everywhere, which
    is also the reading a user who wrote 0 most likely meant.

    It WARNS rather than raising or silently clamping -- rope, not gates.  A
    zero is a plausible spelling of "let the machine decide", so the run
    continues with that reading, but the user is told which reading they got
    and that ``cores: 1`` is how to ask for serial instead.  The wording
    matches this function's own refusal and ``_resolve_polish_cores``'s
    warning: all three say that an absent cores IS the automatic grant and
    that ``cores: 1`` is serial.
    """
    if raw is None:
        return None
    try:
        n = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"sampler: cores: {raw!r} is not a number of cores. Omit the "
            f"`cores:` key entirely for the automatic grant (a fraction of "
            f"the physical cores, leaving one for the OS and your shell), "
            f"or write `cores: 1` for serial."
        ) from None
    if n <= 0:
        logger.warning(
            f"sampler: cores: {n} is not a number of cores; taking the "
            f"automatic grant instead (which is also what an absent cores "
            f"takes: a fraction of the physical cores, leaving one for the "
            f"OS and your shell). If you meant one core, write cores: 1 for "
            f"serial."
        )
        return None
    return n


def warn_retired_sampler_keys(sampler_cfg):
    """Say what became of a `sampler:` key this project used to accept.

    Split out of ``warn_unknown_sampler_keys`` so a retired key gets an
    explanation rather than a typo suggestion: a user who wrote it was
    following documentation that used to be right, and "Did you mean
    'method'?" tells them nothing about what to do now.

    Returns the sorted list of retired keys present, so the check is
    exercisable without running a fit -- same shape as its siblings.
    """
    retired = sorted(set(sampler_cfg) & set(RETIRED_SAMPLER_KEYS))
    for key in retired:
        logger.warning(
            f"sampler key '{key}' is RETIRED and does nothing. "
            f"{RETIRED_SAMPLER_KEYS[key]}"
        )
    return retired


def warn_unknown_sampler_keys(sampler_cfg):
    """Warn about `sampler:` keys this module does not consume.

    Returns the sorted list of unrecognized keys (empty when all are known),
    so the check is exercisable without running a fit.

    Retired keys are excluded here and reported by
    ``warn_retired_sampler_keys`` instead -- two messages about one line
    would be one too many, and only one of them is useful.
    """
    unknown = sorted(
        set(sampler_cfg) - KNOWN_SAMPLER_KEYS - set(RETIRED_SAMPLER_KEYS)
    )
    if unknown:
        logger.warning(
            f"Unrecognized key(s) {', '.join(map(repr, unknown))} in the "
            f"sampler block will be ignored.{_did_you_mean(unknown, KNOWN_SAMPLER_KEYS)}"
            f"\nCorrect or remove them; valid sampler keys: "
            f"{', '.join(sorted(KNOWN_SAMPLER_KEYS))}."
        )
    return unknown


def _did_you_mean(unknown, known):
    """' Did you mean ...?' for the unknown keys with a near-miss among the
    known ones (case is never folded: a case variant is suggested, never
    accepted); empty when none is close."""
    import difflib

    hints = []
    for key in unknown:
        close = difflib.get_close_matches(
            str(key), sorted(map(str, known)), n=1, cutoff=0.75
        )
        if close:
            hints.append(f"'{key}' -> '{close[0]}'")
    return f"  Did you mean: {', '.join(hints)}?" if hints else ""


def warn_unknown_block_keys(block_cfg, known, name):
    """Warn about unrecognized sub-keys in one reserved config BLOCK.

    The same shape as ``warn_unknown_sampler_keys`` above, deliberately:
    before review 2.3.10 the file had two shapes for this and only one
    block that used either -- ``modeling:`` warned through an inline loop
    while ``modes:``, ``mkparam:`` and ``gui:`` said nothing, so
    ``modes: {ledgr: false}`` left the seed ledger on and
    ``mkparam: {forse: true}`` left the invalid-seed refusal armed.  A
    params-or-config key that states an intention and silently delivers the
    opposite is the whole defect.

    ``known`` comes from ``system.KNOWN_BLOCK_KEYS``, which is the one owner
    of these vocabularies (introspect.py publishes the same table to the
    GUI).  Returns the sorted unrecognized keys, so the check is exercisable
    without running a fit.
    """
    if not isinstance(block_cfg, dict):
        return []
    unknown = sorted(set(block_cfg) - set(known))
    if unknown:
        logger.warning(
            f"Unrecognized key(s) {', '.join(map(repr, unknown))} in the "
            f"{name} block will be ignored.{_did_you_mean(unknown, known)}"
            f"\nCorrect or remove them; valid {name} keys: "
            f"{', '.join(sorted(known))}."
        )
    return unknown


def warn_unknown_config_blocks(config):
    """Run ``warn_unknown_block_keys`` over every reserved block (2.3.10).

    Called once at startup rather than where each block is consumed: two of
    the four are read by other modules (``mkparam:`` by mkparam.py,
    ``gui:`` by gui/status.py) and ``modeling:`` is not read until wrap-up,
    so a warning at the point of use would reach the user hours into a fit
    -- or, for a fit that died first, never.
    """
    reported = {}
    for name, known in KNOWN_BLOCK_KEYS.items():
        unknown = warn_unknown_block_keys(config.get(name) or {}, known, name)
        if unknown:
            reported[name] = unknown
    return reported


def run_fit(config, user_params=None):
    """The main library entry point to run an orbital fit.

    ``config`` is the system-config dict (what the CLI loads from the YAML
    file). ``user_params`` optionally supplies the parameter overrides as an
    in-memory dict; when omitted, ``config["parameter_file"]`` is read from
    disk as before. Data-file paths inside ``config`` are resolved relative
    to the current working directory, so a dict caller should chdir first
    (the same contract as solve_api).

    Thin wrapper around ``_run_fit`` that guarantees the GUI status file (when
    enabled via config["gui"]["snapshot"] or EXOZIPPY_GUI_SNAPSHOT=1) is left
    on a terminal phase on EVERY exit path -- a normal completion writes
    "done", a Ctrl+C / SIGTERM graceful abort writes "stopped", any other
    exception writes "error". A monitoring GUI therefore never sees the file
    stranded on a non-terminal phase after the process is gone. The reporter
    is a no-op when the flag is off, so ordinary non-GUI runs write nothing
    extra.
    """
    from exozippy.gui.status import GuiReporter
    # Probe the C toolchain before anything compiles: a missing g++ or
    # missing Python.h otherwise surfaces as a CompileError deep inside the
    # first pytensor.function call. Falls back to the (much slower)
    # pure-Python backend with a WARNING naming the fix.  Called by
    # _run_fit right after setup_logging, so that warning reaches
    # <prefix>.log and the recap (it was printed to stderr only).

    gui = GuiReporter.from_config(config)
    gui.phase("preparing")
    try:
        result = _run_fit(config, gui, user_params=user_params)
    except KeyboardInterrupt:
        # PTDE/NUTS raise KeyboardInterrupt for a during-tune or second-signal
        # abort; a graceful during-draws stop instead returns partial draws and
        # completes normally (-> "done" below).
        #
        # An interrupt during WRAP-UP is a different event and now says so:
        # the trace is already on disk, so nothing irreplaceable was lost
        # and the reports can be regenerated.  Sampling's own interrupt
        # behavior is announced by the samplers; this was the one phase that
        # left the user guessing (review 2.3.5d).
        if getattr(gui, "last_phase", None) == "writing":
            logger.warning(_wrapup_interrupt_note(config))
        gui.terminal("stopped")
        raise
    except BaseException:
        # Record the traceback in the status file: the interpreter is gone by
        # the time a monitor sees phase "error", so this is the only place the
        # cause survives (e.g. a wrap-up crash after a graceful stop).
        gui.terminal("error", error=traceback.format_exc())
        raise
    gui.terminal("done")
    return result


def _run_fit(config, gui, user_params=None):
    """
    The main library entry point to run an orbital fit.
    """

    # 1. Prepare output directory
    prefix = Path(config.get("prefix", "fitresults/planet"))
    parent_dir = prefix.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(prefix, config.get("logger_level", "INFO"))
    from exozippy.pytensor_fallback import ensure_usable_backend

    ensure_usable_backend()

    # 1b. The credible-interval width every report is written in.  Applied
    # HERE, before anything can summarize a posterior, because the setting is
    # process-wide (exozippy.reporting) and a summary computed at the default
    # would be cached with that width.  Unrecognized keys are warned about and
    # ignored, matching the modeling: block below.
    reporting_cfg = config.get("reporting", {}) or {}
    for _key in reporting_cfg:
        if _key != reporting.CONFIG_KEY:
            logger.warning(
                f"Unrecognized key '{_key}' in the reporting block will be "
                f"ignored. Recognized keys: ['{reporting.CONFIG_KEY}']."
            )
    reporting.configure_from(reporting_cfg)

    # 2. Load the sampler settings (flat under sampler:)
    sampler_cfg = config.get("sampler", {})
    tune = int(sampler_cfg.get("tune", 2000))
    draws = int(sampler_cfg.get("draws", 2000))
    chains = int(sampler_cfg.get("chains", 4))
    # None (absent, or explicitly null) means AUTO everywhere -- never
    # serial; serial is cores: 1 (review 6.11.3).
    cores = resolve_cores_setting(sampler_cfg.get("cores", None))
    if cores is None:
        cores = default_cores()
    target_accept = sampler_cfg.get("target_accept", 0.9)
    method = sampler_cfg.get(
        "method", None
    )  # None → auto-select after system is built
    # "auto" passes through to the sampler, which sizes the ladder from the
    # parameter count once the model is built (ptde.resolve_n_temps).
    # Barrier-equalizing ladder re-spacing during tune (Syed et al. 2022).
    # Off by default, matching the synchronous sampler; worth turning on when
    # ladder_health_report shows NON-UNIFORM per-rung swap acceptance, since a
    # round trip must cross every pair and more rungs cannot fix a badly
    # SHAPED ladder.
    adapt_ladder = bool(sampler_cfg.get("adapt_ladder", False))
    # ter Braak 2006 mode hopping: probability of a gamma=1 DE proposal.  0
    # (default) is off and bit-identical.  Forwarded to BOTH PTDE samplers --
    # a knob one of them silently ignores is exactly the adapt_ladder bug
    # (tests/test_sampler_kwarg_plumbing.py pins the symmetry).
    de_mode_hop = float(sampler_cfg.get("de_mode_hop", 0.0) or 0.0)
    _n_temps_raw = sampler_cfg.get("n_temps", 8)
    n_temps = (
        _n_temps_raw if isinstance(_n_temps_raw, str) else int(_n_temps_raw)
    )
    T_max = float(sampler_cfg.get("T_max", 200.0))
    _n_chains_raw = sampler_cfg.get("n_chains", None)
    n_chains = int(_n_chains_raw) if _n_chains_raw is not None else None
    # Reproducibility: one seed for the whole run (review 2.14.4b).
    #
    # run.py passed NO random_seed to anything -- not pm.sample, not
    # sample_jax_nuts, not nutpie, and not PTDE's own `seed=` argument, which
    # had been sitting unused on all four in-house samplers -- so a user could
    # not reproduce their OWN fit.
    #
    # ABSENT is not the same as UNSEEDED.  Hardcoding a default would be
    # strictly worse than nothing: it would correlate every user's chains
    # while looking responsible.  So when the key is absent a seed is DRAWN
    # from the OS entropy pool, LOGGED, and stamped onto the trace, which
    # keeps "different every run" -- right for a fresh fit -- without giving
    # up reproducibility after the fact.  mkparam copies it into the restart
    # file's header, so a rerun can reproduce the run that actually happened
    # by pasting one line.
    _seed_raw = sampler_cfg.get("seed", None)
    if _seed_raw is None:
        seed = int(np.random.SeedSequence().entropy % (2**31 - 1))
        seed_source = "drawn"
    else:
        seed = int(_seed_raw)
        seed_source = "config"
    recompute_trace = sampler_cfg.get("recompute_trace", False)
    # A numpyro fit resuming from its NUTS checkpoint continues chains STARTED
    # under the checkpoint's seed, so that is the seed this run reports, stamps
    # and tells the user to reuse (samplers/nuts_checkpoint.py).  Only a run
    # that can resume it adopts it: numpyro (or a method still to be chosen),
    # checkpointing on, and no trace about to be reused.  A run that cannot
    # leaves the file alone and says so; one whose method turns out not to be
    # numpyro raises below (resuming_nuts) rather than report a seed it never
    # used.
    ckpt_path = f"{prefix}_nutsckpt.pkl"
    ckpt_every = int(sampler_cfg.get("checkpoint_every", 100))
    ckpt_candidate = False
    if os.path.exists(ckpt_path):
        ckpt_candidate = (
            method in (None, "numpyro")
            and ckpt_every > 0
            and not (
                os.path.exists(str(prefix) + "_trace.nc")
                and not recompute_trace
            )
        )
        if ckpt_candidate:
            seed = nuts_checkpoint.checkpoint_seed(ckpt_path)
            seed_source = "from the NUTS checkpoint being resumed"
        else:
            logger.warning(
                f"{ckpt_path} is not resumed by this run (method "
                f"{method!r}, checkpoint_every {ckpt_every}, or a trace is "
                f"being reused); it is left as it is."
            )
    # Storage thinning: keep every nthin-th draw.  The PTDE samplers apply
    # it IN MEMORY (review 6.4.7: they used to hold every draw until the
    # save, ~190 kB/draw on a ~40-parameter fit); every other sampler is
    # thinned at the save (_save_sampled_trace).  Checked here, once, for
    # every method: a value below 1 used to mean "no thinning" on one path
    # and would raise on the other.
    nthin = int(sampler_cfg.get("nthin", 1))
    if nthin < 1:
        raise ValueError(f"sampler.nthin must be >= 1, got {nthin}")
    # Data-driven whitening: probe each raw element's true local scale from
    # the start and rescale the model's whitening in place before sampling.
    # On by default; 'measure_scales: false' keeps the preliminary scales
    # (defaults.yaml init_scale or the span-fraction fallback).  It gates the
    # MEASUREMENT only -- reusing a trace still restores the whitening that
    # trace was sampled under, whatever this says.
    measure_scales = sampler_cfg.get("measure_scales", True)
    profile = sampler_cfg.get("profile", False)
    _min_ess_raw = sampler_cfg.get("min_ess", 1000)
    min_ess = int(_min_ess_raw) if _min_ess_raw is not None else None
    _max_rhat_raw = sampler_cfg.get("max_rhat", 1.01)
    max_rhat = float(_max_rhat_raw) if _max_rhat_raw is not None else None
    _maxtime_raw = sampler_cfg.get("maxtime", None)
    maxtime = float(_maxtime_raw) if _maxtime_raw is not None else None
    _eval_timeout_raw = sampler_cfg.get("eval_timeout", None)
    eval_timeout = (
        float(_eval_timeout_raw) if _eval_timeout_raw is not None else None
    )
    # Passed through as given (number, list or 'auto'); the ladder is not
    # known here, so _common.resolve_start_dispersion validates it against
    # the rung count and raises there (review 8.4.7).
    start_dispersion = sampler_cfg.get("start_dispersion", None)
    # What the PTDE loops do when the measured step rate puts the end of
    # TUNE past maxtime (samplers.md): "shorten" (default), "abort", "off".
    tune_forecast = sampler_cfg.get("tune_forecast", DEFAULT_TUNE_FORECAST)
    tune_forecast_after = int(
        sampler_cfg.get("tune_forecast_after", DEFAULT_TUNE_FORECAST_AFTER)
    )
    # Thinned hot-rung retention (ptde_async only): detector data for
    # post-hoc discovery of posterior-suppressed modes; see
    # outputs.ledger.discover_hot_modes.  "auto" | False | True (thin 20) |
    # int thin.  "auto" (the default) is resolved from the TOPOLOGY -- on for
    # microlensing, off otherwise -- in
    # samplers._common.resolve_store_hot_chains, which logs the decision and
    # its trace-size cost.  Passed through unresolved on purpose: the
    # component list does not exist yet at this point in run_fit.
    store_hot_chains = sampler_cfg.get("store_hot_chains", "auto")
    # Default ON: it is a correctness fix (2.4.20), not a tuning knob.  The
    # key exists so the old behaviour stays reachable for a head-to-head.
    de_partner_snapshot = bool(sampler_cfg.get("de_partner_snapshot", True))
    rung_thin_factor = int(sampler_cfg.get("rung_thin_factor", 1))
    _rung_thin_start_raw = sampler_cfg.get("rung_thin_start", None)
    rung_thin_start = (
        int(_rung_thin_start_raw) if _rung_thin_start_raw is not None else None
    )
    rung_thin_after = int(sampler_cfg.get("rung_thin_after", 0))
    collect_rung_timing = bool(sampler_cfg.get("collect_rung_timing", False))
    swap_schedule = sampler_cfg.get("swap_schedule", "deo")
    # NUTS options (dense_mass, max_tree_depth), validated HERE -- before
    # any work exists to lose -- and translated per backend at the dispatch
    # (samplers/nuts_options.py, #623).  An unknown key RAISES.
    nuts_opts = nuts_options.validate_nuts_options(
        sampler_cfg.get("nuts", None)
    )
    if profile:
        pytensor.config.profile = True

    # Warn about unrecognized keys in the sampler block so they are never silently ignored.
    warn_retired_sampler_keys(sampler_cfg)
    warn_unknown_sampler_keys(sampler_cfg)

    # ... and in every other reserved block, for the same reason (2.3.10).
    # Here, not at each block's point of use: `mkparam:` and `gui:` are
    # consumed by other modules and `modeling:` not until wrap-up, so a
    # typo there would surface hours in or not at all.
    warn_unknown_config_blocks(config)

    # The multimode block, read once: its two consumers below (the seed
    # ledger switch and the mode-report call) used to read `config["modes"]`
    # separately, which left the block's vocabulary spelled in two places.
    modes_cfg = config.get("modes", {}) or {}

    # 3. Build the stellar system into a PyMC Graph
    system = System(config, user_params=user_params)
    system.prepare()  # this triggers I/O
    # A trace about to be REUSED was sampled in whatever coordinates its run
    # chose for each angle (exozippy.angles: the automatic direct-angle switch
    # is decided from the polished start, which this path never computes), and
    # its raw draws decode only through those -- so they are restored from the
    # trace BEFORE the build, the way the whitening is restored after it.
    if os.path.exists(str(prefix) + "_trace.nc") and not recompute_trace:
        restore_direct_angles(system, str(prefix) + "_trace.nc")
        # Likewise the build choices the run settled after its polish (the
        # automatic exposure ninterp): the draws were scored under them.
        restore_build_choices(system, str(prefix) + "_trace.nc")
    # A NUTS checkpoint about to be resumed (samplers/nuts_checkpoint.py)
    # holds chains sampled in the angle coordinates and under the build
    # choices (the automatic exposure ninterp) its fresh run settled after
    # its polish, which a resume does not run, and its saved whitening
    # describes that model; both are restored from the checkpoint BEFORE the
    # build for the same reason.  The method may still be "auto" here, so
    # whether this run really resumes the checkpoint is checked once it is
    # known (resuming_nuts, below).
    if ckpt_candidate:
        ckpt_angles = nuts_checkpoint.checkpoint_direct_angles(ckpt_path)
        if ckpt_angles is not None:
            apply_direct_angle_choices(
                system,
                direct_angle_choices_from_json(ckpt_angles, ckpt_path),
            )
        system.restore_build_choices(
            nuts_checkpoint.checkpoint_build_choices(ckpt_path)
        )
    gui.phase("compiling")  # build_model + get_mcmc_init compile the graph
    model = system.build_model()

    # Aggregate sampler requirements from all active components.
    # Components advertise incompatible/recommended samplers via sampler_requirements();
    # run.py stays agnostic about which component imposes the constraint.
    _incompatible, _recommended, _reasons = set(), set(), []
    for comp in system.active_components.values():
        reqs = comp.sampler_requirements()
        _incompatible.update(reqs.get("incompatible", set()))
        if "recommended" in reqs:
            _recommended.add(reqs["recommended"])
        if "reason" in reqs:
            _reasons.append(reqs["reason"])

    # sorted(), not next(iter(...)): _recommended is a set, so with two
    # components recommending different samplers the choice would be a
    # PYTHONHASHSEED coin flip -- i.e. a different sampler per run.  Only one
    # component recommends anything today (mulensing's MulensEvent), so this is
    # inert; it stops being inert silently.
    if method is None:
        method = sorted(_recommended)[0] if _recommended else "nuts"
    elif method.lower() in _incompatible:
        rec_str = sorted(_recommended)[0] if _recommended else "ptde"
        reason_str = (
            "; ".join(_reasons) if _reasons else "incompatible with this model"
        )
        logger.warning(
            f"Sampler '{method}' cannot be used with this model ({reason_str}). "
            f"Set 'method: {rec_str}' in the sampler block."
        )
    method = method.lower()
    warn_method_only_sampler_keys(sampler_cfg, method)

    # First modeling-draft checkpoint: the components declared their prose
    # during stages 1-7 and the sampler is now resolved, so the citation
    # scaffold (<prefix>_paper.tex) can be written BEFORE sampling --
    # the user keeps it even if the fit dies hours in.  Regenerated (not
    # appended) at wrap-up with the results/convergence/figures/table
    # sections. Never fatal: the draft is a bonus deliverable.
    _add_sampler_prose(system, method, swap_schedule=swap_schedule)
    try:
        build_modeling_output(system, prefix)
    except Exception:
        logger.warning(
            f"The paper draft {prefix}_paper.tex could not be written (an "
            f"internal error; the traceback is in the log file).  The fit "
            f"continues; the draft is regenerated at wrap-up."
        )
        logger.debug("modeling-draft generation failed", exc_info=True)

    # 4. Sample
    #
    # Nothing here uses a pymc `init` method, and the claim that used to sit
    # on this line ("we use adapt_diag to start exactly at our estimated
    # means") was false in both halves: pm.sample ignores `init` whenever an
    # explicit NUTS step is passed, and adapt_diag JITTERS its start rather
    # than sitting on a mean.  The start is built below instead -- explicitly,
    # in raw coordinates -- and handed to each sampler by its own spelling
    # (review 5.3.3a; which branches consume it is review 1.3.6).
    #
    # An ExitStack rather than a bare `with model:`, so the automatic
    # direct-angle switch below can LEAVE this model's context before it
    # rebuilds: a pm.Model constructed inside another one's context becomes
    # its sub-model, sharing its variable containers.
    model_context = contextlib.ExitStack()
    with model_context:
        model_context.enter_context(model)
        # Build the raw starting point explicitly: 0 for logit params,
        # (initval - mu)/sigma for Gaussian-path params, so the physical
        # start is always our initval.
        raw_start = system.get_raw_start(model)

        # THE USER-START CONTRACT IS JUDGED HERE, AT THE BUILD START -- the
        # relaxation engine's own output -- before the seed polish and the
        # anchor re-centering move anything.  Judged after them (as it was
        # until 2026-09-25, inside inspect_start) every value the POLISH
        # moved came back as "your value was kept, but the derivation
        # reproduces it only approximately", which is false on both counts:
        # the derivation had reproduced it exactly and an optimizer then
        # left it.  examples/ob09020 reported nine err_scale / q_source
        # seeds it had in fact delivered, moved by up to +8800% by the DE
        # polish, as derivation misses.  The values are ALSO recorded so
        # inspect_start can report the polish's own moves as what they are.
        build_auditor = ModelAuditor(
            model, system, system.get_mcmc_init(model)
        )
        build_start_misses = build_auditor.check_user_starts()
        build_start_values = build_auditor.user_start_values()
        # The BUILD start's physical point, for the `_start` plots: the
        # model at the seeds the user wrote (plus what the engine derived
        # from them).  Taken here, before the polish and the re-centering,
        # for the same reason as the audit above.  The polished start gets
        # its own `_polished` plots below, so the two can be compared.
        build_internal_start = system.get_internal_point(model, raw_start)
        polished_start = False

        # Every component's plot at the BUILD start (`_start`: the model at
        # the seeds the user wrote, plus what the relaxation engine derived
        # from them), written NOW -- before the seed polish, the whitening
        # probe and the startup table, which can take tens of minutes.  The
        # `_start` plots are the quick look ("is my start in the ball
        # park?") a user iterates the params file against; written after
        # the polish (as they were until 2026-11), a bad seed cost a whole
        # polish to discover (JDE, 2026-11-05).  `build_internal_start` is
        # plain numbers, so nothing after this (polish, whitening rescale,
        # angle switch) can change what it plots.
        #
        # Two sets on purpose: when the seed polish runs, the model is
        # plotted again at the POLISHED start (`_polished`, below).  The
        # `_start` plots used to be drawn at the polished point, so a polish
        # that had walked into another basin -- examples/ob09020's DE polish
        # dropped the lens companion and inflated every err_scale -- was
        # invisible, since the only picture of "the start" was the picture
        # of where the polish ended (JDE, 2026-09-25).  With both, the seeds
        # and what the polish made of them can be compared by eye.
        for comp in system.active_components.values():
            comp.plot(
                system,
                [build_internal_start],
                filename_prefix=str(prefix) + "_start",
            )
        logger.info(
            f"Start plots written: {prefix}_start_* -- the model at your "
            f"starting values, before the seed polish.  Check them now; if "
            f"the start is far off, stop the fit and adjust the params file."
        )

        # Data-driven whitening: measure every raw element's true local
        # scale from the relaxation-engine start and rescale the model's
        # whitening in place (Parameter.set_whitening), then measure the
        # soft-bound barrier steepness scales the same way.  After this, a
        # unit step along any raw direction costs ~0.5 nats -- the
        # "curvature = -1" conditioning the retired curvature check used to
        # ask users to approximate by hand-tuning init_scale.
        #
        # The state is persisted next to the trace: a reload
        # (recompute_trace: false with an existing trace) restores the exact
        # scales the trace was sampled with instead of re-probing -- raw
        # draws only decode correctly under the whitening they were sampled
        # under.  On a FRESH run a model mismatch falls back to a fresh
        # measurement (nothing is sampled yet, so the coordinates are still
        # a free choice); on the reuse path they are not, and a mismatch
        # raises instead -- see whitening.restore_whitening_for_trace.
        trace_path = str(prefix) + "_trace.nc"
        whitening_path = str(prefix) + "_whitening.json"
        reusing_trace = os.path.exists(trace_path) and not recompute_trace
        # A NUTS checkpoint being resumed (samplers/nuts_checkpoint.py) was
        # sampled in the coordinates its fresh run polished, measured and
        # saved here, so they are restored as a reused trace's are, and the
        # polish and the probe do not run again.  Its chains continue from
        # their saved positions: a second polish would only rebuild the
        # start they left, minutes per resume, and one that landed a digit
        # off (another machine, another BLAS) would have the checkpoint
        # refused as a different fit.  The checkpoint's fingerprint still
        # checks the restored start's logp against the one it was made at.
        resuming_nuts = (
            ckpt_candidate
            and method == "numpyro"
            and os.path.exists(whitening_path)
        )
        # The seed, the direct angles and the build choices were all taken
        # from the checkpoint above; a run that then does not resume it
        # would report a seed it never used and build a model its own start
        # did not choose.
        if ckpt_candidate and not resuming_nuts:
            raise ValueError(
                f"{ckpt_path} was adopted for resuming (its seed, direct "
                f"angles and build choices), but this run cannot resume it "
                f"(method {method!r}, or no {whitening_path}).  Delete the "
                f"checkpoint to start the fit over."
            )

        # Pre-whitening seed polish (sampler-config `seed_polish`): promote
        # each solution-estimate start to its basin's optimum BEFORE the
        # whitening probe measures scales around it.  A start far below its
        # optimum makes the probe gradient-dominated (scales come out
        # orders of magnitude too tight -- examples/ob140939 measured
        # ~1000x tight from a start ~5900 nats low and diverged on 86% of
        # its draws), freezes the barrier steepness against dishonest unit
        # steps, and starts every sampler outside the typical set.  'auto'
        # (default) polishes the canonical single start and component seed
        # sets, never multi-seed posterior-draw restart sets (already at
        # equilibrium; polishing would collapse their overdispersion);
        # on/off/int override (int = step count).  L-BFGS on logp+grad
        # when the model is differentiable, the PR #56 T=1 DE polish
        # otherwise.  Skipped when reusing an existing trace (nothing will
        # be sampled).  This supersedes the PTDE-internal seed polish,
        # which ran after the probe and only under PTDE.
        #
        # On both engines the polish runs in ROUNDS -- polish, re-whiten at
        # the polished point, polish again -- until a round stops paying
        # (polish.polish_rounds; review 2.4.14 for DE, and since 2026-10-07
        # the same driver for L-BFGS).  `polish_timeout` (seconds, default
        # polish.DEFAULT_POLISH_TIMEOUT_S, null = none) bounds the whole
        # polish's wall clock and stops it when spent.
        angle_logp_fn = None
        if not reusing_trace:
            raw_starts_pre, _seed_indices_pre = system.get_raw_starts(model)
            polish_steps = resolve_polish_steps(
                sampler_cfg.get("seed_polish", "auto"),
                n_seeds=len(raw_starts_pre),
                has_seed_hints=bool(system.config_manager.seed_hint_sets),
                overdisperse=system.overdisperse,
            )
            polish_timeout = resolve_polish_timeout(
                sampler_cfg.get("polish_timeout", DEFAULT_POLISH_TIMEOUT_S)
            )
            if polish_steps and not resuming_nuts:
                polish_rounds(
                    system,
                    model,
                    n_steps=polish_steps,
                    # Same core grant the sampler is about to use: the DE
                    # engine ran serial here while every one of them sat
                    # idle, which on a 64-core microlensing job was the
                    # whole polish stage at 1/64 throughput.
                    cores=cores,
                    # Re-whitening between rounds is a probe; a run that
                    # asked for none (`measure_scales: false`) gets plain
                    # restarts instead.
                    rewhiten=measure_scales,
                    timeout_s=polish_timeout,
                    # Per-call budget for the DE engine and the between-round
                    # probe (reviews 2.6.35, 2.6.41): polish_timeout only ends
                    # seeds and cannot write off a call already inside the
                    # model.
                    eval_timeout=eval_timeout,
                )
                raw_start = system.get_raw_start(model)
                polished_start = True

                # Build choices made at the BUILD start, re-checked at the
                # polished one (Component.check_at_point): an automatic
                # exposure ninterp that no longer meets its tolerance is
                # raised (components/instrument.md, "Choosing ninterp").
                # A raise changes the likelihood graph but no coordinate,
                # so the model is rebuilt with the polished point carried
                # across physically -- HERE, before the anchor re-centering
                # and the whitening probe, so neither runs twice.  The old
                # model's context is left first (the direct-angle rebuild
                # below does the same).
                if system.check_at_point(model, raw_start, "polished"):
                    model_context.close()
                    model = system.rebuild_carrying_start(raw_start)
                    model_context.enter_context(model)
                    raw_start = system.get_raw_start(model)

            # The automatic direct-angle switch needs a compiled logp; it is
            # compiled ONCE here and shared with the probe below, so a model
            # with latent angles pays no extra compile.
            if has_auto_angle_slots(system):
                angle_logp_fn = model.compile_logp()

            # Re-center the whitening anchor on the (now polished) start, so
            # raw = 0 IS the start and `model.initial_point()` is correct BY
            # CONSTRUCTION on every path (review 4.3.1).  HERE, between the
            # polish and the probe, because the probe must measure its
            # contours around the NEW anchor -- it reads the pytensor.shared
            # anchor through the model, and its raw start is re-read below,
            # so nothing carries a stale copy across.
            #
            # Unconditional rather than gated on `polish_steps`: the
            # Gaussian-path half is a `Model.set_initval` that is worth
            # making structural even when it changes nothing, and the logit
            # half is a no-op on an unpolished start.  Not on the reuse path
            # (this whole block) -- there the anchor comes out of
            # whitening.json, which is the anchor the draws were sampled
            # under, and re-centering on a start nothing will sample from
            # would silently re-coordinate the trace.
            system.recenter_whitening_anchor(model)
            raw_start = system.get_raw_start(model)

        whiten_report = None
        if resuming_nuts:
            restore_whitening_for_resume(system, whitening_path)
            raw_start = system.get_raw_start(model)
            # The restored anchor IS the polished start the checkpoint's
            # fresh run sampled from.
            polished_start = True
        # Fresh run -> measure + persist.  Reuse -> restore only: the
        # whitening is a property of the draws being decoded, so it is
        # never re-measured and never rewritten there (a mismatch
        # raises StaleWhiteningError, a missing file warns and keeps
        # the preliminary scales).  The old code fell back to
        # measure + save on BOTH, silently re-coordinating the trace it
        # was reusing and overwriting the only record of how to read it.
        #
        # `measure_scales: false` gates only the MEASUREMENT, and cannot gate
        # the restore: it asks "do not probe this run's start", which is a
        # statement about a run that is about to sample.  A trace sampled
        # under measured scales and reloaded with the key off would otherwise
        # decode its raw draws under preliminary scales, silently and with no
        # message -- the exact failure restore_whitening_for_trace exists to
        # prevent.  The reuse path's honest answer when the trace really was
        # sampled without measurement is already built in: no whitening file
        # exists, so the restore warns and keeps the preliminary scales, which
        # for that trace ARE the sampled coordinates.
        elif reusing_trace or measure_scales:
            whiten_report = prepare_whitening(
                system,
                model,
                raw_start,
                whitening_path,
                trace_path,
                reusing_trace=reusing_trace,
                # The probe runs on the sampler's grant, every call under
                # eval_timeout (review 2.6.41): serial it held a 112-core
                # OGLE-2013-BLG-0341 job on one core for 12.85 h.
                cores=cores,
                eval_timeout=eval_timeout,
                logp_fn=angle_logp_fn,
            )
            if whiten_report is not None:
                # The rescale re-expressed a polished (nonzero) start in
                # the new raw coordinates; re-read it for every consumer
                # below (a no-op for an unpolished all-zeros start).
                raw_start = system.get_raw_start(model)

        # The automatic DIRECT-ANGLE switch (exozippy.angles; JDE
        # 2026-11-04/05): an angle sampled through direction latents that the
        # data measure to better than DIRECT_ANGLE_MAX_SIGMA at this polished
        # start -- conditionally (a probe along the circle) AND marginally
        # (the Laplace covariance) -- is sampled directly instead, on a
        # window centered here.  AFTER the probe, so the Hessian is taken in
        # whitened coordinates; when nothing switches (two logp calls per
        # angle) the model, the start and the whitening are untouched.  When
        # something does, the model is rebuilt outside the old context, the
        # polished point carried over, and the whitening measured again on
        # the new model (that file supersedes the first).
        if not reusing_trace:
            if resuming_nuts:
                # restored from the checkpoint before the build (above)
                angle_choices = system.direct_angles or {}
            else:
                angle_choices, _ = choose_direct_angles(
                    system, model, raw_start, angle_logp_fn
                )
            if angle_choices != (system.direct_angles or {}):
                model_context.close()
                model = adopt_direct_angles(
                    system, model, raw_start, angle_choices
                )
                model_context.enter_context(model)
                raw_start = system.get_raw_start(model)
                # The same guard as the first call (reusing_trace is False on
                # this path, so it reduces to measure_scales), kept in that
                # spelling so the restore can never be gated on
                # measure_scales alone (tests/test_run_whitening_reuse.py).
                if reusing_trace or measure_scales:
                    whiten_report = prepare_whitening(
                        system,
                        model,
                        raw_start,
                        whitening_path,
                        trace_path,
                        reusing_trace=reusing_trace,
                        cores=cores,
                        eval_timeout=eval_timeout,
                    )
                    raw_start = system.get_raw_start(model)

        # 1. Get your starting dictionaries (after the rescale, so the
        # diagnostic table reports the measured scales)
        transformed_inits = system.get_mcmc_init(model)
        inspect_start(
            model,
            system,
            transformed_inits,
            whiten_report=whiten_report,
            build_start_misses=build_start_misses,
            build_start_values=build_start_values,
        )

        # Multi-seed starts (P4): a list of raw start dicts (one per solved
        # seed) plus their original seed indices. seed 0 == raw_start above;
        # get_raw_starts returns just [raw_start], [0] for the ordinary case.
        # After a polish, seed 0 comes from the polished raw_initval and
        # seeds k>0 are re-derived from their polished physical values.
        #
        # Not built on the trace-REUSE path, where nothing consumes it
        # (review 5.3.3d): no sampler branch is entered and the seed ledger
        # is already skipped, so the only effect was re-solving every seeded
        # parameter's forward transform, once per seed, for a fit that is not
        # going to happen.  Empty LISTS rather than None, because the two
        # readers below ask len() of it.
        raw_starts, seed_indices = [], []
        if not reusing_trace:
            raw_starts, seed_indices = system.get_raw_starts(model)

        # Seeded-solution ledger (multi-seed fits only): a Laplace record
        # of every polished seed -- peak logp and curvature widths at the
        # basin optimum -- measured NOW, while the seeds exist, so the
        # final report can distinguish "considered and rejected at
        # delta lp = X" from "never looked" even for modes the T=1
        # posterior abandons entirely. Costs n_seeds x n_params x O(15)
        # logp calls on the freshly whitened model. Disable with config
        # `modes: {ledger: false}`.
        # (Skipped when reusing an existing trace: the polish was skipped
        # there too, so seed lp would be a start value, not a basin peak.)
        seed_ledger = None
        _ledger_on = modes_cfg.get("ledger", True)
        if len(raw_starts) > 1 and _ledger_on and not reusing_trace:
            from .outputs.ledger import build_seed_ledger

            try:
                seed_ledger = build_seed_ledger(
                    system,
                    model,
                    raw_starts,
                    seed_indices,
                    # The sampler's grant and per-call budget (review
                    # 2.6.43): serial in this process, the ledger held
                    # OGLE-2013-BLG-0341's 112-core jobs 19.5 h at ~225 s
                    # per logp, silent and untimed.
                    cores=cores,
                    eval_timeout=eval_timeout,
                )
            except Exception:
                logger.warning(
                    "Seed ledger measurement failed; final report will "
                    "not carry rejected-mode records",
                    exc_info=True,
                )

        # convert raw starting point to the internal starting point
        internal_start = system.get_internal_point(model, raw_start)

        # The plots at the POLISHED start the sampler will begin from
        # (`_polished`), the second of the two sets; the `_start` set was
        # written right after the build start was taken (above).
        if polished_start:
            for comp in system.active_components.values():
                comp.plot(
                    system,
                    [internal_start],
                    filename_prefix=str(prefix) + "_polished",
                )

        if profile:
            func = model.logp_dlogp_function(profile=True)
            func.profile.summary()

        if reusing_trace:
            # if we've already done the sampling and don't want to redo it, load it
            idata = _load_trace(trace_path)
            # ...but only if it was sampled from THIS model. The raw draws
            # decode through this build's bounds/links/whitening, so a trace
            # from an edited config would be relabeled and reported as if it
            # belonged here. Unlike the whitening reload above, which can
            # honestly re-measure on a mismatch, there is no load-time repair
            # for foreign draws: a mismatch raises (trace_meta).
            # allow_unfinished: this is the one reader that may load a trace
            # whose post-save step never ran -- it finishes it below, in
            # _finish_saved_trace, through the code a live fit uses.
            check_trace_freshness(
                idata, system, trace_path, allow_unfinished=True
            )
            # ...and drawn in THIS model's sampled coordinates: the hash
            # covers the config and params, not the code, and newer code can
            # sample different coordinates for the same files (an orbit's
            # conjunction near the data, orbit.md).
            check_trace_coordinates(idata, model, trace_path)
            # The seed ledger the original run measured before sampling
            # travels with the trace; this run skipped the polish, so it
            # cannot measure one of its own (review 2.14.12 prereq. 2).
            seed_ledger = _seed_ledger_from_trace(idata, trace_path)
        else:
            # Everything the saved trace is stamped with, built BEFORE
            # sampling: it reads the System, not the draws, and building it
            # can fail -- which is allowed here and not between the sampler
            # and the save (review 2.14.12; see _save_sampled_trace).
            trace_stamp = structural_metadata(system)
            trace_stamp[UNITS_ATTR] = POSTERIOR_UNITS_UNFINISHED
            trace_stamp[SEED_LEDGER_ATTR] = ledger_to_json(seed_ledger)

            # The setup's warnings, repeated as one short recap right where
            # the user is looking before a long sampling phase begins: the
            # originals are scattered through the setup log, and the one
            # that matters can sit among dozens of narrative lines
            # (docs/logging.md, "Warnings must not be buried").
            log_warning_recap("during setup", logfile=f"{prefix}.log")

            # do the sampling and save the results
            gui.phase("sampling")
            if method in ("numpyro", "blackjax", "nutpie"):
                try:
                    importlib.import_module(method)
                except ImportError:
                    logger.warning(
                        f"{method} is not installed -- falling back to PyMC NUTS. "
                        f"Install with: poetry install --extras jax"
                    )
                    method = "nuts"

            # Placed AFTER the import fallback above, so a config asking for
            # numpyro on a box without it -- which lands on PyMC NUTS, where
            # maxtime IS honored -- is not warned about a limit that will be
            # applied.
            warn_maxtime_unsupported(
                method, maxtime, checkpoint_every=ckpt_every
            )

            # Say what the seed is, and say honestly what it buys on THIS
            # path.  One generic sentence would be true for one sampler and
            # false for another: ptde_async consumes worker results in
            # ARRIVAL order (`result_q.get`), and a proposal's accept/reject
            # depends on which partners' states happen to be visible when it
            # lands -- so a seed fixes the draws but not the trajectory.
            # Buffering arrivals into a canonical order to fix that IS the
            # synchronous sampler, so this is a trade the user bought when
            # they chose ptde_async, not an unfixed defect.  Sync `ptde` is
            # parallel but deterministic on purpose (polish_seed_starts
            # re-imposes per-seed order before any state is touched), so it
            # reproduces; so do NUTS, numpyro, blackjax and nutpie, whose
            # chains are independent.
            if method == "ptde_async":
                logger.info(
                    f"random seed ({seed_source}): {seed} -- fixes the draws, "
                    f"but ptde_async consumes results in arrival order, so "
                    f"the run is NOT bit-reproducible.  Use method: ptde for "
                    f"a reproducible run.  To reuse this seed: "
                    f"sampler: {{seed: {seed}}}"
                )
            else:
                logger.info(
                    f"random seed ({seed_source}): {seed} -- rerunning this "
                    f"config with sampler: {{seed: {seed}}} reproduces this "
                    f"fit."
                )

            if method == "ptde":
                idata = ptde_sample(
                    model,
                    system,
                    draws,
                    tune,
                    seed=seed,
                    store_hot_chains=store_hot_chains,
                    n_temps=n_temps,
                    T_max=T_max,
                    n_chains=n_chains,
                    cores=cores,
                    raw_starts=raw_starts,
                    seed_indices=seed_indices,
                    raw_scales=(
                        whiten_report["raw_scales"] if whiten_report else None
                    ),
                    plot_prefix=str(prefix),
                    min_ess=min_ess,
                    max_rhat=max_rhat,
                    maxtime=maxtime,
                    eval_timeout=eval_timeout,
                    start_dispersion=start_dispersion,
                    rung_thin_factor=rung_thin_factor,
                    rung_thin_start=rung_thin_start,
                    rung_thin_after=rung_thin_after,
                    collect_rung_timing=collect_rung_timing,
                    swap_schedule=swap_schedule,
                    adapt_ladder=adapt_ladder,
                    de_mode_hop=de_mode_hop,
                    progress_callback=gui.progress_callback,
                    tune_forecast=tune_forecast,
                    tune_forecast_after=tune_forecast_after,
                    nthin=nthin,
                )
            elif method == "ptde_async":
                # The non-blocking PTDE dispatch loop (see samplers.md)
                # -- the recommended default for Op-based models;
                # see exozippy/samplers/ptde_async.py's module docstring for
                # the stale-DE-partner caveat and how swaps stay rigorous.
                # rung_thin_factor/rung_thin_start are ptde-only (thinning
                # addresses the blocking problem that async dispatch removes
                # outright) and are not forwarded here.
                idata = ptde_async_sample(
                    model,
                    system,
                    draws,
                    tune,
                    seed=seed,
                    de_partner_snapshot=de_partner_snapshot,
                    store_hot_chains=store_hot_chains,
                    n_temps=n_temps,
                    T_max=T_max,
                    n_chains=n_chains,
                    cores=cores,
                    raw_starts=raw_starts,
                    seed_indices=seed_indices,
                    raw_scales=(
                        whiten_report["raw_scales"] if whiten_report else None
                    ),
                    plot_prefix=str(prefix),
                    min_ess=min_ess,
                    max_rhat=max_rhat,
                    maxtime=maxtime,
                    eval_timeout=eval_timeout,
                    start_dispersion=start_dispersion,
                    collect_rung_timing=collect_rung_timing,
                    swap_schedule=swap_schedule,
                    adapt_ladder=adapt_ladder,
                    de_mode_hop=de_mode_hop,
                    progress_callback=gui.progress_callback,
                    tune_forecast=tune_forecast,
                    tune_forecast_after=tune_forecast_after,
                    nthin=nthin,
                )
            elif method == "nested":
                # Nested sampling on the full model (samplers/nested.py):
                # gradient-free, needs no seeds or transport, returns mass
                # weights and logZ, and its dead points are the explored-
                # and-rejected record.  tune/draws/n_temps do not apply; the
                # posterior group is equal-weight pseudo-chains so every
                # downstream consumer works unchanged, and the full weighted
                # run rides along as the `nested` trace group.
                from exozippy.samplers.nested import nested_sample

                if raw_starts is not None and len(raw_starts) > 1:
                    logger.debug(
                        "nested: multi-seed starts are ignored -- the "
                        "search is prior-driven by construction"
                    )
                idata = nested_sample(
                    model,
                    system,
                    seed=seed,
                    backend=sampler_cfg.get("nested_backend", "dynesty"),
                    nlive=int(sampler_cfg.get("nlive", 500)),
                    dlogz=float(sampler_cfg.get("dlogz", 0.5)),
                    walks=(
                        int(sampler_cfg["walks"])
                        if "walks" in sampler_cfg
                        else None
                    ),
                    cores=cores,
                    # SIGTERM-survivable by default: ultranest resumes from
                    # the stored live points; dynesty writes a checkpoint
                    # file (restore is manual).  The first d=27 pilot
                    # burned 2.9 unrecoverable days for lack of this.
                    checkpoint_dir=sampler_cfg.get(
                        "checkpoint_dir", f"{prefix}_nsckpt"
                    ),
                )
            elif method in ("numpyro", "blackjax"):
                import jax

                jax.config.update("jax_enable_x64", True)
                if method == "blackjax":
                    # pymc forwards its own progress_bar kwarg into blackjax's
                    # kernel, which raises for every model. See
                    # exozippy/compat/blackjax_progressbar.py; self-retiring.
                    from .compat import patch_blackjax_progress_bar

                    patch_blackjax_progress_bar()
                from pymc.sampling.jax import sample_jax_nuts

                chain_method = sampler_cfg.get("chain_method", "parallel")
                if method == "blackjax":
                    chain_method = _blackjax_chain_method(
                        chain_method, chains, jax.local_device_count()
                    )
                # No `initvals=`: the start is `Model.initial_point()` and
                # `System.recenter_whitening_anchor` made that the polished
                # start by construction (review 4.3.1).  VERIFIED against
                # pymc 6.3.2 and 6.0.0 -- `sample_jax_nuts` with no initvals
                # draws the same first point, bit for bit, as it did with
                # them.
                #
                # jitter=False: the JAX samplers default to jittering each
                # chain by U(-1, 1) in raw (whitened) space, i.e. +/- one
                # whitening scale per parameter.  We deliberately construct
                # the start from the relaxation-engine solution.  With
                # measured scales the historical failure mode (a scale much
                # wider than the posterior launching chains at logp ~ -1e6,
                # collapsing the step size to zero) mostly goes away, but
                # with 'measure_scales: false' the preliminary scales bring
                # it right back -- so the default stays off.  Opt back in
                # with 'jitter: true'.
                # Checkpointed (samplers/nuts_checkpoint.py): the warmup and
                # every `checkpoint_every` draws are saved beside the trace, so
                # a fit stopped mid-sampling resumes on a rerun instead of
                # losing every draw.  0 turns it off.  numpyro only.
                if method == "numpyro" and ckpt_every > 0:
                    ckpt = nuts_checkpoint.checkpointed_numpyro(
                        ckpt_path,
                        ckpt_every,
                        nuts_checkpoint.fingerprint(
                            trace_stamp,
                            tune=tune,
                            draws=draws,
                            chains=chains,
                            target_accept=target_accept,
                            chain_method=chain_method,
                            # Every other sampler key that can change a chain
                            # (jitter, and any key added later), so a resume
                            # can never mix two samplers' chains.
                            sampler=nuts_checkpoint.chain_settings(
                                sampler_cfg
                            ),
                            # The model's VALUE at the start, not only its
                            # structure: a code or data change that keeps
                            # every name and shape (a potential's width, a
                            # light curve edited) must not resume another
                            # model's chains.  The polish and whitening are
                            # deterministic, so a true resume reproduces it.
                            start_logp=nuts_checkpoint.start_logp_stamp(model),
                        ),
                        direct_angles=(
                            direct_angle_choices_to_json(system.direct_angles)
                            if system.direct_angles
                            else None
                        ),
                        build_choices=system.build_choices(),
                        # The PTDE samplers' early stop after every chunk
                        # of draws, and maxtime between chunks.
                        min_ess=min_ess,
                        max_rhat=max_rhat,
                        maxtime=maxtime,
                    )
                else:
                    ckpt = contextlib.nullcontext()
                with ckpt:
                    idata = sample_jax_nuts(
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        target_accept=target_accept,
                        jitter=sampler_cfg.get("jitter", False),
                        chain_method=chain_method,
                        nuts_sampler=method,
                        random_seed=seed,
                        nuts_kwargs=(
                            nuts_options.numpyro_kwargs(nuts_opts)
                            if method == "numpyro"
                            else nuts_options.blackjax_kwargs(nuts_opts)
                        ),
                    )
            elif method == "nutpie":
                # No start is passed, and here that FIXES the branch rather
                # than merely simplifying it (review 4.3.1).  It used to hand
                # nutpie `init_mean`, a flat float64 array in free_RVs order,
                # on the belief that nutpie ignores `initvals` and reads
                # that instead.  MEASURED against nutpie 0.16.11 + pymc
                # 6.3.2: `init_mean` is inert for a pymc-compiled model
                # through EITHER spelling (`nuts_sampler_kwargs=` or the
                # newer `nuts=`).  The mechanism is in nutpie's own source --
                # `CompiledPyMCModel._make_model(init_mean)` takes the
                # argument and never uses it, passing
                # `self.initial_point_func` to `PyMcModel` instead -- so the
                # start comes from the MODEL, and this branch was a second
                # live instance of 1.3.6's bug class.  Probed three ways
                # (init_mean, no start, set_initval): the first two give an
                # identical first draw and the third moves it by exactly the
                # requested offset.
                #
                # Wrapped like the other two pm.sample branches, and it pays
                # off here: nutpie.sample catches a KeyboardInterrupt and
                # returns `background_sampler.abort()`, i.e. the draws taken
                # so far (verified against nutpie 0.16.11).  So a scheduler
                # SIGTERM buys a partial trace instead of an immediate kill,
                # which is exactly what this context manager is for.
                with sigterm_as_interrupt():
                    idata = pm.sample(
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        nuts_sampler="nutpie",
                        target_accept=target_accept,
                        cores=cores,
                        random_seed=seed,
                        return_inferencedata=True,
                        nuts=nuts_options.nutpie_kwargs(nuts_opts),
                    )
            elif method in de_metropolis.STEP_CLASSES:
                # Gradient-free differential-evolution MCMC (ter Braak 2006 /
                # ter Braak & Vrugt 2008) on PyMC's own step methods, started
                # from the same over-dispersed population PTDE's T=1 rung
                # uses -- see samplers/de_metropolis.py.  `chains` is read
                # off the raw config rather than the resolved default so an
                # unset key can mean "size the DE population from the
                # parameter count" (2 x n_params) instead of silently
                # accepting the generic 4.
                with sigterm_as_interrupt():
                    idata = de_metropolis.de_metropolis_sample(
                        model,
                        system,
                        draws,
                        tune,
                        variant=method,
                        seed=seed,
                        chains=sampler_cfg.get("chains", None),
                        cores=cores,
                        raw_starts=raw_starts,
                        seed_indices=seed_indices,
                        raw_scales=(
                            whiten_report["raw_scales"]
                            if whiten_report
                            else None
                        ),
                        maxtime=maxtime,
                        plot_prefix=str(prefix),
                    )
            else:
                nuts_callback = None
                if maxtime is not None:
                    _nuts_start = time.time()

                    def nuts_callback(trace, draw):
                        if time.time() - _nuts_start > maxtime:
                            logger.info(
                                f"NUTS: wall-clock limit {maxtime:.0f}s reached"
                            )
                            raise KeyboardInterrupt

                # NO start is passed, and the reason is structural rather
                # than an omission (review 4.3.1, building on 1.3.6).  The
                # chains begin at `Model.initial_point()`, and
                # `System.recenter_whitening_anchor` above made that the
                # POLISHED start by construction: the logit anchor was
                # re-centered onto it (free -- a logit raw coordinate is flat
                # and its prior is section C's Jacobian, so the anchor is pure
                # parameterization) and
                # the Gaussian-path elements, whose center IS their prior
                # mean and so may not move, were pushed through
                # `Model.set_initval`.  1.3.6 proposed `initvals=` here
                # (PR #263) and that was HELD and superseded by this: it
                # starts at a better PHYSICAL point and a far worse RAW one
                # (measured on examples/kelt4 RV-only, max |raw| = 684 under
                # `measure_scales: false`, 10.58 with it on), and with this
                # branch's identity metric on raw that is what made a 1-draw
                # integration test scatter to 6.7 Mjup.  Re-centering gives
                # both: the polished physical point AND raw = 0, where the
                # metric is calibrated.  It also kills the bug CLASS rather
                # than the instance -- this branch was one of five passing a
                # start by five spellings, and that only dies when there is
                # nothing to pass.  See also review 2.3.18: the polish stores
                # its displacement in PRELIMINARY scale units and
                # `set_whitening` was what re-expressed it, so
                # `measure_scales: false` left the displacement full-size;
                # the re-centering runs before that guard and so is
                # independent of the flag.
                #
                # The explicit `step` is KEPT, and after review 5.3.3 deleted
                # the dead `init` key that is the only thing still holding
                # the door shut.  pymc's own docstring says of `init`, "This
                # argument is ignored when manually passing the NUTS step
                # method", and of `initvals`, "Initialization methods for
                # NUTS (see ``init`` keyword) can overwrite the default" --
                # so a LIVE `init` (this branch passing one, or a future pymc
                # honoring it alongside a step) could let an adapt_diag
                # jitter move the chain off the polished point, the exact
                # pathology seed_polish exists to prevent.  Passing no start
                # and no init, with the step explicit, is what makes
                # `Model.initial_point()` authoritative.  The upstream half
                # of that is pinned in tests/test_nuts_start.py.
                #
                # pm.NUTS(target_accept=) with no scaling/potential builds a
                # QuadPotentialDiagAdapt IDENTITY metric on raw -- the right
                # metric precisely because the graph is already whitened --
                # and what the old bug cost was the CO-LOCATION of the start
                # with that metric, not the metric itself.  The polish runs
                # BEFORE the probe so the scales are measured around the
                # polished point; re-centering is what makes the start sit
                # there too.
                step = pm.NUTS(
                    target_accept=target_accept,
                    **nuts_options.pymc_nuts_step_kwargs(nuts_opts, model),
                )
                with sigterm_as_interrupt():
                    idata = pm.sample(
                        draws=draws,
                        tune=tune,
                        chains=chains,
                        step=step,
                        cores=cores,
                        random_seed=seed,
                        return_inferencedata=True,
                        callback=nuts_callback,
                    )
            # SAMPLING -> SAVE (review 2.14.12, JDE ruling 2026-09-25): the
            # one window where a raise loses an irreplaceable trace, so only
            # work that cannot fail by construction runs here.  lp, the
            # user-unit conversion and every report happen AFTER the save,
            # where a raise is recoverable with `recompute_trace: false`.
            idata = _save_sampled_trace(
                idata, trace_path, nthin=nthin, seed=seed, stamp=trace_stamp
            )
            # The trace is on disk, so the NUTS checkpoint has done its job
            # (samplers/nuts_checkpoint.py); left behind, it would resume a
            # later fit of a changed config only to be refused.  Only a run
            # that checkpointed removes it: another method's run leaves a
            # numpyro fit's checkpoint alone.
            if (
                method == "numpyro"
                and ckpt_every > 0
                and os.path.exists(ckpt_path)
            ):
                os.remove(ckpt_path)

    # Sampling is done (or the trace was reloaded); the rest is post-
    # processing + report/plot output, from a trace that is already on disk.
    # AFTER the save, a raise is the rule (review 2.14.12, JDE ruling
    # 2026-09-25): an internal failure here is a code bug, and the recovery is
    # the code fix plus a `recompute_trace: false` rerun, which reruns this
    # whole wrap-up from the saved trace through the same code.  The one thing
    # a failure must also do is SAY so in the artifacts a user reads.
    gui.phase("writing")
    wrapup = WrapupProgress()
    logger.info(
        f"Sampling finished; starting wrap-up (reports, plots, restart "
        f"file). The trace is already saved to {trace_path}, so an "
        f"interrupt here costs only what is not yet written."
    )
    try:
        _wrap_up(
            config,
            user_params,
            system,
            model,
            idata,
            prefix,
            trace_path,
            seed_ledger,
            wrapup,
            cores=cores,
            eval_timeout=eval_timeout,
            modes_cfg=modes_cfg,
            min_ess=min_ess,
            max_rhat=max_rhat,
        )
    except Exception as exc:
        _record_wrapup_failure(exc, wrapup.current, prefix, trace_path)
        log_warning_recap(
            "during this run, which stopped with an error",
            logfile=f"{prefix}.log",
        )
        raise
    # Every warning of the run, setup and sampling and wrap-up, once more at
    # the end, where a user who walked away from the fit looks first.
    log_warning_recap("during this run", logfile=f"{prefix}.log")


def _median_raw_point(system, model, idata):
    """The posterior's median draw (``summary_plot.median_draw_point``) as
    a raw point keyed by the model's value variables, the form
    ``Component.check_at_point`` takes."""
    from .outputs.summary_plot import median_draw_point

    _, (chain, draw), _ = median_draw_point(system, idata)
    posterior = idata.posterior
    point = {}
    for var in model.value_vars:
        if var.name not in posterior:
            raise KeyError(
                f"The trace has no sampled variable {var.name!r} of the "
                f"model; it cannot give the model's median point."
            )
        point[var.name] = np.asarray(
            posterior[var.name].values[chain, draw], dtype=float
        )
    return point


def _wrap_up(
    config,
    user_params,
    system,
    model,
    idata,
    prefix,
    trace_path,
    seed_ledger,
    wrapup,
    *,
    cores,
    eval_timeout,
    modes_cfg,
    min_ess,
    max_rhat,
):
    """Everything after the trace is on disk: finish it, then report.

    Shared by a fresh fit and a `recompute_trace: false` rerun, which is the
    point -- the rerun that resumes after a wrap-up failure IS this code.
    Nothing here swallows an exception (review 2.14.12): a failure
    propagates to ``_run_fit``, which records it in the artifacts and
    re-raises.
    """
    # The post-save half of the save path: lp from the model and the
    # user-unit conversion, then the trace is rewritten finished.  A fresh
    # trace always needs it; a reused one only when the run that wrote it
    # died before this point (it is then stamped POSTERIOR_UNITS_UNFINISHED).
    wrapup.stage("finishing the saved trace (lp, user units)")
    _finish_saved_trace(
        idata,
        model,
        system,
        trace_path,
        cores=cores,
        eval_timeout=eval_timeout,
    )

    # The build choices re-checked at the posterior median, warn only
    # (Component.check_at_point; the automatic exposure ninterp and a
    # user's, components/instrument.md "Choosing ninterp"): the start can
    # be far from the posterior, and a count fixed before sampling cannot
    # change now.
    if system.checks_at_point():
        wrapup.stage("re-checking exposure node counts at the median")
        system.check_at_point(
            model, _median_raw_point(system, model, idata), "median"
        )

    # Collapse any exact label degeneracy a component declares (review
    # 1.8.3's ascending node is the one case today).  HERE, and exactly once:
    # this is the seam both paths -- fresh draws and a reloaded trace --
    # arrive at, and everything below consumes what it leaves.  Folding per
    # consumer is how the convergence check, the mode reporter and the seed
    # ledger come to disagree about how many solutions a chain found.
    wrapup.stage("collapsing declared label degeneracies")
    fold_degeneracies(system, model, idata)

    # Post-hoc burn-in + stuck-chain trimming (samplers/convergence.py). We
    # keep the FULL, untrimmed trace on disk (idata.to_netcdf above / the
    # loaded .nc) so any reanalysis can recompute this, but every downstream
    # report -- mode ID, medians/CIs, corner, trace plots -- runs on the
    # trimmed view so the initial transient never biases the science. This is
    # the fix for the DC2018_128 pathology: the reported
    # summary previously discarded zero burn-in even though a likelihood-flat
    # degenerate direction drifted for ~half the run.
    # Hot-chain mode discovery (store_hot_chains): cluster the thinned
    # hot-rung draws, polish each new basin's best point, and append
    # Laplace records to the seed ledger -- so a mode the T=1 posterior
    # never held still shows up as "considered and rejected" in the final
    # report. Runs BEFORE burn-in trimming (hot draws are detectors; no
    # burn-in semantics) and tolerates a missing/empty group.
    # The outcome is recorded in `hot_status` and rendered into
    # <prefix>_modes.txt: "searched and found nothing", "never searched"
    # (what a non-microlensing topology gets by default) and "the search
    # crashed" used to be indistinguishable in every output the user reads,
    # which turns a silent failure into false assurance that a candidate
    # mode was considered.  The broad catch INSIDE run_hot_mode_discovery
    # predates review 2.14.12's three-phase ruling (post-save failures
    # raise) and is retired separately; meanwhile the exception type and
    # message reach the report.
    # The search reads only the saved hot draws, so on a REUSED trace it
    # would recompute what the run that wrote the trace already found -- and
    # it is the most expensive wrap-up stage by far (the candidate polish:
    # 41 of 47 minutes of a replot of examples/KMT-2021-BLG-1122L).  A
    # completed search is therefore stamped on the trace in place
    # (trace_meta.HOT_SEARCH_ATTR) and read back here; `modes:
    # {rerun_hot_search: true}` asks for a fresh one (a code fix to the
    # search itself is the case).  A FAILED search is never stamped.
    from .outputs.ledger import run_hot_mode_discovery

    persisted = _hot_search_from_trace(idata, modes_cfg)
    if persisted is not None:
        seed_ledger, hot_status = persisted
    else:
        wrapup.stage(
            "hot-chain suppressed-mode search (cluster, then polish each "
            "candidate to its basin optimum)"
        )
        seed_ledger, hot_status = run_hot_mode_discovery(
            system,
            model,
            idata,
            seed_ledger,
            # The core grant the sampler just used.  Without it the
            # candidate polish ran serial on one core -- the same omission
            # run.py's own polish call above already carries a comment
            # about, missed at this second call site (review 6.11.3).
            # Measured on examples/ob09020: 1 core of 36 busy for 38+
            # minutes on a single candidate.
            cores=cores,
            # ...and the per-call budget, so one stuck candidate proposal
            # cannot hang a finished fit's report (review 2.6.35).
            eval_timeout=eval_timeout,
        )
        _persist_hot_search(trace_path, idata, seed_ledger, hot_status)

    wrapup.stage("burn-in + stuck-chain analysis")
    # The REPORT-ONLY Deterministics (review 2.6.14) are in the trace so a
    # dead wrap-up cannot lose them; every consumer below that enumerates
    # the trace leaves them out and so sees the variable set it always did.
    report_only = set(system.report_only_labels())
    idata, burn_diag = convergence.analyze_idata(
        idata, min_ess=min_ess, max_rhat=max_rhat, exclude=report_only
    )
    convergence.log_convergence(burn_diag, logger)

    # Identify posterior modes, distribute the posterior onto the Parameter
    # objects, and write the mode report + LaTeX/CSV tables
    # (outputs/report_pipeline.py).  Reprocessing a saved trace runs this
    # same _wrap_up (`recompute_trace: false`, or exozippy-modes, which is
    # that), so it cannot drift from a live fit (review 1.3.9).  A live fit must
    # not silently emit final tables from a numerically broken run (hence
    # raise_on_invalid=True, overridable via config
    # `modes: {max_invalid_frac: ..., force: true}`), and may opt into
    # per-mode evidence weighting via `modes: {weights: evidence}`.
    wrapup.stage("mode identification + result tables (LaTeX/CSV)")
    mode_report = build_mode_reports(
        system,
        idata,
        prefix,
        model=model,
        trace_path=trace_path,
        max_invalid_frac=modes_cfg.get(
            "max_invalid_frac", DEFAULT_MAX_INVALID_FRAC
        ),
        force=modes_cfg.get("force", False),
        raise_on_invalid=True,
        evidence_weights=str(modes_cfg.get("weights", "")).lower()
        == "evidence",
        seed_ledger=seed_ledger,
        hot_status=hot_status,
        # The bridge's logp pool takes the sampler's grant (2.6.43 audit)
        # and bounds each call by eval_timeout (2.6.44).
        cores=cores,
        eval_timeout=eval_timeout,
    )

    # A posterior piled against a component's modelling cap (the hogg
    # mixture's out_scale / out_frac; review 8.6.3) is an architecture
    # alarm, not a result: the noise model wants more freedom than the cap
    # allows.  Manifest-driven (Parameter.cap_alarm), so nothing here names
    # a component.  Needs the distributed posterior, hence after the mode
    # reports; the findings also feed the modeling draft below.
    wrapup.stage("pile-at-cap check on data-capped parameters")
    cap_findings = cap_alarm_findings(system)
    log_cap_alarms(cap_findings, logger)
    # Raw-z outliers the mode pass kept as a BOUND PILEUP (their lp is inside
    # the bulk's range; outputs.modes.DEFAULT_PILEUP_LP_QUANTILE): name the
    # parameter and the bound each one is against.
    log_bound_pileups(bound_pileup_findings(system, mode_report), logger)

    # The robust-likelihood audit (outputs/outliers.py): per hogg file, the
    # nats the mixture forgives against a Gaussian, the outlier count and
    # how concentrated those points are in the signal's event window, at
    # the highest-lp and the median draw.  Writes <prefix>_outliers.txt
    # only when some file uses the mixture; WARNs per flagged file.
    from .outputs.outliers import has_robust_audit, write_robust_audit

    if has_robust_audit(system):
        wrapup.stage("robust-likelihood audit (outlier enrichment)")
        write_robust_audit(system, idata, prefix, log=logger)

    # Announced like every other wrap-up step (review 2.3.12).
    wrapup.stage("convergence summary")
    # The summary, the global corner and the detailed trace plots enumerate
    # the trace, so they read it with every INACTIVE element left out -- by
    # the same Parameter.element_is_active the tables and CSV use (review
    # 2.11.26).  A view: `idata` keeps the full vectors for what follows.
    reported = without_inactive(idata, system.inactive_element_masks())
    summary_path = Path(str(prefix) + "_summary.txt")
    summary_path.write_text(
        _format_summary(reported, burn_diag, system, exclude=report_only),
        encoding="utf-8",
    )

    # make a corner plot of fitted parameters (similar to EXOFASTv2 covar plot)
    wrapup.stage(
        f"corner plots (1 global + up to {len(system.active_components)} "
        f"per-component)"
    )
    make_corner(reported, str(prefix) + "_corner.png", exclude=report_only)

    # Component-specific corner plots (e.g. mulensing geometry). Unlike
    # comp.plot(), which also runs pre-flight on a single point, this only
    # runs here, once, when the full posterior (idata) actually exists.
    for comp in system.active_components.values():
        comp.plot_corner(idata, filename_prefix=str(prefix))

    # Save a 1D trace plot (similar to EXOFASTv2 chain file)
    wrapup.stage("detailed trace plots")
    all_params = system.get_all_parameters()
    plot_vars = [
        p.label
        for p in all_params
        if p.label in reported["posterior"] and p.label not in report_only
    ]
    save_multipage_trace(
        reported, plot_vars, str(prefix) + "_trace_detailed.pdf", model=model
    )

    # Generate final plots.  The modeling draft below reads draws[0] for its
    # model-bearing figures.
    wrapup.stage(
        f"posterior plots for {len(system.active_components)} component(s)"
    )
    draws = _plot_points(system, idata, idata, exclude=report_only)
    # The posterior plots, the summary figure and the per-mode plots call
    # plot_data once per draw; on a finite-source binary lens that is ~74
    # logp-equivalents a draw (review 2.6.44), so they get the sampler's
    # grant and eval_timeout (plotrender.plot_pool).
    with plot_pool(cores, eval_timeout):
        for comp in system.active_components.values():
            comp.plot(system, draws, filename_prefix=str(prefix) + "_mcmc")

    # The one-page system figure (outputs/summary_plot.py) at the median
    # draw of the posterior the tables above were built from -- `idata` is
    # already trimmed, mode-labelled and distributed onto the Parameters --
    # with the same `draws` overlaid as the component PDFs above.  A fit
    # with nothing it draws (no component declares a summary chart) gets
    # none: write_summary_plot says so at INFO and returns.  Like every
    # post-save stage it raises on any other failure, and a
    # `recompute_trace: false` rerun (or `exozippy-summary <config>`)
    # redraws it from the saved trace.
    wrapup.stage("one-page summary figure")
    from .outputs.summary_plot import write_summary_plot

    with plot_pool(cores, eval_timeout):
        write_summary_plot(
            system,
            idata,
            f"{prefix}_mcmc_summary.pdf",
            title=(config.get("run") or {}).get("name"),
            # the random draws only: the figure draws its own median-draw
            # point, which _plot_points put first in `draws` for the
            # component PDFs
            draws=draws[1:],
        )

    # Multimodal posteriors: re-emit the same corner + component plots once
    # per mode, restricted to that mode's draws (interim solution; a
    # recolored/stratified single figure is deferred). Per-mode LaTeX columns and CSV rows are already
    # produced above via mode_report=mode_report; this loop only covers the
    # plot outputs, which have no such mechanism. Single-mode runs take this
    # branch never, so they emit zero new files.
    if mode_report is not None and mode_report.n_modes > 1:
        wrapup.stage(
            f"per-mode outputs for {mode_report.n_modes} identified modes"
        )
        with plot_pool(cores, eval_timeout):
            _emit_per_mode_outputs(system, idata, mode_report, prefix)

    # Final modeling-draft checkpoint: the table fragments and posterior
    # plots now exist on disk and the convergence/mode facts are known, so
    # regenerate <prefix>_paper.tex with its Results sections and
    # (config `modeling: {compile: false}` to opt out) compile the draft
    # PDF.  A failing or missing TeX toolchain is an ENVIRONMENT condition
    # that compile_modeling_pdf reports and absorbs itself (the .tex sources
    # are the deliverable); anything else here is a code bug and raises.
    modeling_cfg = config.get("modeling", {}) or {}
    wrapup.stage(
        "modeling draft (paper.tex)"
        + (" + pdflatex compile" if modeling_cfg.get("compile", True) else "")
    )
    # (the unknown-key warning for this block, and for the other three, is
    # warn_unknown_config_blocks at startup -- not an inline loop here)
    _add_wrapup_prose(system, burn_diag, mode_report, cap_findings)
    # One posterior draw unlocks the model-bearing charts (phased
    # panels), whose figures otherwise never enter the draft.
    tex_path = build_modeling_output(
        system, prefix, point=draws[0] if draws else None
    )
    if modeling_cfg.get("compile", True):
        compile_modeling_pdf(tex_path)

    wrapup.stage("restart parameter file (mkparam)")
    # mkparam re-derives the structural fingerprint from this config and
    # the params, not from the live System; measured to reproduce the
    # System snapshot exactly (see the note at the check inside
    # mkparam.write_param_file).  The params half has to be handed over
    # when run_fit was called with an in-memory dict: the file at
    # config['parameter_file'] is then not what was fitted (it may be
    # stale, or absent), and write_param_file would merge ITS priors and
    # bounds into the restart file.  Left None for a file-driven run, so
    # that path still reads the file itself and its error messages still
    # name it.
    write_param_file(config, trace_path=trace_path, user_params=user_params)

    wrapup.done()


def _user_initval(config_manager, par, index):
    """Start value (INTERNAL units) for element ``index`` of ``par`` as spelled
    in the user/solved parameter table, or None if the table does not set one.

    The key lookup mirrors ``ConfigManager.resolve``: the same three forms
    (``comp.param``, ``comp.<index>.param``, ``comp.<name>.param``) in the same
    precedence (later wins), each canonicalized through
    ``ConfigManager.canonical_key``.  Without that canonicalization a NAMED
    instance never matches, because ``standardize_param_names`` stores every
    entry in index form -- so the lookup used to succeed or fail depending on
    whether the user had named their components.
    """
    prefix = par.label.split(".")[0]
    attr = par.label.split(".")[-1]
    candidates = [
        f"{prefix}.{attr}",
        f"{prefix}.{index}.{attr}",
        par.get_display_label(index),
    ]

    val = None
    for key in candidates:
        entry = user_entry(
            config_manager.user_params, config_manager.canonical_key(key)
        )
        if entry is None:
            continue
        if "initval" not in entry:
            continue
        v = entry["initval"]
        # List-valued initvals are per-seed starts (P4); seed 0 is canonical.
        if isinstance(v, (list, tuple)):
            v = v[0] if len(v) else None
        if v is not None:
            val = v

    if val is None:
        return None
    try:
        return float(par.to_internal(float(val), index=index))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _is_unset(x):
    """True when a start-value element carries no usable number."""
    if x is None:
        return True
    try:
        return bool(np.isnan(float(x)))
    except (TypeError, ValueError):
        return False


def _prints_in_startup_table(p):
    """Does this Parameter get a row in the startup audit table?

    Two flags, and the order between them is the content of review 3.14.9.

    ``print_to_table: false`` is a VETO, checked first.  The startup table
    is a table, and until now it was the one table that ignored the flag --
    so a parameter its author (or the user, since ``print_to_table`` is a
    params-file key) marked as not-for-tables still appeared here.  Making
    it a veto rather than merely a default is what gives a USER a way to
    suppress a row: the parameters that opt in below do so in their
    component's defaults.yaml, which a user cannot edit.

    ``debug_print`` then decides among what is left.  It is this table's own
    switch: ``True`` shows a DERIVED parameter that a reader needs at the
    start anyway (``star.mass``, ``orbit.period``, the microlensing
    timescales), ``False`` hides a sampled one, and ``None`` -- the default
    -- means "show it if the sampler moves it".

    The item asked whether the two tables should differ at all, and named
    ``orbit.n`` as the live case.  That half is wrong and is recorded here
    so it is not re-derived: ``orbit.n`` is derived, so the sampled-only
    default already excluded it, and it is the only ``print_to_table:
    false`` in the shipped tree.  The defect is real but its reachable form
    is a user marking a SAMPLED parameter not-for-tables.
    """
    if not p.print_to_table:
        return False
    should_print = getattr(p, "debug_print", None)
    if should_print is None:
        should_print = np.any(getattr(p, "is_sampled", False))
    return bool(np.any(should_print))


def _flat_probe_directions(all_params, mult_map, whiten_report):
    """Every sampled element the whitening probe found FLAT, table or no table.

    A NaN (or infinite) multiplier means the probe could not find a 0.5-nat
    contour along that raw direction: logp ignores it, the element keeps its
    preliminary scale, and -- as the warning this feeds says out loud -- even
    one unconstrained direction destroys HMC efficiency.  That is a statement
    about the SAMPLER, so it is collected here rather than inside the startup
    table's row loop, which is where it used to live: the loop `continue`s on
    ``_prints_in_startup_table``, so ``print_to_table: false`` (a params-file
    key, i.e. a user's own cosmetic choice) or a ``debug_print: false`` in a
    component's defaults.yaml silently disabled a health diagnostic (review
    2.3.7).  No shipped default hits that; a user marking a SAMPLED parameter
    not-for-tables does.

    Element-by-element, and INACTIVE elements are skipped, because that is
    what the row loop did: an inactive element is not part of its instance's
    parameterization and is not sampled, so it has no direction to be flat
    along.  A parameter with no ``mult_map`` entry at all counts as flat on
    every sampled element, which is also the old behaviour -- the probe
    reports one entry per sampled raw variable, so a missing entry means the
    element was never measured.

    Returns the display labels, in table order, for the warning to name.
    """
    if whiten_report is None:
        return []
    flat = []
    for p in all_params:
        n_elements = int(np.prod(p.shape)) if p.shape not in ((), None) else 1
        m_phys = np.atleast_1d(
            mult_map.get(p.label, np.full(n_elements, np.nan))
        )
        sampled_arr = np.atleast_1d(getattr(p, "is_sampled", False))
        for i in range(n_elements):
            if not p.element_is_active(i):
                continue
            if not (bool(sampled_arr[i]) if i < sampled_arr.size else False):
                continue
            raw_m = m_phys[i] if i < m_phys.size else np.nan
            if np.isnan(raw_m) or np.isinf(raw_m):
                flat.append(p.get_display_label(i))
    return flat


def _expression_start_values(auditor):
    """Start values for the parameters whose START is an expression's value.

    A parameter reaches this only when it carries NO ``initval`` and the
    user/solved table has nothing for it either -- so neither of the
    table's two ordinary sources exists and the row would otherwise be
    dropped.  For such a parameter the start genuinely IS whatever its
    expression computes, so the value is read off the compiled graph at the
    start point (``ModelAuditor.values_at_start``, which is also what
    ``check_user_starts`` reads and which exists because ``p.value.eval()``
    would draw from the prior instead).

    Review 3.14.16: the gate here used to be ``p.expression is not None``,
    inherited from 1.10.9.  A vector derived one element at a time has no
    whole-vector ``expression`` -- ``element_expressions`` is where its
    derivation lives -- so it failed that test, fell off the end of the
    lookup chain and got NO ROW AT ALL: ``examples/ob09020``'s
    ``lens.alpha``, the one shipped case, was simply missing from the
    startup table.  The posterior-side twin of the same gate was widened in
    the same way (``System._set_comp_posterior``, review 1.10.9), and this
    keeps the two tables' notions of "derived and therefore evaluable"
    identical.

    Returns ``{id(parameter): internal-unit array}``, empty (and with no
    PyTensor compile at all) when nothing needs it -- which is every
    shipped example but one.
    """
    cfg_mgr = getattr(auditor.system, "config_manager", None)
    needy = []
    for p in auditor.all_params:
        if not _prints_in_startup_table(p):
            continue
        if p.initval is not None:
            continue
        if p.expression is None and not getattr(
            p, "element_expressions", None
        ):
            continue
        n_elements = int(np.prod(p.shape)) if p.shape not in ((), None) else 1
        try:
            if any(
                _user_initval(cfg_mgr, p, i) is not None
                for i in range(n_elements)
            ):
                continue
        except Exception:
            continue
        needy.append(p)
    if not needy:
        return {}
    produced = auditor.values_at_start(needy)
    # Size every vector to the parameter's own element count, so the row
    # loop below cannot silently print fewer rows than the vector has (a
    # scalar answer for a 2-element parameter would otherwise drop one).
    sized = {}
    for p in needy:
        arr = produced.get(id(p))
        if arr is None:
            continue
        n_elements = int(np.prod(p.shape)) if p.shape not in ((), None) else 1
        if arr.size == n_elements:
            sized[id(p)] = arr
        else:
            full = np.full(n_elements, np.nan)
            full[: min(arr.size, n_elements)] = arr[:n_elements]
            sized[id(p)] = full
    return sized


def inspect_start(
    model,
    system,
    transformed_inits,
    whiten_report=None,
    build_start_misses=None,
    build_start_values=None,
):
    # No physical inits/scales arguments: this reads p.initval / p.init_scale
    # off the Parameters below, so the two dicts get_mcmc_init used to build
    # and hand over were never read.
    #
    # `build_start_misses` / `build_start_values` are the user-start audit
    # taken at the BUILD start, before the polish (see _run_fit).  Without
    # them (a caller that never polished) the contract is judged here, on
    # `transformed_inits`, which is then the build start too.
    auditor = ModelAuditor(model, system, transformed_inits)
    param_logps, other_nodes = auditor.get_aggregated_logps()

    # Map the whitening probe's measured multipliers (one per SAMPLED element,
    # keyed by raw-variable name) back to full per-parameter element vectors.
    # Used only for flat detection: NaN marks a direction the probe found
    # flat (logp ignores it), which keeps its preliminary scale and earns a
    # warning after the table.
    mult_map = {}
    if whiten_report is not None:
        multipliers = whiten_report.get("multipliers", {})
        for p in auditor.all_params:
            m = multipliers.get(f"{p.label}_raw")
            if m is None:
                continue
            n_elements = np.prod(p.shape).astype(int) if p.shape != () else 1
            full = np.full(n_elements, np.nan)
            m = np.asarray(m, dtype=float).reshape(-1)
            is_sampled = np.atleast_1d(getattr(p, "is_sampled", False))
            if is_sampled.size == n_elements and np.sum(is_sampled) == m.size:
                full[is_sampled] = m
            elif m.size <= n_elements:
                full[: m.size] = m
            mult_map[p.label] = full

    # SAMPLER HEALTH, not table content: collected over every sampled element
    # rather than over the rows the table prints (review 2.3.7).
    flat_warnings = _flat_probe_directions(
        auditor.all_params, mult_map, whiten_report
    )

    # Parameters whose START IS their expression's value: no initval of
    # their own and no user/solved entry either, so the only honest source
    # for the row is what the built graph computes (review 3.14.16).
    expression_starts = _expression_start_values(auditor)

    # Dynamic Width Logic -- over the rows the table will actually print, so
    # a suppressed parameter with a long label cannot widen it for nothing.
    display_labels = [
        p.get_display_label(i)
        for p in auditor.all_params
        if _prints_in_startup_table(p)
        for i in range(np.prod(p.shape).astype(int) if p.shape != () else 1)
    ]
    max_label_len = max(
        [len(l) for l in display_labels]
        + [len(k) for k in other_nodes.keys()]
        + [24]
    )

    header = f"{'Parameter':>{max_label_len}} | {'Value':>15} | {'Scale':>10} | {'Units':>12} | {'Log-Prob':>10} | Priors & Bounds (*=user) |"
    table_width = len(header)

    def _banner(text):
        # Pad each caption line so its trailing dashes line up with the
        # table's horizontal rules, whatever max_label_len came out to.
        line = f"-----   {text}"
        return line + " " * max(table_width - len(line) - 5, 1) + "-----"

    # The table is ONE log record (docs/logging.md): it is the deliberate
    # table of the startup narrative, and one record keeps it in one block
    # in the file log's timestamps and in any handler that counts records.
    table = []
    table.append("-" * table_width)
    table.append(
        _banner(
            "Starting points and penalties (Physical Space) with measured whitening scales"
        )
    )
    table.append(
        _banner(
            "Scale is the data-driven 1-sigma step measured from the start (the 0.5-nat logp contour);"
        )
    )
    table.append(
        _banner(
            "the sampler steps in units of it.  N/A marks parameters that are not sampled (fixed/derived)."
        )
    )
    table.append(
        _banner(
            "Log-Prob for parameters includes summed penalties from bounds and priors."
        )
    )
    # A component revised the topology once the starts were known (review
    # 2.9.15: the SED severed a star no grid can host), so the parameter set
    # below is NOT the one the config describes.  Said in the table's own
    # caption, where nobody reading the table can miss it.
    for message, _paths in system.topology_revisions:
        for line in textwrap.wrap(
            f"TOPOLOGY REVISED: {message}", max(table_width - 13, 40)
        ):
            table.append(_banner(line))
    table.append("-" * table_width)
    table.append(header)
    table.append("-" * table_width)

    # --- PART 1: CORE PARAMETERS ---
    for p in auditor.all_params:
        if not _prints_in_startup_table(p):
            continue

        raw_v = p.initval
        raw_s = p.init_scale

        n_elements = int(np.prod(p.shape)) if p.shape not in ((), None) else 1
        cfg_mgr = auditor.system.config_manager

        if raw_v is None:
            # 1. Try the user/solved parameter table, one element at a time so
            #    a vector parameter still reports every element.
            try:
                vals = np.full(n_elements, np.nan)
                for i in range(n_elements):
                    uv = _user_initval(cfg_mgr, p, i)
                    if uv is not None:
                        vals[i] = uv
                if np.any(np.isfinite(vals)):
                    raw_v = vals if n_elements > 1 else float(vals[0])
            except Exception:
                pass

            # 2. Last resort: what the BUILT GRAPH computes at the start
            #    point.  For a parameter with neither an initval nor a
            #    user/solved entry the start IS its expression's value, and
            #    this is the only source that has it.  See
            #    _expression_start_values: the gate used to be
            #    `p.expression is not None`, which a vector derived
            #    element-by-element fails, so its row was dropped
            #    (review 3.14.16); and the eval used to be
            #    `p.expression().eval()`, which draws from the prior.
            produced = expression_starts.get(id(p))
            if raw_v is None and produced is not None:
                raw_v = produced if n_elements > 1 else float(produced[0])

        if raw_v is None:
            continue

        # inspect_start is a READ-ONLY diagnostic.  np.atleast_1d returns the
        # SAME object for a 1-D array, so without the copy every write below
        # lands in Parameter.initval itself -- which used to revert the
        # polished starts apply_polished_starts had just stored there, so the
        # table lied AND get_raw_starts/_seed_initvals_for rebuilt the later
        # seeds from the reverted values.
        v_phys = np.atleast_1d(raw_v).copy()
        s_phys = np.atleast_1d(raw_s if raw_s is not None else np.nan)
        if s_phys.size < v_phys.size:
            # A fully DERIVED multi-element parameter has no measured
            # whitening scales (raw_s is None -> one NaN), and a mixed
            # vector's scale array covers only its sampled elements with
            # no alignment information here -- padding positionally would
            # attribute a sampled element's scale to a derived one.  All
            # rows show N/A instead.  First hit by the pre-split lens.t_E on a
            # TWO-source event (ob161003, queue task 3): every earlier
            # example's derived vectors were single-element, so
            # s_phys[i>0] never happened.
            s_phys = np.full(v_phys.size, np.nan)

        user_flag = "*" if getattr(p, "user_prior_modified", False) else ""

        for i in range(len(v_phys)):
            # An INACTIVE element is not a parameter of its instance's
            # parameterization (a non-MIST star's EEP, a linear-law band's u2):
            # it is held at a bookkeeping value nothing reads, so a row for it
            # would report a start value the fit does not have.
            if not p.element_is_active(i):
                continue

            row_label = p.get_display_label(i)

            # Parameter.initval is the AUTHORITATIVE start: it is what
            # get_raw_start encodes and what the sampler actually begins from.
            # ConfigManager.resolve already layered the solver-reconciled
            # user_params value into it at construction, and a pre-whitening
            # seed polish (apply_polished_starts) may legitimately have moved
            # it since.  So the user_params entry is only a FALLBACK, for an
            # element the Parameter never got a number for -- re-asserting it
            # over a live initval would make this table report a start the
            # sampler is not going to use.
            if _is_unset(v_phys[i]):
                uv = _user_initval(cfg_mgr, p, i)
                if uv is not None:
                    v_phys[i] = uv

            def safe_float(x):
                if x is None or (hasattr(x, "size") and x.size == 0):
                    return np.nan
                if hasattr(x, "eval"):
                    x = x.eval()
                    # Extract scalar from numpy arrays/scalars
                val = x.item() if hasattr(x, "item") else x
                try:
                    return float(val)
                except (TypeError, ValueError):
                    return np.nan

            # Internal -> user for THIS element.  index=i matters as soon as
            # a parameter carries per-element units (a `unit:` override on
            # one instance of a vector): the whole-vector call returned an
            # n-element array for a scalar input, and the .item() below then
            # raised "can only convert an array of size 1", killing the fit
            # in its startup table.
            val_out = float(p.from_internal(safe_float(v_phys[i]), index=i))
            scale_out = float(p.from_internal(safe_float(s_phys[i]), index=i))

            # Float/Scientific formatting logic ---
            def smart_format(val, width):
                # 2. Print a clean N/A instead of 'nan'
                if np.isnan(val):
                    return f"{'N/A':>{width}}"
                if val == 0:
                    return f"{0.0:>{width}.6f}"

                abs_v = abs(val)
                # Use scientific notation if it's outside the "clean" range
                # (below 1e-3 the Scale column's 3 decimals round to 0.000)
                if abs_v < 1e-3 or abs_v > 1e6:
                    precision = max(0, width - 7)
                    return f"{val:>{width}.{precision}e}"

                # Otherwise, use standard fixed-point
                precision = max(0, width - 7)
                return f"{val:>{width}.{precision}f}"

            val_str = smart_format(val_out, width=15)

            # Only sampled elements were probed; everything else (fixed,
            # derived) has no whitening scale to report.
            sampled_arr = np.atleast_1d(getattr(p, "is_sampled", False))
            elem_sampled = (
                bool(sampled_arr[i]) if i < sampled_arr.size else False
            )
            scale_str = (
                smart_format(scale_out, width=10)
                if elem_sampled
                else f"{'N/A':>10}"
            )

            # The flat-direction check used to live here, and that gating it
            # behind this row loop is what review 2.3.7 was about -- see
            # _flat_probe_directions, which now collects it over every sampled
            # element whether or not the element gets a row.

            prior_str = p.get_prior_str(i, latex=False)

            table.append(
                f"{row_label:>{max_label_len}} | {val_str} | {scale_str} | {p.get_unit_str(i):>12} | {param_logps.get(p.label, 0.0):10.2f} | {prior_str}{user_flag}"
            )

    # --- 2. Potentials & Likelihoods ---
    for node, lp in other_nodes.items():
        # logit_uniform_prior nodes are constant log-volume factors (−log range) that
        # never change during sampling and add nothing informative to the table.
        if node.startswith("logit_uniform_prior"):
            continue

        clean_node = (
            node.replace("up_bound.", "")
            .replace("low_bound.", "")
            .replace("prior.", "")
            .replace("user_prior.", "")
        )
        parent = auditor.param_lookup.get(clean_node)
        is_bound = "low_bound" in node or "up_bound" in node

        # Bug fix: skip inactive bounds — lp≈0 means we're well within the bound.
        # They clutter the table without conveying useful information.
        if is_bound and abs(lp) < 1e-6:
            continue

        # Bug fix: for bound nodes mark * only when the user explicitly set the
        # prior/bounds (sigma, lower, upper), NOT merely because they set initval.
        # user_modified is True for any user touch; user_prior_modified requires
        # an explicit physics override (sigma, lower, upper, mu).
        if is_bound:
            is_user = parent and getattr(parent, "user_prior_modified", False)
        else:
            is_user = (parent and parent.user_modified) or (
                clean_node in auditor.user_params
            )

        if abs(lp) > 1e-6 or is_user:
            p_info = "Likelihood/Det."

            if is_user:
                if "up_bound" in node and parent:
                    val = (
                        parent.upper[0] if parent.upper is not None else "N/A"
                    )
                    p_info = f"< {val}"
                elif "low_bound" in node and parent:
                    val = (
                        parent.lower[0] if parent.lower is not None else "N/A"
                    )
                    p_info = f"> {val}"
                elif parent:
                    p_info = parent.get_prior_str(latex=False)

            table.append(
                f"{node:>{max_label_len}} | {'N/A':>15} | {'N/A':>10} | {'---':>12} | {lp:10.2f} | {p_info}{' *' if is_user else ''}"
            )
    table.append("-" * table_width)
    logger.info("\n".join(table))

    # --- 3. THE FATAL CHECK ---
    bad_params = {k: v for k, v in param_logps.items() if not np.isfinite(v)}
    bad_nodes = {k: v for k, v in other_nodes.items() if not np.isfinite(v)}

    # if we start at a bad spot, PyMC will draw randomly from the prior, which will never work
    # raise an error here
    if bad_params or bad_nodes:
        bad_list = "\n".join(
            f"  -> {k}: {v}" for k, v in {**bad_params, **bad_nodes}.items()
        )
        logger.error(
            "The starting model has an infinite or NaN log-probability, so "
            "the fit cannot start.  Non-finite terms:\n"
            f"{bad_list}\n"
            "Check those start values against their bounds and priors in "
            "the params file."
        )
        raise ValueError(
            "Initialization failed due to non-finite Log-Probability."
        )

    if flat_warnings:
        logger.warning(
            f"logp is flat along {flat_warnings}: the start does not "
            "constrain them, so they keep their preliminary whitening scale "
            "and even one unconstrained parameter destroys HMC efficiency.\n"
            "Give each a prior or tighter bounds in the params file, or "
            "check its start value."
        )

    # The unmatched-params-key warning used to be emitted here, from this
    # function -- i.e. only for `exozippy <config>`, so a harness driving a
    # sampler directly got nothing and a mis-keyed bound was silently absent
    # (review 2.3.16, measured on DC2018_128).  Same authority
    # (ModelAuditor.check_unused_yaml), now reported from
    # System.build_model, which every caller passes through.

    # THE CONTRACT: a value the user set is either produced by the model or
    # explained.  Until this block the second half did not happen -- a pin
    # the derivation could not deliver was silent, so the only way to find
    # one was to compile the graph by hand.  Published parameter sets are
    # routinely NOT self-consistent (marginal medians from one table, or
    # values taken from two papers), so this is the expected case for a
    # real fit, not an error: report it and start.
    #
    # Judged at the BUILD start (_run_fit hands it over), never at the
    # polished one: the contract is about the DERIVATION, and the polish is
    # an optimizer that may leave a value the derivation delivered exactly.
    # Its moves are the second block below, reported as moves.
    start_misses = (
        build_start_misses
        if build_start_misses is not None
        else auditor.check_user_starts()
    )
    if start_misses:
        # One WARNING: the headline names every key, then the remedies
        # (the component's own seeding recipe, Parameter.seed_remedy, review
        # 8.6.15, once per distinct sentence -- mulensevent.t_E, pi_E_N and
        # pi_E_E share one and miss together).  The per-key detail is DEBUG.
        remedies = {}
        for f in start_misses:
            logger.debug(
                f"  {f['key']}: you set {f['requested']:.6g}, the model "
                f"is built at {f['produced']:.6g} ({f['rel']:+.2%}) -- "
                f"{f['detail']}"
            )
            if f["remedy"]:
                remedies.setdefault(f["remedy"], []).append(f["key"])
        named = bullets(
            f"{f['key']}: you set {f['requested']:.6g}, the model is built "
            f"at {f['produced']:.6g} ({f['rel']:+.1%})"
            for f in start_misses
        )
        remedy_text = "".join(
            f"\nFor {', '.join(keys)}: {remedy}"
            for remedy, keys in remedies.items()
        )
        logger.warning(
            f"The model is not built at every value you set "
            f"({len(start_misses)}).  They are start values, so the fit can "
            f"still move, but a "
            f"value you meant to pin is not where the model starts "
            f"(per-key detail in the log file).\n{named}" + remedy_text
        )

    # THE SEED POLISH'S OWN ACCOUNT.  A value the derivation delivered and
    # the polish then moved is not a derivation miss; it is a measurement of
    # how far the seed sits from THIS model's basin optimum.  Large moves
    # (examples/ob09020: err_scale 1.03 -> 92, q_source 0.27 -> 1.73) say
    # the seeds are stale or the model is not the one they were fitted
    # with, and that is the reader's cue to refresh them -- so the report
    # names the seed, not the derivation.
    #
    # Every move is listed at DEBUG; only a LARGE move -- more than
    # LARGE_POLISH_MOVE_SIGMA of the element's own 1-sigma width at the
    # start -- is a WARNING: the polish exists to move the start to the
    # optimum, and a move inside the parameter's uncertainty is the polish
    # working, not news (docs/logging.md).  An element the sampler does not
    # move (derived, pinned) has no width; its move follows from the sampled
    # elements it is computed from, which are judged themselves.
    if build_start_values:
        report_polish_moves(auditor.polish_moves(build_start_values))


def report_polish_moves(moves):
    """Log the seed polish's moves of the user's start values: every move at
    DEBUG, and ONE WARNING listing the moves larger than
    LARGE_POLISH_MOVE_SIGMA of the element's own width (``n_sigma`` from
    ``ModelAuditor.polish_moves``; None for an element the sampler does not
    move, which never warns).  Returns the list of moves that warned."""

    def _move_str(m):
        rel = (
            f"{m['rel']:+.3g} from 0"
            if m.get("absolute")
            else f"{m['rel']:+.0%}"
        )
        if m["n_sigma"] is None:
            return f"{rel}; not sampled"
        return f"{rel}, {m['n_sigma']:.3g} sigma"

    for m in moves:
        logger.debug(
            f"  seed polish: {m['key']}: you set {m['requested']:.6g}, "
            f"the polish moved the start to {m['polished']:.6g} "
            f"({_move_str(m)})"
        )
    large = [
        m
        for m in moves
        if m["n_sigma"] is not None and m["n_sigma"] > LARGE_POLISH_MOVE_SIGMA
    ]
    if large:
        logger.warning(
            f"The seed polish moved {len(large)} of your start values by "
            f"more than {LARGE_POLISH_MOVE_SIGMA:g} sigma:\n"
            + bullets(
                f"{m['key']}: {m['requested']:.6g} -> {m['polished']:.6g} "
                f"({m['n_sigma']:.3g} sigma)"
                for m in large
            )
            + '\nSet "sampler: {seed_polish: false}" to start at the seeds or '
            '"sigma: 0" in the params file to fix it throughout the fit.'
        )
    elif moves:
        logger.debug(
            f"seed polish moved {len(moves)} start value(s) you set, none by "
            f"more than {LARGE_POLISH_MOVE_SIGMA:g} sigma."
        )
    return large


def _add_sampler_prose(system, method, swap_schedule="deo"):
    """Declare the run-level modeling prose (intro + sampler paragraph).

    Config facts only, per the prose contract (outputs/prose.py): the
    sampler's identity and citations.  The actual draw/burn-in counts are
    measured facts and belong to ``_add_wrapup_prose``.
    """
    prose = system.prose
    prose.add(
        r"This analysis used the EXOZIPPy modeling suite (Eastman et al., "
        r"in preparation), a successor to EXOFAST \citep{Eastman:2013} and "
        r"EXOFASTv2 \citep{Eastman:2019} built on PyMC "
        r"\citep{AbrilPla:2023}.",
        section="intro",
        key="run.exozippy",
        rank=5,
    )
    if method in ("ptde", "ptde_async"):
        swap_cite = (
            r" and the non-reversible deterministic even--odd (DEO) swap "
            r"schedule \citep{Syed:2022}"
            if str(swap_schedule).lower() == "deo"
            else ""
        )
        prose.add(
            r"We sampled the posterior with a parallel-tempered "
            r"differential-evolution MCMC "
            r"\citep{terBraak:2006, terBraak:2008} with adaptive "
            r"temperature-ladder placement \citep{Vousden:2016}"
            + swap_cite
            + ", as implemented in EXOZIPPy.",
            section="sampling",
            key="run.sampler",
            rank=10,
        )
    elif method == "demc":
        prose.add(
            r"We sampled the posterior with differential-evolution MCMC "
            r"\citep{terBraak:2006} as implemented in PyMC "
            r"\citep{AbrilPla:2023}.",
            section="sampling",
            key="run.sampler",
            rank=10,
        )
    elif method == "demcz":
        prose.add(
            r"We sampled the posterior with the DE-MC$_Z$ variant of "
            r"differential-evolution MCMC, which draws its proposal vectors "
            r"from each chain's own past states \citep{terBraak:2008}, as "
            r"implemented in PyMC \citep{AbrilPla:2023}.",
            section="sampling",
            key="run.sampler",
            rank=10,
        )
    else:
        # nuts / numpyro / blackjax are all NUTS implementations.
        prose.add(
            r"We sampled the posterior with the No-U-Turn Sampler "
            r"\citep{Hoffman:2014} as implemented in PyMC "
            r"\citep{AbrilPla:2023}.",
            section="sampling",
            key="run.sampler",
            rank=10,
        )


def _add_wrapup_prose(system, diag, mode_report, cap_findings=None):
    """Declare the post-fit prose: burn-in, convergence criteria, modes, and
    any parameter piled against a modelling cap.

    These are diagnostics of the run (the convergence criteria the user
    asked the draft to record), not fitted values -- posterior numbers stay
    in the table, whose macros are the mechanism for citing them in prose.
    The pile-at-cap sentence quotes the cap (a config-derived bound) and
    the fraction of draws (a run diagnostic, like the burn-in fraction),
    never a posterior value.
    """
    from .outputs.prose import join_names
    from .outputs.texutils import latex_escape

    prose = system.prose
    prose.add(
        r"The median values and 68\% confidence intervals of the "
        r"posterior are listed in Table~\ref{tab:"
        + str(getattr(system, "name", "system"))
        + r"}.",
        section="results",
        key="run.table_ref",
        rank=10,
    )
    if diag:
        prose.add(
            f"We discarded the first {diag.get('burnin', 0)} draws "
            f"({100 * diag.get('burnin_frac', 0.0):.0f}\\% of "
            f"{diag.get('n_draws', 0)}) of each chain as burn-in, keeping "
            f"{diag.get('n_chains_used')} chains.",
            section="convergence",
            key="run.burnin",
            rank=10,
        )
        criteria = []
        if diag.get("max_rhat_threshold") is not None:
            criteria.append(rf"$\hat{{R}} \le {diag['max_rhat_threshold']}$")
        if diag.get("min_ess_threshold") is not None:
            criteria.append(rf"ESS $\ge {diag['min_ess_threshold']}$")
        verdict = "met" if diag.get("converged", False) else "NOT met"
        measured = []
        if diag.get("max_rhat") is not None:
            measured.append(rf"maximum $\hat{{R}} = {diag['max_rhat']:.3f}$")
        if diag.get("min_ess") is not None:
            measured.append(f"minimum ESS $= {diag['min_ess']:.0f}$")
        prose.add(
            r"Convergence was assessed with the rank-normalized "
            r"Gelman--Rubin statistic and the effective sample size "
            r"\citep{Gelman:1992, Vehtari:2021} as implemented in ArviZ "
            r"\citep{Kumar:2019}"
            + (
                ", requiring "
                + " and ".join(criteria)
                + " for every sampled parameter"
                if criteria
                else ""
            )
            + f"; these criteria were {verdict}"
            + (" (" + ", ".join(measured) + ")." if measured else "."),
            section="convergence",
            key="run.convergence",
            rank=20,
        )
        drift = diag.get("drift")
        if drift is not None and drift["n_tests"]:
            # Rhat compares chains, so it cannot see a population that moves
            # as one body (review 1.4.4); say that the ensemble mean was
            # tested too, and what the test found.
            prose.add(
                "Because the chains of a population sampler can drift "
                "together, which leaves the Gelman--Rubin statistic near "
                "unity, we also tested the chain-averaged value of each of "
                f"the {drift['n_tests']} sampled quantities, the "
                "log-posterior included, for a linear trend across the "
                "retained draws, against its autocorrelation-corrected "
                "error at a family-wise false-alarm rate of "
                f"{100 * convergence.DRIFT_FAMILY_ALPHA:g}\\%; "
                + (
                    "none drifted."
                    if drift["stationary"]
                    else "the test FAILED, so the reported values may "
                    "still be moving with the population."
                ),
                section="convergence",
                key="run.drift",
                rank=25,
            )
    if cap_findings:
        # Instance names are data: escape them.  Idempotent by key, so a
        # re-report with no finding leaves the sentence out (regenerate,
        # never append -- outputs.md).
        items = [
            latex_escape(f["display"])
            + f" ({100 * f['frac']:.0f}\\% of draws within the top "
            f"{100 * f.get('top_frac', 0.05):.0f}\\% of its allowed range, "
            f"whose upper bound is {f['cap']:.4g}"
            + (" " + latex_escape(f["unit"]) if f.get("unit") else "")
            + ")"
            for f in cap_findings
        ]
        prose.add(
            "The posterior of "
            + join_names(items)
            + " piled against its upper bound, which is a modelling cap "
            "rather than a physical limit: the noise model asked for more "
            "freedom than the cap allows, so the residuals of the affected "
            "data should be inspected before that bound is loosened.",
            section="convergence",
            key="run.cap_alarm",
            rank=30,
        )
    if mode_report is not None and getattr(mode_report, "n_modes", 1) > 1:
        # The provenance is plain text (N_eff, >=): escape it for LaTeX
        # text mode, exactly as latex.py does for \tablecomments.
        from .outputs.texutils import latex_escape_prose

        provenance = latex_escape_prose(
            getattr(mode_report, "provenance", "see the table notes")
        )
        prose.add(
            f"The posterior is multimodal: {mode_report.n_modes} distinct "
            "modes were identified and are reported separately in the "
            f"parameter table. Mode weights: {provenance}.",
            section="modes",
            key="run.modes",
            rank=10,
        )


def _format_summary(idata, diag, system=None, exclude=()):
    """Build the *_summary.txt body: physical params only, worst Rhat first.

    Drops the ``*_raw`` unconstrained duplicates (rank-identical to their
    physical partners -- the confusing rows whose raw means blow up to ~1000
    on a degenerate direction) and sorts by r_hat descending so any
    convergence trouble sits at the top. A burn-in note and a loud NOT-
    CONVERGED banner (when applicable) are prepended so the file is honest
    about what was trimmed and whether thresholds were met.
    """
    post = idata.posterior
    var_names = [
        v
        for v in post.data_vars
        if not v.endswith("_raw") and v != "mode" and v not in exclude
    ]
    if not var_names:
        # Every saved trace carries the physical Deterministics beside the
        # raw draws; az.summary on an empty selection dies inside arviz with
        # an anonymous "'NoneType' object is not iterable".
        raise ValueError(
            f"_format_summary: the posterior holds no physical variables to "
            f"summarize (only {sorted(post.data_vars)}); a trace written by a "
            f"fit always carries the model's Deterministics"
        )
    df = az.summary(idata, var_names=var_names)
    if "r_hat" in df.columns:
        df = df.sort_values("r_hat", ascending=False)

    header = [
        f"# burn-in discarded: {diag['burnin']} draws "
        f"({100 * diag.get('burnin_frac', 0.0):.0f}% of {diag.get('n_draws', 0)}); "
        f"chains kept: {diag.get('n_chains_used')}",
    ]
    if not diag.get("good_reliable", True):
        header.append(
            "# NOTE: <3 chains reached the good-likelihood region; "
            "all chains kept (possible stuck-chain contamination)"
        )
    for hit in getattr(system, "_near_bound_hits", None) or []:
        what = (
            "median on the wall"
            if hit.get("trigger") == "median"
            else f"{hit.get('frac', 0.0):.0%} of draws on the wall"
        )
        kind = f"{hit['grid']} EXTENT" if hit.get("grid") else "bound"
        header.append(
            f"# BOUND: {hit['label']} against its {hit['side']} {kind} "
            f"[{hit['lower']:.4g}, {hit['upper']:.4g}] -- {what}; the "
            f"reported interval is cut off there, not measured"
        )
    for msg in getattr(system, "_posterior_warnings", None) or []:
        header.append(f"# WARNING: {msg}")
    drift = diag.get("drift")
    if drift is not None:
        flag = "" if drift["stationary"] else "WARNING: "
        header.append(f"# {flag}{convergence.format_drift(drift)}")
    if not diag.get("converged", False):
        header.append(
            f"# WARNING: convergence NOT reached -- max Rhat={diag['max_rhat']:.3f} "
            f"({diag.get('worst_rhat_var')}), min ESS={diag['min_ess']:.0f} "
            f"({diag.get('worst_ess_var')}); thresholds "
            f"Rhat<={diag.get('max_rhat_threshold')}, "
            f"ESS>={diag.get('min_ess_threshold')}"
        )
    # to_string(), not str(): str(df) elides middle columns ("...") at
    # narrow terminal widths, silently dropping ess_bulk/ess_tail/r_hat --
    # the columns downstream tooling (e.g. examples/DC2018's collector)
    # parses from this file.
    return "\n".join(header) + "\n" + df.to_string() + "\n"


def without_inactive(idata, inactive_masks):
    """``idata`` with every INACTIVE element left out of its posterior.

    ``inactive_masks`` is ``System.inactive_element_masks()`` -- the same
    ``Parameter.element_is_active`` answer the LaTeX table and the results
    CSV filter on -- so the consumers that enumerate the trace (the
    summary, the global and per-mode corners, the detailed trace plots)
    report exactly the elements the tables do.  An inactive element is a
    bookkeeping pin, so each one used to reach those as a "constant at 0"
    row and a no-density warning (review 2.11.26).

    A shallow copy: the posterior group is rebuilt from the surviving
    elements (a variable with none left is dropped), every other group is
    shared, and ``idata`` itself is untouched -- the mode pass, the
    distributed posterior and the restart file need the full vectors.
    Element coordinates are kept, so a surviving element keeps its index in
    every label.  Returns ``idata`` itself when nothing is inactive.
    """
    post = idata["posterior"]
    hit = [v for v in post.data_vars if v in inactive_masks]
    if not hit:
        return idata
    data = {}
    for v in post.data_vars:
        da = post[v]
        if v in inactive_masks:
            mask = inactive_masks[v]
            extra = [d for d in da.dims if d not in ("chain", "draw")]
            if len(extra) != 1 or da.sizes[extra[0]] != mask.size:
                raise ValueError(
                    f"without_inactive: {v} has element dims "
                    f"{[(d, da.sizes[d]) for d in extra]}, but its Parameter "
                    f"has {mask.size} elements; a Parameter's trace variable "
                    f"is (chain, draw, element)"
                )
            if not mask.any():
                continue
            da = da.isel({extra[0]: np.flatnonzero(mask)})
        data[v] = da
    view = idata.copy()
    view["posterior"] = xr.DataTree(xr.Dataset(data, attrs=dict(post.attrs)))
    return view


def make_corner(idata, filename, max_samples=1000, exclude=()):
    """Corner-plot every physical variable in a trace's posterior group.

    Takes no `model` (review 5.3.3b): it selects its variables by NAME off
    idata.posterior -- dropping the `_raw` companions, the interval-transform
    duplicates and the mode label -- so it never needed one, and the argument
    it used to accept made the call sites look like they were plotting from a
    model they were not.

    ``exclude`` names variables to leave out: run.py passes
    ``System.report_only_labels()`` (review 2.6.14), so the corner shows the
    variables it always did while the trace also carries every reported
    derived quantity.
    """
    all_vars = list(idata["posterior"].data_vars)
    physical_vars = [
        v
        for v in all_vars
        if "_raw" not in v
        and "_interval" not in v
        and v != "mode"
        and v not in exclude
    ]
    var_specs = [
        (v, _element_coord_labels(idata["posterior"][v]))
        for v in physical_vars
    ]
    samples, labels = collect_corner_samples(idata, var_specs)
    save_corner_plot(samples, labels, filename, max_samples=max_samples)


def _element_coord_labels(da):
    """``["v[i]", ...]`` from a vector variable's element COORDINATE, or
    None for a scalar.

    Positional labels (corner_utils' default) would renumber a vector that
    ``without_inactive`` thinned -- the surviving `orbit.gammadot[1]` of a
    planet-plus-trend fit would be drawn as `orbit.gammadot[0]`, the
    inactive one -- so the label is the element's own index, as the
    summary's and the trace plots' are.  Identical to the positional label
    for an unthinned vector.
    """
    extra = [d for d in da.dims if d not in ("chain", "draw")]
    if len(extra) != 1:
        return None
    dim = extra[0]
    if dim not in da.coords:
        return None
    return [f"{da.name}[{c}]" for c in da.coords[dim].values]


# Module-level globals for fork-based parallel lp evaluation.
# PyTensor compiled functions can't be pickled, so they're set here before
# forking; child processes inherit them via copy-on-write without IPC.
_LP_FN = None
_LP_POINT_MAP = None
_LP_DRAWS = None


def _write_trace_atomic(idata, trace_path):
    """Write ``idata`` to ``trace_path`` via a temp file + rename.

    A reader with the old file open, or a crash mid-write, never sees a
    partially written trace; an earlier trace at the path survives a failed
    write intact.
    """
    tmp = str(trace_path) + ".tmp"
    idata.to_netcdf(tmp)
    os.replace(tmp, str(trace_path))


def _save_sampled_trace(idata, trace_path, *, nthin, seed, stamp):
    """The SAMPLING -> SAVE window: write the draws, nothing that can fail.

    Review 2.14.12 (JDE ruling 2026-09-25): "everything between sampling and
    saving the trace shouldn't raise".  So this does only bookkeeping that
    cannot fail by construction -- storage thinning, two scalar attrs, the
    dict-to-JSON attr flattening netCDF needs, and the stamp built BEFORE
    sampling -- and writes the draws exactly as the sampler returned them:
    internal units, lp only where the sampler wrote it, stamped
    ``POSTERIOR_UNITS_UNFINISHED``.  Computing lp from the model and the
    user-unit conversion used to run here and could fail (a swallowed lp
    failure shipped a trace without lp; review 2.3.21); they are the first
    post-save stage now (``_finish_saved_trace``), where a raise costs
    nothing a `recompute_trace: false` rerun cannot redo.

    The write itself can still fail (a full disk).  Then the draws are
    pickled beside the trace as a last record and the ORIGINAL error
    propagates -- this never continues past an unsaved trace.

    Storage thinning happens ONCE per group.  The PTDE samplers thin their
    T=1 draws in memory (review 6.4.7) and mark the trace with
    ``posterior.attrs[NTHIN_IN_MEMORY_ATTR]``; for a marked trace only the
    groups the sampler did NOT thin (the hot-rung group) are thinned here,
    as they always were.  An unmarked trace -- NUTS, numpyro, blackjax,
    nutpie, demc -- is thinned here whole, as before.  run_fit hands the
    samplers the same nthin it hands this function.
    """
    if nthin > 1:
        if NTHIN_IN_MEMORY_ATTR in idata.posterior.attrs:
            for group in [
                g
                for g in idata.children
                if g not in IN_MEMORY_THINNED_GROUPS
                and "draw" in idata[g].dims
            ]:
                idata[group] = idata[group].sel(draw=slice(None, None, nthin))
        else:
            idata = idata.sel(draw=slice(None, None, nthin))
    # Record the storage thinning on the trace.  Consecutive stored draws
    # that are really nthin sampler steps apart make mode changes look more
    # independent than they are, so outputs.modes must be told rather than
    # left to assume 1 (see ModeReport.thin_factor / thin_known).
    idata.posterior.attrs["nthin"] = int(nthin)
    # The seed the run ACTUALLY used, whether the user named it or it was
    # drawn.  mkparam reads it back out for the restart file's header, so a
    # fit's exact state stays recoverable from its own output.
    idata.posterior.attrs["random_seed"] = int(seed)
    _sanitize_netcdf_attrs(idata)
    apply_metadata(idata, stamp)
    try:
        _write_trace_atomic(idata, trace_path)
    except BaseException:
        dump = str(trace_path) + ".unsaved.pkl"
        logger.critical(
            "COULD NOT WRITE THE TRACE to %s; pickling the draws to %s as a "
            "last record before re-raising",
            trace_path,
            dump,
            exc_info=True,
        )
        import pickle

        with open(dump, "wb") as fh:
            pickle.dump(idata, fh)
        raise
    return idata


def _finish_saved_trace(
    idata, model, system, trace_path, cores=None, eval_timeout=None
):
    """The post-save half of the save path; returns whether it ran.

    A trace stamped ``POSTERIOR_UNITS_UNFINISHED`` (a fresh one, or one
    whose run died here) gets lp computed from the model where the sampler
    wrote none, its posterior converted to user units, the units stamp set
    to ``POSTERIOR_UNITS``, and is rewritten.  Any other trace -- finished,
    or written before the unfinished stamp existed -- is left alone.  A
    failure RAISES: the draws are already on disk, and a `recompute_trace:
    false` rerun lands back here.
    """
    if idata.attrs.get(UNITS_ATTR) != POSTERIOR_UNITS_UNFINISHED:
        return False
    # Ensure lp is in sample_stats; computed and persisted once, so no later
    # reader (modes, mkparam, the plotters) has to recompute it.
    _ensure_lp(
        idata,
        model,
        cores=cores,
        trace_path=trace_path,
        eval_timeout=eval_timeout,
    )
    # Convert sampled variables to user-facing units before archiving, so
    # the trace file, trace plots, ArviZ summary and mkparam output all use
    # the units the user specified.
    _convert_posterior_to_user_units(idata, system.get_parameter_lookup())
    idata.attrs[UNITS_ATTR] = POSTERIOR_UNITS
    _write_trace_atomic(idata, trace_path)
    return True


def _load_trace(trace_path):
    """Read a saved trace fully into memory and release the file.

    ``az.from_netcdf`` hands back a LAZY DataTree that keeps its HDF5 handle
    open for the life of the process, and HDF5 refuses to open a file for
    writing while this process holds it read-only -- which is what the
    wrap-up's in-place stamp (trace_meta.stamp_trace_attr, after the
    hot-chain search) does to this very file.  Every consumer below reads
    the whole trace anyway, so load it and close the handle here, once.
    """
    idata = az.from_netcdf(trace_path)
    idata.load()
    idata.close()
    return idata


def _hot_search_from_trace(idata, modes_cfg):
    """The hot-chain search a REUSED trace already carries, or None.

    Returns ``(seed_ledger, hot_status)`` from trace_meta.HOT_SEARCH_ATTR
    when the trace was stamped with a completed search and the user did not
    ask for a fresh one (``modes: {rerun_hot_search: true}``); None means
    "search now" -- the stamp is absent (a fresh fit, a trace whose wrap-up
    never reached the search, or one written before the stamp existed).
    Only completed searches are ever stamped (_persist_hot_search), so a
    stamp carrying a FAILED state is not this code's output and raises.
    """
    if modes_cfg.get("rerun_hot_search", False):
        if HOT_SEARCH_ATTR in idata.attrs:
            logger.debug(
                "hot-chain suppressed-mode search: the trace carries a "
                "completed search, but modes: {rerun_hot_search: true} asks "
                "for a fresh one; searching again."
            )
        return None
    blob = idata.attrs.get(HOT_SEARCH_ATTR)
    if blob is None:
        return None
    seed_ledger, hot_status = hot_search_from_json(blob)
    if hot_status["state"] in (HOT_FAILED, HOT_NOT_SEARCHED):
        raise RuntimeError(
            f"the trace's {HOT_SEARCH_ATTR} stamp records a "
            f"'{hot_status['state']}' search; only completed searches are "
            "stamped, so this stamp was not written by exozippy"
        )
    n_hot = sum(1 for rec in (seed_ledger or []) if rec.source == "hot-chain")
    logger.info(
        "hot-chain suppressed-mode search: reusing the completed search "
        "stamped on the trace (state '%s', %d hot-chain record(s)) instead "
        "of clustering and polishing the hot draws again; set modes: "
        "{rerun_hot_search: true} to search afresh.",
        hot_status["state"],
        n_hot,
    )
    return seed_ledger, hot_status


def _persist_hot_search(trace_path, idata, seed_ledger, hot_status):
    """Stamp a COMPLETED hot-chain search on the trace, in place.

    A search that did not run (no hot draws) costs nothing to repeat, and a
    FAILED one must be repeated, so neither is stamped.  The in-memory
    ``idata.attrs`` gets the same stamp, so everything downstream in this
    process (mkparam reloads the file; the summary reads attrs) sees one
    trace.
    """
    if hot_status["state"] in (HOT_FAILED, HOT_NOT_SEARCHED):
        return
    blob = hot_search_to_json(seed_ledger, hot_status)
    stamp_trace_attr(trace_path, HOT_SEARCH_ATTR, blob)
    idata.attrs[HOT_SEARCH_ATTR] = blob
    logger.debug(
        "hot-chain suppressed-mode search stamped on %s (%s); a "
        "recompute_trace: false rerun reuses it.",
        trace_path,
        HOT_SEARCH_ATTR,
    )


def _seed_ledger_from_trace(idata, trace_path):
    """The seed ledger a REUSED trace's original run measured, or None.

    Stamped by the fresh save path (trace_meta.SEED_LEDGER_ATTR).  A trace
    written before the ledger was persisted carries no attr; its seeds were
    never recorded anywhere a rerun can read, so the report has none -- and
    says so here rather than letting "no rejected seeds" read as a finding.
    """
    blob = idata.attrs.get(SEED_LEDGER_ATTR)
    if blob is None:
        logger.warning(
            "%s carries no persisted seed ledger (it predates the ledger "
            "travelling with the trace), so this rerun cannot report which "
            "seeds the posterior rejected; a multi-seed fit's rejected-seed "
            "records are simply absent from these reports, NOT empty.",
            trace_path,
        )
        return None
    return ledger_from_json(blob)


def _lp_eval_range(lo, hi):
    """lp at flattened draws [lo, hi) (in a forked worker, or in-process).

    Reads the compiled logp, the trace->value-variable name map and the
    (chain*draw, ...) draw arrays from the module globals
    _compute_lp_from_model sets before samplers._common.map_draws forks.
    """
    return [
        float(
            _LP_FN(
                {
                    _LP_POINT_MAP[tname]: np.atleast_1d(_LP_DRAWS[tname][i])
                    for tname in _LP_DRAWS
                }
            )
        )
        for i in range(lo, hi)
    ]


def _ensure_lp(
    idata, model=None, cores=None, trace_path=None, eval_timeout=None
):
    """Make sure ``idata.sample_stats["lp"]`` exists; return whether it does.

    NUTS writes lp itself; the Metropolis/DE families and PTDE do not, so it
    is computed from the model and persisted -- once, right after sampling,
    so the saved trace carries it and no reader has to recompute it.  The
    fallback also serves old trace files written before that was done.

    One function for two call sites that had drifted, and the merge turned up
    that BOTH were broken for a trace carrying no ``sample_stats`` group at
    all -- just differently.  The save path checked
    ``hasattr(idata, "sample_stats")`` and then assigned into
    ``idata.sample_stats`` regardless, so the assignment raised; the plotting
    path guarded it with ``idata.add_groups(...)``, which is arviz 0.x API
    that no supported arviz has (``pyproject.toml`` floors it at 1.1.0, where
    ``InferenceData`` IS an ``xarray.DataTree``), so it raised too. Adding a
    group on a DataTree is ``idata["sample_stats"] = xr.Dataset()``.

    ``model=None`` means "report, do not compute": the plotting path can be
    handed a trace with no model, and there is nothing to fall back to.
    With a model, lp is either computed or the failure RAISES (review
    2.3.21): model and trace come from the same run, so a failure is a bug,
    and the old swallow shipped a trace without lp that mkparam then seeded
    from the last draw of chain 0.  It runs after the trace is saved
    (``_finish_saved_trace``), so the raise costs nothing.
    """
    ss = getattr(idata, "sample_stats", None)
    if ss is not None and "lp" in ss.data_vars:
        return True
    if model is None:
        return False

    logger.debug("lp is not in the trace -- computing it from the model")
    lp_vals, n_timed_out = _compute_lp_from_model(
        model,
        idata,
        cores=cores,
        trace_path=trace_path,
        eval_timeout=eval_timeout,
    )

    import xarray as xr

    if getattr(idata, "sample_stats", None) is None:
        idata["sample_stats"] = xr.Dataset()
    idata.sample_stats["lp"] = xr.DataArray(
        lp_vals,
        dims=["chain", "draw"],
        coords={
            "chain": idata.posterior.chain,
            "draw": idata.posterior.draw,
        },
    )
    # How many of those draws have NaN lp because their call outlasted
    # eval_timeout (review 2.6.44): on the trace, not only in the log.
    idata.sample_stats["lp"].attrs["n_eval_timeout"] = int(n_timed_out)
    return True


def _compute_lp_from_model(
    model, idata, cores=None, trace_path=None, eval_timeout=None
):
    """Compute log posterior at each draw by evaluating the compiled model logp.

    Used when the sampler (Metropolis) doesn't write lp to sample_stats.
    Chains are processed in parallel via fork so the PyTensor compiled function
    is inherited without pickling (numpy chain data is all that's sent over IPC).
    Returns an (n_chains, n_draws) float64 array.

    RAISES RuntimeError naming the trace and the cause on any failure
    (review 2.3.21): a free RV with no value variable, a trace holding none
    of the model's free RVs, or an evaluation error.  The model and trace
    come from one run, so each is a bookkeeping bug, never a state to
    report around.
    """
    where = trace_path if trace_path is not None else "the in-memory trace"
    try:
        n_chains = idata.posterior.sizes["chain"]
        n_draws = idata.posterior.sizes["draw"]

        with model:
            logp_fn = model.compile_logp(jacobian=False)

        # In EXOZIPPy's non-centered parameterization, the free RVs ARE the raw
        # unconstrained variables (e.g. "star.logmass_raw"). ArviZ stores them in
        # the posterior under the same name. Do NOT append another "_raw" here.
        point_map = {}  # trace var name → logp_fn input name
        for rv in model.free_RVs:
            vv = model.rvs_to_values.get(rv)
            if vv is None:
                raise RuntimeError(
                    f"free RV {rv.name!r} has no value variable in the model"
                )
            if rv.name in idata.posterior.data_vars:
                point_map[rv.name] = vv.name

        if not point_map:
            raise RuntimeError(
                f"none of the model's free RVs "
                f"{sorted(rv.name for rv in model.free_RVs)} is in the "
                f"trace's posterior"
            )

        logger.debug(
            f"Computing lp for {n_chains}x{n_draws} draws "
            f"({len(point_map)} unconstrained vars)"
        )

        # The draws, flattened to (chain*draw, ...), and the compiled logp
        # go in module globals the forked workers inherit -- nothing but two
        # integers per task crosses IPC, and logp_fn is never pickled.
        global _LP_FN, _LP_POINT_MAP, _LP_DRAWS
        _LP_FN = logp_fn
        _LP_POINT_MAP = point_map
        _LP_DRAWS = {
            tname: np.asarray(idata.posterior[tname].values).reshape(
                (n_chains * n_draws,) + idata.posterior[tname].values.shape[2:]
            )
            for tname in point_map
        }

        # RESPECT THE USER'S GRANT (review 2.3.9).  This read
        # mp.cpu_count() directly, which is the NODE's CPU count and not
        # what the job was given, so on a 128-CPU node with 78 chains it
        # forked 78 workers -- and it forks them AFTER the caller has loaded
        # the whole trace, so each worker inherits a multi-GB parent.  fork
        # is copy-on-write in principle, but CPython touches refcounts on
        # everything it reads, so the pages copy in practice.  Measured: it
        # destroyed the WRAP-UP of three completed multi-day runs at 771,
        # 613 and 705 GB (severed-v3/v5/v6, all exit 137, all after sampling
        # finished and the trace was written).  cores=None means AUTO, the
        # same convention as _common.default_cores everywhere else, which
        # create_pool (inside map_draws) applies.
        #
        # BELOW ONE TASK PER CHAIN, UNDER eval_timeout (review 2.6.44).  It
        # was one pool.map task per chain with no timeout: a hung call held
        # its chain, and so the trace's finish, forever, and with more
        # chains than cores the last round ran one chain per worker while
        # the rest idled.  map_draws cuts the draws into ranges sized to
        # the pool and writes off a call past eval_timeout.
        try:
            values, timed_out = map_draws(
                _lp_eval_range,
                n_chains * n_draws,
                cores=cores,
                eval_timeout=eval_timeout,
                label="lp from the model",
                log=logger,
            )
        finally:
            # Also 2.3.9: these kept the compiled logp alive for the whole
            # of wrap-up, which is the other half of the footprint the fork
            # above multiplies.
            _LP_FN = None
            _LP_POINT_MAP = None
            _LP_DRAWS = None

        # A draw whose call outlasted eval_timeout has NO lp: NaN, which
        # every lp consumer already reads as an invalid draw (the mode
        # pass's invalid-draw gate counts it).  Counted, logged, and
        # stamped on the trace -- never a silent hole.
        flat = np.array(
            [np.nan if v is None else v for v in values], dtype=float
        )
        lp_vals = flat.reshape(n_chains, n_draws)
        if timed_out:
            logger.warning(
                f"lp: {len(timed_out)} of {flat.size} draw(s) exceeded "
                f"eval_timeout={float(eval_timeout):g}s; their lp is NaN, "
                f"so the mode pass counts them as invalid draws "
                f"(sample_stats['lp'].attrs['n_eval_timeout'])."
            )
        for chain_idx in range(n_chains):
            chain_lp = lp_vals[chain_idx]
            seen = chain_lp[~np.isnan(chain_lp)]
            lo, hi = (seen.min(), seen.max()) if seen.size else (np.nan,) * 2
            logger.debug(f"  chain {chain_idx}: lp range [{lo:.1f}, {hi:.1f}]")

        return lp_vals, len(timed_out)

    except Exception as exc:
        raise RuntimeError(
            f"could not compute lp from the model for {where}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _chunk_by_rows(specs, rows_per_page):
    """Yield (chunk, n_rows) pairs sized so each page needs <= rows_per_page rows.

    ``specs`` is a list of (var_name, coords, n_rows) triples as produced by
    _split_degenerate_vars.  A spec carrying a non-None ``coords`` element
    selection gets a page to itself: ArviZ takes ONE coords mapping for the
    whole call, so two variables sharing a dimension name but needing
    different element subsets would silently cross-contaminate.
    """
    chunk, chunk_rows = [], 0
    for name, coords, r in specs:
        solo = coords is not None
        if chunk and (solo or chunk_rows + r > rows_per_page):
            yield chunk, chunk_rows
            chunk, chunk_rows = [], 0
        chunk.append((name, coords))
        chunk_rows += r
        if solo:
            yield chunk, chunk_rows
            chunk, chunk_rows = [], 0
    if chunk:
        yield chunk, chunk_rows


# arviz_stats builds its KDE on a fixed 512-interval grid spanning exactly
# [min, max] of the finite draws (bound_correction=True, so the grid is NOT
# widened by a bandwidth).  np.histogram then raises
#   ValueError: Too many bins for data range. Cannot create 512 finite-sized bins.
# whenever np.linspace(min, max, 513) cannot produce 513 strictly increasing
# float64 edges -- i.e. whenever the entire range spans fewer than ~512 ULPs.
# That kills the whole page, and with it the rest of the PDF and all of
# wrap-up, for one variable that did not move.
_KDE_GRID_LEN = 512


def _dist_degeneracy(values):
    """Why no density can be drawn for ``values``, or None if one can.

    Returns a short human-readable reason string.  Three shapes qualify, and
    all three are things a real fit produces:

    * no finite draws at all (a Deterministic whose physics went NaN);
    * exactly constant (an element pinned with ``sigma: 0`` inside an
      otherwise-sampled vector -- GP and robust-likelihood hyperparameters
      are full-length vectors with the non-opted-in files pinned, and such a
      vector IS tracked as a Deterministic, so its pinned elements reach the
      plot as constants);
    * finite but spanning fewer than _KDE_GRID_LEN float64 steps -- a chain
      that never moved except in the last few bits, which is what a
      gracefully stopped, unmixed run produces and what actually crashed CI.

    The third test is the exact condition numpy itself raises on, so it
    tracks the failure rather than approximating it, and it is asked through
    ``corner_utils.histogram_grid_degenerate`` -- the SAME predicate the corner
    plot uses to decide whether a parameter gets a column at all, only over
    corner's 20-bin grid instead of arviz's 512.  The two must agree, so there
    is one implementation.
    """
    arr = np.asarray(values, dtype=float)
    x = arr.ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return "no finite draws"
    lo, hi = float(x.min()), float(x.max())
    if lo == hi:
        return f"constant at {lo:.10g}"
    if histogram_grid_degenerate(lo, hi, _KDE_GRID_LEN + 1):
        return (
            f"range {hi - lo:.3g} around {lo:.10g} spans fewer than "
            f"{_KDE_GRID_LEN} float64 steps"
        )
    # The dist column draws one KDE PER CHAIN (plot_trace_dist overlays the
    # chains), so the pooled test above is not enough: one chain spanning a
    # nonzero range narrower than the grid -- a single near-stuck chain, or a
    # per-mode subset with a couple of draws in it -- makes numpy raise "Too
    # many bins for data range" even though the pooled range is fine (it took
    # down the ob09020 integration wrap-up, review 7.13.9).  An EXACTLY
    # constant chain is not tested here: arviz handles that one itself (with a
    # warning) and draws the remaining chains, as it always has.
    if arr.ndim >= 2:
        for c, chain in enumerate(arr.reshape(arr.shape[0], -1)):
            cx = chain[np.isfinite(chain)]
            if cx.size == 0:
                continue
            clo, chi = float(cx.min()), float(cx.max())
            if clo != chi and histogram_grid_degenerate(
                clo, chi, _KDE_GRID_LEN + 1
            ):
                return (
                    f"chain {c} spans {chi - clo:.3g} around {clo:.10g}, "
                    f"fewer than {_KDE_GRID_LEN} float64 steps"
                )
    return None


class _DegenerateRow:
    """One (variable, element) row whose density cannot be drawn."""

    __slots__ = ("label", "reason", "values")

    def __init__(self, label, reason, values):
        self.label = label
        self.reason = reason
        self.values = values


def _element_rows(dataset, var):
    """Yield (selection, label, values) for every plotted row of ``var``.

    One row per element, matching _render_trace_page's compact=False layout
    (the row count that used to come from a separate _n_trace_rows helper is
    just len(list(_element_rows(...))) now).  ``selection`` is the label
    mapping that isolates the element -- ``{}`` for a scalar variable, and
    None when a dimension carries no coordinates and so cannot be
    label-selected at all; ``values`` is the element's (chain, draw) array.
    """
    da = dataset[var]
    extra = [d for d in da.dims if d not in ("chain", "draw")]
    if not extra:
        yield {}, var, np.asarray(da.values)
        return
    labelled = all(d in da.coords for d in extra)
    for combo in itertools.product(*(range(da.sizes[d]) for d in extra)):
        pos = dict(zip(extra, combo))
        # .isel, not .sel: a dimension without coordinates cannot be
        # label-selected, and only a label-selectable one can be handed back
        # to ArviZ as a ``coords`` mapping (see _split_degenerate_vars).
        vals = np.asarray(da.isel(pos).values)
        if labelled:
            sel = {
                d: np.asarray(da.coords[d].values)[i] for d, i in pos.items()
            }
        else:
            sel = None
        shown = sel if sel is not None else pos
        label = f"{var}[{', '.join(str(shown[d]) for d in extra)}]"
        yield sel, label, vals


def _split_degenerate_vars(idata, var_names, group="posterior"):
    """Split plot rows into ArviZ-renderable ones and density-less ones.

    Returns ``(specs, degenerate)``:

    * ``specs`` -- list of (var_name, coords, n_rows) for _chunk_by_rows.
      ``coords`` is None when the whole variable renders normally (so a fit
      with no degenerate element takes byte-identical code to before), and a
      {dim: [kept values]} mapping when only some elements of a vector do.
    * ``degenerate`` -- list of _DegenerateRow, rendered on their own pages.

    Each degenerate row is logged as a warning naming the variable element
    and the reason: a missing density is reported, never swallowed.
    """
    dataset = idata[group]
    specs, degenerate = [], []
    for v in var_names:
        if v not in dataset.data_vars:
            # Unknown name: pass it straight through so ArviZ raises the same
            # error it always did rather than having it silently disappear.
            specs.append((v, None, 1))
            continue
        rows = list(_element_rows(dataset, v))
        bad = [
            i
            for i, (_, _, vals) in enumerate(rows)
            if _dist_degeneracy(vals) is not None
        ]
        if not bad:
            specs.append((v, None, len(rows)))
            continue
        for i in bad:
            _, label, vals = rows[i]
            reason = _dist_degeneracy(vals)
            logger.debug(
                f"trace plot: no density for {label} ({reason}); its trace "
                "panel is still drawn"
            )
            degenerate.append(_DegenerateRow(label, reason, vals))
        good = [i for i in range(len(rows)) if i not in set(bad)]
        if not good:
            continue
        extra = [d for d in dataset[v].dims if d not in ("chain", "draw")]
        if len(extra) == 1 and rows[good[0]][0] is not None:
            dim = extra[0]
            kept = [rows[i][0][dim] for i in good]
            specs.append((v, {dim: kept}, len(kept)))
        else:
            # >= 2 element dimensions (a coords mapping would select the
            # CROSS PRODUCT of the per-dimension survivors, which can readmit
            # a degenerate element) or an unlabelled dimension ArviZ cannot be
            # given a coords mapping for.  No EXOZIPPy Parameter is shaped
            # either way (Parameter vectors are 1-D and ArviZ always names
            # their dimension), so rather than risk a re-crash the surviving
            # elements go on the annotated pages too, saying so.
            for i in good:
                _, label, vals = rows[i]
                degenerate.append(
                    _DegenerateRow(
                        label,
                        f"density omitted: other elements of {v} are "
                        "degenerate and this variable's element layout "
                        "cannot be split",
                        vals,
                    )
                )
    return specs, degenerate


def _render_degenerate_page(idata, rows, title, group="posterior"):
    """One page of rows whose density cannot be drawn.

    Same two-column geometry as _render_trace_page (dist column then trace
    column, one row per element), so the page reads continuously with the
    ArviZ ones and _shade_trace_axes_by_mode's even/odd axis convention still
    holds.  The trace panel is drawn for real -- a flat chain is exactly what
    the reader needs to see -- and the dist panel carries the reason and the
    value instead of a density.

    Annotating beats the alternatives: a skipped panel looks like a plotting
    bug, and a single-bin histogram looks like a real (if uninformative)
    density while conveying neither the value nor why it is the only bin.
    """
    dataset = idata[group]
    draw_coord = np.asarray(dataset["draw"].values)
    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(12, 3 * n), squeeze=False)
    for r, row in enumerate(rows):
        ax_dist, ax_trace = axes[r]
        ax_dist.set_title(row.label)
        ax_dist.text(
            0.5,
            0.5,
            f"no density\n{row.reason}",
            ha="center",
            va="center",
            transform=ax_dist.transAxes,
            fontsize=9,
            color="0.25",
        )
        ax_dist.set_xticks([])
        ax_dist.set_yticks([])

        vals = np.atleast_2d(np.asarray(row.values, dtype=float))
        finite = np.isfinite(vals)
        if finite.any():
            for c in range(vals.shape[0]):
                ax_trace.plot(draw_coord, vals[c], lw=0.8)
        else:
            ax_trace.text(
                0.5,
                0.5,
                "no finite draws",
                ha="center",
                va="center",
                transform=ax_trace.transAxes,
                fontsize=9,
                color="0.25",
            )
        ax_trace.set_xlabel("Draw")
        ax_trace.set_ylabel(row.label)
    fig.suptitle(title, fontsize=14)
    _shade_trace_axes_by_mode(fig, idata)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig


def save_multipage_trace(
    idata,
    var_names,
    filename,
    rows_per_page=4,
    draws_per_chain=100,
    model=None,
):
    n_draws = idata.posterior.draw.size

    # Thin to cap matplotlib memory and render time.  The target is per-CHAIN.
    # Deriving thin_factor from the TOTAL sample count (n_chains * n_draws) but
    # applying it to the draw axis alone left every chain with only
    # max_samples/n_chains points -- ~28 for a 70-chain run, no matter how long
    # it actually sampled.  That is too few to read anything off the trace
    # column, and it silently pushed arviz's kind="auto" under its
    # 100-draws-per-chain threshold, so the dist column rendered ECDFs (which
    # saturate at 1.0 and look like the posterior is clipped) instead of
    # densities.
    #
    # isel on the InferenceData -- not az.from_dict, which expects dicts of
    # arrays rather than Datasets -- thins every group carrying a draw dim and
    # preserves the original `draw` coordinate, so the trace x axis stays in
    # true, unthinned draw numbers.
    if n_draws > draws_per_chain:
        thin_factor = max(1, n_draws // draws_per_chain)
        idata = idata.isel(draw=slice(None, None, thin_factor))

    # lp is in sample_stats for NUTS traces and for every trace saved after
    # the fix that computes and persists it right after pm.sample().  Fall
    # back to computing it for old trace files; a trace with no model to
    # fall back to simply gets no lp page.
    if _ensure_lp(idata, model):
        lp_idata, lp_var = idata, "lp"
    else:
        lp_idata, lp_var = None, None

    with PdfPages(filename) as pdf:
        # lp gets its own first page when available — mixing two different
        # datasets (sample_stats + posterior) in a pre-allocated axes grid
        # caused ArviZ 0.19 to silently ignore the passed axes and render
        # into its own floating figure, leaving our fig blank.  Let ArviZ
        # own the figure and retrieve it from the returned axes instead.
        if lp_var and lp_idata is not None:
            for fig in _trace_page_figures(
                lp_idata,
                [lp_var],
                rows_per_page=1,
                group="sample_stats",
                title_fn=lambda _i: "Trace Plots: log-posterior (lp)",
            ):
                pdf.savefig(fig)
                plt.close(fig)
                gc.collect()

        for fig in _trace_page_figures(
            idata,
            var_names,
            rows_per_page=rows_per_page,
            group="posterior",
            title_fn=lambda i: f"Trace Plots: Page {i}",
        ):
            pdf.savefig(fig)
            plt.close(fig)
            gc.collect()


def _trace_page_figures(idata, var_names, rows_per_page, group, title_fn):
    """Yield one figure per page, ArviZ pages first then annotated ones.

    Variables (or single vector elements) whose draws admit no density are
    routed to _render_degenerate_page instead of being handed to ArviZ, whose
    KDE grid is what raises on them.  With no such element the split is the
    identity and the ArviZ call is exactly the one made before this existed.
    """
    specs, degenerate = _split_degenerate_vars(idata, var_names, group=group)

    page_num = 0
    for chunk, n_rows in _chunk_by_rows(specs, rows_per_page):
        page_num += 1
        names = [name for name, _ in chunk]
        coords = next((c for _, c in chunk if c is not None), None)
        yield _render_trace_page(
            idata,
            names,
            n_rows,
            title=title_fn(page_num),
            group=group,
            coords=coords,
        )

    for start in range(0, len(degenerate), max(1, rows_per_page)):
        page_num += 1
        rows = degenerate[start : start + max(1, rows_per_page)]
        yield _render_degenerate_page(
            idata,
            rows,
            title=f"{title_fn(page_num)} (no density)",
            group=group,
        )


def _render_trace_page(
    idata, var_names, n_rows, title, group="posterior", coords=None
):
    """One trace-plot page: dist column + trace column, one row per element.

    plot_trace_dist (not plot_trace) is the ArviZ 1.0 equivalent of the old
    dist + trace two-column layout; plain plot_trace now renders only the
    trace lines.  compact=False keeps one row per vector element, matching
    the rows_per_page pagination math.

    kind is pinned to "kde" rather than left to default.  The default is
    rcParams["plot.density_kind"] = "auto", which silently switches to an ECDF
    whenever a chain carries fewer than 100 draws -- the dist column then plots
    a cumulative curve that plateaus at 1.0, which reads as a posterior clipped
    at its maximum.  A density is always what this column is meant to show.

    ``coords`` restricts which elements of a vector variable are drawn; it is
    set only when some of that vector's elements have no density (see
    _split_degenerate_vars) and is None for every ordinary page.
    """
    pc = az.plot_trace_dist(
        idata,
        var_names=var_names,
        group=group,
        coords=coords,
        compact=False,
        kind="kde",
        figure_kwargs={"figsize": (12, 3 * n_rows)},
    )
    fig = pc.viz["figure"].item()
    fig.suptitle(title, fontsize=14)
    _shade_trace_axes_by_mode(fig, idata)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig


# Qualitative colormap for per-draw mode markers; wraps at 10 modes (a
# sensible ceiling given identify_modes' max_modes default of 8).
_MODE_CMAP = plt.get_cmap("tab10")
_MODE_INVALID_COLOR = (0.6, 0.6, 0.6, 0.9)


def _shade_trace_axes_by_mode(fig, idata):
    """Overlay per-draw markers colored by mode label on each trace axis.

    Makes mode-hopping (or its absence) visible directly in the chain trace
    plot: draws from the same chain keep their line but gain a dot colored
    by posterior['mode'] at that draw (gray for invalid/unassigned draws).
    No-op when idata has no 'mode' variable (older trace files, or mode
    identification failed/found only one mode) so unimodal runs render
    exactly as before this feature was added.

    Relies on _render_trace_page's fixed layout: compact=False with a dist
    column then a trace column, one row per variable element, so trace axes
    are every other axis (odd index) in fig.axes, and each trace axis's
    per-chain Line2D objects are in chain order (arviz's default behavior).
    """
    if not hasattr(idata, "posterior") or "mode" not in idata.posterior:
        return
    mode_vals = np.asarray(idata.posterior["mode"].values)  # (chain, draw)
    if mode_vals.size == 0 or mode_vals.max() < 1:
        return  # unimodal (single label 0) or nothing valid: nothing to show
    n_chain = mode_vals.shape[0]
    # x values are true (unthinned) draw numbers taken from the preserved
    # `draw` coordinate, so they index mode_vals only after being mapped back
    # to positions along the thinned axis.
    draw_coord = np.asarray(idata.posterior["draw"].values)

    for i, ax in enumerate(fig.axes):
        if i % 2 == 0:
            continue  # dist column; only shade the trace column
        for c, line in enumerate(list(ax.lines)):
            if c >= n_chain:
                break
            xd = np.asarray(line.get_xdata())
            yd = np.asarray(line.get_ydata())
            if xd.size == 0:
                continue
            idx = np.searchsorted(draw_coord, xd)
            idx = np.clip(idx, 0, mode_vals.shape[1] - 1)
            labels = mode_vals[c, idx]
            colors = [
                _MODE_CMAP(int(l) % 10) if l >= 0 else _MODE_INVALID_COLOR
                for l in labels
            ]
            ax.scatter(xd, yd, c=colors, s=8, zorder=5, linewidths=0)


def _sanitize_netcdf_attrs(idata):
    """Flatten dict-valued attrs to JSON strings so xarray can serialize to netCDF.

    nutpie stores rich metadata (dicts) in sample_stats attrs; netCDF only allows
    scalars/strings/arrays.
    """
    import json

    for group in idata.children:
        ds = getattr(idata, group, None)
        if ds is None or not hasattr(ds, "attrs"):
            continue
        for k, v in list(ds.attrs.items()):
            if isinstance(v, dict):
                # default=str: this runs between the sampler and the save
                # (_save_sampled_trace), where nothing may raise, and a
                # sampler's metadata dict may hold a value json cannot encode.
                ds.attrs[k] = json.dumps(v, default=str)


def fold_degeneracies(system, model, idata):
    """Collapse the declared label degeneracies of a user-unit posterior,
    in place (``System.fold_degenerate_draws``), keeping it in user units.

    The wrap-up's fold, shared with ``exozippy-summary``: the fold is not
    written to the trace on disk, so a reader that rebuilds the reported
    posterior from that trace must apply it too, and the same way.
    """
    refolded = system.fold_degenerate_draws(idata, model)
    if refolded:
        # The regenerated deterministics come back in INTERNAL units --
        # PyMC recomputes them from the model graph, which knows nothing
        # about the conversion already applied to the rest of the
        # posterior -- so put just those back in the user's units.
        _convert_posterior_to_user_units(
            idata, system.get_parameter_lookup(), only=refolded
        )


def _convert_posterior_to_user_units(idata, param_lookup, only=None):
    """Convert idata.posterior in-place from internal math units to user units.

    Each non-raw variable in the posterior whose Parameter has a non-trivial
    unit conversion is multiplied by the internal→user factor.  This is called
    once after sampling so that the saved trace, trace plots, ArviZ summary,
    and mkparam output are all in user-facing units (e.g. jupiterMass, m/s).

    This and ``get_draws`` below are the deliberate exceptions to "convert
    through Parameter.to_internal / from_internal": the operand is a
    (chain, draw, element) DataArray, so the factor has to broadcast against
    the TRAILING axis and the owner's element-count check -- which sees the
    total size -- would reject it.  The direction is the only thing that
    matters here, and it is stated: internal -> user multiplies, and
    get_draws (user trace -> internal for the physics) divides.

    `only` restricts the pass to a subset, which the degeneracy fold
    (review 1.8.3) needs: it runs AFTER this conversion and regenerates
    some deterministics from PyMC, so those few come back in internal
    units and have to be converted again -- while re-converting the whole
    posterior would multiply everything else a second time.
    """
    names = list(idata.posterior.data_vars) if only is None else list(only)
    for var_name in names:
        if var_name.endswith("_raw") or var_name not in param_lookup:
            continue
        factor = np.squeeze(
            np.asarray(
                param_lookup[var_name]._get_conversion_factors(), dtype=float
            )
        )
        if np.all(factor == 1.0):
            continue
        idata.posterior[var_name] = idata.posterior[var_name] * factor


def _plot_points(system, idata, idata_ref, mode=None, exclude=()):
    """The points a posterior plot is drawn at: the REFERENCE point first,
    then ``get_draws``' random spaghetti draws.

    Every plotter treats ``points[0]`` as the reference -- the phased
    panels fold the data on its period and conjunction and label the axis
    with them, the per-observation "isolated" data subtract its other
    signals, and the modeling draft takes its model-bearing figures from it
    (plotrender.render_spec_groups, dopptom, the mulens zooms).  It used to
    be simply the first of the random draws, so a phased RV panel was folded
    on whatever period one random draw had -- examples/gaia4's joint fit was
    labelled P = 574.38 d against a posterior median of 575.8 +/- 1.3, and
    an RV-only fit with a period prior 578.6 +/- 3.5 was folded at 568.87,
    2.8 sigma out -- and the fold changed from one rendering to the next.
    The reference is now ``summary_plot.median_draw_point``: the valid joint
    draw nearest the posterior median in the sampled coordinates, the same
    point the one-page summary figure is drawn at (outputs.md, "The point is
    the median draw of the REPORTED posterior").  ``idata_ref`` is the trace
    the median is taken over -- the full posterior, or one mode's -- and
    ``mode`` restricts the spaghetti draws to that mode.
    """
    from .outputs.summary_plot import median_draw_point

    reference = median_draw_point(system, idata_ref)[0]
    return [reference] + get_draws(
        idata,
        param_lookup=system.get_parameter_lookup(),
        mode=mode,
        exclude=exclude,
    )


def get_draws(idata, n_draws=50, param_lookup=None, mode=None, exclude=()):
    """
    Extracts a random subset of draws from the posterior for plotting.

    The trace is stored in user units.  Component physics functions expect
    internal units, so each variable is divided by its conversion factor
    before being returned when ``param_lookup`` is provided.

    ``mode``: if given, restrict to draws whose ``posterior['mode']`` label
    equals this integer (used by the per-mode output loop in run_fit to
    build a mode-specific draw set). If omitted (default), every valid draw
    (mode >= 0) is eligible, matching the combined-posterior behavior.

    THE DRAW IS UNSEEDED, BY DESIGN -- do not "helpfully" pin a seed here
    (review 2.14.4a).  These are the posterior-spaghetti curves overlaid on
    the model plots, and the point of overlaying 50 of them is to SHOW the
    posterior's spread; re-rendering the same trace and getting a different
    50 is a correct picture of the same distribution, and a fixed subset
    would quietly become "the" 50 curves the reader believes are special.
    Nothing downstream is compared between runs, and no reported number comes
    from this selection.  Contrast ``corner_utils.save_corner_plot``, whose
    thinning IS seeded (``constants.CORNER_THIN_SEED``) because a corner plot
    is a figure that goes in a paper and must redraw identically, and
    ``sampler: {seed:}``, which fixes the chains themselves.

    ``exclude`` names posterior variables to leave out of each point: run.py
    passes ``System.report_only_labels()`` (review 2.6.14), so the plotting
    points carry exactly the keys they did before those nodes existed.
    """
    # 1. Flatten chains/draws into a single 'sample' dimension
    post = az.extract(idata, combined=True, keep_dataset=True)

    # Never plot draws flagged invalid by mode identification (mode == -1:
    # runaway/stuck-chain draws with broken lp). With an explicit `mode`,
    # restrict to exactly that mode's draws instead.
    if "mode" in post:
        labels = np.asarray(post["mode"].values, dtype=int)
        keep = (labels == mode) if mode is not None else (labels >= 0)
        post = post.isel(sample=keep)
    elif mode is not None:
        raise ValueError(
            "get_draws: mode=%r requested but idata has no "
            "posterior['mode'] variable (identify_modes was "
            "not run or failed)" % (mode,)
        )

    total_available = post.sample.size
    n_to_extract = min(n_draws, total_available)

    # 2. Pick random indices
    indices = np.random.choice(
        total_available, size=n_to_extract, replace=False
    )

    draw_list = []
    for idx in indices:
        point = {}
        for var in post.data_vars:
            if var == "mode" or var in exclude:
                continue
            val = post[var].isel(sample=idx).values
            if (
                param_lookup is not None
                and var in param_lookup
                and not var.endswith("_raw")
            ):
                factor = np.squeeze(
                    np.asarray(
                        param_lookup[var]._get_conversion_factors(),
                        dtype=float,
                    )
                )
                val = val / factor
            point[var] = val
        draw_list.append(point)

    return draw_list


def _idata_for_mode(idata, mode_k):
    """Build a synthetic single-chain InferenceData holding only mode_k's draws.

    ``make_corner`` (and anything else that reads idata.posterior directly,
    as opposed to Parameter.posterior) needs a real InferenceData with
    (chain, draw) dims to stack over; the mode label lives at the (chain,
    draw) granularity of the original trace, so the cheapest way to hand it
    a mode-restricted view is to flatten the selected draws into one
    synthetic chain (chain identity doesn't matter for a corner plot).
    """
    post = az.extract(idata, combined=True, keep_dataset=True)
    labels = np.asarray(post["mode"].values, dtype=int)
    sub = post.isel(sample=(labels == mode_k))

    data = {}
    for var in sub.data_vars:
        if var == "mode":
            continue
        arr = np.asarray(sub[var].values)  # dims: (*extra, sample)
        arr = np.moveaxis(arr, -1, 0)  # -> (sample, *extra)
        data[var] = arr[np.newaxis, ...]  # -> (1, sample, *extra)
    return az.from_dict({"posterior": data})


def _emit_per_mode_outputs(system, idata, mode_report, prefix):
    """Re-emit the combined-posterior corner + component plots once per mode.

    Interim (P7) multimodal reporting: loop the existing single-posterior
    plot calls once per detected mode instead of building a new stratified
    figure. Only called when mode_report.n_modes > 1 (see the guard at the
    call site in run_fit); per-mode LaTeX columns and CSV rows already exist
    via build_latex_output/build_csv_output's mode_report kwarg and are not
    duplicated here.

    Model plots (comp.plot) can be expensive (e.g. VBM microlensing
    evaluations), so each mode's wall-clock cost is logged -- a slow
    per-mode loop should be visible in logs, not silent.
    """
    prefix = str(prefix)
    report_only = set(system.report_only_labels())
    inactive = system.inactive_element_masks()
    for k, m in enumerate(mode_report.modes):
        suffix = mode_suffix(k)
        t0 = time.time()

        idata_k = _idata_for_mode(idata, k)
        make_corner(
            without_inactive(idata_k, inactive),
            f"{prefix}_corner_{suffix}.png",
            exclude=report_only,
        )

        # Same draw-count knob as the combined-posterior plots (get_draws'
        # n_draws default) -- no extra stratification needed here since each
        # mode draws from its own full, already-labeled set of samples.
        draws_k = _plot_points(
            system, idata, idata_k, mode=k, exclude=report_only
        )
        for comp in system.active_components.values():
            comp.plot(
                system, draws_k, filename_prefix=f"{prefix}_mcmc_{suffix}"
            )

        logger.info(
            f"Per-mode outputs for {suffix} (weight={m.weight:.3f}, "
            f"n_draws={m.n_draws}) written in {time.time() - t0:.1f}s"
        )
