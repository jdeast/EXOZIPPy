"""
Shared, zero-statistical-risk scaffolding for the PTDE samplers.

exozippy.samplers.ptde (synchronous) and exozippy.samplers.ptde_async
(asynchronous) are two dispatch loops over the same non-sampling machinery:
worker-pool plumbing, compiled raw -> physical conversion, start-population
generation, signal handling, posterior assembly, and diagnostics. That
machinery lives here exactly once so the two samplers cannot drift apart
again (they did -- fixed in #71: the sync
sampler grew the lp-plausibility guard while async had neither the parameter
nor the check, and log_interval silently meant different things in the two).

The sampling LOOPS stay separate by design: this module must never grow
accept/reject, temperature-swap, or adaptation logic. Anything statistical
belongs in the sampler that owns it.

Helpers that log take the calling sampler's ``log`` (a logging.Logger) so
messages appear under "exozippy.samplers.ptde" / "...ptde_async" -- the
logger names tests and users filter on.
"""

import ctypes
import gc
import logging
import multiprocessing as mp
import os
import signal
import sys
import threading
import time

import arviz as az
import numpy as np
import pytensor
import pytensor.tensor as pt
from pytensor.graph.replace import vectorize_graph

from exozippy.samplers import convergence, ladder

# Force single-threaded BLAS/OMP in every forked worker.  Without this,
# numpy (OpenBLAS/MKL) and C extensions (VBBinaryLensing) each spawn their
# own thread pool, producing n_workers x n_blas_threads threads on a fixed
# number of physical cores and causing catastrophic scheduler thrash -- and,
# separately, each with a memory arena sized to the (over-subscribed) thread
# count, which is what actually blows up h_vmem once forked N-ways.
# exozippy/__init__.py already sets these before numpy/pytensor/pymc/arviz/
# jax are imported at all -- the only point where it's effective, since a
# native thread pool can't be shrunk after the fact by setting os.environ
# once numpy et al. are already loaded (import exozippy always runs
# __init__.py first, before this module). This block is redundant there;
# kept as a guard for any environment that imports the samplers without
# ever importing the exozippy package proper.
for _tvar in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_tvar, "1")

# Below the thread-var block on purpose: that block has to run before any
# import that spins up a native thread pool, and isort treats a statement as
# a wall, so an import moved above it would be silently hoisted past it.
from exozippy.constants import CORE_FRACTION
from exozippy.logger import ProgressCadence

logger = logging.getLogger(__name__)

# Shared with outputs.modes.identify_modes: |lp| above this is numerically
# broken, not a real posterior mode (no realistic dataset's logp reaches
# 1e12). Imported (not duplicated) so the two ceilings can't drift apart.
from exozippy.outputs.modes import DEFAULT_LP_ABS_MAX  # noqa: E402

# The chain-initialization probe lives in exozippy.whitening (it is also the
# engine behind the data-driven whitening rescale done at model setup); PTDE
# re-probes the already-whitened model, where every scale is ~1, so the
# default (narrow) dynamic range is the right one here.
from exozippy.whitening import probe_scales as _probe_scales  # noqa: E402

# ---------------------------------------------------------------------------
# Worker-side logp evaluation (fork-inherited globals)
# ---------------------------------------------------------------------------

# Module-level logp function: set in the parent process (set_worker_globals)
# before the Pool is forked.  Fork children inherit the compiled PyTensor
# function via copy-on-write without pickling.  Proposals (dicts of numpy
# arrays) are the only IPC payload.
_PTDE_LOGP_FN = None

# Diagnostic flag (see collect_rung_timing in ptde_sample, which carries
# the rationale): set in the parent before forking, like
# _PTDE_LOGP_FN, so workers inherit it via copy-on-write. When True,
# _eval_logp times its own call and returns (lp, elapsed_seconds) instead of
# a bare float, so the parent can attribute wall time to a rung.
_PTDE_COLLECT_TIMING = False


def set_worker_globals(logp_fn, collect_timing=False):
    """Install the compiled logp function (and the timing flag) in this
    module's namespace BEFORE the worker pool is forked, so children inherit
    both via copy-on-write. Both samplers must call this instead of writing
    the globals directly -- _eval_logp's __globals__ point here."""
    global _PTDE_LOGP_FN, _PTDE_COLLECT_TIMING
    _PTDE_LOGP_FN = logp_fn
    _PTDE_COLLECT_TIMING = collect_timing
    reset_logp_reports()


class PositionalLogp:
    """A dict-in logp that calls the compiled function BY POSITION.

    ``model.compile_logp()`` returns a pymc ``PointFunc``, whose ``__call__``
    is ``self.f(**point)``: pytensor then looks every name up, and -- with
    ``trust_input`` off, its default -- runs each value through the input's
    ``filter`` (a dtype/shape check and possible copy).  That is a per-INPUT
    cost on a call whose useful work may be microseconds, and PTDE makes one
    such call per proposal, n_temps x n_chains of them per step.  Measured
    per call on a 27-element model, evaluated 20k times (review 6.4.3):

        raw vars   PointFunc(dict)   this wrapper    saved
             3          7.5 us          3.1 us       2.4x
            10         18.8 us          6.2 us       3.0x
            20         35.7 us         10.1 us       3.5x
            27         45.9 us         13.0 us       3.5x

    i.e. ~1.4 us per raw variable, against ~0.4 us here.  On the 20-variable,
    432-proposal step that a DC2018-class fit runs, that is ~11 ms of worker
    CPU per step.

    THE COERCION IS NOT OPTIONAL, and dropping it is how this turns into a
    crash or worse.  ``trust_input`` disables filtering entirely, and the
    values PTDE hands over are NOT always what the filter would have made
    them: ``de_proposal`` computes ``pop[i][k] + gamma*(...)``, and for a
    0-d parameter numpy returns a np.float64 SCALAR rather than a 0-d array.
    Passed straight through, that raises inside the numba backend
    (reproduced: "Vectorized inputs must be arrays") -- and an unfiltered
    wrong dtype is worse, since it is read as raw memory.  So each value goes
    through ``np.asarray(v, dtype)`` here, which is exactly the conversion
    the filter would have done and costs ~0.1 us.

    Falls back to the wrapped callable unchanged if the function cannot be
    introspected (a plain callable in a test, a future pymc that renames the
    attributes) -- this is an optimization, and losing it must never mean
    losing the fit.  The wrapped function is one the SAMPLER compiled, so
    setting trust_input on it cannot surprise another holder.
    """

    def __init__(self, logp_fn):
        self.logp_fn = logp_fn
        self.spec = None
        f = getattr(logp_fn, "f", None)
        try:
            inputs = [i for i in f.maker.inputs if not i.implicit]
            spec = [(i.variable.name, i.variable.type.dtype) for i in inputs]
            if any(name is None for name, _ in spec):
                raise AttributeError("unnamed compiled-logp input")
        except (AttributeError, TypeError):
            logger.debug(
                "PositionalLogp: cannot introspect %r; keeping the dict "
                "call path",
                type(logp_fn),
            )
            return
        f.trust_input = True
        self.f = f
        self.spec = spec

    def __call__(self, point):
        if self.spec is None:
            return self.logp_fn(point)
        return self.f(
            *[np.asarray(point[name], dtype=dt) for name, dt in self.spec]
        )


# Exception types _eval_logp has already reported, so a failing region does
# not emit one log line per proposal.  Per worker process, by construction.
_LOGP_EXC_SEEN = set()

# Whether this worker has already reported a NaN logp (review 2.4.23).  A
# one-element list so the reset below can clear it without a `global`.
_LOGP_NAN_SEEN = [False]


def reset_logp_reports():
    """Forget which logp failures this process has already reported.

    Called by set_worker_globals, i.e. in the PARENT before each pool is
    forked, so every run's workers start with a clean slate and report their
    own first failure.  Without it a serial run (the parent IS the worker)
    or a second sampler in the same process would inherit the previous run's
    "already said that" state and stay silent about its own failures.
    """
    _LOGP_EXC_SEEN.clear()
    _LOGP_NAN_SEEN[0] = False


def format_raw_proposal(proposal):
    """Short RAW-space rendering of a proposal dict, for a failure log line.

    RAW values: a worker has no raw_to_phys map (that lives on the parent,
    which is what describe_proposal needs), and a diagnostic that cannot be
    produced is worth less than one in the wrong coordinates.
    """
    try:
        return ", ".join(
            f"{k}={np.asarray(v).ravel()[:4]}"
            for k, v in sorted(proposal.items())
        )
    except Exception:  # pragma: no cover - diagnostics must not raise
        return "<unprintable proposal>"


def _report_logp_exception(exc, proposal):
    """Log the first occurrence of each logp exception type in this worker.

    The -inf below is kept -- a failed evaluation has to return SOMETHING and
    the samplers are built around it -- but -inf is not "absent": both
    Metropolis tests read it as ZERO POSTERIOR DENSITY, so a region that
    merely raises is excluded from the posterior exactly as if the model had
    ruled it out.  If it borders the mode, the posterior is truncated there
    and the failures are absorbed into the acceptance rate as ordinary
    rejections.  It used to be a bare `except Exception: return -np.inf`
    with no counter, no warning and no sample_stats entry -- and it also
    swallowed the exception before ptde_async's error_callback could fire,
    making that logger.error dead code.  Note the SAME logp called on the
    parent side during initialization is not wrapped at all, so an identical
    failure is fatal at startup and was invisible during sampling.
    """
    key = type(exc).__name__
    if key in _LOGP_EXC_SEEN:
        return
    _LOGP_EXC_SEEN.add(key)
    where = format_raw_proposal(proposal)
    logger.error(
        f"logp evaluation raised {key}: {exc}.  The proposal is being "
        f"REJECTED (logp = -inf), i.e. treated as zero posterior density, "
        f"so this region is excluded from the posterior rather than "
        f"explored.  First occurrence in this worker; further {key} will "
        f"not be logged.  Proposal: {where}",
        exc_info=True,
    )


def _report_logp_nan(proposal):
    """Log the first NaN logp this worker sees (review 2.4.23).

    A NaN is NOT a hard bound.  -inf is legal -- a proposal outside a prior
    wall -- and the samplers reject it for free.  A NaN is a model bug: the
    0*inf / where-trap class (CLAUDE.md), an unguarded sqrt or log, a
    backend returning garbage.  Every consumer tests `np.isfinite`, so a NaN
    is rejected exactly like -inf, and before this it was absorbed into the
    acceptance rate with no log line, no counter and no trace attr -- the
    same silent truncation _report_logp_exception was written to end, by
    the one route it did not cover.  The value is still returned as NaN (not
    rewritten to -inf) so the PARENT can count it: a worker's log is per
    process and says only its first occurrence, while the parent's count
    (`n_nan_logp`) reaches the run summary and the trace attrs.  Passing
    NaN on changes no accept/reject decision and draws no random number
    (every Metropolis test short-circuits on `np.isfinite` first).
    """
    if _LOGP_NAN_SEEN[0]:
        return
    _LOGP_NAN_SEEN[0] = True
    logger.error(
        f"logp evaluation returned NaN.  A NaN is a model bug (a 0*inf or "
        f"where-trap, an unguarded sqrt/log), not a bound: the proposal is "
        f"REJECTED like -inf, so this region is excluded from the posterior "
        f"rather than explored.  First NaN in this worker; further NaNs are "
        f"counted (n_nan_logp in the run summary) but not logged.  "
        f"Proposal: {format_raw_proposal(proposal)}"
    )


def _eval_logp(proposal):
    """Worker: evaluate logp for one raw-space proposal dict.

    Returns a bare float normally. When _PTDE_COLLECT_TIMING is set, returns
    (lp, elapsed_seconds) instead (diagnostic mode; see the comment above
    _PTDE_COLLECT_TIMING).  A NaN is reported (first per worker) and passed
    back AS NaN so the parent can count it (count_nan_logps); an exception
    is reported and becomes -inf.
    """
    if _PTDE_COLLECT_TIMING:
        t0 = time.perf_counter()
        try:
            lp = float(_PTDE_LOGP_FN(proposal))
        except Exception as exc:
            _report_logp_exception(exc, proposal)
            lp = -np.inf
        if np.isnan(lp):
            _report_logp_nan(proposal)
        return lp, time.perf_counter() - t0
    try:
        lp = float(_PTDE_LOGP_FN(proposal))
    except Exception as exc:
        _report_logp_exception(exc, proposal)
        return -np.inf
    if np.isnan(lp):
        _report_logp_nan(proposal)
    return lp


def count_nan_logps(lps):
    """Number of NaN entries in a batch of bare-float logps (parent side)."""
    return int(np.count_nonzero(np.isnan(np.asarray(lps, dtype=float))))


# ---------------------------------------------------------------------------
# Worker pool lifecycle
# ---------------------------------------------------------------------------


_PR_SET_PDEATHSIG = 1  # linux/prctl.h


def _worker_init():
    """Pool worker: ignore SIGINT/SIGTERM so only the parent handles graceful
    stop. A batch scheduler typically signals the whole process group, and a
    worker that died mid pool.map() would break the parent's current step
    (BrokenProcessPool) instead of letting it finish and wrap up cleanly.

    The other half: a worker dies with its parent (Linux).  When the parent
    is killed instead of stopping the pool, a worker waiting on its queue
    exits, but one still inside a long logp call has nobody left to stop it
    and ignores SIGTERM; two seed polishes stopped by a wall-clock limit
    left one behind.  PR_SET_PDEATHSIG has the kernel SIGKILL the worker when
    its parent exits, which SIG_IGN cannot block.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if sys.platform.startswith("linux"):
        parent = os.getppid()
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
            err = ctypes.get_errno()
            raise OSError(err, f"prctl(PR_SET_PDEATHSIG): {os.strerror(err)}")
        if os.getppid() != parent:
            # the parent died between reading its pid and the prctl
            os._exit(1)


def _shutdown_pool(pool, grace=1.0):
    """terminate() a Pool, escalating to SIGKILL for workers that outlive the
    grace period.

    _worker_init has the workers ignore SIGTERM (so a batch scheduler signalling
    the whole process group cannot break the parent mid-step). But pool.terminate()
    kills workers *by sending SIGTERM*, then joins them -- so a worker stuck in a
    pathological logp evaluation ignores the terminate and the join blocks forever.
    That is the "recycling worker pool" hang: a timed-out worker is exactly the
    one that can never be reaped this way.

    The SIGKILL is issued from a watchdog thread rather than up front, because it
    must land only AFTER terminate() is past its _help_stuff_finish step. That
    step drains inqueue while holding inqueue._rlock; a worker blocked in
    inqueue.get() holds that same lock, so SIGKILLing it before terminate()
    reaches _help_stuff_finish wedges the lock and deadlocks terminate() even
    earlier. Waiting `grace` seconds lets a well-behaved terminate() finish
    untouched (the escalation never fires), and only forces the issue when a
    worker is genuinely wedged.
    """
    done = threading.Event()

    def _reaper():
        if done.wait(grace):
            return  # terminate()/join() completed cleanly; no escalation needed
        for p in pool._pool:
            if p.exitcode is None:
                try:
                    os.kill(p.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass

    watchdog = threading.Thread(target=_reaper, daemon=True)
    watchdog.start()
    try:
        pool.terminate()
        pool.join()
    finally:
        done.set()
        watchdog.join()


def default_cores():
    """Cores a parallel stage takes when the caller names no grant.

    ONE spelling of the rule, because there were three and they had already
    started to drift: run.py resolved it from constants.CORE_FRACTION,
    create_pool hardcoded 0.75 under a comment claiming it was the "same
    75% formula", and nested.py hardcoded 0.75 while dropping the
    `n_phys - 1` arm that is the whole reason the rule exists (leave one
    core for the OS and the user's shell).

    ``cores=None`` therefore means AUTO everywhere, never serial.  That
    equivalence is load-bearing: the polish read None as "run on one core"
    while the sampler pool two modules away read it as "take the machine",
    and the gap between those two readings is exactly review 6.11.3 -- a
    hot-mode polish pinned to 1 of 36 cores for 38 minutes because one
    caller passed nothing.  A caller that genuinely wants serial says
    ``cores=1``, which is a statement rather than an omission.
    """
    phys_cores = mp.cpu_count()
    return max(1, min(int(phys_cores * CORE_FRACTION), phys_cores - 1))


def create_pool(cores, total_proposals, label, log):
    """Resolve the core count and fork the worker pool.

    Must be called AFTER set_worker_globals so fork children inherit the
    compiled logp function. Returns (pool_or_None, actual_cores); pool is
    None in serial mode (actual_cores <= 1).
    """
    phys_cores = mp.cpu_count()
    # `cores <= 0` is the automatic grant, exactly like `cores=None` (review
    # 2.4.8).  It used to fall through to `min(0, total_proposals)` -> 0 ->
    # SERIAL here, while the same 0 took the AUTO grant in nested.py and
    # serial again in the polish: one written number, three behaviors.
    # run.py normalizes at the parse boundary; this arm is what makes a
    # direct caller (a test, a script) land the same way.
    if cores is None or cores <= 0:
        cores = default_cores()
    actual_cores = min(cores, total_proposals)
    if cores > phys_cores:
        log.warning(
            f"{label}: cores={cores} exceeds physical core count ({phys_cores}); "
            f"over-subscription will slow sampling via context switching."
        )
    pool = fork_pool(actual_cores) if actual_cores > 1 else None
    return pool, actual_cores


def fork_pool(n_proc):
    """Fork a worker pool whose workers SHARE the parent's heap.

    Every worker pool in exozippy is forked, so the workers inherit the
    compiled logp, the model and the System copy-on-write.  But CPython's
    cyclic collector, running in a worker, writes the gc header of every
    tracked object it inherited, and each page it writes is copied into that
    worker.  So each worker gradually took a private copy of most of the
    parent's Python heap: measured on examples/kelt4, 0.30 GB private per
    worker against a 0.81 GB parent; on a 108-parameter, 36k-point transit
    fit ~2.5 GB per worker, which is what forced it down to 4 workers on a
    30 GB machine.

    ``gc.freeze()`` just before the fork moves every tracked object into
    the permanent generation, which no collection in the CHILD scans, so the
    children leave those pages alone (kelt4: 0.01 GB private per worker).
    The parent unfreezes right after the fork: its own objects become
    collectable again, and when its collector does touch them the parent
    takes ONE copy of its heap, not one per worker.  multiprocessing.Pool
    forks all its workers in its constructor, so they are all covered.

    No ``gc.collect()`` first: a full collection of a large heap takes
    seconds, a pool is forked at every recycle as well as at startup, and
    the only cost of skipping it is that garbage already in the heap is
    frozen in the children too (never collected there, never written
    either).  recycle_pool collects anyway, to free the old pool's fds.
    """
    gc.freeze()
    try:
        return mp.get_context("fork").Pool(n_proc, initializer=_worker_init)
    finally:
        gc.unfreeze()


def recycle_pool(pool, actual_cores):
    """Tear down a pool with a possibly-hung worker and fork a fresh one.

    Terminated Pools sit in reference cycles (handler threads, worker
    sentinels, queue pipes) that only the cyclic GC frees; without an
    explicit collect each recycle leaks ~2 fds per worker until the process
    hits EMFILE ("Too many open files") after enough timeouts.
    """
    _shutdown_pool(pool)
    gc.collect()
    return fork_pool(actual_cores)


def warn_serial_eval_timeout(eval_timeout, pool, actual_cores, label, log):
    """One-time startup warning: eval_timeout is unenforceable without a pool."""
    if eval_timeout is not None and pool is None:
        log.warning(
            f"{label}: eval_timeout={eval_timeout:.0f}s has no effect with a "
            f"single core (cores={actual_cores}) -- there is no worker process "
            f"to enforce a wall-clock timeout against a hung logp call."
        )


def _map_logp(pool, proposals):
    if pool is None:
        return [_eval_logp(p) for p in proposals]
    return pool.map(_eval_logp, proposals)


# ---------------------------------------------------------------------------
# Per-STEP wall-clock alarm (review 2.4.14 (e))
# ---------------------------------------------------------------------------

# A step is "slow" once it has run longer than BOTH of these: the absolute
# floor keeps a fast model's ordinary jitter quiet, the factor keeps an
# expensive model's ordinary step quiet.  examples/ob09020's 2000-sweep arm
# spent 98,756 s on ONE synchronous PTDE step with no eval_timeout message at
# all -- at ~10 s per evaluation and 928 proposals that cannot all have been
# inside logp -- and nothing said so until the step ended a day later.
STEP_ALARM_MIN_S = 600.0
STEP_ALARM_FACTOR = 20.0
# How often the watchdog thread looks.  Alarms then repeat at doubling
# elapsed time (1x, 2x, 4x ... the threshold), so a wedged step produces a
# handful of lines, not one per poll.
STEP_ALARM_POLL_S = 5.0


class StepAlarm:
    """Wall-clock alarm for one sampler step, raised WHILE the step runs.

    A step is split into named phases (``begin`` opens a step in its first
    phase, ``phase`` moves to the next, ``end`` closes it).  A daemon thread
    watches the open step: once it has run longer than
    ``max(min_s, factor * median completed step)`` it logs a WARNING naming
    the step, the phase it is in NOW and how long each phase has taken so
    far, then again at 2x, 4x ... that threshold.  When a step that alarmed
    finally ends, one more line gives its complete phase split.  The split is
    the point: "inside the parallel logp batch" and "outside it" (building
    proposals, accept/reject, storage, adaptation, convergence checks) are
    different bugs, and the 98,756 s ob09020 step could not tell them apart.

    Purely diagnostic: it reads clocks and logs, and touches no sampler
    state.  ``close()`` stops the thread (idempotent); the owner calls it in
    a ``finally``.
    """

    def __init__(
        self,
        label,
        log,
        *,
        min_s=STEP_ALARM_MIN_S,
        factor=STEP_ALARM_FACTOR,
        poll_s=STEP_ALARM_POLL_S,
        history=200,
    ):
        self.label = label
        self.log = log
        self.min_s = float(min_s)
        self.factor = float(factor)
        self.poll_s = float(poll_s)
        self._history = []
        self._history_len = int(history)
        self._lock = threading.Lock()
        self._step = None
        self._t_step = None
        self._phase = None
        self._t_phase = None
        self._phases = {}
        self._next_alarm = None
        self._alarmed = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._watch, name=f"{label} step alarm", daemon=True
        )
        self._thread.start()

    def threshold(self):
        """Seconds a step may run before it alarms."""
        with self._lock:
            hist = list(self._history)
        med = float(np.median(hist)) if hist else 0.0
        return max(self.min_s, self.factor * med)

    def begin(self, step, phase):
        """Open step ``step`` in ``phase`` (closing any step still open)."""
        if self._step is not None:
            self.end()
        now = time.monotonic()
        thr = self.threshold()
        with self._lock:
            self._step = step
            self._t_step = now
            self._phase = phase
            self._t_phase = now
            self._phases = {}
            self._next_alarm = thr
            self._alarmed = False

    def phase(self, phase):
        """Move the open step into ``phase``."""
        now = time.monotonic()
        with self._lock:
            if self._step is None:
                return
            self._phases[self._phase] = (
                self._phases.get(self._phase, 0.0) + now - self._t_phase
            )
            self._phase = phase
            self._t_phase = now

    def end(self):
        """Close the open step; report its split if it alarmed."""
        now = time.monotonic()
        with self._lock:
            if self._step is None:
                return
            self._phases[self._phase] = (
                self._phases.get(self._phase, 0.0) + now - self._t_phase
            )
            total = now - self._t_step
            step, phases, alarmed = (
                self._step,
                dict(self._phases),
                self._alarmed,
            )
            self._step = None
            self._history.append(total)
            if len(self._history) > self._history_len:
                self._history.pop(0)
        if alarmed:
            self.log.debug(
                f"{self.label}: slow step {step} finished after "
                f"{total:.0f} s -- " + self._split(phases, total) + "."
            )

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0 * self.poll_s)

    @staticmethod
    def _split(phases, total):
        return ", ".join(
            f"{name} {sec:.0f} s ({100.0 * sec / total:.0f}%)"
            if total > 0
            else f"{name} {sec:.0f} s"
            for name, sec in phases.items()
        )

    def check(self, now=None):
        """One watchdog look (the thread calls this; tests call it directly).

        Returns True when it logged an alarm.
        """
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._step is None:
                return False
            elapsed = now - self._t_step
            if elapsed < self._next_alarm:
                return False
            phases = dict(self._phases)
            phases[self._phase] = (
                phases.get(self._phase, 0.0) + now - self._t_phase
            )
            step, cur = self._step, self._phase
            thr = self._next_alarm
            self._next_alarm = 2.0 * elapsed
            self._alarmed = True
            hist = list(self._history)
        med = f"{np.median(hist):.1f} s" if hist else "none completed yet"
        self.log.warning(
            f"{self.label}: step {step} has been running {elapsed:.0f} s "
            f"(alarm at {thr:.0f} s; median step {med}) and is IN "
            f"'{cur}' now -- so far " + self._split(phases, elapsed) + "."
        )
        return True

    def _watch(self):
        while not self._stop.wait(self.poll_s):
            self.check()


def _map_logp_timeout(
    pool, proposals, timeout, *, fn=None, poll=None, on_poll=None
):
    """Evaluate logps with a per-call wall-clock timeout.

    Each proposal individually gets up to `timeout` seconds (not a deadline
    shared across the whole batch -- a slow-but-legitimate early proposal must
    not eat into the budget of proposals evaluated later in the same step).
    A proposal that doesn't complete in time receives -inf, so the caller's
    normal Metropolis accept/reject logic rejects it automatically.
    ``timeout=None`` never gives up, which is how a caller that wants only
    the `poll` behaviour below asks for it.

    A logp evaluation can call into external/compiled code that occasionally
    enters a genuine infinite loop for some pathological parameter
    combination. When that happens the worker process that drew the
    timed-out proposal is stuck forever and never becomes available again;
    this function has no way to kill a single worker without tearing down
    the whole Pool, so the caller is responsible for recycling `pool`
    whenever `timed_out` is non-empty. Without that, a long run slowly
    bleeds workers, one per hang, until the pool is exhausted.

    With no pool (single-core / serial mode), there is no subprocess to time
    out, so `timeout` cannot be enforced -- proposals run to completion as
    before. The caller should warn about this once at startup if cores<=1
    (warn_serial_eval_timeout).

    `fn` is the worker callable, defaulting to this module's `_eval_logp`.
    It is submitted to the pool by reference, so anything else passed here
    must be picklable (a module-level function, not a closure) -- the
    samplers all want the default; `polish_seed_starts` is documented to
    accept whatever logp the caller installed in the workers.

    `poll` / `on_poll` are what let a CALLER'S heartbeat fire in the middle
    of a batch.  With `poll=None` the wait for one item is exactly
    ``r.get(timeout=timeout)``, so a batch that blocks blocks silently --
    which is the right shape for a sampler that logs per step, and the wrong
    one for a stage whose single batch IS the long pole (review 3.4.4).
    With `poll` set, the wait wakes every `poll` seconds and calls
    ``on_poll(n_resolved)`` -- also once after every item that comes back,
    so a batch of many FAST items still reports progress -- where
    `n_resolved` counts the entries already in `lps` (returned or timed
    out).  The per-item wait is then bounded by BOTH: it wakes on the poll
    interval and still gives up at that item's own `timeout` deadline.
    `on_poll` must be cheap and idempotent; it is called on a clock the
    callee does not own.

    Returns (lps, timed_out) where timed_out is a list of indices into
    `proposals`.
    """
    if fn is None:
        fn = _eval_logp
    if pool is None:
        return [fn(p) for p in proposals], []

    async_results = [pool.apply_async(fn, (p,)) for p in proposals]
    lps = []
    timed_out = []
    # Keep the timeout sentinel the same shape _eval_logp returns (a bare
    # float, or (lp, elapsed) in collect_rung_timing diagnostic mode) so
    # every entry in `lps` is uniformly typed for the caller to unpack.
    timeout_val = (-np.inf, timeout) if _PTDE_COLLECT_TIMING else -np.inf
    for idx, r in enumerate(async_results):
        if poll is None:
            try:
                lps.append(r.get(timeout=timeout))
            except mp.TimeoutError:
                lps.append(timeout_val)
                timed_out.append(idx)
            continue
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if deadline is None:
                wait = poll
            else:
                wait = min(poll, deadline - time.monotonic())
                if wait <= 0.0:
                    lps.append(timeout_val)
                    timed_out.append(idx)
                    break
            try:
                lps.append(r.get(timeout=wait))
                break
            except mp.TimeoutError:
                if on_poll is not None:
                    on_poll(len(lps))
        if on_poll is not None:
            on_poll(len(lps))
    return lps, timed_out


# ---------------------------------------------------------------------------
# DE proposal construction
# ---------------------------------------------------------------------------

# ter Braak 2006 epsilon term: without it a DE proposal is a pure linear
# combination of population states, so sampling is confined to the affine
# hull of the initial T=1 starts FOREVER (swaps only exchange states within
# the same hull). With the default n_chains = 2*n_params the hull is almost
# surely full-rank and this never bites, but a user setting
# n_chains <= n_params would otherwise silently explore a proper subspace
# and get a wrong posterior. Raw (whitened) space has scales ~1 by
# construction, so a fixed 1e-4 is small against any posterior width --
# a correctness backstop, not a mixing mechanism (see
# warn_if_population_degenerate for the mixing side).
DE_JITTER = 1e-4

# Smallest DE population this code will run with.
#
# A DE proposal for member i is x_i + gamma*(x_j1 - x_j2) with j1 != j2 != i,
# so it needs two OTHER members: n = 2 has only one other and _pick_two used
# to die inside numpy with "Cannot take a larger sample than population when
# replace is False" (review 2.9.4, #104).  n = 2 is not a
# perverse setting -- it is what the DEFAULT n_chains = 2 * n_params produces
# for a one-parameter model.  n = 3 is the smallest population that can move
# at all, but the two others are then FORCED, so every proposal for member i
# lies along the single direction +/-(x_j1 - x_j2); 4 is the smallest that
# offers any choice of difference vector, and is what the default is floored
# at.  This is a hard floor on the MOVE being defined, not a mixing
# recommendation -- warn_if_population_degenerate below owns that, and it
# asks for a great deal more (n_params + 2).
MIN_DE_CHAINS = 4


def _pick_two(rng, n, exclude):
    """Pick two distinct indices from [0, n) excluding `exclude`."""
    if n < 3:
        raise ValueError(
            f"A DE proposal needs two other population members, but n={n} "
            f"leaves only {max(n - 1, 0)}. There is no meaningful "
            f"difference vector to propose with -- raise n_chains to at "
            f"least {MIN_DE_CHAINS} (the default is 2 x n_params, floored "
            f"at {MIN_DE_CHAINS})."
        )
    idx = rng.choice(n - 1, 2, replace=False)
    return tuple(int(i + (1 if i >= exclude else 0)) for i in idx)


def resolve_n_chains(n_chains, n_params, label, log):
    """Resolve and validate the DE population size for one rung.

    ``None`` takes the default 2 * n_params, floored at MIN_DE_CHAINS so the
    default can never land on a population too small to form a difference
    vector (n_params = 1 -> 2; see MIN_DE_CHAINS).  An explicit value below 3
    RAISES rather than being silently bumped: the user asked for something
    the DE move cannot do, and quietly running a different sampler than the
    one requested is worse than stopping.  Also emits the
    warn_if_population_degenerate mixing warning.
    """
    if n_chains is None:
        n_chains = max(2 * n_params, MIN_DE_CHAINS)
        if n_chains > 2 * n_params:
            log.debug(
                f"{label}: default n_chains = 2 x n_params = "
                f"{2 * n_params} is below the DE minimum; using "
                f"{n_chains} chains/rung."
            )
    else:
        n_chains = int(n_chains)
        if n_chains < 3:
            raise ValueError(
                f"{label}: n_chains={n_chains} is too small for a DE "
                f"proposal, which needs two OTHER population members "
                f"(x_i + gamma*(x_j1 - x_j2), j1 != j2 != i). Use "
                f"n_chains >= {MIN_DE_CHAINS}, or omit n_chains for the "
                f"default 2 x n_params."
            )
    warn_if_population_degenerate(n_chains, n_params, label, log)
    return n_chains


# ---------------------------------------------------------------------------
# Per-rung explored span
# ---------------------------------------------------------------------------


class SpanTracker:
    """Running min/max of every raw coordinate, per temperature rung.

    The cheapest honest answer to "how far can this ladder actually reach?".
    Raw space is whitened, so one unit is one measured posterior sigma and
    the span is directly comparable to the distance to a candidate
    alternative solution.

    Why this rather than an inline mode search: on DC2018 event 128 the known
    second basin (s = 0.854 against the posterior's 0.9755) sits 296 sigma
    away in log_s.  A rung at temperature T explores a width ~sqrt(T) sigma,
    so T_max=200 spans ~14 sigma -- 21 widths away, unreachable at any
    runtime -- while T_max=8500 spans ~92 sigma, 3.2 widths, rare per step
    but reachable across 54 chains.  Reporting the span per rung turns that
    from an after-the-fact calculation into something visible WHILE the run
    is going: if the top rung's span is not of order the distance to whatever
    you hoped to find, more runtime will not find it and T_max is too low.

    Updated only where a slot's state changes (first evaluation and accepted
    moves), so the cost is two numpy ops on one parameter vector per accepted
    proposal -- negligible against a logp evaluation.
    """

    def __init__(self, n_temps, raw_start, layout=None):
        # PACKED, matching what the samplers actually carry: since review
        # 6.4.2 a proposal is a (total,) float64 vector from RawLayout, not a
        # dict of per-parameter arrays.  This class was written against the
        # dict form and called state.items() on it, which merged cleanly with
        # the packing (different regions of the file) and then died at run
        # time with "'numpy.ndarray' object has no attribute 'items'" across
        # every ptde_async test.  Packing it here is also simply less work:
        # two whole-vector minimum/maximum calls per update instead of a
        # Python loop over the keys.
        self.layout = layout if layout is not None else RawLayout(raw_start)
        self.lo = np.full((n_temps, self.layout.total), np.inf)
        self.hi = np.full((n_temps, self.layout.total), -np.inf)
        self.n_temps = n_temps

    def update(self, k, vec):
        """Fold one packed state into rung ``k``'s running extremes."""
        np.minimum(self.lo[k], vec, out=self.lo[k])
        np.maximum(self.hi[k], vec, out=self.hi[k])

    def reset(self):
        """Discard the accumulated extremes and start a fresh window.

        The CUMULATIVE span cannot answer the question it appears to.
        min/max only ever widens, so a rung's span is permanently set by the
        widest excursion it ever made -- which early in a run is where the
        chains were thrown at initialization, not where the rung explores at
        equilibrium, and no amount of subsequent sampling washes that out.
        Measured on DC2018 event 128 still in its tune phase, the cumulative
        T=1 span read 5995 sigma: a burn-in transient, reported in the same
        field and the same units as a posterior width.

        Both windows are worth having and the samplers keep two trackers:
        the cumulative one is the honest answer to "where has this rung ever
        been" (the reachability question this class was written for), the
        windowed one to "how far is it exploring now".
        """
        self.lo[:] = np.inf
        self.hi[:] = -np.inf

    def _slice_of(self, key):
        """(start, stop) of ``key``'s elements in the packed vector."""
        for name, (a, b, _) in zip(self.layout.keys, self.layout.slices):
            if name == key:
                return a, b
        raise KeyError(f"{key!r} is not a raw variable of this layout")

    def _key_of(self, j):
        """Parameter that owns packed element ``j``."""
        for key, (a, b, _) in zip(self.layout.keys, self.layout.slices):
            if a <= j < b:
                return key
        return "-"

    def _widest(self, k, key=None):
        """(span, owning parameter) at rung ``k``, over one variable or all.

        A keyed call keeps naming its variable even where the span is 0.0:
        the caller asked about that one, and reporting "-" back would lose
        which parameter the zero belongs to.
        """
        unvisited = "-" if key is None else key
        a, b = (0, self.layout.total) if key is None else self._slice_of(key)
        span = self.hi[k, a:b] - self.lo[k, a:b]
        finite = np.isfinite(span)
        if not finite.any():
            return 0.0, unvisited
        masked = np.where(finite, span, -np.inf)
        j = int(np.argmax(masked))
        best = float(masked[j])
        if best <= 0.0:
            return 0.0, unvisited
        return best, key if key is not None else self._key_of(a + j)

    def report(self, key=None):
        """[(widest span in sigma, which parameter)] per rung.

        A rung no slot has reported yet gives (0.0, "-") rather than nan or
        inf: an unvisited rung has no span, and a diagnostic that prints inf
        reads as a bug rather than as "no data yet".

        With ``key``, report THAT variable's span at every rung instead of
        each rung's own widest.  That is what makes a top/cold RATIO
        meaningful: each rung's independent max is generally a different
        parameter, so dividing one by the other is not a ratio of anything.
        On event 128 the hot rung's widest was log_f_total and the cold
        rung's was pm_ra, and the reported "3x" compared the two.
        """
        return [self._widest(k, key) for k in range(self.n_temps)]

    def ratio_key(self, k_cold, k_hot):
        """Variable whose k_hot/k_cold span RATIO is largest, or None.

        The right selector for "is tempering doing any work?", and not the
        same as the widest absolute span.  `widest_at(hot)` picks whichever
        variable RANGES furthest at the top of the ladder, which in practice
        is whichever has the broadest PRIOR: on DC2018 event 128 it reported
        star.pm_ra (top/cold 2.1x) and then star.logmass (5.9x), both of them
        galactic-prior dominated, and never lens.log_s -- the one direction
        the run existed to measure, whose second basin sits ~296 sigma away.
        A prior-dominated coordinate explores its prior at every rung, so its
        ratio is near 1 and it carries no information about the barrier.

        The ratio picks out the direction where the hot rungs reach somewhere
        the cold rung cannot, which is exactly the reachability question.
        """
        best, best_key = -np.inf, None
        for name in self.layout.keys:
            hot, _ = self._widest(k_hot, name)
            cold, _ = self._widest(k_cold, name)
            if not np.isfinite(hot) or hot <= 0.0:
                continue
            # A cold span of zero would divide to inf and win trivially; floor
            # it at the smallest span that has actually been observed.
            r = hot / max(cold, 1e-12)
            if r > best:
                best, best_key = r, name
        return best_key

    def widest_at(self, k):
        """Name of the widest-spanning variable at rung ``k``, or None.

        The argument to pass back as ``report(key=...)`` when what is wanted
        is one variable measured at both ends of the ladder.
        """
        _, key = self._widest(k)
        return None if key == "-" else key


# ---------------------------------------------------------------------------
# Hot-rung retention (store_hot_chains)
# ---------------------------------------------------------------------------

# Thinning applied when hot-rung retention is on but no factor was given.
DEFAULT_HOT_THIN = 20


def hot_chain_trace_share(n_temps, hot_thin, n_raw_elements, n_out_elements):
    """Fraction of the saved trace the ``posterior_hot`` group will occupy.

    Both groups scale with n_chains x draws, so those cancel exactly and the
    share is fixed by three things: the ladder height, the thinning, and --
    the term nobody expects -- the DERIVED-variable count.  The cold group
    stores PHYSICAL variables (sampled plus every pm.Deterministic), the hot
    group stores RAW ones only, so a model with many derived quantities
    dilutes the hot share even at the same n_temps.

    examples/ob140939: n_temps=24, hot_thin=20, 19 raw and 39 output
    elements -> 23 x 20/20 = 23 against 40, i.e. 36.5% of the file.
    """
    if n_temps < 2 or hot_thin <= 0:
        return 0.0
    hot = (n_temps - 1) * (n_raw_elements + 1) / float(hot_thin)
    cold = float(n_out_elements + 1)
    return hot / (hot + cold)


def resolve_store_hot_chains(
    spec, system, n_temps, n_raw_elements, n_out_elements, label, log
):
    """Resolve ``store_hot_chains`` to a thinning factor (0 = off).

    Vocabulary, matching the rest of the sampler block ('auto' as in
    `seed_polish` and `n_temps`): ``True``/'on' -> the default
    thinning, ``False``/None/'off' -> off, an int -> that thinning factor,
    and 'auto' (the default) -> decided by TOPOLOGY.

    'auto' turns retention on when any active component declares
    ``expects_suppressed_modes`` -- today the microlensing lens, whose
    degeneracies are structural rather than accidental.  Hot-rung draws are
    the only detector for a basin the T=1 posterior abandons
    (outputs.ledger.discover_hot_modes), and they cost real trace size, so
    the default follows the topology the way `chen` and
    `fitlogq`/`fitmsini` do on the planet component: resolved from the
    built system, overridable per fit, and never silent -- the decision and
    its price are logged where it is made.

    ``isinstance(spec, bool)`` comes first deliberately: ``spec is True``
    already guarded the ``store_hot_chains: 1`` case here, but the same
    ``1 == True`` collision cost `seed_polish` a whole value
    (review 2.9.1, #104), so the guard is now explicit
    rather than incidental.

    An int <= 0 is OFF, the same as ``false``, and not the ``max(1, ...)``
    it used to take -- which resolved ``store_hot_chains: 0`` to thin=1,
    i.e. MAXIMUM retention (every hot iteration of every hot rung), the
    exact opposite of what the summary line above promises and of what
    anyone writing a zero means (review 1.4.2).  A negative factor has no
    other reading either, so it takes the same branch rather than raising:
    the vocabulary already spells off three ways and a fourth spelling of
    it costs nothing, while a raise would fail a fit at the sampler for a
    key that changes only what is STORED.
    """
    auto = False
    if isinstance(spec, bool):
        hot_thin = DEFAULT_HOT_THIN if spec else 0
    elif spec is None:
        hot_thin = 0
    elif isinstance(spec, str):
        key = spec.strip().lower()
        if key == "auto":
            auto = True
            hot_thin = 0
        elif key == "on":
            hot_thin = DEFAULT_HOT_THIN
        elif key == "off":
            hot_thin = 0
        else:
            raise ValueError(
                f"{label}: store_hot_chains={spec!r} is not recognized; use "
                f"auto (default), true/on, false/off, or an integer "
                f"thinning factor."
            )
    else:
        hot_thin = max(0, int(spec))

    named = sorted(
        name
        for name, comp in getattr(system, "active_components", {}).items()
        if getattr(comp, "expects_suppressed_modes", False)
    )
    if auto:
        hot_thin = DEFAULT_HOT_THIN if named else 0

    if n_temps < 2:
        if hot_thin:
            log.log(
                logging.DEBUG if auto else logging.WARNING,
                f"{label}: store_hot_chains is set but n_temps={n_temps} "
                f"leaves no hot rungs, so nothing will be stored.  Raise "
                f"n_temps, or remove store_hot_chains.",
            )
        return 0

    share = hot_chain_trace_share(
        n_temps, hot_thin, n_raw_elements, n_out_elements
    )
    if auto and hot_thin:
        log.debug(
            f"{label}: store_hot_chains: auto -> ON (thin {hot_thin}). "
            f"Component(s) {named} expect posterior-suppressed modes, so "
            f"thinned draws from the {n_temps - 1} hot rungs are kept to "
            f"search for solutions the T=1 posterior abandons "
            f"(outputs.ledger.discover_hot_modes). Cost: roughly "
            f"{100 * share:.0f}% of the trace file. Set "
            f"`store_hot_chains: false` to opt out."
        )
    elif auto:
        log.debug(
            f"{label}: store_hot_chains: auto -> OFF. No active component "
            f"expects posterior-suppressed modes, so hot-rung draws are not "
            f"kept and NO search for suppressed modes will run. Set "
            f"`store_hot_chains: true` to enable it (adds roughly "
            f"{100 * hot_chain_trace_share(n_temps, DEFAULT_HOT_THIN, n_raw_elements, n_out_elements):.0f}% "
            f"to the trace file)."
        )
    elif hot_thin:
        log.debug(
            f"{label}: store_hot_chains set explicitly -> ON (thin "
            f"{hot_thin}), roughly {100 * share:.0f}% of the trace file."
        )
    else:
        log.debug(
            f"{label}: store_hot_chains set explicitly -> OFF; no search "
            f"for posterior-suppressed modes will run."
        )
    return hot_thin


def de_proposal(rng, pop, i, gamma, keys, jitter=DE_JITTER):
    """One ter Braak DE-MC proposal for population member `i`:
    x_i + gamma * (x_j1 - x_j2) + jitter * N(0, 1), j1 != j2 != i.

    THE REFERENCE IMPLEMENTATION, and no longer the production path: both
    samplers now hold their populations packed and call RawLayout.propose,
    which is the same move on a flat vector and 5x cheaper (review 6.4.2).
    This one is kept -- deliberately, do not delete it as unused -- because
    it is what the packed move is PINNED AGAINST: a test builds the same
    proposal both ways from the same seed and demands they agree bit for
    bit.  Written in the obvious dict-at-a-time way, it is the readable
    statement of the move, and the thing to change first if the move ever
    changes.
    """
    j1, j2 = _pick_two(rng, len(pop), i)
    prop = {}
    for key in keys:
        step = gamma * (pop[j1][key] - pop[j2][key])
        if jitter:
            step = step + jitter * rng.standard_normal(np.shape(pop[i][key]))
        prop[key] = pop[i][key] + step
    return prop


# Largest factor by which one adaptation window may move gamma.  A window is
# a few hundred proposals, so its acceptance estimate is noisy; the clip is
# what keeps one unlucky window from moving the step size by orders of
# magnitude.
GAMMA_CLIP_FACTOR = 10.0


def next_gamma(gamma, ar, target_accept, clip=GAMMA_CLIP_FACTOR):
    """The DE step-size update, shared by everything that adapts gamma.

    ``gamma *= (ar / target)**0.5``, clipped to a factor `clip` per update.
    The square root dampens the oscillation a proportional rule would set
    up: acceptance responds to gamma with a lag of one whole window, so a
    full correction consistently overshoots.

    ``ar <= 0`` -- nothing accepted at all -- has no signal for the ratio to
    use, and shrinks by the clip factor instead of stalling at a step size
    already proven too large.  ptde/ptde_async guard on `ar > 0` before
    calling and so never take that branch; polish_seed_starts relies on it,
    since a T=1 optimizer routinely sustains sub-1% acceptance.

    THE single owner of the rule, for the same reason de_proposal is the
    single owner of the move: the sampler's T=1 kernel and the polish's
    engine are the same move, so a second tuning story would be one more
    thing to keep in sync.
    """
    shrink = 1.0 / clip  # NOT gamma/clip below: the callers this replaced
    # multiplied by 0.1, and 1.0/10.0 IS 0.1 in float64 while gamma/10.0
    # need not equal gamma*0.1 in the last bit.
    scale = (ar / target_accept) ** 0.5 if ar > 0 else shrink
    return float(np.clip(gamma * scale, gamma * shrink, gamma * clip))


# Ensemble spread, in probe-scale units, below which the start population is
# reported as under-dispersed.  1.0 is not a tuning choice: the probe scale IS
# an estimate of the posterior width (the 0.5-nat step), so a spread below it
# means the chains start INSIDE the posterior, which is the one assumption
# Rhat cannot check for itself.
UNDERDISPERSED_SPREAD = 1.0


def start_spread_ratios(starts, scales):
    """Between-chain spread of a start population, in units of `scales`.

    Returns {key: ndarray} of ``std(starts, over chains) / scale``, i.e. one
    ratio per raw ELEMENT.  Elements whose scale is not finite and positive
    are dropped -- a flat probe direction (see _PROBE_FLAT_SCALE) has no
    posterior width to be dispersed against.
    """
    if len(starts) < 2:
        return {}
    ratios = {}
    for key in starts[0]:
        stacked = np.stack(
            [np.ravel(np.asarray(s[key], dtype=float)) for s in starts]
        )
        spread = stacked.std(axis=0, ddof=1)
        scale = np.ravel(
            np.broadcast_to(
                np.asarray(scales[key], dtype=float), stacked.shape[1:]
            )
        )
        ok = np.isfinite(scale) & (scale > 0)
        if not np.any(ok):
            continue
        ratios[key] = spread[ok] / scale[ok]
    return ratios


#: Absolute start dispersion at the T=1 rung, in probe-scale units (review
#: 8.4.7).  3.0 is not a new number: ``min(sqrt(500/D), 3)`` has been the
#: rule since the EXOFASTv2 port, and its CAP BINDS for every model with
#: <= 55 parameters -- essentially every PTDE run this repo has made.
#: Spelling it absolutely says what actually happens, instead of hiding it
#: behind a dimension term that is dead in practice.  The one place the two
#: spellings differ is D > 500 (where sqrt(500/D) drops below 1), and
#: ``resolve_start_dispersion`` says so out loud rather than letting it be
#: discovered.
DEFAULT_T1_DISPERSION = 3.0


#: Legacy rule, kept only so the difference can be reported (and so
#: ``dispersion=None`` still reproduces it bit-for-bit).
def legacy_dispersion(n_params):
    """The pre-8.4.7 rule: min(sqrt(500/D), 3)."""
    return float(min(np.sqrt(500.0 / max(int(n_params), 1)), 3.0))


def resolve_start_dispersion(spec, temperatures, n_params, log=None):
    """Per-rung ABSOLUTE start dispersion, in probe-scale units.

    JDE's ruling on 8.4.7: per-TEMPERATURE, and absolute rather than a
    multiplier -- "defaulting to 3 for the t=1 rung (so absolute, not
    multiplier, but recreating the current behavior) and then scaling with
    temperature."

    ``spec`` accepts:

    * ``None`` / ``'auto'`` -- ``DEFAULT_T1_DISPERSION * sqrt(T)`` per rung.
      The sqrt law is not a taste: a rung at temperature ``T`` targets a
      distribution ~``sqrt(T)`` wider for a Gaussian, so this is the choice
      that keeps each rung's start population matched to the width it is
      being dispersed against.  T=1 therefore lands on exactly 3.0.
    * a NUMBER -- that dispersion at EVERY rung.  This is the control arm,
      and it is what the sampler did before 8.4.7: hot rungs were verbatim
      copies of the T=1 population, i.e. T=1's dispersion everywhere.
    * a LIST -- one value per rung, explicitly.  Length must match the
      ladder, because a short list silently leaves hot rungs at a value
      nobody chose.

    WHAT CHANGES vs. before: only the HOT rungs, and only under 'auto'.
    T=1 keeps 3.0, which equals the old ``min(sqrt(500/D), 3)`` for every
    model with D <= 55.  For D > 500 the old rule fell below 1.0 and this
    does not, so those models start wider than they used to; that is
    reported at WARNING rather than left to be discovered.

    Returns ``(dispersions, description)``.
    """
    temps = np.asarray(temperatures, dtype=float)
    if temps.ndim == 0:
        temps = temps.reshape(1)
    n_rungs = int(temps.size)
    legacy = legacy_dispersion(n_params)

    if spec is None or (isinstance(spec, str) and spec.lower() == "auto"):
        base = DEFAULT_T1_DISPERSION
        disp = base * np.sqrt(temps)
        desc = f"auto ({base:g}*sqrt(T))"
        if log is not None and not np.isclose(legacy, base):
            log.debug(
                f"PTDE start dispersion: T=1 is now {base:g} (absolute, "
                f"review 8.4.7) where the previous rule min(sqrt(500/D), 3) "
                f"gave {legacy:.3f} for D={int(n_params)}. This model starts "
                f"{base / legacy:.2f}x wider at T=1 than it used to; set "
                f"`start_dispersion: {legacy:.3f}` to keep the old value."
            )
    elif isinstance(spec, (list, tuple, np.ndarray)):
        disp = np.asarray(spec, dtype=float)
        if disp.size != n_rungs:
            raise ValueError(
                f"start_dispersion has {disp.size} entries but the ladder "
                f"has {n_rungs} rungs; it is consumed positionally, so a "
                f"short list would leave hot rungs at a value nobody chose. "
                f"Give one value per rung, a single number for all rungs, "
                f"or omit the key for auto (3*sqrt(T))."
            )
        desc = "explicit per-rung list"
    else:
        try:
            val = float(spec)
        except (TypeError, ValueError):
            raise ValueError(
                f"start_dispersion must be a number, a list with one entry "
                f"per rung, or 'auto'; got {spec!r}."
            ) from None
        disp = np.full(n_rungs, val, dtype=float)
        desc = f"flat {val:g} at every rung"

    if not np.all(np.isfinite(disp)) or np.any(disp <= 0):
        raise ValueError(
            f"start_dispersion must be finite and positive at every rung; "
            f"resolved to {np.array2string(disp, precision=3)}. A zero would "
            f"start every chain of that rung at the same point, which is the "
            f"one thing Rhat cannot diagnose (review 2.4.5)."
        )
    return disp, desc


def report_rung_dispersion(populations, scales, temperatures, rung_lps, log):
    """Per-rung start spread and start logp -- 8.4.7's observability half.

    ``rung_lps[k][i]`` is the logp of ``populations[k][i]`` AS THE BUILD
    SCORED IT (_make_starts' ``start_lps``): every start is accepted on a
    finite logp, so the number is already in hand and this report costs no
    evaluation at all.  It used to re-evaluate every chain of every rung
    serially in the main process -- 124 chains x 8 rungs = 992 calls, no
    pool and no eval_timeout, ~62 h at OGLE-2013-BLG-0341's ~225 s per
    three-lens logp, for a log line (review 2.6.45).

    The knob is useless without this.  Before 8.4.7 the ONLY witness to the
    start population was the single "PTDE init:" line, measured on T=1, and
    the hot rungs were never examined at all -- ptde.py replicated T=1 to
    every rung under the comment "hotter chains spread quickly during tune",
    an assumption the code stated and never verified.  Reporting spread AND
    logp per rung is what makes it checkable, and is what lets 7.4.5's "all
    rungs seed off one pool" question be answered.
    """
    for k, (starts, T, lps) in enumerate(
        zip(populations, temperatures, rung_lps, strict=True)
    ):
        lps = np.asarray(lps, dtype=float)
        if lps.shape != (len(starts),):
            raise ValueError(
                f"report_rung_dispersion: rung {k} has {len(starts)} starts "
                f"but {lps.size} start logps; the build must score every "
                f"start it returns."
            )
        finite = lps[np.isfinite(lps)]
        spread_txt = ""
        if scales is not None and len(starts) > 1:
            ratios = start_spread_ratios(starts, scales)
            if ratios:
                med = float(
                    np.median(
                        np.concatenate([np.ravel(v) for v in ratios.values()])
                    )
                )
                spread_txt = f", median spread {med:.2f} probe-sigma"
        if finite.size:
            log.debug(
                f"PTDE rung {k} (T={T:.3g}): start lp median "
                f"{np.median(finite):.1f} [min {finite.min():.1f}, max "
                f"{finite.max():.1f}]{spread_txt}"
            )
        else:
            log.warning(
                f"PTDE rung {k} (T={T:.3g}): NO finite start logp in "
                f"{len(starts)} chains{spread_txt}"
            )


def warn_if_starts_underdispersed(starts, scales, label, log):
    """Warn when the chains start narrower than the posterior they sample.

    Rhat compares between-chain to within-chain variance, so it can only
    diagnose non-convergence if the chains START further apart than the
    posterior is wide.  Starts drawn from INSIDE the target -- a restart
    seeded from a previous run's posterior draws, or a hand-written
    initvals list -- make the between-chain term small from the first
    draw, and Rhat then reads ~1.00 while the chains have explored
    nothing.  convergence.good_chain_mask and converged_on_tail both
    inherit that assumption, and the early-stop check acts on it, so an
    under-dispersed restart can stop a fit that never mixed (review 2.4.5).

    Reported, never corrected: widening someone's deliberately tight start
    would move the fit they asked for, and a legitimate high-dimensional
    run is under-dispersed BY CONSTRUCTION -- _make_starts scatters at
    min(sqrt(500/D), 3) scale units, which drops below 1 past D = 500.
    The number is what matters, so the message quotes it.

    Returns the median ratio (NaN when it could not be measured).
    """
    if len(starts) < 2:
        return float("nan")
    ratios = start_spread_ratios(starts, scales)
    if not ratios:
        return float("nan")
    flat = np.concatenate([np.ravel(v) for v in ratios.values()])
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return float("nan")
    median = float(np.median(flat))
    if median < UNDERDISPERSED_SPREAD:
        worst = min(ratios, key=lambda k: float(np.min(np.ravel(ratios[k]))))
        log.warning(
            f"{label}: the {len(starts)} chain starts are UNDER-DISPERSED -- "
            f"their between-chain spread is {median:.2f}x the measured "
            f"posterior scale (tightest: {worst} at "
            f"{float(np.min(np.ravel(ratios[worst]))):.2f}x). Rhat assumes "
            f"chains start FURTHER apart than the posterior is wide; below "
            f"that it reads ~1.00 whether or not the chains have mixed, and "
            f"the min_ess/max_rhat early stop acts on it. Seeding from a "
            f"previous run's posterior draws does exactly this. Widen the "
            f"seed spread, or judge convergence on a longer run."
        )
    return median


class RawLayout:
    """One flat float64 vector per state, instead of a dict of small arrays.

    A raw-space state is a dict of ~20 little arrays, one per free RV, and
    that shape is what made the DE move expensive: every proposal ran a
    Python loop over the keys doing three array operations and a dict
    insert, plus its own ``standard_normal`` draw per key.  Measured on a
    DC2018-shaped model (27 elements over 20 raw variables, 20k proposals):

        _pick_two (rng.choice)                8.8 us
        20 per-key standard_normal draws     18.3 us   -> 0.9 us as one draw
        20 per-key arithmetic + dict         29.2 us   -> 2.1 us packed
        loop/np.shape/branch overhead       ~28 us     -> gone
        ------------------------------------------------------------------
        de_proposal total                    85.2 us   -> ~20 us

    which on an 8 x 54 ladder is 36.8 ms of SERIAL parent time per step
    against ~8 ms -- and the parent is the bottleneck the async sampler
    exists to keep fed (review 6.4.2).

    BIT-IDENTICAL, not merely equivalent in distribution, and both halves of
    that are load-bearing:

    * The partner draw stays per member, exactly the ``_pick_two`` the dict
      path used.  A batched partner draw would consume the bit stream in a
      different order and change every subsequent number.
    * ONE ``standard_normal(total)`` per proposal is the same SEQUENCE as
      one draw per key in key order -- numpy's generator fills sequentially
      with no per-call buffering, verified over mixed shapes including 0-d
      and 2-d, and verified again after an intervening ``rng.choice``.
    * The arithmetic is elementwise, so concatenating the operands changes
      no float operation and no rounding.

    ``unpack`` returns views into ONE freshly copied buffer, so the dict a
    worker is handed cannot be aliased by a later proposal, and shapes come
    back exactly as the model declared them (a 0-d parameter comes back as
    a 0-d ARRAY, where the dict path produced a numpy scalar -- strictly
    closer to what the compiled logp wants; see PositionalLogp).
    """

    def __init__(self, raw_start, keys=None):
        self.keys = list(raw_start.keys() if keys is None else keys)
        self.shapes = [np.shape(raw_start[k]) for k in self.keys]
        self.sizes = [int(np.prod(s)) if s else 1 for s in self.shapes]
        offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(int)
        self.total = int(offsets[-1])
        self.slices = [
            (int(a), int(b), sh)
            for a, b, sh in zip(offsets[:-1], offsets[1:], self.shapes)
        ]

    def pack(self, state):
        """dict -> (total,) float64 vector."""
        out = np.empty(self.total, dtype=float)
        for key, (a, b, _) in zip(self.keys, self.slices):
            out[a:b] = np.ravel(np.asarray(state[key], dtype=float))
        return out

    def pack_many(self, states):
        """list of dicts -> (n, total) float64 array."""
        out = np.empty((len(states), self.total), dtype=float)
        for row, state in zip(out, states):
            for key, (a, b, _) in zip(self.keys, self.slices):
                row[a:b] = np.ravel(np.asarray(state[key], dtype=float))
        return out

    def unpack(self, vec):
        """(total,) vector -> dict of arrays in the model's own shapes."""
        buf = np.array(vec, dtype=float, copy=True)
        return {
            key: buf[a:b].reshape(sh)
            for key, (a, b, sh) in zip(self.keys, self.slices)
        }

    def store_draw(self, stored_raw, vec, *index):
        """Write one packed state into the per-variable draw buffers.

        ``index`` is whatever leads the buffer's draw axis -- (chain, draw)
        for the cold group, (rung, chain, draw) for the hot one.
        """
        for key, (a, b, sh) in zip(self.keys, self.slices):
            stored_raw[key][index] = vec[a:b].reshape(sh)

    def propose(self, rng, pop, i, gamma, jitter=DE_JITTER, partners=None):
        """The ter Braak DE-MC move of ``de_proposal``, on packed rows.

        ``pop`` is an (n_chains, total) array; returns a new (total,)
        vector.  Draws exactly what de_proposal draws, in the same order.

        ``partners`` supplies the DIFFERENCE VECTOR's population when it is
        not the same array the base comes from -- ptde_async's snapshot
        archive (review 2.4.20).  The base stays ``pop[i]``, which is the
        point whose logp the acceptance test will compare against; taking
        the base from a stale array instead would propose from a position
        the chain is not at.  Same rng draws either way (one ``_pick_two``
        over an equal-length population, one ``standard_normal``), so the
        bit stream is unchanged and ``partners=pop`` is exactly the old
        behaviour.
        """
        src = pop if partners is None else partners
        j1, j2 = _pick_two(rng, len(src), i)
        step = gamma * (src[j1] - src[j2])
        if jitter:
            step = step + jitter * rng.standard_normal(self.total)
        return pop[i] + step


def de_span_floor(n_params):
    """Smallest DE population that can span parameter space: n_params + 2.

    A DE proposal for member i draws its difference vector from the OTHER
    members, so n - 1 members span at most n - 2 directions and it takes
    n >= n_params + 2 to reach every direction at all.  ONE definition, because
    the same number gates two different quantities -- the CHAIN count
    (warn_if_population_degenerate) and the number of UNIQUE SEEDS a
    `overdisperse: false` population is built from
    (warn_if_seed_population_degenerate, review 8.3.3) -- and two constants
    meaning the same thing would drift.
    """
    return n_params + 2


#: What running below ``de_span_floor`` costs, stated wherever it is warned
#: about.  Raw (whitened) scales are ~1 by construction, so escaping the hull
#: on DE_JITTER alone is a random walk of step 1e-4: off-hull displacement
#: goes as jitter*sqrt(steps), and covering ONE whitened sigma therefore takes
#: ~(1/DE_JITTER)**2 = 1e8 accepted steps.  Ergodic in principle, hopeless in
#: practice -- which is the difference between "mixes slowly" and "does not
#: sample that direction", and is why the wording escalates here.
SUBSPACE_CONSEQUENCE = (
    "The DE difference vectors then span a proper SUBSPACE of parameter "
    "space and the only escape is the epsilon jitter (DE_JITTER=1e-4) "
    "alone: off-hull diffusion goes as jitter*sqrt(steps), so covering ONE "
    "whitened sigma takes ~1e8 accepted steps -- ergodic in principle, "
    "hopeless in practice."
)


def warn_if_population_degenerate(n_chains, n_params, label, log):
    """Warn when the DE population cannot span parameter space.

    With n_chains < de_span_floor(n_params) the difference vectors span a
    proper subspace, and the epsilon jitter (DE_JITTER) is the only escape
    from it. The default n_chains = 2 * n_params never triggers this.
    """
    floor = de_span_floor(n_params)
    if n_chains < floor:
        log.warning(
            f"{label}: n_chains={n_chains} < n_params + 2 = {floor}; "
            f"DE difference vectors cannot span parameter space. "
            f"{SUBSPACE_CONSEQUENCE} Raise n_chains (default 2 x n_params)."
        )


def warn_if_seed_population_degenerate(n_unique, n_params, label, log):
    """Warn when an ``overdisperse: false`` start set is built from too few
    distinct seeds.

    Only reachable when the params file declares ``overdisperse: false``:
    every chain then starts exactly at its round-robin seed, so the
    population's affine hull is the hull of the UNIQUE SEEDS, not of
    n_chains points.  Seeding many chains from few unique values is ALLOWED
    -- it is a legitimate way to start a restart -- but it is warned about
    in two tiers, because the two say different things:

      * below 2 * n_params (the default chain count, and ter Braak's mixing
        recommendation, so this tier has headroom) it is a MIXING complaint:
        DE has few difference vectors to choose from and explores slowly.
      * below de_span_floor(n_params) it stops being a mixing complaint at
        all -- the population cannot span parameter space at all, with the
        consequence SUBSPACE_CONSEQUENCE states, so some directions are
        effectively never sampled.

    THE CHECK LIVES HERE, AT SAMPLER START, AND NOT IN mkparam, and that is
    not a convenience: ``n_params`` belongs to the NEXT fit's model, which
    may differ from the one that produced the seeds (added data, a changed
    parameterization), so the writer cannot evaluate the threshold at all.

    What this cannot see: K seeds drawn off a chain whose bulk-ESS is n_eff
    are only ~n_eff EFFECTIVELY INDEPENDENT points, so the affine-hull
    argument really applies with n_eff and not with K -- forty seeds off an
    ESS-5 chain span at most a 4-dimensional hull.  And seeds drawn from an
    unconverged or mode-stuck posterior are properly dispersed with respect
    to what was SAMPLED while being badly under-dispersed with respect to
    the TRUE posterior.  No local test on the seed list can detect either,
    which is why mkparam RECORDS the min ESS / max Rhat of the fit its seeds
    came from in the file it writes, for the human to read.
    """
    floor = de_span_floor(n_params)
    remedy = (
        "Write more seeds (mkparam: {n_seeds: N} emits a length-N initval "
        "list), or set `overdisperse: true` in the params file to scatter "
        "the chains around them."
    )
    if n_unique < floor:
        log.warning(
            f"{label}: `overdisperse: false` with only {n_unique} unique "
            f"seed(s) against n_params={n_params}. {n_unique} points span at "
            f"most {max(n_unique - 2, 0)} directions, below the "
            f"n_params + 2 = {floor} needed to span parameter space at all. "
            f"{SUBSPACE_CONSEQUENCE} {remedy}"
        )
    elif n_unique < 2 * n_params:
        log.warning(
            f"{label}: `overdisperse: false` with {n_unique} unique seeds "
            f"against n_params={n_params}. That spans parameter space "
            f"({n_unique} >= n_params + 2 = {floor}) but is below the "
            f"default chain count 2 x n_params = {2 * n_params}, ter Braak's "
            f"mixing recommendation, so DE has few difference vectors to "
            f"choose from and will mix slowly. {remedy}"
        )


# ---------------------------------------------------------------------------
# Compiled conversions (logp is compiled by the caller; see set_worker_globals)
# ---------------------------------------------------------------------------


def compile_conversions(model):
    """Compile the raw -> physical conversion functions ONCE.

    raw_to_phys is the single-sample form, kept for the (rare) eval_timeout
    diagnostic log path, which converts exactly one proposal at a time.
    raw_to_phys_batched vectorizes the same graph over an extra leading
    sample axis (pytensor's vectorize_graph -- adds the batch dim to every
    op in the graph rather than looping in Python) and is what the
    ensemble-start-plot and final posterior conversions use, since those
    can be tens of thousands to millions of samples: the free_RVs +
    deterministics graph is pure elementwise/indexing math (each
    Parameter's physical-unit conversion; verified empirically that no
    deterministic here touches the magnification Ops, which only feed the
    likelihood), so it vectorizes cleanly and cuts what was a
    Python-level per-sample loop (dominant cost: interpreter + pytensor
    call overhead, not the underlying math) down to a handful of batched
    calls.

    Returns (raw_to_phys, raw_to_phys_batched, raw_var_names, out_var_names).
    """
    output_vars = model.free_RVs + model.deterministics
    raw_to_phys = pytensor.function(
        inputs=model.free_RVs,
        outputs=output_vars,
        on_unused_input="ignore",
    )
    batched_inputs = [
        pt.tensor(
            name=f"batched_{v.name}",
            dtype=v.type.dtype,
            shape=(None,) + v.type.shape,
        )
        for v in model.free_RVs
    ]
    raw_to_phys_batched = pytensor.function(
        inputs=batched_inputs,
        outputs=vectorize_graph(
            output_vars, replace=dict(zip(model.free_RVs, batched_inputs))
        ),
        on_unused_input="ignore",
    )
    raw_var_names = [v.name for v in model.free_RVs]  # ordered input names
    out_var_names = [v.name for v in output_vars]  # ordered output names
    return raw_to_phys, raw_to_phys_batched, raw_var_names, out_var_names


def describe_proposal(prop, raw_to_phys, raw_var_names, out_var_names):
    """Render one raw proposal as (physical_params, raw_params) dicts of
    plain lists, for the eval-timeout diagnostic log."""
    raw_vals = [prop[k] for k in raw_var_names]
    phys_vals = raw_to_phys(*raw_vals)
    phys_params = {
        name: np.asarray(val).tolist()
        for name, val in zip(out_var_names, phys_vals)
    }
    raw_params = {k: np.asarray(v).tolist() for k, v in prop.items()}
    return phys_params, raw_params


def log_eval_timeout(
    logger, prefix, eval_timeout, where, n_timed_out, describe
):
    """Log ONE eval-timeout diagnostic for a batch of written-off proposals.

    `describe` is a zero-argument callable rendering the culprit as the
    (physical, raw) pair `describe_proposal` returns.  It is called exactly
    once, here, so a caller that used to render every write-off now pays for
    one.

    FOR THE ASYNC SAMPLER ONLY, and deliberately so.  `ptde_async` scans its
    in-flight set on a wall clock, and a timeout there tears down the WHOLE
    pool: there is no way to kill one hung worker, so every evaluation
    queued behind the hang ages past `eval_timeout` and is written off
    alongside it.  Only the oldest is evidence; the rest are collateral,
    identical in kind and silent about the hang.  `ptde` is NOT the same
    shape -- `_map_logp_timeout` gives each proposal its own deadline, so
    every index it returns really did run long and really is a distinct
    pathological point worth dumping.  Routing it through here would throw
    those away, which is why it still logs per proposal.

    WHY ONLY ONE IS DUMPED.  Dumping each collateral write-off
    rendered ~1400 proposals through `raw_to_phys` and wrote ~4 KB apiece
    PER RECYCLE -- about 1.8 GB per event over one RMDC26 run, written
    TWICE (the run log under `prefix` and the scheduler's stdout).  That
    filled a 95 GB home quota in under three hours and killed all twelve
    array tasks of job 52549712, which then ran on for another one to two
    hours unable to write so much as the traceback saying why.  The count
    is what carries the information the other dumps did not.
    """
    phys_params, raw_params = describe()
    others = (
        f" and {n_timed_out - 1} other in-flight evaluation(s) written off "
        f"with it"
        if n_timed_out > 1
        else ""
    )
    logger.error(
        f"{prefix}: logp call exceeded eval_timeout={eval_timeout:.0f}s "
        f"at {where} -- rejecting this proposal{others}.\n"
        f"  physical params: {phys_params}\n"
        f"  raw params: {raw_params}"
    )


# ---------------------------------------------------------------------------
# Start-population generation + ensemble plots
# ---------------------------------------------------------------------------


class StartEvaluator:
    """Scores start-population candidates, serially or on the sampler pool.

    The start build used to call ``logp_fn`` once per candidate in the main
    process -- 124 chains x 8 rungs plus retries on OGLE-2013-BLG-0341, at
    ~225 s per call, with the sampler's cores idle and no eval_timeout
    (review 2.6.45).  With a pool the candidates of one batch go out
    together, one per worker, each under ``eval_timeout`` (a timed-out
    candidate scores -inf, which the build redraws exactly like a bound
    hit, and the pool is recycled because a hung worker never rejoins).
    Without one (``cores: 1``) it is the old in-process call, and ``width``
    is 1, which makes _make_starts' batches single draws: the serial path
    is the pre-2.6.45 loop, call for call.

    The pool's workers evaluate the logp installed by set_worker_globals,
    which prepare_ptde_run sets to the same ``logp_fn`` it passes here.
    ``pool`` is the live pool after any recycle; the owner reads it back.
    """

    def __init__(
        self, logp_fn, pool=None, cores=1, eval_timeout=None, label="PTDE init"
    ):
        if pool is not None and int(cores) < 2:
            raise ValueError(
                f"StartEvaluator: a pool was passed with cores={cores}; "
                f"create_pool returns a pool only for cores > 1."
            )
        self.logp_fn = logp_fn
        self.pool = pool
        self.cores = int(cores) if pool is not None else 1
        self.eval_timeout = eval_timeout
        self.label = label
        self.n_timed_out = 0

    @property
    def width(self):
        """How many candidates one batch may usefully hold."""
        return self.cores

    def __call__(self, points):
        if self.pool is None:
            return [float(self.logp_fn(p)) for p in points]
        raw, timed_out = _map_logp_timeout(
            self.pool, points, self.eval_timeout
        )
        if _PTDE_COLLECT_TIMING:
            raw = [r[0] for r in raw]
        if timed_out:
            self.n_timed_out += len(timed_out)
            logger.error(
                f"{self.label}: {len(timed_out)} start candidate(s) exceeded "
                f"eval_timeout={self.eval_timeout:.0f}s and score -inf "
                f"(redrawn like a bound hit); recycling the worker pool.  "
                f"First one (raw): {format_raw_proposal(points[timed_out[0]])}"
            )
            self.pool = recycle_pool(self.pool, self.cores)
        return [float(v) for v in raw]


# ---------------------------------------------------------------------------
# Wrap-up evaluations over posterior draws (review 2.6.44)
# ---------------------------------------------------------------------------

# A task (a contiguous range of draws) is sized to take about this long, so
# a fast model is not paying one IPC round trip per microsecond logp.  A
# slower model (one call >= this) gets one draw per task, where the per-call
# eval_timeout is exact.
DRAW_TASK_TARGET_S = 1.0
# A multi-draw task's deadline is eval_timeout PLUS this many times its
# expected legitimate work (m draws x the measured per-draw time), so a hung
# call is still caught within ~eval_timeout and ordinary jitter never is.
DRAW_TASK_SLACK = 10.0
# Wall-clock interval between progress lines (the 2.6.41 probe's cadence).
DRAW_PROGRESS_S = 60.0


def _run_draw_range(task):
    """Pool worker: ``worker(lo, hi)`` over one range of draws, timed.

    ``worker`` is a module-level function (pickled by reference) that reads
    its compiled function and its draws from fork-inherited globals the
    caller set before the pool was created, so a task's IPC payload is two
    integers.  It is NOT wrapped in an except: a failure here is a model or
    bookkeeping bug, and it re-raises in the parent from ``get()``.
    """
    worker, lo, hi = task
    t0 = time.perf_counter()
    out = list(worker(lo, hi))
    return out, time.perf_counter() - t0


def map_draws(worker, n_items, *, cores, eval_timeout, label, log=None):
    """Evaluate ``worker`` over ``n_items`` draws on the sampler's grant.

    The wrap-up passes that re-evaluate the model at every posterior draw
    (lp for a sampler that writes none, the branch weights of a V_c/V_e
    fit, the evidence bridge) used to fork one task per CHAIN (or per
    worker block) with no eval_timeout: one hung call held its whole chain,
    and so the stage, forever, and a run with more chains than cores waited
    a full extra chain for the remainder (review 2.6.44).  Here the draws
    are cut into ranges and dispatched on the same machinery StartEvaluator
    uses -- ``create_pool``, ``_map_logp_timeout``, ``recycle_pool`` -- one
    task per worker in flight, each under its own deadline:

      1. a first batch of single draws, one per worker, measures the
         per-draw time (it is also real work: those draws are done);
      2. the rest go out in ranges of ``m = DRAW_TASK_TARGET_S / t_draw``
         draws (1 for any model slower than that), at most as many as
         keep every worker busy, each under ``eval_timeout`` for m == 1 or
         ``eval_timeout + DRAW_TASK_SLACK * m * t_draw`` for a range;
      3. a range that timed out is re-run ONE DRAW PER TASK under
         ``eval_timeout``, so only the draws that really hang are lost.

    The pool is recycled after any batch with a timeout (a hung worker never
    rejoins).  ``worker(lo, hi)`` must be a module-level function returning
    ``hi - lo`` results and reading its state from globals set BEFORE this
    is called (create_pool forks).  Serial (``cores`` resolving to 1) is one
    in-process ``worker(0, n_items)``: there is nothing to time out against,
    which ``warn_serial_eval_timeout`` says.

    Returns ``(results, timed_out)``: ``results[i]`` is draw i's output, or
    None for a draw that outlasted ``eval_timeout``; ``timed_out`` is the
    sorted list of those indices.  The caller reports them -- a timed-out
    draw is never silently dropped.  Which range a draw lands in changes
    no value: every draw is the same pure function of its inputs.
    """
    log = logger if log is None else log
    n_items = int(n_items)
    if n_items == 0:
        return [], []
    pool, n_proc = create_pool(cores, n_items, label, log)
    warn_serial_eval_timeout(eval_timeout, pool, n_proc, label, log)
    if pool is None:
        return list(worker(0, n_items)), []

    results = [None] * n_items
    timed_out = []
    t_start = time.monotonic()
    state = {"done": 0, "last": t_start}
    log.debug(
        f"{label}: {n_items} draw(s) on {n_proc} worker(s), "
        + (
            f"each logp call under eval_timeout={float(eval_timeout):g}s"
            if eval_timeout is not None
            else "no eval_timeout (a hung call is not written off)"
        )
    )

    cadence = ProgressCadence()

    def _progress(force=False):
        now = time.monotonic()
        if not force and now - state["last"] < DRAW_PROGRESS_S:
            return
        state["last"] = now
        # Every line to the file log; one per INFO_PROGRESS_S (and the
        # closing one) to the console (docs/logging.md).
        level = cadence.level(force=force)
        done = state["done"]
        el = now - t_start
        eta = (
            f", ETA {el * (n_items - done) / done:.0f} s"
            if 0 < done < n_items
            else ""
        )
        log.log(
            level,
            f"{label}: {done}/{n_items} draw(s) evaluated, "
            f"{len(timed_out)} timed out, {el:.0f} s{eta}",
        )

    def _batches(ranges, timeout):
        """Run ranges, n_proc in flight; return (timed-out ranges, s/draw)."""
        nonlocal pool
        lost, per_draw = [], []
        for b in range(0, len(ranges), n_proc):
            batch = ranges[b : b + n_proc]
            out, to = _map_logp_timeout(
                pool,
                [(worker, lo, hi) for lo, hi in batch],
                timeout,
                fn=_run_draw_range,
            )
            to = set(to)
            for j, (lo, hi) in enumerate(batch):
                if j in to:
                    lost.append((lo, hi))
                    continue
                vals, dt = out[j]
                if len(vals) != hi - lo:
                    raise RuntimeError(
                        f"{label}: the worker returned {len(vals)} result(s) "
                        f"for the {hi - lo} draw(s) [{lo}, {hi})"
                    )
                results[lo:hi] = vals
                per_draw.append(dt / (hi - lo))
                state["done"] += hi - lo
            if to:
                log.debug(
                    f"{label}: {len(to)} task(s) exceeded their deadline "
                    f"({timeout:.0f} s); recycling the worker pool."
                )
                pool = recycle_pool(pool, n_proc)
            _progress()
        return lost, per_draw

    try:
        n_first = min(n_proc, n_items)
        lost, per_draw = _batches(
            [(i, i + 1) for i in range(n_first)], eval_timeout
        )
        timed_out.extend(lo for lo, _hi in lost)
        t_draw = float(np.median(per_draw)) if per_draw else np.inf
        rest = n_items - n_first
        if rest > 0:
            if not np.isfinite(t_draw) or t_draw >= DRAW_TASK_TARGET_S:
                m = 1
            else:
                m = max(
                    1,
                    min(
                        int(DRAW_TASK_TARGET_S / max(t_draw, 1e-9)),
                        -(-rest // n_proc),
                    ),
                )
            if eval_timeout is None:
                timeout = None
            elif m == 1:
                timeout = float(eval_timeout)
            else:
                timeout = float(eval_timeout) + DRAW_TASK_SLACK * m * t_draw
            ranges = [
                (lo, min(lo + m, n_items)) for lo in range(n_first, n_items, m)
            ]
            lost, _ = _batches(ranges, timeout)
            singles = []
            for lo, hi in lost:
                if hi - lo == 1:
                    timed_out.append(lo)
                else:
                    singles.extend((i, i + 1) for i in range(lo, hi))
            if singles:
                log.debug(
                    f"{label}: re-running the {len(singles)} draw(s) of "
                    f"{len(lost)} timed-out range(s) one per task, so only "
                    f"the draws that hang are lost."
                )
                lost, _ = _batches(singles, eval_timeout)
                timed_out.extend(lo for lo, _hi in lost)
    finally:
        _shutdown_pool(pool)
    timed_out.sort()
    if timed_out:
        log.error(
            f"{label}: {len(timed_out)} of {n_items} draw(s) exceeded "
            f"eval_timeout={float(eval_timeout):g}s and were not evaluated "
            f"(first: draw {timed_out[0]})."
        )
    _progress(force=time.monotonic() - t_start >= DRAW_PROGRESS_S)
    return results, timed_out


def _make_starts(
    n_chains,
    raw_starts,
    logp_fn,
    rng,
    seed_indices=None,
    system=None,
    raw_scales=None,
    overdisperse=None,
    dispersion=None,
    label="PTDE init",
    probe_cache=None,
    *,
    evaluator=None,
    seed_lp_cache=None,
    start_lps=None,
):
    """Generate n_chains starting points near one or more seeds (P4).

    `raw_starts` is a single raw-start dict (legacy) or a LIST of K raw-start
    dicts (multi-seed sampling). Chains are assigned to seeds round-robin
    (chain j -> seed j % K); the first chain of each seed group starts exactly
    at that seed's solved point, the rest jitter around their seed's center.

    ``overdisperse`` is the params file's declaration of whether its seeds
    still want scattering (review 8.3.3); ``None`` reads it off the system,
    where an ABSENT key means True.  It exists because K seeds mean one of
    exactly two things and nothing here can tell them apart at run time --
    K modes a user is trying, each of which wants dispersing, or K posterior
    draws off a finished fit, which are already dispersed -- so the WRITER
    declares it instead of the reader guessing.  False means "use these seeds
    exactly as they are": every chain starts at its round-robin seed with no
    jitter at all.  It RAISES on a single seed (every chain would start at the
    identical point, every difference vector would be exactly zero) and warns
    in two tiers when the unique-seed count is small
    (warn_if_seed_population_degenerate).

    Mirrors EXOFASTv2: scatter chains by factor x scale where
    factor = min(sqrt(500/n_params), 3), accept any finite logp (no proximity
    threshold), and apply exponential decay only when proposals hit hard prior
    boundaries (lp=-inf).  Raises RuntimeError if a chain cannot be initialized
    within max_iter retries, and ValueError if the logp is NaN AT a seed it
    evaluates exactly (review 2.4.23: a NaN is a model bug, not a bound, so
    it is not jittered away); NaN jitter draws are redrawn like bound hits
    but counted separately and reported at ERROR.

    The scatter is delegated to `system.jitter_raw_start` when the system
    provides it, which draws in physical space from a Gaussian truncated to
    each parameter's bounds.  Scattering in raw space instead saturates the
    logit transform and starts a large fraction of chains pinned at the bounds
    (31.5% within 1% of a bound for a parameter whose logp is flat out to them,
    against uniform's 2.0%); see System.jitter_raw_start.  Systems without that
    method (minimal test stubs) fall back to the historical raw-space jitter.

    ``raw_scales`` (optional) is the per-element dispersion scale in current
    raw units, as measured by the startup whitening pass (run.py passes
    whiten_report["raw_scales"]).  When given, the probe is skipped entirely
    -- the model was just whitened against the very same start, so re-probing
    would re-derive ~1.0 everywhere at n_elements x O(10) logp calls.  When
    absent (measure_scales: false, or standalone use), the probe runs as
    before.

    ``probe_cache`` (optional, a dict) lets several calls around the SAME
    seed share one probe: an empty dict is filled with this call's
    ``(map_lp, scales)``, a filled one is used instead of probing.
    build_rung_populations passes one per run, because the probe is a
    deterministic function of (seed 0, logp_fn) -- no RNG, no temperature --
    and re-running it per rung re-derived the identical scales at
    n_elements x O(10) serial logp calls each: on the ob09020 integration
    test (58 raw elements, 2 rungs) that was half of the fixture's cost.

    ``evaluator`` (a StartEvaluator; default: serial calls of ``logp_fn``)
    scores the candidates, and the scale probe, when it runs, gets its
    cores and eval_timeout.  Jitter draws go to it in BATCHES drawn in
    exactly the order the one-at-a-time loop draws them: a batch is either
    the next chains' first tries (speculating that each succeeds) or the
    current chain's next retries (speculating that each fails), the rng
    state is saved after every draw, and at the first outcome that breaks
    the speculation the rest of the batch is discarded and the rng rewound
    to just after the last draw actually used.  The population is
    therefore bit-identical for any pool width; a width of 1 IS the serial
    loop (review 2.6.45).

    ``seed_lp_cache`` (optional, a dict seed-index -> lp) shares the seeds'
    own logps across calls around the same seeds, as ``probe_cache`` shares
    the probe: every rung's exact-start chains sit at the same seeds.

    ``start_lps`` (optional, a list) is extended with the logp of every
    returned start, in order -- each start was accepted on that very
    number, so report_rung_dispersion needs no evaluation of its own.

    Returns (starts, chain_seed_index) where chain_seed_index[j] is the original
    seed index that chain j was drawn from (for trace-attr provenance).
    """
    if isinstance(raw_starts, dict):
        raw_starts = [raw_starts]
    K = len(raw_starts)
    if seed_indices is None:
        seed_indices = list(range(K))

    if overdisperse is None:
        overdisperse = getattr(system, "overdisperse", True)
    overdisperse = bool(overdisperse)
    # Before the probe: this is an input error, and the probe costs
    # n_elements x O(10) logp calls to tell the user nothing they did not
    # already write.
    if not overdisperse and K < 2:
        raise ValueError(
            f"The params file declares `overdisperse: false`, but it carries "
            f"only {K} seed. That declaration means 'use these seeds exactly "
            f"as they are', so every one of the {n_chains} chains would start "
            f"at the IDENTICAL point: every DE difference vector is exactly "
            f"zero and the population can never move apart. Either write "
            f"several seeds (mkparam: {{n_seeds: N}} emits a length-N initval "
            f"list), or set `overdisperse: true` -- which is also what an "
            f"ABSENT `overdisperse:` key means -- to scatter the chains "
            f"around the one seed."
        )

    if evaluator is None:
        evaluator = StartEvaluator(logp_fn, label=label)
    if seed_lp_cache is None:
        seed_lp_cache = {}

    def _seed_lps(wanted):
        missing = [s for s in dict.fromkeys(wanted) if s not in seed_lp_cache]
        if missing:
            got = evaluator([raw_starts[s] for s in missing])
            seed_lp_cache.update(zip(missing, got))
        return [seed_lp_cache[s] for s in wanted]

    # Cap the number of chains that start EXACTLY at a seed. With K ~
    # n_chains (a params.2-style posterior-draw seed set), every chain
    # would otherwise start at a previous-run posterior draw with zero
    # jitter -- and since the DE population's spread IS the proposal
    # generator, the restart could then never explore beyond the previous
    # posterior, entrenching whatever that run missed. At least half the
    # chains always get the factor-scaled jitter.
    max_exact = max(1, n_chains // 2)

    if raw_scales is not None:
        # The seeds the exact-start chains will ask for, scored in ONE batch
        # (a seed with a non-finite lp sends the loop to the next one, which
        # is then scored on demand).  Seed 0 is the "MAP lp" of the log line.
        n_cand = min(K, n_chains) if not overdisperse else min(K, max_exact)
        map_lp = _seed_lps(list(range(max(1, n_cand))))[0]
        scales = {
            k: np.asarray(
                raw_scales.get(k, np.ones_like(np.asarray(v, dtype=float))),
                dtype=float,
            ).reshape(np.shape(v))
            for k, v in raw_starts[0].items()
        }
    elif probe_cache:
        map_lp, scales = probe_cache["map_lp"], probe_cache["scales"]
    else:
        # Probe scales once from seed 0 (the canonical MAP-ish start); the same
        # per-parameter jitter scale is reused around every seed.
        map_lp, scales = _probe_scales(
            raw_starts[0],
            logp_fn,
            cores=evaluator.cores,
            eval_timeout=evaluator.eval_timeout,
        )
        if probe_cache is not None:
            probe_cache["map_lp"], probe_cache["scales"] = map_lp, scales
    # The probe's map_lp is float(logp_fn(raw_starts[0])): seed 0's own lp.
    seed_lp_cache.setdefault(0, map_lp)
    n_params = sum(v.size for v in raw_starts[0].values())
    # ``dispersion`` is the ABSOLUTE per-rung value from
    # resolve_start_dispersion (review 8.4.7).  None keeps the pre-8.4.7
    # rule verbatim, so every caller that does not pass it -- and
    # de_metropolis, which has no ladder at all -- is bit-identical.
    factor = (
        legacy_dispersion(n_params)
        if dispersion is None
        else float(dispersion)
    )
    max_iter = 1000

    _jitter = (
        getattr(system, "jitter_raw_start", None)
        if system is not None
        else None
    )
    logger.debug(
        f"{label}: MAP lp={map_lp:.1f}, n_params={n_params}, factor={factor:.2f}, "
        f"jitter={'physical (truncated)' if _jitter else 'raw (fallback)'}"
        + (
            f", {K} seeds (round-robin over {n_chains} chains)"
            if K > 1
            else ""
        )
    )

    starts = []
    chain_seed_index = []
    seed_seen = set()
    n_exact = 0
    # Rejected jitter draws, by CAUSE (review 2.4.23): -inf is a hard bound
    # and the retry loop exists for it; NaN is a model bug that the same
    # loop used to absorb silently, shaping the START population away from
    # the NaN region with nothing in the log.  Counting either draws no
    # random number, so a model that never NaNs builds the same starts.
    n_bound_hits = 0
    n_nan_hits = 0
    first_nan = None
    if overdisperse:
        if K > max_exact:
            logger.debug(
                f"PTDE init: {K} seeds > {max_exact} exact-start budget "
                f"(half the {n_chains} chains); the rest start jittered around "
                f"their seed to keep restart overdispersion."
            )
    else:
        # The writer declared these seeds already dispersed, so the budget
        # above does not apply: EVERY chain starts exactly at its round-robin
        # seed.  The population's affine hull is therefore the hull of the
        # UNIQUE seeds, which is what the two-tier warning measures.
        logger.debug(
            f"PTDE init: `overdisperse: false` -- all {n_chains} chains start "
            f"exactly at their round-robin seed (no jitter), from {K} seeds."
        )
        warn_if_seed_population_degenerate(K, n_params, "PTDE init", logger)

    def _wants_exact(jj, seen):
        return not overdisperse or (
            (jj % K) not in seen and n_exact < max_exact
        )

    def _draw(center, niter):
        eff = factor / np.exp(niter / 1000.0)
        if _jitter is not None:
            return _jitter(center, scales, eff, rng)
        return {
            k: v + eff * scales[k] * rng.standard_normal(v.shape)
            for k, v in center.items()
        }

    width = max(1, int(evaluator.width))
    j = 0  # the chain being placed
    niter = 0  # jitter draws chain j has already spent
    jittering = False  # chain j has left (or skipped) the exact branch
    while j < n_chains:
        s = j % K
        center = raw_starts[s]
        # First chain of each seed group starts exactly at the solved seed
        # (up to the overdispersion budget above); with overdisperse false,
        # every chain does.
        if not jittering:
            if _wants_exact(j, seed_seen):
                lp0 = _seed_lps([s])[0]
                if np.isnan(lp0):
                    # A seed is a point the user or the relaxation engine
                    # CLAIMS is a valid start.  -inf there is a seed outside
                    # the support, which jittering can repair; NaN is the
                    # model failing to evaluate at the claimed start, and
                    # jittering away from it would hide exactly the bug a
                    # NaN reports.
                    raise ValueError(
                        f"{label}: the model's logp is NaN at seed "
                        f"{seed_indices[s]} exactly (not -inf: this is not a "
                        f"bound hit but a model that cannot evaluate its own "
                        f"start -- a 0*inf / where-trap or an unguarded "
                        f"sqrt/log).  Raw seed: {format_raw_proposal(center)}"
                    )
                if np.isfinite(lp0):
                    starts.append({k: v.copy() for k, v in center.items()})
                    chain_seed_index.append(seed_indices[s])
                    if start_lps is not None:
                        start_lps.append(lp0)
                    seed_seen.add(s)
                    n_exact += 1
                    logger.debug(
                        f"PTDE init chain {j}: exact seed {seed_indices[s]} "
                        f"(lp={lp0:.1f})"
                    )
                    j += 1
                    continue
                logger.warning(
                    f"PTDE init: seed {seed_indices[s]} exact start has "
                    f"non-finite lp; jittering to find a finite start."
                )
            jittering, niter = True, 0

        # One batch of jitter draws, in the serial loop's own draw order.
        # A chain that has already failed speculates on failing again (its
        # next retries); otherwise the batch speculates that every draw
        # succeeds (the following chains' first tries), stopping before a
        # chain that would take the exact branch instead.
        retrying = niter > 0
        if retrying:
            plan = [(j, n) for n in range(niter, min(niter + width, max_iter))]
        else:
            plan = [(j, 0)]
            seen = seed_seen | {s}
            jj = j + 1
            while len(plan) < width and jj < n_chains:
                if _wants_exact(jj, seen):
                    break
                plan.append((jj, 0))
                seen.add(jj % K)
                jj += 1
        props, states = [], []
        for jc, n in plan:
            props.append(_draw(raw_starts[jc % K], n))
            states.append(rng.bit_generator.state)
        lps = evaluator(props)

        for e, ((jc, n), prop, lp) in enumerate(zip(plan, props, lps)):
            sc = jc % K
            if np.isnan(lp):
                n_nan_hits += 1
                if first_nan is None:
                    first_nan = prop
            elif not np.isfinite(lp):
                n_bound_hits += 1
            if np.isfinite(lp):
                starts.append(prop)
                chain_seed_index.append(seed_indices[sc])
                if start_lps is not None:
                    start_lps.append(lp)
                seed_seen.add(sc)
                logger.debug(
                    f"PTDE init chain {jc} (seed {seed_indices[sc]}): accepted "
                    f"after {n} retries (lp={lp:.1f}, dlp={lp - map_lp:.1f})"
                )
                j, niter, jittering = jc + 1, 0, False
                as_planned = not retrying
            else:
                if n % 200 == 0 and n > 0:
                    logger.warning(
                        f"PTDE init chain {jc}: {n} retries still seeking "
                        f"finite lp (eff={factor / np.exp(n / 1000.0):.3g})"
                    )
                j, niter, jittering = jc, n + 1, True
                if niter >= max_iter:
                    raise RuntimeError(
                        f"PTDE chain {jc} initialization failed after "
                        f"{max_iter} retries ({n_bound_hits} jitter draws so "
                        f"far hit -inf, {n_nan_hits} returned NaN).  Check "
                        f"initval/bounds in your params.yaml -- a parameter "
                        f"may be starting outside its prior bounds"
                        + (
                            "; the NaNs are a model bug, not a bound."
                            if n_nan_hits
                            else "."
                        )
                    )
                as_planned = retrying
            if not as_planned and e + 1 < len(plan):
                # The rest of the batch was drawn for an outcome that did
                # not happen: discard it and rewind the rng to just after
                # this draw, where the serial loop would stand.
                rng.bit_generator.state = states[e]
                break
    if n_nan_hits:
        logger.error(
            f"{label}: {n_nan_hits} jitter draw(s) returned a NaN logp and "
            f"were redrawn ({n_bound_hits} others hit -inf, i.e. a hard "
            f"bound).  A NaN is a model bug, not a bound, and redrawing "
            f"shaped the start population away from that region.  First "
            f"NaN draw (raw): {format_raw_proposal(first_nan)}"
        )
    elif n_bound_hits:
        logger.debug(
            f"{label}: {n_bound_hits} jitter draw(s) hit -inf (hard bound) "
            f"and were redrawn; no NaN."
        )
    # Over-dispersion is what makes Rhat mean anything; measure it once, on
    # the population that will actually run (review 2.4.5).
    warn_if_starts_underdispersed(starts, scales, label, logger)
    return starts, chain_seed_index


def resolve_start_population(
    model,
    system,
    n_chains,
    logp_fn,
    rng,
    raw_start,
    initvals=None,
    raw_starts=None,
    seed_indices=None,
    raw_scales=None,
    overdisperse=None,
    dispersion=None,
    label="PTDE init",
):
    """Resolve the T=1 chain starts: explicit initvals, or multi-seed
    round-robin via _make_starts (P4).

    raw_starts/seed_indices come from run.py when available; else fall back
    to system.get_raw_starts, and further to a bare raw_start (single start)
    for minimal test/system stubs that don't implement get_raw_starts at all.

    ``overdisperse`` (None -> read off the system, where an absent params-file
    key means True) is forwarded to _make_starts; the explicit-``initvals``
    bypass ignores it, since that list already IS one start per chain and
    nothing here has ever scattered it.

    The explicit-``initvals`` bypass RAISES on a length mismatch rather than
    asserting it: `python -O` compiles an assert out entirely, and the list
    is consumed positionally (start j becomes chain j), so a wrong-length
    list would silently pair chains with the wrong starts -- or, shorter
    than n_chains, hand the sampler a population it then indexes past.

    Returns (t1_starts, chain_seed_index).
    """
    if initvals is not None:
        if len(initvals) != n_chains:
            raise ValueError(
                f"initvals has {len(initvals)} start(s) but there are "
                f"{n_chains} chains per rung; the list is consumed "
                f"positionally, so it must have exactly one entry per "
                f"chain. Pass n_chains={len(initvals)}, or omit initvals to "
                f"start from the solved point."
            )
        return initvals, [0] * n_chains
    if raw_starts is None:
        if hasattr(system, "get_raw_starts"):
            raw_starts, seed_indices = system.get_raw_starts(model)
        else:
            raw_starts, seed_indices = [raw_start], [0]
    return _make_starts(
        n_chains,
        raw_starts,
        logp_fn,
        rng,
        seed_indices,
        system=system,
        raw_scales=raw_scales,
        overdisperse=overdisperse,
        dispersion=dispersion,
        label=label,
    )


def build_rung_populations(
    model,
    system,
    n_chains,
    logp_fn,
    rng,
    raw_start,
    temperatures,
    dispersion_spec=None,
    *,
    initvals=None,
    raw_starts=None,
    seed_indices=None,
    raw_scales=None,
    overdisperse=None,
    n_params=None,
    log=logger,
    evaluator=None,
):
    """One start population PER RUNG, each at its own dispersion (8.4.7).

    Before this, both PTDE variants resolved a single T=1 population and
    REPLICATED it verbatim to every rung ("hotter chains spread quickly
    during tune") -- so there was no per-rung dispersion to set and nothing
    per-rung to check.  This generates each rung's population at the
    dispersion ``resolve_start_dispersion`` gives it, and reports spread and
    start logp per rung.

    Rung 0 IS the T=1 population and is returned separately, because it is
    what the ensemble start plots and ``chain_seed_index`` describe.  It is
    drawn FIRST from ``rng``, so a run whose rung-0 dispersion matches the
    old rule draws exactly the numbers it used to.

    ``initvals`` is one explicit start per chain and has never been
    scattered, so it cannot be dispersed per rung: every rung gets the same
    list.  An EXPLICIT non-flat request alongside it is refused rather than
    silently ignored; the non-flat DEFAULT is not, since raising on that
    would break every existing initvals run.

    ``evaluator`` (a StartEvaluator, default serial) scores every
    candidate; prepare_ptde_run hands it the sampler's pool and
    eval_timeout, so the build runs on the cores the sampler will use
    rather than one at a time in the main process (review 2.6.45).

    Returns ``(t1_starts, chain_seed_index, populations, dispersions, desc)``
    where ``populations`` is a list of per-rung start lists.
    """
    temps = np.asarray(temperatures, dtype=float)
    if temps.ndim == 0:
        temps = temps.reshape(1)
    n_rungs = int(temps.size)

    # Resolve the seeds FIRST: every rung disperses around the same seeds,
    # and n_params is read off them rather than guessed from raw_start
    # (which may be a bare dict or a list depending on the caller).
    if raw_starts is None and initvals is None:
        if hasattr(system, "get_raw_starts"):
            raw_starts, seed_indices = system.get_raw_starts(model)
        else:
            raw_starts, seed_indices = [raw_start], [0]
    if n_params is None:
        ref = raw_starts[0] if raw_starts else raw_start
        n_params = sum(int(np.asarray(v).size) for v in ref.values())

    dispersions, desc = resolve_start_dispersion(
        dispersion_spec, temps, n_params, log=log
    )

    if initvals is not None:
        # Only an EXPLICIT non-flat request is a contradiction.  The DEFAULT
        # is non-flat (3*sqrt(T)), and raising on it would break every
        # existing initvals run -- which is not a ruling anybody made.
        asked_explicitly = dispersion_spec is not None and not (
            isinstance(dispersion_spec, str)
            and dispersion_spec.lower() == "auto"
        )
        if asked_explicitly and not np.allclose(dispersions, dispersions[0]):
            raise ValueError(
                "start_dispersion asks for different dispersion per rung, but "
                "`initvals` supplies one explicit start per chain and has "
                "never been scattered -- there is nothing to disperse. Drop "
                "one of the two."
            )
        t1_starts, chain_seed_index = resolve_start_population(
            model,
            system,
            n_chains,
            logp_fn,
            rng,
            raw_start,
            initvals=initvals,
            raw_starts=raw_starts,
            seed_indices=seed_indices,
            raw_scales=raw_scales,
            overdisperse=overdisperse,
        )
        return (
            t1_starts,
            chain_seed_index,
            [t1_starts for _ in range(n_rungs)],
            dispersions,
            desc + " (initvals: one start per chain, replicated)",
        )

    log.debug(
        f"PTDE start dispersion: {desc}, {n_rungs} rung(s), "
        f"T=1 {dispersions[0]:.3g} -> T={temps[-1]:.3g} {dispersions[-1]:.3g} "
        f"(probe-scale units)"
    )

    populations = []
    # Every rung disperses around the same seed 0 with the same logp_fn, so
    # the scale probe (when raw_scales was not handed in) is measured ONCE
    # and shared; see _make_starts' probe_cache.
    probe_cache = {}
    seed_lp_cache = {}
    rung_lps = []
    if evaluator is None:
        evaluator = StartEvaluator(logp_fn)
    for k in range(n_rungs):
        lps_k = []
        starts, idx = _make_starts(
            n_chains,
            raw_starts,
            logp_fn,
            rng,
            seed_indices,
            system=system,
            raw_scales=raw_scales,
            overdisperse=overdisperse,
            dispersion=float(dispersions[k]),
            label="PTDE init" if k == 0 else f"PTDE init rung {k}",
            probe_cache=probe_cache,
            evaluator=evaluator,
            seed_lp_cache=seed_lp_cache,
            start_lps=lps_k,
        )
        populations.append(starts)
        rung_lps.append(lps_k)
        if k == 0:
            t1_starts, chain_seed_index = starts, idx

    scales_for_report = None
    if raw_scales is not None:
        scales_for_report = {
            k: np.asarray(
                raw_scales.get(k, np.ones_like(np.asarray(v, dtype=float))),
                dtype=float,
            ).reshape(np.shape(v))
            for k, v in raw_starts[0].items()
        }
    report_rung_dispersion(
        populations, scales_for_report, temps, rung_lps, log
    )
    return t1_starts, chain_seed_index, populations, dispersions, desc


def plot_start_ensemble(
    system,
    t1_starts,
    raw_to_phys_batched,
    raw_var_names,
    out_var_names,
    plot_prefix,
    log,
):
    """Ensemble start plots (T=1 starts only; raw -> physical via the
    batched fn). No-op when plot_prefix is None."""
    if plot_prefix is None:
        return
    log.debug("Generating ensemble start plots...")
    batched_vals = raw_to_phys_batched(
        *[np.stack([s[k] for s in t1_starts], axis=0) for k in raw_var_names]
    )
    internal_starts = [
        {
            name: np.asarray(val)[i]
            for name, val in zip(out_var_names, batched_vals)
        }
        for i in range(len(t1_starts))
    ]
    for comp in system.active_components.values():
        comp.plot(
            system,
            internal_starts,
            filename_prefix=plot_prefix + "_start_ensemble",
        )


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------


def install_stop_handlers(handler):
    """Route SIGINT/SIGTERM (and Windows SIGBREAK) to `handler`.

    SIGTERM gets the same handler as SIGINT so a batch scheduler (e.g.
    `qsig -s SIGTERM <job_id>` / `kill -TERM <pid>`) can request the same
    graceful stop-after-this-step behavior as a Ctrl+C at a terminal,
    instead of Python's default SIGTERM action (immediate termination,
    discarding whatever draws were already collected).  Windows delivers
    the GUI's stop request as CTRL_BREAK_EVENT, which arrives as SIGBREAK
    rather than SIGINT (see gui/runner.py); without wiring it the request
    is received and silently ignored.

    Returns an opaque token for restore_stop_handlers.
    """
    old_sigint = signal.signal(signal.SIGINT, handler)
    old_sigterm = signal.signal(signal.SIGTERM, handler)
    old_sigbreak = (
        signal.signal(signal.SIGBREAK, handler)
        if hasattr(signal, "SIGBREAK")
        else None
    )
    return old_sigint, old_sigterm, old_sigbreak


def restore_stop_handlers(token):
    old_sigint, old_sigterm, old_sigbreak = token
    signal.signal(signal.SIGINT, old_sigint)
    signal.signal(signal.SIGTERM, old_sigterm)
    if old_sigbreak is not None:
        signal.signal(signal.SIGBREAK, old_sigbreak)


# ---------------------------------------------------------------------------
# Runaway-lp guard
# ---------------------------------------------------------------------------


class LpPlausibilityGuard:
    """Warn ONCE when a T=1 chain's accepted lp exceeds the plausibility
    ceiling.

    A T=1 chain's lp this large always indicates a model bug (an unbounded/
    uncancelled logp term), never real physics -- no finite dataset's logp
    reaches 1e12. PTDE accepts on lp_new > lp_old, so such a bug is a
    ratchet: once a chain's lp is inflated this way it can only climb
    further, wasting the rest of the run (see examples/DC2018_128, a real
    occurrence of exactly this failure mode). Warn once so it's noticed
    immediately rather than discovered post-hoc via identify_modes, which
    rejects draws on the same ceiling (outputs.modes.DEFAULT_LP_ABS_MAX).
    """

    def __init__(self, ceiling, label, log):
        self.ceiling = DEFAULT_LP_ABS_MAX if ceiling is None else ceiling
        self.label = label
        self.log = log
        self.warned = False

    def check(self, chain_i, lp):
        """Call with every ACCEPTED T=1 (chain index, lp)."""
        if self.warned or abs(lp) <= self.ceiling:
            return
        self.log.warning(
            f"{self.label}: T=1 chain {chain_i} lp={lp:.3e} exceeds "
            f"the plausibility ceiling "
            f"(|lp| > {self.ceiling:g}); this "
            "almost always means a model bug (e.g. an "
            "unbounded logp term), not physics -- since "
            "PTDE only accepts lp increases, this chain "
            "will likely keep climbing for the rest of the "
            "run. See outputs.modes.identify_modes, which "
            "rejects draws on the same ceiling post-hoc."
        )
        self.warned = True


# ---------------------------------------------------------------------------
# Posterior assembly + diagnostics reports
# ---------------------------------------------------------------------------


def assemble_inference_data(
    stored_raw,
    stored_lp,
    actual_draws,
    n_chains,
    raw_start,
    raw_var_names,
    out_var_names,
    raw_to_phys_batched,
    chain_seed_index,
    label,
    log,
    nthin=1,
):
    """Convert the stored T=1 raw draws to physical space and build the
    arviz.InferenceData (posterior + sample_stats.lp + multi-seed attrs).

    Flattens (n_chains, draws) -> (n_total,) per raw variable and runs the
    batched converter in chunks (bounds memory for large n_params/draws;
    chunk_size is independent of param count/shape, only of sample count).

    ``actual_draws`` counts STORED draws.  With ``nthin`` > 1 those are the
    in-memory-thinned draws 0, nthin, 2*nthin, ..., and the `draw`
    coordinate carries those true draw numbers -- the coordinate save-time
    `sel` thinning used to leave -- so the trace plots keep plotting
    against the sampler's real draw count.
    """
    log.debug(
        f"{label}: converting {n_chains} x {actual_draws} draws to "
        f"physical space..."
    )
    n_total = n_chains * actual_draws
    flat_raw = {
        k: stored_raw[k][:, :actual_draws].reshape(
            (n_total,) + raw_start[k].shape
        )
        for k in raw_var_names
    }
    chunk_size = 20000
    out_chunks = {name: [] for name in out_var_names}
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        chunk_out = raw_to_phys_batched(
            *[flat_raw[k][start:end] for k in raw_var_names]
        )
        for name, val in zip(out_var_names, chunk_out):
            out_chunks[name].append(np.asarray(val, dtype=float))

    # assemble posterior dict: (n_chains, draws, ...) per variable
    posterior_dict = {}
    for name in out_var_names:
        arr = np.concatenate(out_chunks[name], axis=0)  # (n_total, ...)
        # The batched converter already returns each variable at (n_total,) +
        # its own model shape, so keep that shape exactly -- no squeeze.  A
        # trailing length-1 dim here is a real one-element vector (a lone
        # star's teffsed), and PyMC-built traces keep it (`<var>_dim_0: 1`).
        # The squeeze that used to be here dated from a per-sample path that
        # padded scalars to (1,); on this path it could only flatten those
        # vectors, so PTDE traces disagreed in shape with every other
        # sampler's and NextGen's SED plot indexed a scalar per star.
        posterior_dict[name] = arr.reshape(
            (n_chains, actual_draws) + arr.shape[1:]
        )

    # nthin == 1 keeps az.from_dict's default coordinate, untouched.
    coords = (
        {"draw": np.arange(actual_draws) * int(nthin)} if nthin > 1 else None
    )
    idata = az.from_dict(
        {
            "posterior": posterior_dict,
            "sample_stats": {"lp": stored_lp[:, :actual_draws]},
        },
        coords=coords,
    )

    # Multi-seed provenance (P4): record which solved seed each T=1 chain was
    # started from.  With seeded starts, occupancy weights are initialization
    # artifacts BY DESIGN unless chains mix, so downstream reporting must be
    # able to say "chains 0-3 at seed 0, 4-7 at seed 1".
    # TODO(P4): surface this in outputs/modes.py ModeReport once chains->modes
    # attribution is wired; for now the per-chain attr is the source of truth.
    idata.posterior.attrs["chain_seed_index"] = list(chain_seed_index)
    if len(set(chain_seed_index)) > 1:
        log.debug(
            f"{label} multi-seed provenance (chain -> seed): "
            f"{list(chain_seed_index)}"
        )
    return idata


# Draws allocated per growth step (see grow_draw_storage).  Large enough
# that the reallocation is rare (one per 10k draws/chain), small enough that
# a run stopped early has not reserved a trace it never wrote.
DRAW_CHUNK = 10000


# ---------------------------------------------------------------------------
# In-memory thinning of the T=1 draws (`sampler: {nthin: N}`, review 6.4.7)
#
# Both PTDE loops keep only every nthin-th post-tune T=1 draw -- draw
# numbers 0, nthin, 2*nthin, ... counted from the first post-tune draw, the
# same draws run.py's save-time `sel(draw=slice(None, None, nthin))` keeps
# -- at buffer index draw // nthin.  nthin used to act only at the save, so
# the buffers held EVERY draw: ~190 kB/draw on a ~40-parameter fit, and four
# nthin=10, draws=100000 fits were killed at 19-24 GB on a 30 GB machine.
#
# The trace a PTDE sampler returns is therefore already thinned, and says
# so with posterior.attrs[NTHIN_IN_MEMORY_ATTR]; run._save_sampled_trace
# reads that marker so it does not thin the same groups a second time.
# Every other sampler (NUTS, numpyro, blackjax, nutpie, demc) returns no
# marker and is still thinned at the save.  The marker covers exactly
# IN_MEMORY_THINNED_GROUPS: the hot-rung group has its own thinning
# (store_hot_chains) and is left to the save exactly as before.
# ---------------------------------------------------------------------------

NTHIN_IN_MEMORY_ATTR = "nthin_in_memory"
IN_MEMORY_THINNED_GROUPS = ("posterior", "sample_stats")


def validate_nthin(nthin, label):
    """Return ``nthin`` as a plain int >= 1, or raise naming the sampler.

    An integer type is required (a bool is refused): a float or a string
    here is a caller bug, and silently truncating 2.5 to 2 would store a
    different trace than the one asked for.
    """
    if isinstance(nthin, bool) or not isinstance(nthin, (int, np.integer)):
        raise TypeError(
            f"{label}: nthin must be an integer >= 1, got {nthin!r}"
        )
    if nthin < 1:
        raise ValueError(f"{label}: nthin must be >= 1, got {nthin}")
    return int(nthin)


def n_stored_draws(n_draws, nthin):
    """How many of the first ``n_draws`` post-tune draws are stored:
    ceil(n_draws / nthin), i.e. draws 0, nthin, 2*nthin, ... below n_draws."""
    return -(-int(n_draws) // int(nthin))


def grow_draw_storage(stored_raw, stored_lp, needed, chunk=DRAW_CHUNK):
    """Ensure the T=1 draw buffers hold `needed` draws per chain; grow if not.

    The buffers used to be allocated at the FULL configured draw count up
    front, which is wrong in both directions once `draws` is large.  A run
    that stops on convergence, maxtime or a user interrupt has reserved --
    and, being np.zeros, touched -- the whole thing regardless: at
    draws=252600 on a 27-parameter model that is ~1.6 GB of resident memory
    for draws the run will never take (review 6.4.5).

    Grows by whole chunks with np.resize-free concatenation on the DRAW axis,
    and mutates the dict in place, because the same dict object is handed to
    the GUI progress callback and to _check_convergence by reference.  The
    caller must therefore re-read `stored_lp` from the return value -- it is
    a bare array, not a container.

    Returns the (possibly new) stored_lp array.
    """
    return _grow_storage(
        stored_raw, stored_lp, needed, chunk, axis=1, lp_fill=0.0
    )


def _grow_storage(stored_raw, stored_lp, needed, chunk, axis, lp_fill):
    """Shared growth core for the cold (2-D) and hot (3-D) draw buffers.

    `axis` is the DRAW axis of stored_lp, and of every array in stored_raw
    (whose trailing axes are the parameter's own shape).  Mutates the dict
    in place and returns the new lp array -- see grow_draw_storage for why
    the two halves are handled differently.
    """
    have = stored_lp.shape[axis]
    if needed <= have:
        return stored_lp
    add = max(chunk, needed - have)
    for key, arr in stored_raw.items():
        pad_shape = list(arr.shape)
        pad_shape[axis] = add
        pad = np.zeros(pad_shape, dtype=arr.dtype)
        stored_raw[key] = np.concatenate([arr, pad], axis=axis)
    pad_shape = list(stored_lp.shape)
    pad_shape[axis] = add
    return np.concatenate(
        [stored_lp, np.full(pad_shape, lp_fill, dtype=stored_lp.dtype)],
        axis=axis,
    )


def hot_draw_chunk(n_hot_groups, chunk=DRAW_CHUNK):
    """Draws per growth step for the thinned hot-rung buffers.

    The hot buffers carry a leading rung axis, so a growth step of
    DRAW_CHUNK draws would cost (n_temps - 1) times what the same step
    costs at T=1 -- 816 MB for a DC2018-shaped 8-rung x 54-chain run.
    Dividing by the rung count makes one growth step cost the same memory
    in both groups.
    """
    return max(1, int(chunk) // max(int(n_hot_groups), 1))


def grow_hot_draw_storage(stored_hot_raw, stored_hot_lp, needed, chunk=None):
    """grow_draw_storage's sibling for the (rung, chain, draw) hot buffers.

    Same contract: mutates `stored_hot_raw` in place, returns the new
    `stored_hot_lp`, which the caller must re-bind.  The unwritten lp pad
    is NaN, matching the initial np.full allocation -- the hot group is cut
    rectangularly at per_hot_draws.min() on the way out, so a written-looking
    zero in the tail would be a trap rather than a value.

    `chunk` defaults to hot_draw_chunk() of the buffer's own rung count.
    """
    if chunk is None:
        chunk = hot_draw_chunk(stored_hot_lp.shape[0])
    return _grow_storage(
        stored_hot_raw, stored_hot_lp, needed, chunk, axis=2, lp_fill=np.nan
    )


# ---------------------------------------------------------------------------
# Convergence scheduling and the progress hook
#
# Moved out of ptde.py, which both samplers were importing them from.  None
# of the three has anything to do with synchronous versus asynchronous
# dispatch: when to test for convergence, how to test it, and how to call a
# GUI callback without letting it kill a fit.
# ---------------------------------------------------------------------------


def _convergence_check_schedule(min_draws=100, growth=0.9):
    """Yield cumulative draw counts at which to run a convergence check.

    Positions: round(min_draws / growth**j) for j=0,1,2,...
    Default (growth=0.9): 100, 111, 123, 137, 152, ...
    Gaps grow by ~11% each check, so we check frequently early and less often later.
    """
    j, prev = 0, 0
    while True:
        n = round(min_draws / growth**j)
        if n > prev:
            yield n
            prev = n
        j += 1


def _safe_progress(progress_callback, state):
    """Invoke an optional GUI progress hook without ever letting it break the run.

    The callback (see exozippy.gui.status.GuiReporter.progress_callback) writes
    monitoring artifacts to disk; a filesystem hiccup there must never abort
    sampling, so any exception is logged and swallowed.
    """
    if progress_callback is None:
        return
    try:
        progress_callback(state)
    except Exception:
        logger.warning(
            "PTDE: progress_callback raised; continuing sampling",
            exc_info=True,
        )


def _check_convergence(stored_raw, n_draws, min_ess, max_rhat, stored_lp=None):
    """Live early-stop test on the first ``n_draws`` stored T=1 draws.

    Judges convergence on the trace AFTER dropping stuck chains and trimming
    a generous fixed burn-in (the last-half tail), so the transient can no
    longer poison the Rhat/ESS the stop decision reads -- the reason a run
    with a slow, likelihood-flat degenerate direction otherwise never
    auto-stops. Rank Rhat/bulk-ESS are transform-invariant, so computing on
    the raw draws matches the physical report. The tail must also show a
    stationary ENSEMBLE MEAN (convergence.ensemble_drift, review 1.4.4): a
    DE population drifting as one body keeps Rhat ~1. The precise
    (ESS-maximizing) burn-in is found once at wrap-up by
    convergence.find_burnin; here we only need the cheap pass/fail. See
    samplers/convergence.py.

    Returns (converged, max_rhat_val, min_ess_val, drift). None thresholds
    are treated as "no limit" for that statistic; ``drift`` is the
    ensemble_drift dict, or None when the tail could not be judged.
    """
    posterior = {key: arr[:, :n_draws] for key, arr in stored_raw.items()}
    lp = stored_lp[:, :n_draws] if stored_lp is not None else None
    try:
        return convergence.converged_on_tail(posterior, lp, min_ess, max_rhat)
    except Exception:
        return False, float("nan"), float("nan"), None


def validate_shared_ptde_args(swap_schedule, de_mode_hop, label):
    """Validate the knobs run.py forwards to BOTH PTDE loops.

    The question worth asking of anything run.py hands to both samplers is
    not "is this knob validated" but "is it validated by exactly ONE of
    them" -- reviews 1.4.3 and 2.4.16.  It was: `swap_schedule` was checked
    in both (two copies of one `if`), while `de_mode_hop` was checked only
    in ptde_async, so `de_mode_hop: 1.5` raised under one method and, under
    the other, silently became a hop probability above 1 in a sampler that
    reads it as one.

    Returns the coerced hop probability so the caller has one source for it.
    """
    if swap_schedule not in ("deo", "random"):
        raise ValueError(
            f"{label}: swap_schedule must be 'deo' or 'random', got "
            f"{swap_schedule!r}"
        )
    hop = float(de_mode_hop or 0.0)
    if not 0.0 <= hop < 1.0:
        raise ValueError(f"{label}: de_mode_hop must be in [0, 1), got {hop}")
    return hop


# The tune-phase finish forecast (samplers.md, "A run that cannot finish
# tune says so early").  DC2018 event 208 (2026-10) ran at ~22 s per step
# against ~3 s normally and hit maxtime 72000 s during TUNE, at step 3250 of
# 13000, so it saved nothing: tune-phase states are not kept.  After 250
# steps the measured rate already projected ~79 h.
TUNE_FORECAST_MODES = ("shorten", "abort", "off")
DEFAULT_TUNE_FORECAST = "shorten"
DEFAULT_TUNE_FORECAST_AFTER = 250
# A shortened tune is sized to end the run at this fraction of maxtime, so a
# small slowdown after the forecast does not push the draw phase out again.
TUNE_FORECAST_SAFETY = 0.9


class TuneWontFitError(RuntimeError):
    """`tune_forecast: abort` -- the measured step rate cannot finish tune
    inside maxtime, so the run stops now instead of at maxtime with nothing
    saved."""


class TuneForecast:
    """Project the end of TUNE from the measured step rate; act if it is
    past maxtime.

    Shared by both PTDE loops (samplers.md's parity rule): each passes its
    own notion of progress -- the step count for the synchronous loop, the
    SLOWEST T=1 chain's iteration count for the asynchronous one, since tune
    ends for the run when it ends for that chain -- and gets back the tune
    length to use from here on.

    The rate is the elapsed time since ``t0`` (the clock maxtime is measured
    on, so it includes the start-up evaluation, which errs slow) over the
    progress made.  Nothing happens before ``after`` steps of progress, nor
    after tune has ended, nor without a maxtime.  When the projected end of
    tune is past maxtime:

    * ``"shorten"`` (the default) cuts tune so the run ends at
      ``TUNE_FORECAST_SAFETY * maxtime``, splitting the steps that fit in the
      ratio of the configured tune to draws (never below the progress
      already made), and logs a WARNING.  The trace is stamped
      (``stamp``) so the shortening is on the record.
    * ``"abort"`` raises ``TuneWontFitError`` now, naming the projection.
    * ``"off"`` does nothing; a run that then reaches maxtime in tune saves
      nothing, as before.

    ``check`` is called after every tune step: a rate that degrades later is
    caught by a later call, and a projection that fits costs one division.
    """

    def __init__(
        self,
        tune,
        draws,
        maxtime,
        *,
        mode=DEFAULT_TUNE_FORECAST,
        after=DEFAULT_TUNE_FORECAST_AFTER,
        t0=None,
        label="PTDE",
        log=logger,
        safety=TUNE_FORECAST_SAFETY,
    ):
        mode = str(mode).lower() if mode is not None else "off"
        if mode in ("false", "none"):
            mode = "off"
        if mode not in TUNE_FORECAST_MODES:
            raise ValueError(
                f"{label}: tune_forecast must be one of "
                f"{', '.join(TUNE_FORECAST_MODES)}, got {mode!r}"
            )
        after = int(after)
        if after < 1:
            raise ValueError(
                f"{label}: tune_forecast_after must be >= 1, got {after}"
            )
        self.requested_tune = int(tune)
        self.tune = int(tune)
        self.draws = int(draws)
        self.maxtime = float(maxtime) if maxtime is not None else None
        self.mode = mode
        self.after = after
        # The clock maxtime is measured on; a caller may set it later, once
        # that clock starts.  No forecast is made while it is None.
        self.t0 = None if t0 is None else float(t0)
        self.label = label
        self.log = log
        self.safety = float(safety)
        self.shortened = False
        self._announced = False
        self.active = (
            mode != "off" and self.maxtime is not None and self.tune > 0
        )

    def check(self, progress, now):
        """Return the tune length to use, given ``progress`` steps done."""
        if (
            not self.active
            or self.t0 is None
            or progress < self.after
            or progress >= self.tune
        ):
            return self.tune
        elapsed = float(now) - self.t0
        rate = elapsed / float(progress)
        tune_end = elapsed + rate * (self.tune - progress)
        run_end = tune_end + rate * self.draws
        h = 3600.0
        if not self._announced:
            self._announced = True
            self.log.info(
                f"{self.label}: finish forecast after {progress:.0f} steps "
                f"at {rate:.2f} s/step -- tune ends at {tune_end / h:.1f} h, "
                f"the run at {run_end / h:.1f} h, maxtime "
                f"{self.maxtime / h:.1f} h"
            )
        if tune_end <= self.maxtime:
            return self.tune
        if self.mode == "abort":
            raise TuneWontFitError(
                f"{self.label}: at the measured {rate:.2f} s/step "
                f"({progress:.0f} steps in {elapsed:.0f} s) tune would end "
                f"at {tune_end / h:.1f} h, past maxtime "
                f"{self.maxtime / h:.1f} h, and a run stopped by maxtime in "
                f"tune saves nothing -- stopping now (`sampler: "
                f"{{tune_forecast: abort}}`). Raise maxtime, lower tune, "
                f"or set `tune_forecast: shorten` to keep draws."
            )
        remaining = max(0.0, self.safety * self.maxtime - elapsed)
        n_fit = progress + remaining / rate
        share = self.requested_tune / max(self.requested_tune + self.draws, 1)
        new_tune = max(int(np.ceil(progress)), int(share * n_fit))
        if new_tune >= self.tune:
            return self.tune
        self.log.warning(
            f"{self.label}: TUNE SHORTENED {self.tune} -> {new_tune} steps. "
            f"At the measured {rate:.2f} s/step ({progress:.0f} steps in "
            f"{elapsed:.0f} s) tune would end at {tune_end / h:.1f} h, past "
            f"maxtime {self.maxtime / h:.1f} h, and a run stopped by maxtime "
            f"in tune saves nothing. About {max(0, int(n_fit) - new_tune)} "
            f"draws now fit. The adaptation gets less time than configured: "
            f"treat the result as a pilot and restart from its restart "
            f"file. `sampler: {{tune_forecast: abort}}` stops instead; "
            f"`off` disables the forecast."
        )
        self.tune = new_tune
        self.shortened = True
        return self.tune

    def stamp(self, idata):
        """Record the tune actually run on the trace, and say so again."""
        attrs = idata.posterior.attrs
        attrs["tune_requested"] = int(self.requested_tune)
        attrs["tune_used"] = int(self.tune)
        attrs["tune_shortened"] = int(self.shortened)
        if self.shortened:
            self.log.warning(
                f"{self.label}: this trace was sampled after a SHORTENED "
                f"tune ({self.tune} of {self.requested_tune} steps; the "
                f"finish forecast cut it to fit maxtime) -- stamped on the "
                f"trace as posterior.attrs['tune_shortened']."
            )
        return idata


def progress_state(
    n_draws,
    n_chains,
    max_rhat,
    min_ess,
    start_time,
    converged,
    stored_raw,
    stored_lp,
    raw_var_names,
):
    """The nine-key payload the GUI progress hook receives.

    samplers.md lists this as one of the paths "most likely to drift": it was
    written out verbatim in both loops, so a new key would land in one of
    them.  The only thing that differed was the FIRST value -- sync counts
    draws taken, async the draw index it just checked at -- so that is the
    argument and the other eight are not.

    ``n_draws`` is in STORED draws (after the in-memory nthin thinning,
    review 6.4.7), because the GUI snapshot writer slices the live buffers
    with it: ``stored_raw[k][:, :n_draws]``.  It is therefore also the
    number of draws the saved trace will hold, not the sampler's step count.
    """
    return {
        "n_draws": n_draws,
        "n_chains": n_chains,
        "max_rhat": max_rhat,
        "min_ess": min_ess,
        "elapsed_s": time.time() - start_time,
        "stop_reason": "converged" if converged else None,
        "stored_raw": stored_raw,
        "stored_lp": stored_lp,
        "raw_var_names": raw_var_names,
    }


class PtdeRun:
    """Everything both PTDE loops build before their first proposal.

    `samplers.md` is right that the LOOPS must stay separate -- async is
    completion-driven (a result queue, a wall-clock stale scan, per-chain
    counters) and sync is step-driven (a blocking batch gather, one step
    counter) -- and folding them would re-derive the asynchrony ptde_async
    exists for.  But "two loops" was being used to justify "two copies of
    everything around the loops", and the measurement did not support it:
    after the HotChainRecorder extraction the two files still shared 146
    lines of verbatim text, and the count had gone UP, because moving logic
    into _common costs a 12-to-16-argument call at each of two sites.

    The prologue is not a loop.  It validates, resolves the ladder and the
    chain count, compiles the logp and the conversions, builds the rung
    populations, plots the start ensemble and arms the hot recorder -- in
    that order, for both samplers, with the same arguments.  The only things
    that ever differed were the label and one `gamma` log line that spelled
    itself with a unicode gamma in one file and "gamma" in the other.

    THE ORDER IS LOAD-BEARING, not stylistic.  `rng` is constructed from the
    seed and then consumed by build_rung_populations; anything that consumed
    it earlier, or a build_rung_populations that ran before the ladder was
    resolved, would move every subsequent random number and break the
    bit-identical proposal path that tests/test_ptde.py pins.  Keeping that
    sequence in ONE function is the point: it can no longer drift between
    the two samplers, because there is only one of it.
    """

    __slots__ = (
        "label",
        "log",
        "rng",
        "raw_start",
        "model_keys",
        "n_params",
        "n_temps",
        "temperatures",
        "logp_fn",
        "raw_to_phys",
        "raw_to_phys_batched",
        "raw_var_names",
        "out_var_names",
        "n_chains",
        "gamma",
        "t1_starts",
        "chain_seed_index",
        "rung_starts",
        "layout",
        "hot",
        "lp_guard",
        "de_mode_hop",
        "draws",
        "nthin",
        "pool",
        "actual_cores",
    )

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def prepare_ptde_run(
    model,
    system,
    *,
    label,
    log,
    draws,
    tune,
    n_temps,
    T_max,
    n_chains,
    gamma,
    seed,
    swap_schedule,
    de_mode_hop,
    initvals,
    raw_starts,
    seed_indices,
    raw_scales,
    start_dispersion,
    plot_prefix,
    lp_plausibility_ceiling,
    collect_rung_timing,
    store_hot_chains,
    cores=None,
    eval_timeout=None,
    nthin=1,
):
    """Build the shared prologue for either PTDE sampler.  See PtdeRun.

    The worker pool is forked HERE, right after set_worker_globals, rather
    than by the sampler after the prologue: the start-population build is
    n_rungs x n_chains logp evaluations (plus retries), and it ran serially
    in the main process with no eval_timeout while every core it was about
    to be given sat idle (review 2.6.45).  The pool is returned in
    ``run.pool`` / ``run.actual_cores`` for the sampler to use and shut
    down; it is shut down here if the build raises.
    """
    de_mode_hop = validate_shared_ptde_args(swap_schedule, de_mode_hop, label)
    nthin = validate_nthin(nthin, label)
    lp_guard = LpPlausibilityGuard(lp_plausibility_ceiling, label, log)
    rng = np.random.default_rng(seed)

    # Parameter bookkeeping BEFORE the ladder, since n_temps may be "auto"
    # and is sized from the parameter count (see resolve_n_temps).
    raw_start = system.get_raw_start(model)
    model_keys = list(raw_start.keys())
    n_params = sum(v.size for v in raw_start.values())
    n_temps = ladder.resolve_n_temps(n_temps, n_params, T_max)
    temperatures = ladder._geometric_ladder(n_temps, T_max)

    # Compile the logp ONCE and install it in _common BEFORE forking workers,
    # so fork children inherit it copy-on-write (see set_worker_globals).
    # PositionalLogp calls it by position rather than through pymc's dict
    # wrapper: same value, ~3.5x less call overhead on a 20-variable model
    # (review 6.4.3).
    logp_fn = PositionalLogp(model.compile_logp())
    set_worker_globals(logp_fn, collect_rung_timing)

    raw_to_phys, raw_to_phys_batched, raw_var_names, out_var_names = (
        compile_conversions(model)
    )

    n_chains = resolve_n_chains(n_chains, n_params, label, log)
    if gamma is None:
        gamma = 2.38 / np.sqrt(2 * n_params)
    log.debug(
        f"{label}: {n_params} params, {n_chains} chains/rung, "
        f"gamma={gamma:.4f}"
    )

    # Fork AFTER set_worker_globals so the children inherit the logp fn.
    pool, actual_cores = create_pool(cores, n_temps * n_chains, label, log)
    evaluator = StartEvaluator(
        logp_fn,
        pool=pool,
        cores=actual_cores,
        eval_timeout=eval_timeout,
        label=f"{label} init",
    )
    try:
        t1_starts, chain_seed_index, rung_starts, _dispersions, _disp_desc = (
            build_rung_populations(
                model,
                system,
                n_chains,
                logp_fn,
                rng,
                raw_start,
                temperatures,
                start_dispersion,
                initvals=initvals,
                raw_starts=raw_starts,
                seed_indices=seed_indices,
                raw_scales=raw_scales,
                n_params=n_params,
                log=log,
                evaluator=evaluator,
            )
        )

        plot_start_ensemble(
            system,
            t1_starts,
            raw_to_phys_batched,
            raw_var_names,
            out_var_names,
            plot_prefix,
            log,
        )

        layout = RawLayout(raw_start, model_keys)
        hot = HotChainRecorder(
            store_hot_chains,
            system,
            n_temps,
            n_chains,
            n_params,
            model_keys,
            raw_start,
            raw_to_phys,
            raw_var_names,
            draws,
            layout,
            label,
            log,
        )
    except BaseException:
        if evaluator.pool is not None:
            _shutdown_pool(evaluator.pool)
        raise
    pool = evaluator.pool  # a timeout during the build recycles it
    return PtdeRun(
        label=label,
        log=log,
        rng=rng,
        raw_start=raw_start,
        model_keys=model_keys,
        n_params=n_params,
        n_temps=n_temps,
        temperatures=temperatures,
        logp_fn=logp_fn,
        raw_to_phys=raw_to_phys,
        raw_to_phys_batched=raw_to_phys_batched,
        raw_var_names=raw_var_names,
        out_var_names=out_var_names,
        n_chains=n_chains,
        gamma=gamma,
        t1_starts=t1_starts,
        chain_seed_index=chain_seed_index,
        rung_starts=rung_starts,
        layout=layout,
        hot=hot,
        lp_guard=lp_guard,
        de_mode_hop=de_mode_hop,
        draws=draws,
        nthin=nthin,
        pool=pool,
        actual_cores=actual_cores,
    )


def finish_ptde_run(
    run,
    stored_raw,
    stored_lp,
    actual_draws,
    *,
    early_stop_detail="",
    summary_kwargs,
    hop_counts=(0.0, 0.0),
    rung_times=None,
    rung_step_times=None,
    notes=(),
):
    """Build the InferenceData and emit the wrap-up logs, for either loop.

    The epilogue is as shared as the prologue: refuse an empty run, say so if
    it stopped early, assemble the trace, attach the hot group, stamp the
    ladder statistics, report the mode hops and the ladder health.  What
    varies is text and counters, so those are arguments: `early_stop_detail`
    is appended to the early-stop line (async names the stop reason and the
    furthest-ahead chain; sync has neither concept), `summary_kwargs` is
    passed through to stamp_and_log_run_summary, and `notes` are warnings
    emitted after the ladder report (async's "adapt_ladder never fired").

    ``actual_draws`` is the number of post-tune T=1 draws TAKEN (per chain,
    the slowest chain's for async); the buffers hold
    n_stored_draws(actual_draws, run.nthin) of them, which is what the
    trace is built from.  The trace is stamped NTHIN_IN_MEMORY_ATTR so the
    save does not thin it again.
    """
    label, log = run.label, run.log
    if actual_draws == 0:
        # The phrase "no draws were collected" is the observable contract
        # here -- tests/test_ptde.py matches on it -- so the unified message
        # keeps it verbatim rather than paraphrasing.
        raise RuntimeError(
            f"{label}: sampling stopped -- no draws were collected"
        )
    if actual_draws < run.draws:
        log.info(
            f"{label}: early stop -- {actual_draws}/{run.draws} draws "
            f"collected{early_stop_detail}"
        )

    idata = assemble_inference_data(
        stored_raw,
        stored_lp,
        n_stored_draws(actual_draws, run.nthin),
        run.n_chains,
        run.raw_start,
        run.raw_var_names,
        run.out_var_names,
        run.raw_to_phys_batched,
        run.chain_seed_index,
        label,
        log,
        nthin=run.nthin,
    )
    idata.posterior.attrs[NTHIN_IN_MEMORY_ATTR] = int(run.nthin)
    run.hot.attach(idata, run.temperatures, log)

    # Ladder communication statistics, stamped on the trace so the mode
    # report can quote them as context.
    stamp_and_log_run_summary(
        idata,
        label,
        log,
        actual_draws=actual_draws,
        draws=run.draws,
        **summary_kwargs,
    )
    log_mode_hop_summary(
        label, log, run.de_mode_hop, hop_counts[0], hop_counts[1]
    )
    # Module-attribute lookup, not a from-import: a test that spies on the
    # wrap-up barrier patches exozippy.samplers.ladder.ladder_health_report
    # and has to be able to reach it here.
    ladder.ladder_health_report(
        run.temperatures,
        summary_kwargs["n_swap_accept"],
        summary_kwargs["n_swap_propose"],
    )
    for note in notes:
        log.warning(note)
    if rung_times is not None:
        log_rung_timing(
            rung_times,
            run.temperatures,
            label,
            log,
            step_times=rung_step_times,
        )
    return idata


class HotChainRecorder:
    """Thinned hot-rung retention (``store_hot_chains``), for BOTH PTDE loops.

    The pieces were already shared -- resolve_store_hot_chains,
    hot_draw_chunk, grow_hot_draw_storage and RawLayout.store_draw all live
    here -- but the WIRING lived in ptde_async.py, in three places: the
    buffer allocation, the store site inside the loop, and the ~50-line
    xarray block that attaches the ``posterior_hot`` group.  So `ptde` had
    no way to honor the key and warned that it was ignored, which is not a
    synchronous-versus-asynchronous difference at all: nothing about keeping
    a thinned copy of the hot rungs depends on how proposals are scheduled.
    The A/B on DC2018-194 is what made that concrete -- the sync arm's
    config carried store_hot_chains, run.py forwarded it, and the sampler
    replied "IGNORED", so the arm that converged was also the one arm with
    no suppressed-mode detector and the comparison was not like for like.

    What stays at the call site is exactly the asynchronous bit: WHICH
    COUNTER thins.  ptde_async passes each chain's own iteration count (its
    chains advance independently); ptde passes the step-synchronous draw
    index.  Both mean "one hot sample per `thin`", counted in the only unit
    each loop has.
    """

    def __init__(
        self,
        spec,
        system,
        n_temps,
        n_chains,
        n_params,
        model_keys,
        raw_start,
        raw_to_phys,
        raw_var_names,
        draws,
        layout,
        label,
        log,
    ):
        # The trace-share denominator counts PHYSICAL elements (sampled plus
        # every Deterministic), so it has to come from a real conversion of
        # the start point rather than from the raw count.  Computed here so
        # neither loop carries its own copy of the expression.
        n_out_elements = sum(
            int(np.asarray(v).size)
            for v in raw_to_phys(
                *[np.asarray(raw_start[k]) for k in raw_var_names]
            )
        )
        self.spec = spec
        self.label = label
        self.thin = resolve_store_hot_chains(
            spec, system, n_temps, n_params, n_out_elements, label, log
        )
        self.n_temps = n_temps
        self.n_chains = n_chains
        self._layout = layout
        self._keys = list(model_keys)
        self._raw_start = raw_start
        # The LOGICAL per-(rung, chain) cap the store site tests against;
        # the allocation is only a starting capacity and grows in chunks the
        # way the T=1 buffers do (review 6.4.6).
        self.cap = max(1, draws // self.thin) if self.thin else 0
        if self.thin:
            cap0 = min(self.cap, hot_draw_chunk(n_temps - 1))
            self.raw = {
                k: np.zeros((n_temps - 1, n_chains, cap0) + raw_start[k].shape)
                for k in self._keys
            }
            self.lp = np.full((n_temps - 1, n_chains, cap0), np.nan)
            self.n_stored = np.zeros((n_temps - 1, n_chains), dtype=int)
        else:
            self.raw = self.lp = self.n_stored = None

    @property
    def enabled(self):
        return bool(self.thin)

    def maybe_store(self, rung, chain, state, lp, counter):
        """Store one hot draw if `counter` lands on the thinning stride.

        ``rung`` is the LADDER index, so rung 0 (T=1) is never stored here --
        that is the cold group's job.  ``lp`` must be the UNtempered logp, so
        hot values stay directly comparable to T=1; tempering belongs to the
        acceptance rule, not to what is recorded.  Returns whether a draw
        was written, which is what a test can assert on.
        """
        if not self.thin or rung < 1:
            return False
        if counter % self.thin:
            return False
        j = rung - 1
        d = int(self.n_stored[j, chain])
        if d >= self.cap:
            return False
        self.lp = grow_hot_draw_storage(self.raw, self.lp, d + 1)
        self._layout.store_draw(self.raw, state, j, chain, d)
        self.lp[j, chain, d] = lp
        self.n_stored[j, chain] = d + 1
        return True

    def attach(self, idata, temperatures, log):
        """Add the ``posterior_hot`` group to a built InferenceData."""
        if not self.thin:
            return idata
        import xarray as xr

        # Rectangular cut at the shortest hot chain (rungs run at slightly
        # different speeds); rungs x chains flatten into one 'chain' dim
        # with a per-chain temperature coordinate, which round-trips
        # through netcdf.
        n_hot = int(self.n_stored.min())
        if n_hot <= 0:
            log.warning(
                f"{self.label}: store_hot_chains was set but no hot draws "
                f"accumulated (draws too small for the thinning factor?)"
            )
            return idata
        n_hot_chains = (self.n_temps - 1) * self.n_chains
        data_vars = {}
        for key in self._keys:
            arr = self.raw[key][:, :, :n_hot].reshape(
                (n_hot_chains, n_hot) + self._raw_start[key].shape
            )
            dims = ("chain", "draw") + tuple(
                f"{key}_dim_{j}" for j in range(arr.ndim - 2)
            )
            data_vars[str(key)] = (dims, arr)
        data_vars["lp"] = (
            ("chain", "draw"),
            self.lp[:, :, :n_hot].reshape(n_hot_chains, n_hot),
        )
        idata["posterior_hot"] = xr.Dataset(
            data_vars,
            coords={
                "chain": np.arange(n_hot_chains),
                "draw": np.arange(n_hot),
                "temperature": (
                    "chain",
                    np.repeat(np.asarray(temperatures[1:]), self.n_chains),
                ),
            },
        )
        log.debug(
            f"{self.label}: stored {n_hot} thinned hot draws/chain from "
            f"{self.n_temps - 1} rungs x {self.n_chains} chains "
            f"(store_hot_chains={self.spec}, thin={self.thin})"
        )
        return idata


def stamp_and_log_run_summary(
    idata,
    label,
    log,
    *,
    actual_draws,
    draws,
    n_accept,
    n_propose,
    n_swap_accept,
    n_swap_propose,
    round_trips,
    n_swap_rounds,
    n_temps,
    swap_schedule,
    rate_unit,
    n_nan_logp,
    extras=(),
):
    """Stamp the ladder round-trip attrs and log the one-line run summary.

    Shared by both samplers, which had ~20 near-identical lines each and had
    already started to drift.  Deliberately stops SHORT of the ladder
    diagnostics: ladder_health_report is called by each sampler afterwards,
    because what its counters span differs between them (ptde zeroes at the
    tune -> draw boundary, ptde_async never resets and says so), and because
    that is the code the announced adaptive-rung-spacing work will reshape.

    ``rate_unit`` is "round" (a synchronous DEO round) or "swap" (one async
    swap event) -- the same denominator each sampler already used for its
    round-trip rate.  ``extras`` are pre-formatted trailing fragments (the
    async swap-discard count, either sampler's timeout count), appended in
    order and each already carrying its leading separator.

    THE ROUND TRIPS ARE TEMPERATURE round trips of a replica
    (T=1 -> T_max -> T=1), NOT mode changes: outputs.modes counts the latter
    itself from the stored T=1 labels and labels the two separately, because
    "swap" is ambiguous between them.
    """
    idata.posterior.attrs["ptde_ladder_round_trips"] = int(round_trips)
    idata.posterior.attrs["ptde_swap_rounds"] = int(n_swap_rounds)
    # NaN logps returned over the whole run, every rung, tune included
    # (review 2.4.23).  Stamped ALWAYS, zero included, so a trace says "this
    # run saw no NaN" rather than leaving the reader to infer it from an
    # absent key.  Not in the acceptance rate's denominator any differently
    # from before: a NaN is still a rejected proposal.
    idata.posterior.attrs["n_nan_logp"] = int(n_nan_logp)
    if n_nan_logp:
        extras = [*extras, f"  nan_logp={int(n_nan_logp)}"]
        log.error(
            f"{label}: {int(n_nan_logp)} logp evaluation(s) returned NaN and "
            f"were rejected as if outside the support.  A NaN is a model "
            f"bug, not a bound: the posterior is truncated wherever it "
            f"occurs.  Each worker logged its first NaN proposal above."
        )

    ar_T1 = float(n_accept[0] / max(n_propose[0], 1))
    sr_all = np.asarray(n_swap_accept) / np.maximum(n_swap_propose, 1)
    rt_rate = round_trips / max(n_swap_rounds, 1)
    log.info(
        f"{label} done: {actual_draws}/{draws} draws  "
        f"accept(T=1)={ar_T1:.3f}  "
        + (
            f"swap=[{', '.join(f'{r:.2f}' for r in sr_all)}]  "
            f"round_trips={round_trips} (rate={rt_rate:.3f}/{rate_unit}, "
            f"schedule={swap_schedule})"
            if n_temps > 1
            else ""
        )
        + "".join(extras)
    )


def log_mode_hop_summary(label, log, de_mode_hop, n_hop_accept, n_hop_propose):
    """Log the gamma=1 mode-hop acceptance at wrap-up (no-op when hops are off).

    Shared so the two samplers cannot drift: ptde_async has reported this
    since the feature shipped and ptde reported nothing at all, which is how
    review 1.4.3's windowing bug went unseen in a run's log.

    ``n_hop_accept`` / ``n_hop_propose`` are already-indexed T=1 scalars,
    coerced to int here because ptde counts in a numpy float array and
    ptde_async in a Python list.

    What the counts SPAN differs between the callers, the same asymmetry
    stamp_and_log_run_summary carries for n_accept: ptde zeroes them at the
    tune -> draw boundary (and per window while adapting, because the gamma
    adapter subtracts them from a windowed rate), so it reports the draw
    phase; ptde_async never resets, so it reports the whole run.
    """
    if not de_mode_hop > 0.0:
        return
    n_accept = int(n_hop_accept)
    n_propose = int(n_hop_propose)
    log.debug(
        f"{label} DE mode hops (gamma=1, p={de_mode_hop:g}): "
        f"{n_accept}/{n_propose} accepted "
        f"({n_accept / max(n_propose, 1):.4f}); excluded "
        "from the gamma adaptation. Compare against the mode-change "
        "count in the mode report: hops are the DE path between basins, "
        "PT round trips are the other one."
    )


def log_rung_timing(rung_times, temperatures, label, log, step_times=None):
    """Per-rung logp wall-time summary (collect_rung_timing diagnostic).

    ``step_times`` (sync loop only): one ``(elapsed[], rung[])`` pair per
    gather, i.e. per step.  From it come the two numbers the July 2026
    table lacked (TASK 8 / review 2.4.9): the fraction of steps that hold at
    least one call over 0.5 s, and the mean and P90 of (slowest call in the
    step) / (median call in the step) -- sync's gather blocks on the
    slowest proposal, so that ratio IS the cost of synchrony.  Every
    per-call time is also written, with its step and rung, to
    ``<label>_rung_times.npz`` in the working directory (the run's own
    directory) so the tail can be re-cut offline.
    """
    log.info(f"{label} per-rung logp timing (seconds):")
    for k, times in enumerate(rung_times):
        if not times:
            log.info(f"  rung {k} (T={temperatures[k]:.1f}): no calls")
            continue
        arr = np.asarray(times)
        log.info(
            f"  rung {k} (T={temperatures[k]:.1f}): n={len(arr)}  "
            f"median={np.median(arr):.3f}  mean={arr.mean():.3f}  "
            f"p90={np.percentile(arr, 90):.3f}  "
            f"p99={np.percentile(arr, 99):.3f}  max={arr.max():.3f}  "
            f"n_slow(>0.1s)={int((arr > 0.1).sum())}  "
            f"n_slow(>1s)={int((arr > 1.0).sum())}"
        )
    if not step_times:
        return
    slowest = np.array([e.max() for e, _ in step_times if len(e)])
    median = np.array([np.median(e) for e, _ in step_times if len(e)])
    ratio = slowest / np.maximum(median, 1e-9)
    frac_05 = float(np.mean(slowest > 0.5))
    frac_1 = float(np.mean(slowest > 1.0))
    log.info(
        f"{label} per-step (gather) timing over {len(slowest)} steps: "
        f"fraction of steps with a call > 0.5 s = {frac_05:.4f}, "
        f"> 1 s = {frac_1:.4f}; slowest/median call ratio mean = "
        f"{ratio.mean():.1f}, p90 = {np.percentile(ratio, 90):.1f}, "
        f"max = {ratio.max():.1f}; slowest call per step median = "
        f"{np.median(slowest):.3f} s, p90 = {np.percentile(slowest, 90):.3f} s"
    )
    try:
        step_idx = np.concatenate(
            [np.full(len(e), i) for i, (e, _) in enumerate(step_times)]
        )
        np.savez(
            f"{label.lower()}_rung_times.npz",
            elapsed=np.concatenate([e for e, _ in step_times]),
            rung=np.concatenate([r for _, r in step_times]),
            step=step_idx,
            temperatures=np.asarray(temperatures),
        )
        log.info(
            f"{label} per-call timings written to {label.lower()}_rung_times.npz"
        )
    except Exception as exc:  # noqa: BLE001  a diagnostic must not kill a run
        log.warning(f"{label}: could not write the rung-timing table: {exc}")
