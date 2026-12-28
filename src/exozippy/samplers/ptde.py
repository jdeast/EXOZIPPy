"""
Parallel Tempering + Differential Evolution (PTDE) sampler for PyMC models.

Bypasses pm.sample() to enable:
  - True parallel logp evaluation across all (temperature × chain) proposals
  - Parallel tempering for multi-modal posterior exploration
  - lp values stored during sampling (no post-hoc recomputation)

Default geometric ladder: ntemps=8, T_max=200 (EXOFASTv2 parity).
Adaptive ladder via adapt_ladder=True re-spaces the rungs to equalize the
communication barrier during tuning (Syed et al. 2022).

Temperature swaps use the Deterministic Even-Odd (DEO) schedule by default
(swap_schedule="deo"; Syed et al. 2022, "Non-reversible parallel tempering"),
which turns round-trip transport across the ladder from O(n_temps^2) to
O(n_temps).

swap_schedule="random" restores the legacy random-pair schedule and is
DIAGNOSTIC ONLY. It was measured head-to-head against DEO on a real event
(review 7.4.4 leg (a), 2026-08-27, jobs 15378161-64) and lost decisively:

    DEO     37/41 temperature round trips, converged at  3,995 draws
    random   0/0  round trips,             took         55,648 draws
                                           or never converged at all

Worse, one random arm LOST A MODE -- it reported 1 mode at weight 1.000 with
zero inter-mode transitions and 34/34 chains in one basin, on an event where
every DEO run finds the +/-u_0 pair AND where the -u_0 solution was seeded and
sat in that same run's rejected-seed ledger. Do not use it for a production
fit.

It is kept, rather than deleted, for one real use: it is the CONTROL for
diagnosing ladder transport. Review 2.4.9 (ptde_async's ladder does not
transport) was diagnosable because async-on-DEO behaves like sync-on-random,
which needs a known-bad schedule to compare against. Keeping it also spares
the next investigator from re-implementing it to rediscover that it is worse.
Since the fold in review 7.4.4, it costs one generator rather than a
duplicated swap loop -- the Metropolis test and the state exchange are shared,
so PT invariance cannot differ between the two schedules.

Fork-based parallelism: logp function is inherited by child processes via
copy-on-write, avoiding the picklability constraint that blocks cloudpickle
(PyMC's multiprocessing backend) from serializing PyTensor compiled functions.

This is the SYNCHRONOUS dispatch loop: every chain advances in lockstep, so
each step waits for the slowest of all n_temps*n_chains evaluations.  It is
the RECOMMENDED DEFAULT for Op-based models (since 2026-10-04; review 2.4.9,
TASK 8): the heavy-tailed VBM evaluation that the asynchronous variant
(exozippy.samplers.ptde_async, sampler.method: "ptde_async") was written
to sidestep no longer exists at current master -- on DC2018_128 the slowest
call in a step is ~2x the median at ~2 ms -- and head to head on that
model the synchronous loop gives 5-14x the ESS per reserved core-second
with every chain in the good-likelihood region and real temperature round
trips.  The reference implementation (fully up-to-date DE partner states)
is therefore also the production one; ptde_async stays for A/B
validation and for a model whose evaluation time is measured to be
heavy-tailed (sampler.collect_rung_timing).  The non-sampling scaffolding
both share lives in exozippy.samplers._common.

Returns arviz.InferenceData compatible with the EXOZIPPy pipeline.
"""

import logging
import math
import queue
import signal
import time

import numpy as np

from exozippy.logger import ProgressCadence
from exozippy.polish import (  # the shared polish driver (polish.py)
    POLISH_PROGRESS_S,
    POLISH_TOL_WINDOW,
    PolishMonitor,
)
from exozippy.samplers import _common, convergence
from exozippy.samplers._common import (  # noqa: F401
    DE_JITTER,
    LpPlausibilityGuard,
    _eval_logp,
    _make_starts,
    _map_logp,
    _map_logp_timeout,
    _pick_two,
    _shutdown_pool,
    _worker_init,
    next_gamma,
)

# Re-exported for compatibility: these historically lived here and are
# imported by tests and by polish.py. The single owner is _common (shared
# with ptde_async so the two samplers cannot drift).
from exozippy.samplers._common import (  # noqa: F401
    DEFAULT_LP_ABS_MAX as _DEFAULT_LP_ABS_MAX,
)
from exozippy.samplers.ladder import (
    _deo_pairs,
    _record_round_trips,
    _update_ladder_barrier,
)

logger = logging.getLogger(__name__)

# The chain-initialization probe lives in exozippy.whitening now (it is also
# the engine behind the data-driven whitening rescale done at model setup);
# PTDE re-probes the already-whitened model, where every scale is ~1, so the
# default (narrow) dynamic range is the right one here.  The old private
# names are re-exported for compatibility.
from exozippy.whitening import (
    _PROBE_FLAT_SCALE,
)
from exozippy.whitening import (
    probe_scales as _probe_scales,
)
from exozippy.whitening import (
    probe_step_1d as _probe_step_1d,
)

# IMPROVEMENT WINDOW (the RATE stop) on the gradient-free polish: a seed
# stops when its best point has gained less than `tol` nats over the last
# `tol_window` sweeps.  The window itself is the shared driver's
# (polish.PolishMonitor; POLISH_TOL_WINDOW is defined in polish.py and
# re-exported here), and it is the same rule on the L-BFGS engine, counted
# in iterations.  polish_seed_starts' own default, when it is called
# WITHOUT a monitor, is still OFF (tol=None: run the cap).  The PIPELINE
# turns it on -- polish.polish_raw_starts hands this engine a monitor with
# tol = polish.polish_tol_nats(D) over POLISH_TOL_WINDOW sweeps (review
# 2.4.14, JDE ruling 2026-09-14) -- and this note is the DE measurement
# behind why that is safe there when it was not before.
#
# The L-BFGS engine also has its GRADIENT NORM (polish.py _LBFGS_GTOL) -- an
# actual statement about the local surface.  No such quantity exists here;
# this engine is gradient-free by construction.  The only observable is the
# best-lp history, and on a real binary-lens surface that history is a
# STAIRCASE: exactly-flat plateaus punctuated by jumps, because best_lp is the
# running maximum of a T=1 Metropolis population that spends many sweeps
# before one member escapes to a better region.  Measured on
# examples/DC2018_128 (2 seeds, 300 sweeps, pop 38), SHORT windows:
#
#   window  seed 0 stops at   nats missed    seed 1 stops at   nats missed
#     10        sweep 11          73.2          sweep 20          136.5
#     20        sweep 36          38.8          sweep 30          136.5
#     30        sweep 46          38.8          sweep 40          136.5
#     50        sweep 66          38.8          sweep 158          11.3
#
# and the shortfall is IDENTICAL for tol = 0.05, 0.5 and 2.0 nats: the
# plateaus are exactly flat, so no threshold separates "has converged" from
# "has not jumped yet".  That is still true at any window length, and it is
# why the threshold below is not tuned against it.
#
# Two things make a window usable anyway, and both are measured:
#
# 1. A stop no longer ENDS the polish.  The pipeline runs it in ROUNDS
#    (polish.polish_rounds): a seed that stops is re-whitened at its best
#    point and re-polished by a FRESH population, and the loop ends only when
#    a WHOLE round gains less than the tolerance.  A stop on a flat step
#    costs one probe and a restart, not start quality.
# 2. The window is long enough that a LIVE population does not trip it.  The
#    same two DC2018_128 seeds run to 15000 sweeps (pop 54; the trajectories
#    are examples/DC2018/dc128_polish_traj_seed{0,1}.csv): the longest flat
#    run in a fresh population's first 1000 sweeps is 168 / 228 sweeps, and
#    those 1000 sweeps bring 80% / 74% of the 15000-sweep gain (3910 of 4910,
#    5010 of 6816 nats).  The long plateaus -- 647 to 8222 sweeps -- all come
#    later, from a population that has FROZEN: the share of sweeps accepting
#    nothing climbs from 14-21% in the first 250 to 80-90% after sweep
#    ~2000.  A 400-sweep window (the ruling's ">= 400-sweep windows";
#    W = 400 is 1.75x the longest live flat run) therefore fires on the
#    frozen population, which is exactly where a restart pays: the 14000
#    sweeps after the first 1000 bought 1000 / 1806 more nats at 14x the
#    cost, while 150-sweep restart legs re-jittered at each leg's best reached
#    the DC2018-226 plateau ~40x faster in wall clock than one long polish.
#    Measured on those histories, the window's first stop is the SAME sweep
#    for tol = 1, 13.5 (D/2) and 50 nats at W = 400 (1493 and 1989): the
#    threshold does not matter, the window length does.
#
# ABSOLUTE nats, never relative to |lp|: logp carries an arbitrary additive
# normalization, so a relative threshold means something different for every
# model -- the trap documented on polish._LBFGS_FTOL.
#
#
# POLISH_TOL_WINDOW itself is polish.py's (imported above): the stopping rule
# and the progress line are the shared driver's (JDE 2026-10-07: one code
# path for both engines); this engine reports each sweep to the monitor and
# stops a seed when told to.


# Acceptance the polish adapts gamma toward, and how many proposals it
# measures over before each adjustment.  Same target and same
# (ar/target)**0.5 rule ptde_async uses, deliberately: this engine IS the
# sampler's T=1 move, so a second tuning story would be one more thing to
# keep in sync.
POLISH_TARGET_ACCEPT = 0.2
POLISH_GAMMA_WINDOW = 4  # sweeps between gamma updates


# The polish heartbeat interval, POLISH_PROGRESS_S, is polish.py's (imported
# above): one progress line for both engines.

# Floor on how often the in-batch wait wakes up to let the heartbeat fire.
# The wait aims at a quarter of `progress_interval_s` so a beat is never much
# more than 25% late; the floor is what stops a tiny interval -- the test
# suite passes 1e-9 -- from turning that wait into a spin loop.
POLISH_POLL_MIN_S = 0.05


# Sentinel for polish_seed_starts' stopping arguments: "not given".  They
# have defaults of their own only when no monitor is passed; with one, the
# monitor is the single source and passing them too is refused.
_FROM_MONITOR = object()


def polish_seed_starts(
    raw_starts,
    logp_fn,
    rng,
    scales,
    n_steps=_FROM_MONITOR,
    pop_size=None,
    gamma=None,
    tol=_FROM_MONITOR,
    tol_window=_FROM_MONITOR,
    pool=None,
    adapt_gamma=False,
    trust_fraction=0.5,
    target_accept=POLISH_TARGET_ACCEPT,
    gamma_window=POLISH_GAMMA_WINDOW,
    progress_interval_s=_FROM_MONITOR,
    eval_timeout=None,
    pool_recycler=None,
    asynchronous=True,
    monitor=None,
):
    """Parallel T=1 differential-evolution polish of each seed's raw start.

    For each seed: spawn a small population jittered at ONE scale unit
    (less where the seed's trust radius is smaller than that population's
    reach, so it opens inside the region it may move in)
    around the seed (staying inside its own basin -- this is a local
    refiner, not a search), run DE-MC at T=1 (Metropolis acceptance on
    difference-vector proposals, the same move the sampler itself uses), and
    return the best-lp point visited as the new seed.

    Stopping is NOT this function's: it is the shared driver's
    (``monitor``, a polish.PolishMonitor in sweeps -- the same rule the
    L-BFGS engine runs under, JDE 2026-10-07).  Each completed sweep is
    reported to ``monitor.step`` and a seed stops when that says so: on the
    cap, on the rate window or on the polish's wall-clock deadline.  The
    pipeline's caller, polish.polish_raw_starts, builds the monitor (rate
    window ON) and runs the polish in rounds -- see the POLISH_TOL_WINDOW
    comment for the DE measurement behind both.  Called WITHOUT a monitor,
    this function builds one from ``n_steps`` (default 150 sweeps), ``tol``
    (default None: no rate stop), ``tol_window`` (POLISH_TOL_WINDOW) and
    ``progress_interval_s`` (POLISH_PROGRESS_S) -- the historical standalone
    defaults; with one, those four must not be passed.  The wrap-up line
    names which stop fired ("stopped on rate" / "stopped on cap" / "stopped
    on timeout").

    Rationale: an unpolished solution-estimate seed (e.g. an external
    fitter's solution) can start hundreds of nats below its own basin's optimum, and
    chains rationally defect to whichever basin LOOKS best at
    initialization -- on DC2018 event 128, 26 of 27 chains abandoned the
    true branch (ultimately 500 nats better once refined) because its seed
    started ~100 nats below the wrong branch's seed. Gradient-free by
    construction (the binary-lens magnification Op has no analytic
    gradient). Greedy DE optimizers converge similarly but collapse the
    population to a point; Metropolis-at-T=1 costs the same and the caller
    only takes the best point anyway, with _make_starts re-jittering
    chains around it as usual.

    GAMMA ADAPTATION IS AVAILABLE BUT OFF BY DEFAULT, and the default is
    measured, not cautious.  The rationale for wanting it was sound: the
    fixed 2.38/sqrt(2D) step sustains a T=1 acceptance of 0.003-0.004 here
    with 84-88% of sweeps accepting NOTHING, where ptde_async -- running
    this same move on this same model -- adapts to ~0.055 and sustains
    0.18-0.19.  But measured head to head on DC2018 event 128 at equal
    wall clock, adapting gamma makes the polish WORSE:

      sweeps   adaptive gamma        fixed gamma
         150   127090 / 125321      127628 / 124880
        1500   128553 / 126740      129294 / 128584   <- fixed wins by
                                                         +741 / +1844 nats

    The reason is that 0.2 target acceptance is a SAMPLING criterion and
    this stage is OPTIMIZING.  The oversized fixed step lands few proposals
    but the ones it lands are large, and those rare jumps are what climb
    the basin -- exactly the staircase POLISH_TOL_WINDOW documents.  Tuning
    to 0.2 trades a few big productive leaps for many small well-behaved
    ones: better mixing, worse hill-climbing.  Leave this off unless you
    have measured otherwise on YOUR model.

    The historical note the flag exists for:  ptde_async starts from this same
    2.38/sqrt(2D) rule of thumb and then tunes it; measured on DC2018 event
    128 (D = 27) it settles at ~0.055 against the 0.3239 the formula gives.
    Run fixed at 0.3239 the polish sustained a T=1 acceptance of 0.003-0.004
    with 84-88% of sweeps accepting NOTHING, so most of the population never
    moved off its (badly scaled, pre-whitening) birth position at all: the
    best-lp gains came from a handful of lucky members while the rest sat
    frozen, and best-minus-median stayed ~800-1000 nats instead of the ~D/2
    a converged population shows.  Same rule as the sampler:
    ``gamma *= (ar/target)**0.5``, clipped to a factor 10 per update.

    PARALLELISM.  Proposals are pooled ACROSS SEEDS, not partitioned between
    them.  Each sweep every seed generates all ``pop_size`` proposals from
    its population as frozen at the start of that sweep; the whole batch --
    ``n_seeds * pop_size`` of them -- goes to one shared pool, and workers
    take the next available item.  Two seeds on 64 cores therefore do NOT
    get 32 each, and nothing sits idle while the other seed finishes: the
    only limit is that a batch has n_seeds*pop_size items to hand out.
    Accept/reject is applied afterwards, in the same per-seed order the
    serial engine used.

    That frozen snapshot is the one behavioural change: the serial engine
    updated member i in place, so member i+1 saw it within the same sweep.
    Drawing every proposal in a sweep against the sweep's opening state is
    standard parallel DE-MC (each member's difference vector still comes
    from two OTHER members, and its accept/reject still uses only its own
    lp), and this routine returns the best point VISITED, so what matters is
    coverage rather than the exact chain.

    ``pool`` is anything with a ``map``; ``None`` keeps the serial path,
    which stays byte-for-byte the old behaviour when ``adapt_gamma=False``.
    A pool that also has ``apply_async`` -- every ``multiprocessing.Pool``
    -- gets the interleaved evaluation described under PROGRESS.

    ASYNCHRONOUS BY DEFAULT ON A REAL POOL (``asynchronous=True``, review
    2.4.14, JDE 2026-09-15).  The sweep-batch description above is the
    SYNCHRONOUS engine, and it has the defect ptde_async was written to
    remove: one batch of ``n_seeds * pop_size`` proposals is one barrier,
    so a single expensive evaluation idles every other worker until it
    returns.  Measured on DC2018-226 (32 workers, job 46562457): each ~23 s
    sweep had all 32 workers busy for ~6 s and then drained 19, 15, 10, 8,
    6, 4, 2, 1 while the batch's dearest VBM proposals finished -- 15.3 of
    32 workers computing on average, 43% per-worker CPU over ten hours.
    So on a pool whose ``apply_async`` takes ``callback`` / ``error_callback``
    (every ``multiprocessing.Pool``) the polish now follows ptde_async's
    procedure: every (seed, member) slot keeps ONE proposal in flight,
    results are consumed in ARRIVAL order, each result is accepted or
    rejected against its own member's current lp, and the slot's next
    proposal is drawn from the population AS IT IS THEN -- other members
    may have moved while this one was out.  Nothing waits for anything but
    its own evaluation, so a 15 s proposal costs one worker 15 s and the
    other 31 keep polishing.  The budget is the same ``n_steps`` SWEEPS,
    counted as ``n_steps * pop_size`` completed proposals per seed; gamma
    adaptation and the opt-in improvement window run on the same
    per-sweep cadence, counted in completed proposals.  The trust radius,
    best-visited tracking and every wrap-up line are shared with the
    synchronous engine.

    What the asynchrony costs is exactly what it costs ptde_async
    (samplers.md, "Reproducibility"): the trajectory depends on arrival
    order, so a seed fixes the draws and not the chain, and two runs on a
    pool are no longer bit-identical.  ``asynchronous=False`` restores the
    deterministic batch engine, which is also what the serial path and a
    bare-``map`` pool always run.  The pipeline's start under the DE polish
    is therefore reproducible only with ``cores: 1`` or the synchronous
    flag -- the L-BFGS path has no RNG and is unaffected.  ``eval_timeout``
    is enforced the async way too: in-flight submissions are scanned on a
    wall clock, a stale one writes off EVERY in-flight submission (a pool
    cannot lose one worker), the pool is recycled through ``pool_recycler``
    and the written-off slots are resubmitted with fresh proposals; a
    result that raced the write-off finds its id gone and is dropped.

    PROGRESS.  Every ``progress_interval_s`` seconds of wall clock one line
    is logged (by the monitor -- the shared progress line -- with this
    engine's acceptance counts appended): which sweep against the cap,
    elapsed, an upper-bound ETA at the rate so far, and each seed's gain so
    far.  This engine is the long
    pole of a gradient-free wrap-up and used to run entirely mute -- on
    examples/ob09020 the log's last line was the gradient-fallback notice
    and then nothing for 38 minutes, so the only way to tell computing from
    hung was to sample /proc/<pid>/stat twice (review 2.3.5).  Set
    ``progress_interval_s=None`` to silence it.

    **The beat fires from INSIDE a batch, not only between sweeps** (review
    3.4.4).  One sweep is one batch of ``n_seeds * pop_size`` evaluations,
    and when that batch was one blocking ``pool.map`` the heartbeat could
    only fire after it returned -- so a wedged VBM evaluation, the single
    case this feature exists for, produced silence forever and the /proc
    claim above was false exactly when it mattered.  On a pool with
    ``apply_async`` the batch is now collected one result at a time (in
    submission order, so the accept/reject stream is unchanged), the wait
    wakes every ``POLISH_POLL_MIN_S``-floored quarter-interval, and a
    mid-batch line says which sweep is IN PROGRESS and how many of its
    proposals have come back.  A repeating "17/64 proposals back" is what
    "computing" looks like; a frozen one is what "hung" looks like.  The
    opening batch that scores the populations gets the same treatment.  A
    bare-``map`` pool and the serial path keep the single blocking call and
    beat between sweeps only, as before.

    ``eval_timeout`` (seconds, default None = wait forever) is the same
    contract the samplers' ``sampler: eval_timeout:`` has: a single logp
    call that exceeds it is abandoned and scored -inf, which the Metropolis
    test rejects for free.  It needs a real pool -- there is no way to time
    out a call in-process -- and it leaves a WEDGED WORKER behind, which no
    ``multiprocessing.Pool`` can kill individually.  So a caller that sets
    it should also pass ``pool_recycler``: a callable taking the current
    pool and returning a fresh one (``_common.recycle_pool``), which is
    called after any batch that timed out.  The pool stays the CALLER's to
    tear down -- the recycler is how the caller learns which object it now
    owns, so its own teardown (``_common._shutdown_pool``, never
    ``join()``: review 2.4.1) reaches the live pool rather than the dead
    one.  Without a recycler the timeouts are still honored and the loss of
    the worker is logged.

    Returns (polished_starts, dlp_per_seed).
    """
    # MULTI-SEED TRUST REGION (`trust_fraction`).  The polish is a
    # basin-agnostic optimizer: nothing ties a seed to the basin it was
    # provided to represent, and a seed far below its own optimum will walk
    # wherever the surface leads.  Measured on DC2018 event 128: the two
    # solution seeds (s = 0.977 and its s <-> 1/s mirror at 0.863) BOTH
    # polished across s = 1 onto nearby shoulders, so the mirror basin
    # entered sampling unrepresented -- and, for the record, NOT through
    # cross-seed proposals: difference vectors always came from the seed's
    # own population, and the "pooled across seeds" in this docstring refers
    # to evaluation batching only.  Each seed's own walk did it.
    #
    # With several seeds the whole point is preserving their DISTINCTNESS,
    # so each seed's accepted moves are confined to a radius of
    # `trust_fraction` times the distance (in preliminary-scale units) to
    # its nearest other seed: no seed can cross the midpoint toward a
    # neighbour.  A single seed keeps radius infinity -- the canonical start
    # may legitimately need to travel thousands of nats (ob140939), and its
    # basin identity is not load-bearing.  `trust_fraction=None` disables.
    # Wrap-up logs each seed's displacement and warns when two polished
    # seeds end closer than a quarter of their original separation, which
    # is what basin collapse looks like from the outside.
    if isinstance(raw_starts, dict):
        raw_starts = [raw_starts]
    keys = list(raw_starts[0].keys())
    n_params = sum(np.asarray(v).size for v in raw_starts[0].values())
    own_monitor = monitor is None
    if own_monitor:
        monitor = PolishMonitor(
            len(raw_starts),
            unit="sweeps",
            cap=150 if n_steps is _FROM_MONITOR else n_steps,
            tol=None if tol is _FROM_MONITOR else tol,
            window=(
                POLISH_TOL_WINDOW
                if tol_window is _FROM_MONITOR
                else tol_window
            ),
            label="PTDE seed polish",
            log=logger,
            progress_interval_s=(
                POLISH_PROGRESS_S
                if progress_interval_s is _FROM_MONITOR
                else progress_interval_s
            ),
            opening_text="scoring the initial population",
        )
    else:
        given = [
            name
            for name, v in (
                ("n_steps", n_steps),
                ("tol", tol),
                ("tol_window", tol_window),
                ("progress_interval_s", progress_interval_s),
            )
            if v is not _FROM_MONITOR
        ]
        if given:
            raise TypeError(
                f"polish_seed_starts: {given} passed together with a "
                f"monitor; the monitor owns the cap, the rate window and the "
                f"progress interval"
            )
        if monitor.n_seeds != len(raw_starts):
            raise ValueError(
                f"polish_seed_starts: the monitor is for {monitor.n_seeds} "
                f"seed(s), the call has {len(raw_starts)}"
            )
    progress_interval_s = monitor.progress_interval_s
    n_steps = monitor.cap
    if pop_size is None:
        pop_size = int(max(8, min(2 * n_params, 64)))
    if gamma is None:
        gamma = 2.38 / np.sqrt(2 * max(n_params, 1))

    n_seeds = len(raw_starts)
    n_timeouts = 0
    # NaN logps the polish saw (review 2.4.23), counted HERE in the parent
    # for both engines: the workers log their first one, but only the
    # parent sees them all.
    n_nan = [0]

    # Bound late, not captured: a timeout recycles `pool` into a NEW object
    # and the old one is dead, so `_map = pool.map` would keep calling the
    # corpse.
    def _map(f, xs):
        return pool.map(f, xs) if pool is not None else [f(x) for x in xs]

    # Interleaved collection (see PROGRESS in the docstring) needs a pool
    # that hands back one result at a time.  With neither a heartbeat nor a
    # timeout there is nothing to interleave FOR, so that case keeps the
    # single blocking call it has always made.
    _interleave = (
        pool is not None
        and hasattr(pool, "apply_async")
        and bool(progress_interval_s or eval_timeout is not None)
    )
    poll_s = None
    if _interleave and progress_interval_s:
        poll_s = max(POLISH_POLL_MIN_S, float(progress_interval_s) / 4.0)
    # The asynchronous engine needs a pool whose apply_async delivers results
    # through callbacks (see ASYNCHRONOUS in the docstring).  A bare-map pool
    # and the serial path keep the synchronous batch loop.
    _async = (
        bool(asynchronous)
        and pool is not None
        and hasattr(pool, "apply_async")
    )

    def _lps(props, on_progress=None):
        """Evaluate a flat list of proposals, pooled across seeds."""
        nonlocal pool, n_timeouts
        if not _interleave:
            return [float(v) for v in _map(logp_fn, props)]
        vals, timed_out = _common._map_logp_timeout(
            pool,
            props,
            eval_timeout,
            fn=logp_fn,
            poll=poll_s,
            on_poll=on_progress,
        )
        if timed_out:
            n_timeouts += len(timed_out)
            logger.error(
                f"PTDE seed polish: {len(timed_out)} logp call(s) exceeded "
                f"eval_timeout={float(eval_timeout):.0f}s -- scoring them "
                f"-inf, which the Metropolis test rejects for free."
            )
            if pool_recycler is not None:
                logger.debug(
                    "PTDE seed polish: recycling the worker pool -- a hung "
                    "worker never rejoins it on its own."
                )
                pool = pool_recycler(pool)
            else:
                logger.warning(
                    "PTDE seed polish: no pool_recycler was supplied, so the "
                    "worker(s) that hung are gone for the rest of this "
                    "polish and every later batch runs on fewer of them."
                )
        return [float(v) for v in vals]

    # The previous progress line's per-seed acceptance totals: the next line
    # reports what was accepted in between.  Filled once the populations are
    # scored.  (The line itself, its clock and its rate are the monitor's.)
    beat = {"acc": [], "prop": []}

    def _acc_detail():
        """This engine's column of the shared progress line.

        Accepted proposals since the previous line, per seed.  "A flat
        plateau, still accepting" (the population is moving and may yet
        jump) and "accepting nothing" (a frozen population, 84-88% of
        sweeps on ob09020) are different states that the dlp column alone
        cannot tell apart.  Called only when a line is written.
        """
        acc = ", ".join(
            f"{st['n_acc_tot'] - a0}/{st['n_prop_tot'] - p0}"
            for st, a0, p0 in zip(states, beat["acc"], beat["prop"])
        )
        beat["acc"] = [st["n_acc_tot"] for st in states]
        beat["prop"] = [st["n_prop_tot"] for st in states]
        return f"  accepted since last line=[{acc}]"

    def _heartbeat(n_swept, partial=None, opening=None):
        """The shared progress line (monitor.heartbeat), RATE-LIMITED there.

        Called between sweeps and, on an interleaving pool, once per
        proposal that comes back -- safe because the monitor's one clock
        makes it idempotent, which is what lets it be `_map_logp_timeout`'s
        `on_poll`.  `opening=(n_back, n_batch)` marks the opening batch (no
        sweep has started: it is one blocking batch like any other and
        stalls like any other, so it gets a line, but there is no rate
        yet); `partial=(n_back, n_batch)` marks a batch still in flight.
        """
        if opening is not None:
            monitor.heartbeat(opening=opening)
            return
        monitor.heartbeat(n_done=n_swept, partial=partial, detail=_acc_detail)

    def _dist(a, b):
        return float(
            np.sqrt(
                sum(np.sum(((a[k] - b[k]) / scales[k]) ** 2) for k in keys)
            )
        )

    origins = [
        {k: np.array(c[k], dtype=float) for k in keys} for c in raw_starts
    ]
    if trust_fraction is not None and n_seeds > 1:
        radii = []
        for s_i in range(n_seeds):
            d_min = min(
                _dist(origins[s_i], origins[t])
                for t in range(n_seeds)
                if t != s_i
            )
            radii.append(trust_fraction * d_min)
    else:
        radii = [np.inf] * n_seeds
    # --- build every seed's population, then score them all in one batch ---
    # The opening jitter is one scale unit per coordinate, so a member starts
    # ~sqrt(D) scale units from its seed.  A seed whose trust radius is
    # smaller than that would open with every member outside its own region,
    # and _accept refuses every move that lands outside it: the polish could
    # accept nothing (MOA-2008-BLG-379: four seeds in D = 46, two pairs 3.8
    # scale units apart, radius 1.9, opening members a median 6.7 out; 0 of
    # 25,727 proposals per seed accepted in a 92 min round).  Such a seed
    # opens at the scale that puts its members a median half its radius out.
    n_dim = sum(int(np.size(raw_starts[0][k])) for k in keys)
    pops, states = [], []
    for s_i, center in enumerate(raw_starts):
        jitter = min(1.0, 0.5 * radii[s_i] / np.sqrt(n_dim))
        if jitter < 1.0:
            logger.info(
                f"PTDE seed polish: seed {s_i} opens at {jitter:.3g} scale "
                f"units of jitter, inside its trust radius "
                f"({radii[s_i]:.2f} scale units in {n_dim} dimensions)."
            )
        pop = [{k: np.array(v, dtype=float) for k, v in center.items()}]
        for _ in range(pop_size - 1):
            pop.append(
                {
                    k: center[k]
                    + jitter
                    * scales[k]
                    * rng.standard_normal(np.shape(center[k]))
                    for k in keys
                }
            )
        pops.append(pop)

    n_trust_rej = [0] * n_seeds

    flat = [p for pop in pops for p in pop]
    n_flat = len(flat)
    flat_lps = _lps(
        flat, on_progress=lambda k: _heartbeat(0, opening=(k, n_flat))
    )
    for s, center in enumerate(raw_starts):
        lps = np.array(flat_lps[s * pop_size : (s + 1) * pop_size])
        if np.isnan(lps[0]):
            # Member 0 IS the seed, unjittered.  A NaN there is the model
            # failing at its own claimed start (not a bound); it would also
            # become every re-centered member's lp below and freeze the
            # population, since no Metropolis test against NaN passes.
            raise ValueError(
                f"PTDE seed polish: the model's logp is NaN at seed {s} "
                f"exactly (not -inf: a model bug such as a 0*inf / "
                f"where-trap, not a bound hit).  Raw seed: "
                f"{_common.format_raw_proposal(center)}"
            )
        n_nan[0] += _common.count_nan_logps(lps)
        # Non-finite members re-center (a jitter may cross a hard bound).
        for i in np.nonzero(~np.isfinite(lps))[0]:
            pops[s][i] = {
                k: np.array(v, dtype=float) for k, v in center.items()
            }
            lps[i] = lps[0]
        best_i = int(np.nanargmax(lps))
        states.append(
            {
                "lps": lps,
                "best": {k: v.copy() for k, v in pops[s][best_i].items()},
                "best_lp": float(lps[best_i]),
                # member 0 is the exact center, so this is the seed's own lp
                "lp0": float(lps[0]),
                "gamma": float(gamma),
                "n_acc": 0,
                "n_prop": 0,
                # Run totals for the progress line; n_acc / n_prop above are
                # reset by every gamma adaptation window.
                "n_acc_tot": 0,
                "n_prop_tot": 0,
                "n_acc_member": np.zeros(pop_size, dtype=int),
                "n_done": 0,  # completed proposals (async budget)
                "steps": 0,  # completed sweeps (gamma cadence)
            }
        )
        # The seed's own lp opens its record with the driver; the best of
        # the opening population is already progress.
        monitor.begin(s, lps[0])
        monitor.observe(s, float(lps[best_i]))
    beat["acc"] = [0] * n_seeds
    beat["prop"] = [0] * n_seeds

    def _propose(s, i):
        pop, g = pops[s], states[s]["gamma"]
        j1, j2 = _pick_two(rng, pop_size, i)
        return {
            k: pop[i][k]
            + g * (pop[j1][k] - pop[j2][k])
            + 1e-4 * scales[k] * rng.standard_normal(np.shape(pop[i][k]))
            for k in keys
        }

    def _accept(s, i, prop, lp):
        """One Metropolis test for member i of seed s; shared by both engines."""
        st = states[s]
        st["n_prop"] += 1
        st["n_prop_tot"] += 1
        if np.isnan(lp):
            n_nan[0] += 1
        if np.isfinite(lp) and np.log(rng.random()) < lp - st["lps"][i]:
            if _dist(prop, origins[s]) > radii[s]:
                n_trust_rej[s] += 1
                return
            pops[s][i], st["lps"][i] = prop, lp
            st["n_acc"] += 1
            st["n_acc_tot"] += 1
            st["n_acc_member"][i] += 1
            if lp > st["best_lp"]:
                st["best_lp"] = lp
                st["best"] = {k: v.copy() for k, v in prop.items()}
                monitor.observe(s, lp)

    def _end_of_sweep(s):
        """Per-sweep bookkeeping: gamma adaptation, then the sweep goes to
        the driver, which decides whether the seed stops (cap, rate window,
        wall-clock deadline)."""
        st = states[s]
        st["steps"] += 1
        if adapt_gamma and st["steps"] % gamma_window == 0:
            # Nothing accepted at all is next_gamma's shrink branch:
            # the (ar/target)**0.5 rule has no signal to use there.
            ar = st["n_acc"] / max(st["n_prop"], 1)
            st["gamma"] = next_gamma(st["gamma"], ar, target_accept)
            st["n_acc"] = st["n_prop"] = 0
        monitor.step(s, st["best_lp"])

    def _run_async():
        """ptde_async's procedure for the polish (see ASYNCHRONOUS above)."""
        nonlocal pool, n_timeouts
        budget = math.inf if n_steps is None else int(n_steps) * pop_size
        result_q = queue.Queue()
        in_flight = {}  # sub_id -> (s, i, prop, t_submitted)
        n_sub = [0] * n_seeds
        seq = [0]

        def _submit(s, i):
            prop = _propose(s, i)
            seq[0] += 1
            sub_id = seq[0]
            in_flight[sub_id] = (s, i, prop, time.monotonic())
            n_sub[s] += 1

            def _cb(result, sub_id=sub_id):
                result_q.put((sub_id, result))

            def _ecb(exc, sub_id=sub_id, s=s, i=i):
                logger.error(
                    f"PTDE seed polish: worker exception at seed {s} "
                    f"member {i}: {exc}"
                )
                result_q.put((sub_id, -np.inf))

            pool.apply_async(
                logp_fn, (prop,), callback=_cb, error_callback=_ecb
            )

        def _live():
            return [s for s in range(n_seeds) if not monitor.done(s)]

        def _beat():
            live = _live()
            if not live:
                # The DRAIN: every seed has stopped (cap, rate or the
                # deadline -- which ends seeds, never calls) and the loop is
                # waiting on what is still in flight.  Say so, every
                # interval: this tail held OGLE-2013-BLG-0341's polish ~1 h
                # past its budget and logged nothing for 10.75 h (review
                # 2.6.35).
                if in_flight:
                    oldest = time.monotonic() - min(
                        t0 for (_, _, _, t0) in in_flight.values()
                    )
                    note = (
                        f"each is written off at "
                        f"eval_timeout={float(eval_timeout):.0f}s."
                        if eval_timeout is not None
                        else "no eval_timeout is set, so the polish waits "
                        "for every one of them."
                    )
                    monitor.heartbeat(draining=(len(in_flight), oldest, note))
                return
            done_sweeps = min(states[s]["n_done"] for s in live)
            _heartbeat(
                done_sweeps // pop_size,
                partial=(done_sweeps % pop_size, pop_size),
            )

        wait_s = poll_s if poll_s is not None else 1.0
        if eval_timeout is not None:
            wait_s = min(
                wait_s, max(POLISH_POLL_MIN_S, float(eval_timeout) / 4.0)
            )
        last_scan = [time.monotonic()]

        def _enforce_timeout():
            """Write off every in-flight submission once one is stale."""
            nonlocal pool, n_timeouts
            if eval_timeout is None or not in_flight:
                return
            now = time.monotonic()
            if now - last_scan[0] < wait_s:
                return
            last_scan[0] = now
            stale = [
                sid
                for sid, (_, _, _, t0) in in_flight.items()
                if now - t0 > float(eval_timeout)
            ]
            if not stale:
                return
            n_timeouts += len(stale)
            logger.error(
                f"PTDE seed polish: {len(stale)} logp call(s) exceeded "
                f"eval_timeout={float(eval_timeout):.0f}s -- scoring them "
                f"-inf, which the Metropolis test rejects for free."
            )
            lost = list(in_flight.items())
            in_flight.clear()
            for sid, (s, i, prop, _) in lost:
                if sid in stale:
                    # A timed-out proposal IS a proposal: rejected, counted.
                    _accept(s, i, prop, -np.inf)
                    _complete(s, i)
                else:
                    n_sub[s] -= (
                        1  # legitimate work written off; resubmit below
                    )
            if pool_recycler is not None:
                logger.debug(
                    "PTDE seed polish: recycling the worker pool -- a hung "
                    "worker never rejoins it on its own."
                )
                pool = pool_recycler(pool)
            else:
                logger.warning(
                    "PTDE seed polish: no pool_recycler was supplied, so the "
                    "worker(s) that hung are gone for the rest of this "
                    "polish and every later batch runs on fewer of them."
                )
            for sid, (s, i, _, _) in lost:
                if (
                    sid not in stale
                    and not monitor.done(s)
                    and n_sub[s] < budget
                ):
                    _submit(s, i)

        def _complete(s, i):
            """Count one finished proposal; keep the slot busy while budget remains."""
            st = states[s]
            st["n_done"] += 1
            if st["n_done"] % pop_size == 0:
                _end_of_sweep(s)
            if not monitor.done(s) and n_sub[s] < budget:
                _submit(s, i)

        for s in _live():
            for i in range(pop_size):
                if n_sub[s] < budget:
                    _submit(s, i)

        while in_flight:
            try:
                sub_id, result = result_q.get(timeout=wait_s)
            except queue.Empty:
                _beat()
                _enforce_timeout()
                continue
            meta = in_flight.pop(sub_id, None)
            if meta is None:
                continue  # written off by the timeout recovery
            s, i, prop, _ = meta
            try:
                lp = float(result)
            except (TypeError, ValueError):
                lp = -np.inf
            _accept(s, i, prop, lp)
            _complete(s, i)
            _beat()
            _enforce_timeout()

    if _async:
        _run_async()

    # The synchronous batch engine.  Zero sweeps when the asynchronous one
    # has already spent the budget above.
    # The cap is the driver's (monitor.step ends every seed on it), so the
    # loop runs until no seed is live.
    _sweep = 0
    while not _async:
        live = [s for s in range(n_seeds) if not monitor.done(s)]
        if not live:
            break

        # One batch of proposals from every live seed, against that seed's
        # population as frozen at the start of this sweep.
        batch, index = [], []
        for s in live:
            for i in range(pop_size):
                batch.append(_propose(s, i))
                index.append((s, i))
        n_batch = len(batch)
        lps_batch = _lps(
            batch,
            on_progress=lambda k: _heartbeat(_sweep, partial=(k, n_batch)),
        )

        for (s, i), prop, lp in zip(index, batch, lps_batch):
            _accept(s, i, prop, lp)

        for s in live:
            _end_of_sweep(s)

        _sweep += 1
        # Heartbeat (see PROGRESS in the docstring).
        _heartbeat(_sweep)

    if n_timeouts:
        logger.warning(
            f"PTDE seed polish: {n_timeouts} proposal(s) exceeded "
            f"eval_timeout={float(eval_timeout):.0f}s and were rejected.  "
            f"The polished seeds are still valid -- a rejected proposal "
            f"cannot move a population -- but that part of the surface went "
            f"unexplored, and a hang this repeatable is worth reproducing "
            f"offline."
        )

    if n_nan[0]:
        logger.error(
            f"PTDE seed polish: {n_nan[0]} logp evaluation(s) returned NaN "
            f"and were rejected as if outside the support.  A NaN is a model "
            f"bug, not a bound; the polish could not explore that region "
            f"(each pool worker logged its first NaN proposal)."
        )

    polished, dlps = [], []
    for s, st in enumerate(states):
        polished.append(st["best"])
        dlps.append(st["best_lp"] - st["lp0"])
        engine_detail = (
            f"{st['steps']} steps x {pop_size} pop, accepted "
            f"{st['n_acc_tot']}/{st['n_prop_tot']} proposals, gamma "
            f"{gamma:.4f}->{st['gamma']:.4f}"
        )
        if own_monitor:
            # Standalone call: this line is the only record, so it carries
            # the gain and the stop reason ("on rate", "on cap", "on
            # timeout" in so many words -- a seed still climbing at its cap
            # is a candidate for another round; one that stopped on rate ran
            # a whole window without gaining).  The words are the monitor's.
            logger.debug(
                f"PTDE seed polish: seed {s} lp {st['lp0']:.1f} -> "
                f"{st['best_lp']:.1f} "
                f"(dlp=+{st['best_lp'] - st['lp0']:.1f}, {engine_detail}, "
                f"{monitor.describe(s)})"
            )
        else:
            # Under the driver (polish.polish_raw_starts), which logs the
            # gain and the stop reason in its own per-seed line for both
            # engines; this line adds what only this engine knows.
            logger.debug(f"PTDE seed polish: seed {s}: {engine_detail}.")
        # Where the population ENDED, not only its best member.  At the
        # fixed step's ~0.3% acceptance most members never leave their
        # birth position, and a population that is one migrant plus 63
        # frozen members proposes 70-unit throws for the rest of the run
        # (review 2.4.14).  These two numbers are how that is seen.
        frozen = int(np.sum(st["n_acc_member"] == 0))
        radii_to_best = sorted(_dist(m, st["best"]) for m in pops[s])
        logger.debug(
            f"PTDE seed polish: seed {s} population: {frozen}/{pop_size} "
            f"members never moved; distance to best (scale units) median "
            f"{radii_to_best[pop_size // 2]:.1f}, max {radii_to_best[-1]:.1f}"
            f"{' (asynchronous engine)' if _async else ''}."
        )
    # Basin-coverage diagnostics: say where each seed went, and warn when
    # two polished seeds have effectively merged -- the failure mode the
    # trust region exists to prevent, still reachable via trust_fraction=None
    # or by seeds that were near-duplicates to begin with.
    if n_seeds > 1:
        for s_i in range(n_seeds):
            moved = _dist(polished[s_i], origins[s_i])
            extra = (
                f", {n_trust_rej[s_i]} proposals refused by the trust radius"
                f" ({radii[s_i]:.1f} scale units)"
                if np.isfinite(radii[s_i])
                else ""
            )
            logger.debug(
                f"PTDE seed polish: seed {s_i} moved {moved:.1f} scale "
                f"units from its start{extra}."
            )
        for s_i in range(n_seeds):
            for t in range(s_i + 1, n_seeds):
                d0 = _dist(origins[s_i], origins[t])
                d1 = _dist(polished[s_i], polished[t])
                if d0 > 0 and d1 < 0.25 * d0:
                    logger.warning(
                        f"PTDE seed polish: seeds {s_i} and {t} ended "
                        f"{d1:.1f} scale units apart (started {d0:.1f}) -- "
                        "multi-seed basin coverage may have collapsed; the "
                        "sampler will start these chains in what is "
                        "effectively one basin."
                    )
    return polished, dlps


# ---------------------------------------------------------------------------
# Deterministic Even-Odd (DEO) swap schedule + round-trip diagnostics
# (Syed et al. 2022, JRSS-B, "Non-reversible parallel tempering"; reference
# implementation Pigeons.jl). The DEO schedule changes only WHICH adjacent
# rung pairs are attempted on a given swap round, not the per-swap Metropolis
# test, so parallel-tempering invariance is untouched. Alternating the pair
# offset each round makes the temperature-index process non-reversible: a
# configuration that just moved up the ladder tends to keep moving up rather
# than immediately undoing the move, so round trips (cold -> hot -> cold, the
# excursions that transport a chain out of one posterior mode and into
# another) scale O(n_temps) instead of the O(n_temps^2) of random-pair swaps.
# ---------------------------------------------------------------------------


def _active_rungs(step, n_temps, thin_start, thin_factor, thin_after=0):
    """Rung indices that propose a DE move at this step.

    Rungs below thin_start always propose; rungs at or above it only
    propose every thin_factor-th step (thin_factor<=1 -> always, i.e. no
    thinning).  Before step thin_after every rung proposes every step: the
    warm-up described under rung_thin_after in ptde_sample. Swaps are unaffected by thinning -- they only exchange
    already-cached (population, logp) pairs between adjacent rungs, so a
    rung that skipped its own DE move this step can still participate in
    a swap using its last-computed logp.

    Rationale (the measured slow-evaluation tail; see ptde_async.py's
    module docstring): PTDE's per-step wall time is
    gated by the SLOWEST of all n_temps*n_chains proposals. Hot rungs
    (large T) explore a heavily flattened target and routinely draw
    parameter combinations that are individually expensive to evaluate but
    scientifically irrelevant (only the T=1 rung's draws are kept). Thinning
    them directly cuts the number of chances per step to draw from that
    expensive tail, at the cost of slower mixing for swap partners.
    """
    if thin_factor <= 1 or step < thin_after:
        return list(range(n_temps))
    return [
        k for k in range(n_temps) if k < thin_start or step % thin_factor == 0
    ]


# Shortest window the tune-phase adaptation may use.  gamma reads one
# window's acceptance and the ladder reads its swap rates; both are noisy
# estimates, and a window of a few steps makes the ladder re-space on noise
# (measured: a 15-step window took test_ptde_deo's DEO arm from hundreds of
# round trips to zero).
MIN_ADAPT_WINDOW = 50


def adaptation_window(tune, log_every, min_window=MIN_ADAPT_WINDOW):
    """Steps between tune-phase adaptation windows.

    gamma and the ladder adapt during TUNE only, at these boundaries.  The
    cadence used to be `log_every`, which is derived from tune + draws, so
    the number of windows was 20 * tune/(tune+draws): asking for more draws
    bought LESS step-size tuning.  A DC2018 production run (tune 5000,
    draws 50000) got exactly ONE window -- one sqrt-damped correction,
    gamma 0.2695 -> 0.1046 -- and then sampled 50,000 draws at 4.7%
    acceptance against a 20% target, while the 27-D bench (tune 385, draws
    1158) got five, reached 21%, and looked healthy.  Every short test hid
    it.

    Two guards, in this order:
      * at most `log_every`, so a run NEVER adapts less often than it did;
      * at least `min_window` steps, because both consumers read a window's
        acceptance or swap rates and a few-step window is noise.  A 15-step
        window made the ladder re-space on noise and took
        test_ptde_deo's DEO arm from hundreds of round trips to zero.
    """
    if tune <= 0:
        return log_every
    return min(log_every, max(min_window, tune // 20))


def ptde_sample(
    model,
    system,
    draws,
    tune,
    *,
    n_temps=8,
    T_max=200.0,
    n_chains=None,
    cores=None,
    initvals=None,
    raw_starts=None,
    seed_indices=None,
    raw_scales=None,
    gamma=None,
    target_accept=0.20,
    adapt_gamma=True,
    de_jitter=DE_JITTER,
    swap_interval=1,
    swap_schedule="deo",
    target_swap_rate=None,
    adapt_ladder=False,
    de_mode_hop=0.0,
    rung_thin_factor=1,
    rung_thin_start=None,
    rung_thin_after=0,
    collect_rung_timing=False,
    seed=None,
    log_interval=None,
    plot_prefix=None,
    min_ess=1000,
    max_rhat=1.01,
    maxtime=None,
    eval_timeout=None,
    start_dispersion=None,
    lp_plausibility_ceiling=None,
    progress_callback=None,
    store_hot_chains="auto",
    tune_forecast=_common.DEFAULT_TUNE_FORECAST,
    tune_forecast_after=_common.DEFAULT_TUNE_FORECAST_AFTER,
    nthin=1,
):
    """
    Parallel Tempering + Differential Evolution sampler.

    Parameters
    ----------
    model : PyMC model (from system.build_model())
    system : EXOZIPPy System (MAP start + raw→physical conversion)
    draws, tune : int
    n_temps : int | "auto"  -- temperature rungs (default 8, EXOFASTv2
               parity); "auto" → max(8, ceil(sqrt(D/2)·ln(T_max))), sized
               for adjacent-rung energy overlap (see resolve_n_temps).
               Every run also logs the measured communication barrier and
               warns when the ladder is the mixing bottleneck
               (ladder_health_report).
    T_max : float   -- hottest temperature (default 200, EXOFASTv2 parity)
    n_chains : int | None  -- chains per temperature rung;
               None → 2 × n_params (standard DE minimum for good mixing)
    cores : int | None  -- CPU cores for parallel logp evaluation. NOT one
               core per chain: the pool is capped at the proposal count
               (n_temps x n_chains) but sized from the MACHINE, as
               max(1, min(0.75*n_cpu, n_cpu - 1)) -- see
               _common.create_pool, and run.py, which applies the same
               formula when the sampler block leaves `cores` unset. A
               64-core box therefore runs a 320-proposal step 47 at a time,
               not 320. Passing a value above the physical count is allowed
               and warns.
    initvals : list[dict] | None  -- n_chains raw-space starting dicts for
               the T=1 rung; replicated across hotter rungs.
               None → probe-based from MAP (same logic as DEMetropolis block).
    gamma : float   -- DE proposal scale; None → 2.38 / sqrt(2 × n_params)
    target_accept : float  -- T=1 acceptance rate target for gamma adaptation (default 0.20)
    adapt_gamma : bool     -- scale gamma toward target_accept during tune (default True)
    de_jitter : float  -- epsilon term of the ter Braak 2006 DE move, in raw
               (whitened) units where every scale is ~1 (default
               _common.DE_JITTER = 1e-4; 0 disables). Without it, sampling
               is confined to the affine hull of the initial T=1 starts,
               which silently truncates the posterior when
               n_chains <= n_params.
    swap_interval : int  -- attempt temperature swaps every N steps
    swap_schedule : {"deo", "random"}  -- "deo" (default) uses the
        non-reversible even-odd schedule; "random" is DIAGNOSTIC ONLY and
        measured decisively worse (it lost a mode; see this module's
        docstring for the numbers).  "deo" (default) uses the
               Deterministic Even-Odd non-reversible schedule (Syed et al.
               2022): even swap rounds attempt rung pairs (0,1),(2,3),...;
               odd rounds (1,2),(3,4),.... Within an attempted pair, chain i
               of the colder rung is paired with chain perm[i] of the hotter
               rung under a fresh random permutation each round, so n_chains
               swaps are attempted per pair (each pairwise swap satisfies
               detailed balance at fixed pairing). "random" restores the
               legacy one-random-chain-pair-per-adjacent-rung schedule for
               A/B comparison.
    target_swap_rate  -- reserved (kept so the API won't need to change).
    adapt_ladder : bool  -- when True, re-space the ladder during tuning to
               equalize the per-rung communication barrier (Syed et al. 2022);
               adaptation stops when tuning ends (adapting afterward would
               break invariance -- same rule the gamma adaptation follows).
               Default False keeps the geometric ladder (EXOFASTv2 parity).
    rung_thin_factor : int  -- update rungs >= rung_thin_start only every
               rung_thin_factor-th step (default 1 = no thinning, every rung
               proposes every step). Directly cuts the number of chances per
               step that a hot, heavily-flattened rung draws a parameter
               combination that is expensive to evaluate but scientifically
               irrelevant (see _active_rungs for the measurement this
               is argued from). Swaps are
               unaffected -- they exchange cached (population, logp) pairs
               and need no new evaluation.
    rung_thin_start : int | None  -- first rung index subject to thinning;
               None -> n_temps // 2. Clamped to >= 1: the T=1 rung (index 0,
               the only one whose draws are kept) is never thinned.
    rung_thin_after : int  -- thin only from this step on (default 0: from
               the start).  A thinned rung makes 1/rung_thin_factor of the
               moves, so during burn-in it lags the unthinned rung below it,
               and the swap between them collapses: TOI-1302 (39 rungs,
               factor 4 from rung 8) settled its unthinned pairs at
               0.35-0.39 by step 1500 while the boundary pair sat at 0.00,
               its hot side ~100+ lp behind.  The thinned rungs lag
               TOGETHER, so the pairs above the boundary look healthy and
               only the boundary shows it.  A warm-up of about the steps
               the cold rungs need to settle lets every rung burn in at
               full rate; thinning is a cost choice, not a correctness one,
               so switching it on mid-tune changes nothing else.
    collect_rung_timing : bool  -- diagnostic: record per-call wall time and
               attribute it to a rung, logging a summary (count, median,
               mean, p90, p99, max, counts over 0.1 s and 1 s per rung,
               and -- sync loop only, where a gather IS a step -- the
               fraction of steps holding a call over 0.5 s and the
               slowest/median call ratio per step, which is what synchrony
               costs) when sampling finishes, and writing every per-call
               time with its step and rung to <label>_rung_times.npz in the
               working directory.
               Default False (zero overhead when off). This is the
               measurement the sampler's optimization work is argued from --
               it is what localized the slow-evaluation tail to the top two
               rungs of DC2018_128 (see ptde_async.py's module
               docstring).
    seed : int | None
    log_interval : int | None -- steps between progress log lines (None → 5%)
    plot_prefix : str | None  -- if set, generate ensemble-start plots at this path prefix
    eval_timeout : float | None  -- user-settable per-call wall-clock timeout (seconds)
               for a single logp evaluation (default None = no timeout; proposals run
               to completion no matter how long they take). Opt in with a value
               (e.g. 10.0) for models whose logp can call into a backend known to
               occasionally hang on pathological parameter combinations. A call that
               doesn't return within the timeout is treated as -inf (the proposal is
               rejected by the normal accept/reject logic) and the worker pool is
               recycled, since the stuck worker may never return.
               Has no effect when cores<=1 (no worker pool to enforce it against).
    maxtime : float | None  -- wall-clock budget in seconds; sampling stops
               gracefully once exceeded, keeping whatever draws were already
               collected. SIGINT (Ctrl+C) or SIGTERM (e.g. `qsig -s SIGTERM
               <job_id>` / `kill -TERM <pid>`) trigger the same graceful
               stop-after-this-step behavior on demand, without waiting for
               maxtime.
    tune_forecast : {"shorten", "abort", "off"}  -- what to do when, after
               tune_forecast_after steps, the measured step rate puts the
               end of TUNE past maxtime (a run stopped by maxtime in tune
               saves nothing).  "shorten" (default) cuts tune so draws fit,
               warns, and stamps posterior.attrs['tune_shortened'];
               "abort" raises _common.TuneWontFitError at once.  Inert
               without maxtime.  See _common.TuneForecast.
    tune_forecast_after : int  -- steps of measured rate before the first
               forecast (default _common.DEFAULT_TUNE_FORECAST_AFTER).
    lp_plausibility_ceiling : float | None  -- |lp| threshold above which a
               T=1 chain's logp is logged as a loud one-time warning, since
               no realistic dataset's logp reaches this scale: it always
               indicates a model bug (e.g. an unbounded/uncancelled logp
               term), not physics. None -> outputs.modes.DEFAULT_LP_ABS_MAX
               (the same constant identify_modes uses to reject runaway
               draws post-hoc).
    progress_callback : callable | None  -- optional GUI progress hook invoked
               at each geometric convergence check (bounded overhead) with a
               state dict {n_draws, n_chains, max_rhat, min_ess, elapsed_s,
               stop_reason?} plus, for snapshot writers, stored_raw/stored_lp/
               raw_var_names referencing the live T=1 draw buffers. Exceptions
               raised by the callback are logged and swallowed (see
               _safe_progress), so a monitoring failure never aborts the fit.

    nthin : int  -- keep only every nthin-th post-tune T=1 draw IN MEMORY
               (draws 0, nthin, 2*nthin, ..., at buffer index draw // nthin;
               default 1 keeps every draw).  The convergence checks, the
               progress payload and the returned trace all see the thinned
               draws; the trace's `draw` coordinate carries the true draw
               numbers and posterior.attrs[_common.NTHIN_IN_MEMORY_ATTR]
               tells run.py's save not to thin again (review 6.4.7).  The
               hot-rung group thins by store_hot_chains, not by this.

    Returns
    -------
    arviz.InferenceData with posterior and sample_stats["lp"] from T=1 chains.
    """
    # Validated before the (expensive) prologue; its clock starts with
    # maxtime's, below.
    forecast = _common.TuneForecast(
        tune,
        draws,
        maxtime,
        mode=tune_forecast,
        after=tune_forecast_after,
        label="PTDE",
        log=logger,
    )
    # ONE shared prologue for both PTDE loops (_common.prepare_ptde_run).
    # It validates, resolves the ladder and the chain count, compiles the
    # logp and the conversions, builds the rung populations, plots the start
    # ensemble and arms the hot recorder -- in an order that is load-bearing
    # for the bit-identical proposal path, and which therefore must not be
    # able to drift between the two samplers.
    run = _common.prepare_ptde_run(
        model,
        system,
        label="PTDE",
        log=logger,
        draws=draws,
        tune=tune,
        n_temps=n_temps,
        T_max=T_max,
        n_chains=n_chains,
        gamma=gamma,
        seed=seed,
        swap_schedule=swap_schedule,
        de_mode_hop=de_mode_hop,
        initvals=initvals,
        raw_starts=raw_starts,
        seed_indices=seed_indices,
        raw_scales=raw_scales,
        start_dispersion=start_dispersion,
        plot_prefix=plot_prefix,
        lp_plausibility_ceiling=lp_plausibility_ceiling,
        collect_rung_timing=collect_rung_timing,
        store_hot_chains=store_hot_chains,
        cores=cores,
        eval_timeout=eval_timeout,
        nthin=nthin,
    )
    nthin = run.nthin
    # Names the step loop below reads.  Bound once here rather than threaded
    # through as run.* so the loop body stays the diff-free part.
    lp_guard, rng, de_mode_hop = run.lp_guard, run.rng, run.de_mode_hop
    raw_start, model_keys, n_params = (
        run.raw_start,
        run.model_keys,
        run.n_params,
    )
    n_temps, temperatures = run.n_temps, run.temperatures
    logp_fn, layout, hot = run.logp_fn, run.layout, run.hot
    n_chains, gamma = run.n_chains, run.gamma
    chain_seed_index, rung_starts = run.chain_seed_index, run.rung_starts
    raw_to_phys, raw_to_phys_batched = run.raw_to_phys, run.raw_to_phys_batched
    raw_var_names, out_var_names = run.raw_var_names, run.out_var_names

    # Rung thinning is ptde-only: it addresses the blocking that async
    # dispatch removes outright, so there is nothing for ptde_async to share.
    _rung_thin_factor = max(1, int(rung_thin_factor))
    _rung_thin_start = (
        n_temps // 2 if rung_thin_start is None else int(rung_thin_start)
    )
    _rung_thin_start = max(1, min(_rung_thin_start, n_temps))  # never thin T=1
    _rung_thin_after = int(rung_thin_after)
    if _rung_thin_after < 0:
        raise ValueError(
            f"PTDE: rung_thin_after must be >= 0, got {rung_thin_after}"
        )
    if _rung_thin_factor > 1 and _rung_thin_start < n_temps:
        logger.debug(
            f"PTDE: rung thinning enabled -- rungs >= {_rung_thin_start} "
            f"(of {n_temps}) propose every {_rung_thin_factor} steps"
            + (
                f", from step {_rung_thin_after}"
                if _rung_thin_after > 0
                else ""
            )
        )

    populations = [
        layout.pack_many([pop[i % n_chains] for i in range(n_chains)])
        for pop in rung_starts
    ]

    total_proposals = n_temps * n_chains
    # Forked by prepare_ptde_run, which scored the start populations on it
    # (review 2.6.45).
    pool, actual_cores = run.pool, run.actual_cores
    logger.info(
        f"PTDE: {n_temps} rungs x {n_chains} chains = {total_proposals} proposals/step, "
        f"{actual_cores} cores  "
        f"T=[{', '.join(f'{t:.1f}' for t in temperatures)}]"
    )
    _common.warn_serial_eval_timeout(
        eval_timeout, pool, actual_cores, "PTDE", logger
    )

    # Early-stop state: mutable list so the closure can write back to us.
    stop_requested = False
    actual_draws = 0  # post-tune T=1 draws TAKEN
    n_stored = 0  # ... of which held in the buffers (every nthin-th)
    start_time = time.time()
    forecast.t0 = start_time  # the clock maxtime is measured on
    n_eval_timeouts = 0  # incremented by _eval_logps_safe (nonlocal)
    n_nan_logp = 0  # NaN logps returned (review 2.4.23); ditto
    rung_times = [
        [] for _ in range(n_temps)
    ]  # per-rung wall times (collect_rung_timing only)
    # One entry per GATHER (i.e. per step): (elapsed[], rung[]) for every
    # proposal evaluated in that gather.  Sync pays the slowest call in each
    # gather, so the per-step slowest/median ratio is the cost of synchrony
    # -- the number TASK 8 / review 2.4.9 asks for, which the flat per-rung
    # lists above cannot give.
    rung_step_times = []

    def _eval_logps_safe(proposals, step_label, index_labels=None, rungs=None):
        """Evaluate logps for `proposals`, honoring eval_timeout if set.

        A logp call that exceeds eval_timeout is treated as -inf, which the
        normal Metropolis accept/reject logic rejects automatically. The full
        (raw and physical) parameter set that triggered the timeout is
        logged so the run can be reproduced and diagnosed offline. The
        worker process that was evaluating it may never return on its own,
        so the pool is recycled whenever a timeout occurs -- otherwise a long
        run slowly bleeds workers, one per hang, until none are left.

        index_labels : list[str] | None -- optional per-proposal identity
            (e.g. "rung 3 chain 12"), same length/order as `proposals`, used
            in place of a bare index in the timeout log message.
        rungs : list[int] | None -- optional per-proposal rung index, same
            length/order as `proposals`. When collect_rung_timing is set,
            per-call wall times are attributed to these rungs.
        """
        nonlocal pool, n_eval_timeouts, n_nan_logp
        if eval_timeout is None:
            raw = _map_logp(pool, proposals)
            if collect_rung_timing:
                lps = [r[0] for r in raw]
                if rungs is not None:
                    for r, k in zip(raw, rungs):
                        rung_times[k].append(r[1])
                    rung_step_times.append(
                        (np.array([r[1] for r in raw]), np.array(rungs))
                    )
                n_nan_logp += _common.count_nan_logps(lps)
                return lps
            n_nan_logp += _common.count_nan_logps(raw)
            return raw

        lps, timed_out = _map_logp_timeout(pool, proposals, eval_timeout)
        if timed_out:
            n_eval_timeouts += len(timed_out)
            for idx in timed_out:
                phys_params, raw_params = _common.describe_proposal(
                    proposals[idx], raw_to_phys, raw_var_names, out_var_names
                )
                who = (
                    index_labels[idx]
                    if index_labels is not None
                    else f"proposal {idx}"
                )
                logger.error(
                    f"PTDE: logp call exceeded eval_timeout={eval_timeout:.0f}s "
                    f"at {step_label} ({who}) -- rejecting this proposal.\n"
                    f"  physical params: {phys_params}\n"
                    f"  raw params: {raw_params}"
                )
            if pool is not None:
                logger.debug(
                    f"PTDE: recycling worker pool after {len(timed_out)} "
                    f"timeout(s) at {step_label} -- a hung worker never "
                    f"rejoins the pool on its own."
                )
                pool = _common.recycle_pool(pool, actual_cores)
        if collect_rung_timing:
            if rungs is not None:
                for r, k in zip(lps, rungs):
                    rung_times[k].append(r[1])
                rung_step_times.append(
                    (np.array([r[1] for r in lps]), np.array(rungs))
                )
            lps = [r[0] for r in lps]
        n_nan_logp += _common.count_nan_logps(lps)
        return lps

    _do_convergence = (
        min_ess is not None or max_rhat is not None
    ) and n_chains >= 2
    _check_gen = (
        _common._convergence_check_schedule() if _do_convergence else None
    )
    _next_check = next(_check_gen) if _check_gen else None

    def _stop_handler(sig, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt  # second signal: abort immediately
        stop_requested = True
        logger.info(
            f"PTDE: stop requested ({signal.Signals(sig).name}) -- finishing "
            "current step (send the signal again to abort immediately)"
        )

    _sig_token = _common.install_stop_handlers(_stop_handler)
    # Per-step wall-clock alarm (review 2.4.14 (e)): a step that runs far
    # longer than its peers says so WHILE it runs, and which phase it is in
    # -- the parallel logp batch ("eval") or the serial work around it.
    step_alarm = _common.StepAlarm("PTDE", logger)
    try:
        # initial logp evaluations
        flat_starts = [
            layout.unpack(populations[k][i])
            for k in range(n_temps)
            for i in range(n_chains)
        ]
        flat_start_labels = [
            f"rung {k} chain {i}"
            for k in range(n_temps)
            for i in range(n_chains)
        ]
        flat_start_rungs = [k for k in range(n_temps) for i in range(n_chains)]
        all_lps = _eval_logps_safe(
            flat_starts,
            "initial evaluation",
            index_labels=flat_start_labels,
            rungs=flat_start_rungs,
        )
        logps = [
            [all_lps[k * n_chains + i] for i in range(n_chains)]
            for k in range(n_temps)
        ]
        logger.debug(
            f"PTDE: T=1 initial lp  "
            f"min={min(logps[0]):.1f}  max={max(logps[0]):.1f}"
        )

        # storage: raw values from T=1 chains only
        # Storage for the T=1 draws, grown in chunks rather than allocated
        # at the full `draws` up front: an early stop (convergence, maxtime,
        # a user interrupt) otherwise reserves -- and, being np.zeros,
        # touches -- the entire trace it will never write.  See
        # _common.grow_draw_storage.
        # Sized in STORED draws: only every nthin-th draw is kept.
        _cap0 = min(_common.n_stored_draws(draws, nthin), _common.DRAW_CHUNK)
        stored_raw = {
            k: np.zeros((n_chains, _cap0) + raw_start[k].shape)
            for k in model_keys
        }
        stored_lp = np.zeros((n_chains, _cap0))

        n_accept = np.zeros(n_temps)
        n_propose = np.zeros(n_temps)
        n_swap_accept = np.zeros(max(n_temps - 1, 1))
        n_swap_propose = np.zeros(max(n_temps - 1, 1))
        # gamma=1 mode hops, tracked per rung so they can be REMOVED from the
        # acceptance the gamma adapter reads: hops are deliberately over-sized
        # and mostly rejected, and letting them depress that rate would make
        # the adapter shrink gamma, degrading within-mode sampling as the
        # price of attempting hops.
        n_hop_propose = np.zeros(n_temps)
        n_hop_accept = np.zeros(n_temps)

        # DEO schedule + round-trip diagnostics state. direction[k][i] tags the
        # configuration in slot (k, i) with the last extreme rung it visited;
        # tags travel with the state through swaps (see _record_round_trips).
        swap_round = 0
        n_swap_rounds = 0
        round_trips = [0]
        direction = [[0] * n_chains for _ in range(n_temps)]

        total_steps = tune + draws
        # Every progress line goes to the file log; one per
        # logger.INFO_PROGRESS_S, plus the tune -> draw boundary and the
        # last step, reaches the console (docs/logging.md).
        progress_cadence = ProgressCadence()
        log_every = log_interval or max(1, total_steps // 20)
        # THE TUNING WINDOW IS NOT THE LOGGING WINDOW, and tying them made
        # the step-size adaptation scale the wrong way with run length.
        # gamma and the ladder adapt at these boundaries during tune ONLY,
        # so with one shared cadence the number of adaptation windows was
        # 20 * tune/(tune+draws): a DC2018 production run (tune 5000, draws
        # 50000) got ONE, applied a single sqrt-damped correction
        # (0.2695 -> 0.1046) and then sampled 50,000 draws at 4.7%
        # acceptance against a 20% target, while every short test -- the
        # 27-D bench at tune 385, draws 1158 -- got five windows, reached
        # 21%, and looked fine.  Asking for more draws must not buy less
        # tuning.  Twenty windows inside tune, whatever draws is.
        # ...but never SHORTER than the old window either.  The first cut
        # used tune//20 outright, and on a 300-step tune that is 15 steps
        # per window: the swap statistics the LADDER adaptation reads are
        # then too noisy, it re-spaces on noise, and
        # test_ptde_deo.py::test_deo_achieves_higher_round_trip_rate_than_random
        # went from hundreds of round trips to zero.  So: adapt at least as
        # often as before, never less, and never on a window under
        # MIN_ADAPT_WINDOW steps.  Short runs keep exactly their old
        # cadence; only the long ones -- the ones that were starved -- move.
        adapt_every = adaptation_window(tune, log_every)

        for step in range(total_steps):
            # The finish forecast (section 7) can only SHORTEN tune, and
            # total_steps with it, so the range above is an upper bound.
            if step >= total_steps:
                break
            phase = "tune" if step < tune else "draw"
            draw_idx = step - tune
            _t0 = time.time()
            step_alarm.begin(step + 1, "build proposals")

            # Acceptance/swap counters restart at the tune -> draw boundary,
            # UNCONDITIONALLY.  They are diagnostics -- nothing statistical
            # reads them outside the tune-gated gamma and ladder adaptations
            # below -- and the wrap-up ladder_health_report is a statement
            # about the FINAL ladder, which is only true if the window it
            # measures begins where adaptation ends.  The old rule reset
            # them inside the adapt branch, at log_every boundaries, so the
            # measured window carried however much of tune fell after the
            # last boundary, and with BOTH adaptations off it carried the
            # whole of tune (review 3.4.2).  ptde_async never resets and
            # says so where it reports.
            if step == tune:
                n_accept[:] = 0
                n_propose[:] = 0
                n_swap_accept[:] = 0
                n_swap_propose[:] = 0
                n_hop_propose[:] = 0
                n_hop_accept[:] = 0

            # 1. build DE proposals for every chain at every ACTIVE temperature
            #    (rung thinning skips hot rungs on most steps; see _active_rungs)
            props_vec = []  # packed, for the population
            props_flat = []  # unpacked, for the workers
            props_hop = []  # was this proposal a gamma=1 mode hop?
            prop_map = []
            for k in _active_rungs(
                step,
                n_temps,
                _rung_thin_start,
                _rung_thin_factor,
                _rung_thin_after,
            ):
                pop_k = populations[k]
                for i in range(n_chains):
                    # ter Braak 2006's mode-hopping move: gamma = 1 on a
                    # fraction of proposals.  Decided here rather than inside
                    # RawLayout.propose, which documents bit-identical rng
                    # draw order; the extra draw is consumed only when hops
                    # are enabled, so de_mode_hop=0 is bit-identical.
                    hop = de_mode_hop > 0.0 and rng.random() < de_mode_hop
                    vec = layout.propose(
                        rng,
                        pop_k,
                        i,
                        1.0 if hop else gamma,
                        jitter=de_jitter,
                    )
                    props_vec.append(vec)
                    props_flat.append(layout.unpack(vec))
                    props_hop.append(hop)
                    prop_map.append((k, i))
            _t_build = time.time()
            step_alarm.phase("eval (parallel logp batch)")

            # 2. evaluate all logps in parallel
            prop_labels = [f"rung {k} chain {i}" for k, i in prop_map]
            prop_lps = _eval_logps_safe(
                props_flat,
                f"step {step + 1} ({phase})",
                index_labels=prop_labels,
                rungs=[k for k, i in prop_map],
            )
            _t_eval = time.time()
            step_alarm.phase(
                "rest (accept/swap, storage, adaptation, convergence check)"
            )

            # 3. Metropolis accept/reject at effective temperature T_k
            for idx, (k, i) in enumerate(prop_map):
                T = temperatures[k]
                lp_new = prop_lps[idx]
                n_propose[k] += 1
                if props_hop[idx]:
                    n_hop_propose[k] += 1
                if np.isfinite(lp_new) and rng.random() < np.exp(
                    min(0.0, (lp_new - logps[k][i]) / T)
                ):
                    populations[k][i] = props_vec[idx]
                    logps[k][i] = lp_new
                    n_accept[k] += 1
                    if props_hop[idx]:
                        n_hop_accept[k] += 1
                    # Runaway-lp early detection (see LpPlausibilityGuard).
                    if k == 0:
                        lp_guard.check(i, lp_new)

            # 4. temperature swaps. DEO (deterministic even-odd) schedule by
            #    default -- see _deo_pairs / _record_round_trips. Each pairwise
            #    swap below is the exact same Metropolis test as the legacy
            #    random schedule, so PT invariance is untouched; only WHICH
            #    pairs (and how many) are attempted changes. Swaps are never
            #    filtered by rung thinning: they exchange cached (state, logp)
            #    pairs and need no fresh evaluation (bug 1.14 -- filtering by
            #    the thinning pattern permanently disconnected the ladder).
            if n_temps > 1 and (step + 1) % swap_interval == 0:
                # ONE swap implementation, two schedules. The schedules differ
                # ONLY in which (rung, chain, chain) triples they attempt; the
                # Metropolis test and the state exchange below are shared, so
                # PT invariance cannot differ between them. ptde_async.py has
                # always been written this way; sync duplicated the whole
                # exchange until review 7.4.4.
                #
                # GENERATORS, not lists: DEO draws one permutation then one
                # uniform per attempt, random draws two integers then one
                # uniform per rung. Materializing the attempts would consume
                # every integer draw before any uniform and change both rng
                # streams. DEO is the default, so its stream staying identical
                # is what keeps shipped fits bit-identical.
                def _deo_attempts():
                    # Fresh random chain pairing each round: rung-k chain i is
                    # swapped with rung-(k+1) chain perm[i]. Any fixed or
                    # randomized pairing is valid (each pairwise swap satisfies
                    # detailed balance at fixed pairing); a random permutation
                    # spreads swap attempts symmetrically over all n_chains.
                    perm = rng.permutation(n_chains)
                    for k, kp1 in _deo_pairs(swap_round, n_temps):
                        for i in range(n_chains):
                            yield k, kp1, i, int(perm[i])

                def _random_attempts():
                    # Legacy schedule: one random chain pair per adjacent rung.
                    # DIAGNOSTIC ONLY -- measured decisively worse; see this
                    # module's docstring for the numbers and the one use it is
                    # still good for.
                    for k in range(n_temps - 1):
                        i = int(rng.integers(n_chains))
                        j = int(rng.integers(n_chains))
                        yield k, k + 1, i, j

                attempts = (
                    _deo_attempts()
                    if swap_schedule == "deo"
                    else _random_attempts()
                )
                for k, kp1, i, j in attempts:
                    n_swap_propose[k] += 1
                    # (logp_j - logp_i) * (1/T_k - 1/T_{k+1});
                    # T_k < T_{k+1} -> factor > 0 -> accept lp increase.
                    log_a = (logps[kp1][j] - logps[k][i]) * (
                        1.0 / temperatures[k] - 1.0 / temperatures[kp1]
                    )
                    if rng.random() < np.exp(min(0.0, log_a)):
                        # .copy() first: these are numpy ROWS, so the tuple
                        # form would hold views and the second assignment
                        # would read the first one back.
                        _tmp = populations[k][i].copy()
                        populations[k][i] = populations[kp1][j]
                        populations[kp1][j] = _tmp
                        logps[k][i], logps[kp1][j] = (
                            logps[kp1][j],
                            logps[k][i],
                        )
                        direction[k][i], direction[kp1][j] = (
                            direction[kp1][j],
                            direction[k][i],
                        )
                        n_swap_accept[k] += 1
                if swap_schedule == "deo":
                    swap_round += 1
                _record_round_trips(direction, round_trips, n_temps)
                n_swap_rounds += 1

            _t_step = time.time()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    f"PTDE step {step + 1} ({phase})  "
                    f"n_props={len(props_flat)}  "
                    f"total={_t_step - _t0:.3f}s  "
                    f"build={_t_build - _t0:.3f}s  "
                    f"eval={_t_eval - _t_build:.3f}s  "
                    f"rest={_t_step - _t_eval:.3f}s  "
                    f"T1_lp=[{min(logps[0]):.1f},{max(logps[0]):.1f}]"
                )

            # 5. store T=1 draws (buffers grow in chunks; see
            #    _common.grow_draw_storage for why they are not preallocated
            #    at the full configured draw count).  Only every nthin-th
            #    draw is kept, at index draw_idx // nthin (review 6.4.7;
            #    _common.NTHIN_IN_MEMORY_ATTR); actual_draws still counts
            #    every draw taken, n_stored the ones held.
            if phase == "draw":
                if draw_idx % nthin == 0:
                    s_idx = draw_idx // nthin
                    stored_lp = _common.grow_draw_storage(
                        stored_raw, stored_lp, s_idx + 1
                    )
                    for i in range(n_chains):
                        layout.store_draw(
                            stored_raw, populations[0][i], i, s_idx
                        )
                        stored_lp[i, s_idx] = logps[0][i]
                    n_stored = s_idx + 1
                actual_draws = draw_idx + 1

                # Thinned hot-rung storage (see store_hot_chains).  The
                # thinning counter is the DRAW INDEX, because this loop is
                # step-synchronous and every rung advances together -- that
                # is the synchronous half; the rest is _common's.  Rung 0 is
                # the cold group above and the recorder refuses it.
                if hot.enabled:
                    for k in range(1, n_temps):
                        for i in range(n_chains):
                            hot.maybe_store(
                                k,
                                i,
                                populations[k][i],
                                logps[k][i],
                                draw_idx,
                            )

            # 6. progress log + gamma adaptation during tune
            # During tune the cadence is adapt_every (see above); the
            # counters are reset in this same block, so one boundary has to
            # serve both or a window's acceptance would be measured over
            # the wrong number of steps.
            window = adapt_every if phase == "tune" else log_every
            if (step + 1) % window == 0:
                ar = n_accept / np.maximum(n_propose, 1)
                sr = n_swap_accept / np.maximum(n_swap_propose, 1)

                if phase == "tune" and adapt_gamma:
                    # Scale gamma toward target_accept on the T=1 window
                    # rate (_common.next_gamma owns the rule).  A window
                    # that accepted NOTHING is skipped rather than shrunk:
                    # here that is one log interval of a tempered sampler,
                    # where the T=1 rung can legitimately stall while the
                    # ladder is still equilibrating.
                    # NON-hop T=1 rate: see n_hop_propose above.
                    ar_T1 = (n_accept[0] - n_hop_accept[0]) / max(
                        n_propose[0] - n_hop_propose[0], 1.0
                    )
                    if ar_T1 > 0:
                        gamma_new = next_gamma(gamma, ar_T1, target_accept)
                        if abs(gamma_new - gamma) / gamma > 0.01:
                            logger.debug(
                                f"PTDE gamma: {gamma:.4f} -> {gamma_new:.4f} "
                                f"(T=1 accept={ar_T1:.3f}, target={target_accept:.2f})"
                            )
                            gamma = gamma_new

                # Communication-barrier ladder adaptation (Syed et al. 2022),
                # gated to the tuning phase like the gamma adaptation above --
                # re-spacing after tuning would break invariance. Uses this
                # window's swap accept/propose counts, so it must run before
                # the reset below. Independent of adapt_gamma.
                if (
                    phase == "tune"
                    and adapt_ladder
                    and n_temps > 2
                    and n_swap_propose.sum() > 0
                ):
                    new_T = _update_ladder_barrier(
                        temperatures, n_swap_accept, n_swap_propose
                    )
                    if not np.allclose(new_T, temperatures):
                        logger.debug(
                            "PTDE ladder (barrier-equalized): "
                            f"T=[{', '.join(f'{t:.1f}' for t in new_T)}]"
                        )
                        temperatures = new_T

                # Reset window counters during tune so each adaptation period
                # is a fresh measurement (only matters while adapting; the
                # tune -> draw boundary reset at the top of the loop is
                # unconditional and is what the wrap-up report relies on).
                #
                # THE TWO RESETS MUST AGREE ON THEIR WINDOW.  ar_T1 above
                # subtracts the hop counters from n_accept/n_propose, and a
                # CUMULATIVE count subtracted from a WINDOWED one is not a
                # rate: while the hop counters were left out here, every
                # window after the first shrank its own denominator by all
                # the hops of every earlier window, so ar_T1 ran above 1.0
                # (measured 1.222, gamma 0.872 -> 2.155 instead of adapting
                # toward target_accept) or went negative, which trips the
                # `if ar_T1 > 0` guard and silently ends the adaptation for
                # the rest of tune (review 1.4.3).  Every counter that enters
                # that expression is windowed together.
                #
                # After the tune -> draw boundary reset the hop counters then
                # accumulate over the whole draw phase -- exactly the window
                # n_accept/n_propose report on -- which is what the wrap-up
                # log_mode_hop_summary below quotes.
                if phase == "tune" and (adapt_gamma or adapt_ladder):
                    n_accept[:] = 0
                    n_propose[:] = 0
                    n_swap_accept[:] = 0
                    n_swap_propose[:] = 0
                    n_hop_propose[:] = 0
                    n_hop_accept[:] = 0

                rt_rate = round_trips[0] / max(n_swap_rounds, 1)
                logger.log(
                    progress_cadence.level(
                        force=step + 1 in (tune, total_steps)
                    ),
                    f"PTDE {step + 1}/{total_steps} ({phase})  "
                    f"accept=[{', '.join(f'{r:.2f}' for r in ar)}]  "
                    f"gamma={gamma:.4f}  "
                    + (
                        f"swap=[{', '.join(f'{r:.2f}' for r in sr)}]  "
                        f"round_trips={round_trips[0]} "
                        f"(rate={rt_rate:.3f}/round)  "
                        # Per-rung median lp: a rung that lags its
                        # neighbors (burn-in, or thinning's slower moves)
                        # shows as a step here, which the swap rates
                        # alone only imply.
                        f"lp=[{', '.join(f'{np.median(lp_k):.0f}' for lp_k in logps)}]"
                        if n_temps > 1
                        else ""
                    ),
                )

            # 7. early-stop checks
            # The finish forecast: from tune_forecast_after steps on, a tune
            # whose projected end is past maxtime is shortened (or the run
            # aborted) NOW rather than lost whole at maxtime.  Shrinking
            # `tune` moves the tune -> draw boundary (and its counter reset)
            # forward; it never moves behind the step just completed.
            if phase == "tune":
                new_tune = forecast.check(step + 1, time.time())
                if new_tune != tune:
                    tune = new_tune
                    total_steps = tune + draws
                    adapt_every = adaptation_window(tune, log_every)

            if stop_requested:
                if actual_draws == 0:
                    logger.warning(
                        "PTDE: stop requested during tune -- no draws to save"
                    )
                    raise KeyboardInterrupt
                logger.info(
                    f"PTDE: stopping after {actual_draws} draws (user interrupt)"
                )
                break

            if maxtime is not None and (time.time() - start_time) > maxtime:
                if actual_draws == 0:
                    logger.warning(
                        f"PTDE: time limit {maxtime:.0f}s reached during tune -- no draws to save"
                    )
                    raise KeyboardInterrupt
                logger.info(
                    f"PTDE: wall-clock limit {maxtime:.0f}s reached "
                    f"after {actual_draws} draws"
                )
                break

            # The check schedule counts STORED draws: the test runs on the
            # thinned buffers, and its burn-in trim and ESS are in stored
            # units.  With nthin == 1 the two counts are the same number.
            if (
                phase == "draw"
                and _next_check is not None
                and n_stored >= _next_check
            ):
                converged, rhat_val, ess_val, drift = (
                    _common._check_convergence(
                        stored_raw, n_stored, min_ess, max_rhat, stored_lp
                    )
                )
                logger.info(
                    f"PTDE convergence @ {actual_draws} draws"
                    + (
                        f" ({n_stored} stored, nthin={nthin})"
                        if nthin > 1
                        else ""
                    )
                    + ": "
                    f"max_rhat={rhat_val:.4f}  min_ess={ess_val:.1f}  "
                    f"{convergence.format_drift(drift)}"
                )
                # GUI progress hook: fires at each geometric check, so overhead
                # stays bounded. Passes the live T=1 draw buffers by reference
                # so a snapshot writer can downsample them itself.
                _common._safe_progress(
                    progress_callback,
                    _common.progress_state(
                        n_stored,
                        n_chains,
                        rhat_val,
                        ess_val,
                        start_time,
                        converged,
                        stored_raw,
                        stored_lp,
                        model_keys,
                    ),
                )
                _next_check = next(_check_gen, None)
                if converged:
                    logger.info("PTDE: convergence criterion met, wrapping up")
                    break

    finally:
        step_alarm.end()
        step_alarm.close()
        _common.restore_stop_handlers(_sig_token)
        if pool is not None:
            # _shutdown_pool, not close()+join(): close() waits for every
            # in-flight evaluation to finish, and _worker_init has the
            # workers IGNORE SIGTERM, so a worker wedged in a pathological
            # logp (exactly the case eval_timeout exists for, and the
            # default is eval_timeout=None) blocks join() forever -- on the
            # ABORT path, after Ctrl+C or maxtime, with the draws already
            # collected and nothing left to wait for.  _shutdown_pool
            # terminates and escalates to SIGKILL past a grace period.
            # Safe on the normal path too: every map has completed there,
            # so there is nothing for close() to have waited on (review
            # 2.4.1; ptde_async has done this since it was written).
            _common._shutdown_pool(pool)

    # ONE shared epilogue (_common.finish_ptde_run): refuse an empty run,
    # note an early stop, assemble the trace, attach the hot group, stamp the
    # ladder statistics, report the hops and the ladder health.  What varies
    # is text and counters, so those are arguments.
    idata = _common.finish_ptde_run(
        run,
        stored_raw,
        stored_lp,
        actual_draws,
        summary_kwargs=dict(
            n_accept=n_accept,
            n_propose=n_propose,
            n_swap_accept=n_swap_accept,
            n_swap_propose=n_swap_propose,
            round_trips=round_trips[0],
            n_swap_rounds=n_swap_rounds,
            n_temps=n_temps,
            swap_schedule=swap_schedule,
            rate_unit="round",
            n_nan_logp=n_nan_logp,
            extras=(
                [f"  eval_timeouts={n_eval_timeouts}"]
                if n_eval_timeouts
                else []
            ),
        ),
        hop_counts=(n_hop_accept[0], n_hop_propose[0]),
        rung_times=rung_times if collect_rung_timing else None,
        rung_step_times=rung_step_times if collect_rung_timing else None,
    )
    forecast.stamp(idata)
    return idata
