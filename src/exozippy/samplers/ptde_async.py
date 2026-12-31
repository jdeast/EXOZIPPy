"""
Asynchronous (non-blocking) Parallel Tempering + Differential Evolution sampler.

NOT THE DEFAULT since 2026-10-04 (review 2.4.9, TASK 8): the synchronous
loop in ptde.py is recommended for Op-based models.  The straggler tail
described under MOTIVATION below was measured again on the same model at
current master and is gone (0 of 115,488 calls over 0.1 s; the slowest
call in a step is ~2x the median at ~2 ms), and head to head on
DC2018_128 this loop gave 5-14x LESS ESS per reserved core-second than
ptde.py, exactly one temperature round trip per run at every draw count
(sync 2-7), and 11-28 thousand discarded swaps.  It is kept for A/B
validation and for a model whose evaluation time is MEASURED heavy-tailed
(sampler.collect_rung_timing) -- select it explicitly with
sampler.method: "ptde_async".  The MOTIVATION paragraph is the historical
record of why it was written.  The non-sampling scaffolding both loops
share lives in exozippy.samplers._common.

MOTIVATION: ptde.py's synchronous design must wait for the SLOWEST of all
n_temps*n_chains proposals before ANY chain can advance to its next step,
because every chain's next DE proposal needs its rung-mates' CURRENT states,
and "current" is only well-defined once the whole step resolves. Production
runs on examples/DC2018_128 show this stalls the entire sampler behind a rare
but expensive near-caustic evaluation concentrated in the hottest 1-2 rungs
(measured per rung:
0.09%/0.7% of rung 6/7 calls exceed 0.1 s, and with 320 proposals/step the
odds NONE of them land in that tail across a whole run are essentially zero).
This module removes that
barrier: every (rung, chain) slot is its own continuous pipeline against a
shared worker pool -- as soon as one slot's evaluation resolves, it is
accepted/rejected and that SAME slot's next proposal is immediately
resubmitted, without waiting for any other slot. A slow evaluation ties up
only the one worker running it; every other core keeps advancing its own
chain.

STATISTICAL CAVEAT (read before trusting output): a chain's DE proposal is
built from whatever states its two partner chains CURRENTLY hold, which may
be "last accepted" rather than "just updated" if a partner's own evaluation
is still in flight elsewhere. This kind of stale-partner DE move is used in
the async-ensemble-MCMC literature, but it changes the move's detailed-
balance argument relative to the synchronous version in ptde.py, which always
uses each rung's fully up-to-date population. Swap moves are NOT affected by
this staleness concern -- logp(x) does not depend on when x was last
computed, only on x itself, and a swap always compares one (state, logp) pair
against another self-consistent pair. A swap CAN, however, replace a slot's
state while that slot's own DE proposal is in flight; accepting/rejecting
that proposal against the swapped-in state would violate detailed balance,
so every submission is stamped with its slot's state generation and a result
whose generation no longer matches (the state was swapped away underneath
it) is DISCARDED without an accept/reject transition and the slot resubmits
from its new state (the discard decision depends only on the swap event,
never on the proposal's logp, so it is a valid "do nothing" kernel mixture).
Before trusting a production posterior from this sampler on a new class of
model, validate against a synchronous PTDE run on the same model (see
tests/test_ptde_async.py for the toy-Gaussian recovery check this module
ships with).

Storage differs from ptde.py because chains are no longer synchronized on a
shared step counter: each T=1 chain accumulates its own `draws` post-tune
samples at its own pace (per-chain iteration counters `iter_count`,
per-chain draw counters `per_chain_draws`). A chain that reaches its target
`draws` count keeps evolving (so it does not go stale as a DE/swap partner
for chains still catching up) but stops being recorded. The run stops once
every chain has recorded `draws` samples, or maxtime/convergence/user-
interrupt fires first; at that point output is truncated to
min(per_chain_draws) across chains (the simplest correct option: every
chain then contributes the same number of draws, and no chain contributes
draws its peers have not caught up to).
"""

import logging
import queue
import signal
import time

import numpy as np

from exozippy.logger import ProgressCadence
from exozippy.samplers import _common, convergence
from exozippy.samplers._common import (
    DE_JITTER,
    LpPlausibilityGuard,
    _eval_logp,
    next_gamma,
)
from exozippy.samplers.ladder import (
    _deo_pair_sequence,
    _record_round_trips,
    _update_ladder_barrier,
)

logger = logging.getLogger(__name__)


def ptde_async_sample(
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
    gamma_adapt_window=None,
    adapt_ladder=False,
    ladder_adapt_window=None,
    de_mode_hop=0.0,
    de_jitter=DE_JITTER,
    swap_interval=None,
    swap_schedule="deo",
    seed=None,
    log_interval=None,
    plot_prefix=None,
    min_ess=1000,
    max_rhat=1.01,
    maxtime=None,
    eval_timeout=None,
    start_dispersion=None,
    lp_plausibility_ceiling=None,
    collect_rung_timing=False,
    progress_callback=None,
    store_hot_chains="auto",
    de_partner_snapshot=True,
    tune_forecast=_common.DEFAULT_TUNE_FORECAST,
    tune_forecast_after=_common.DEFAULT_TUNE_FORECAST_AFTER,
    nthin=1,
):
    """
    Asynchronous Parallel Tempering + Differential Evolution sampler.

    See the module docstring for the motivation and the statistical caveat
    around stale DE partners. Parameters mirror exozippy.samplers.ptde.
    ptde_sample where the meaning is identical; a few differ because chains
    are no longer synchronized on a shared step counter:

    swap_interval : int | None -- attempt one swap every `swap_interval`
               completed evaluations (any rung). None -> n_chains, chosen so
               the long-run ratio of evaluations-per-swap-attempt roughly
               matches ptde.py's one-full-round-of-swaps-per-step cadence.
    swap_schedule : {"deo", "random"} -- "random" is DIAGNOSTIC ONLY and
        measured decisively worse than the default (review 7.4.4 leg (a): 0/0
        round trips against DEO's 37/41, and one arm lost a mode).  It is kept
        as the control for diagnosing ladder transport; see ptde.py's module
        docstring.  "deo" (default) walks the adjacent
               rung pairs in a deterministic non-reversible cycling order
               (even pairs (0,1),(2,3),... first, then odd pairs (1,2),(3,4),
               ..., repeating; see ptde._deo_pair_sequence), the event-time
               analog of the synchronous DEO schedule. "random" restores the
               legacy random-adjacent-pair draw for A/B comparison. The chains
               swapped within the chosen pair are random either way, and each
               swap is the identical MH test, so invariance is untouched.
    adapt_ladder : bool -- re-space the ladder during tuning to equalize the
               per-pair communication barrier (Syed et al. 2022). Default
               False, matching the synchronous sampler. Turn it on when the
               per-rung swap acceptances are non-uniform: a round trip must
               cross every pair, so transport is throttled by the WORST
               stretch, and a geometric ladder cannot fix that by getting
               longer (measured on DC2018 event 128 -- see the block that
               calls _update_ladder_barrier below).
    ladder_adapt_window : int | None -- re-space the ladder no more often
               than once per this many swap PROPOSALS. None -> max(200,
               20 * (n_temps - 1)), i.e. about 20 proposals per adjacent
               pair. Unlike gamma's window this is not a cadence knob: the
               adaptation zeroes the per-pair swap counters, so it measures
               only what accumulated since it last ran, and running it more
               often than this makes it re-space on noise (see the block
               that calls _update_ladder_barrier).
    de_mode_hop : float -- probability of replacing the scaled DE gamma with
               gamma = 1 on a given proposal (ter Braak 2006's mode-hopping
               move; 0.1 is conventional). Default 0.0, i.e. OFF and
               bit-identical to before -- the extra rng draw is consumed only
               when this is nonzero.

               Why it exists: the DE move is x_i + gamma*(x_j - x_k) with
               gamma ~ 2.38/sqrt(2d) (0.32 at d=27, and the adapter drives it
               lower still). When x_j and x_k straddle two modes their
               difference IS the inter-mode vector -- but scaled by 0.32 the
               proposal lands a third of the way across, in the valley, and
               is rejected. So the DE move cannot cross modes at its own
               optimal scale, and ALL between-mode transport falls to PT round
               trips. At gamma = 1 the proposal translates by the full
               difference vector and arrives in the other mode. Both kernels
               are symmetric in (x_j, x_k), so the mixture needs no Hastings
               correction.

               Hop proposals are EXCLUDED from the gamma adaptation counters.
               They are deliberately over-sized and mostly rejected, so
               letting them into the measured T=1 acceptance would drive the
               adapter to shrink gamma -- degrading within-mode sampling as
               the price of attempting hops, which is precisely backwards.
    gamma_adapt_window : int | None -- adapt gamma once per this many
               completed T=1 proposals still within their own chain's tune
               phase. None -> max(n_chains, (tune * n_chains) // 20), i.e.
               roughly 20 adaptations over tune, matching ptde.py's cadence.
               Adaptation FREEZES the moment the first T=1 chain enters its
               draw phase: chains record at their own pace here, and a
               recorded draw must never come from a kernel a slower chain's
               tune-phase proposals are still mutating.
    log_interval : int | None -- steps between progress log lines, where one
               async "step" is n_slots (= n_temps x n_chains) completed
               evaluations -- the same amount of work as one ptde.py step, so
               the knob means the same thing for both samplers. None -> 5%.
    lp_plausibility_ceiling : float | None -- same runaway-lp warning as
               ptde.py (None -> outputs.modes.DEFAULT_LP_ABS_MAX).
    store_hot_chains : "auto" | False | True | int -- keep THINNED draws from
               the hot rungs (T > 1) as an extra ``posterior_hot`` group on
               the returned InferenceData: every int-th post-tune iteration of
               each hot chain (True -> 20), with its UNtempered logp and a
               per-chain ``temperature`` coordinate. "auto" (the default)
               decides from the TOPOLOGY -- on when any active component
               declares ``expects_suppressed_modes`` (today the microlensing
               lens), off otherwise; see
               _common.resolve_store_hot_chains, which also logs the decision
               and the resulting trace-size cost. Hot draws are not
               posterior draws -- a T-tempered mode is ~sqrt(T) too wide --
               but they visit posterior-suppressed basins (occupancy
               ~exp(-dlp/T)) that the T=1 chains abandon, so they are the
               mode DETECTOR for outputs.ledger.discover_hot_modes, which
               polishes and Laplace-characterizes anything they find.
               Memory: n_raw_elements x (n_temps-1) x n_chains x
               (draws/thin) float64.
    nthin : int  -- keep only every nthin-th post-tune T=1 draw of EACH
               CHAIN in memory (that chain's own draws 0, nthin, 2*nthin,
               ..., at buffer index draw // nthin; default 1 keeps every
               draw).  Same contract as ptde_sample's nthin: the
               convergence checks and the progress payload count stored
               draws, the trace's `draw` coordinate carries the true draw
               numbers, and posterior.attrs[_common.NTHIN_IN_MEMORY_ATTR]
               tells run.py's save not to thin again (review 6.4.7).

    Returns
    -------
    arviz.InferenceData with posterior and sample_stats["lp"] from T=1 chains.
    """
    # The finish forecast (_common.TuneForecast, shared with ptde.py),
    # validated before the expensive prologue; its clock starts with
    # maxtime's, below.  Progress here is the SLOWEST T=1 chain's iteration
    # count: tune is over for the run only when it is over for that chain.
    forecast = _common.TuneForecast(
        tune,
        draws,
        maxtime,
        mode=tune_forecast,
        after=tune_forecast_after,
        label="PTDE-async",
        log=logger,
    )
    # ONE shared prologue for both PTDE loops (_common.prepare_ptde_run).
    # Identical to ptde.py's call but for the label: nothing in resolving a
    # ladder, compiling a logp or dispersing a start population depends on
    # whether proposals will be dispatched synchronously.
    run = _common.prepare_ptde_run(
        model,
        system,
        label="PTDE-async",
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
    lp_guard, rng, de_mode_hop = run.lp_guard, run.rng, run.de_mode_hop
    if swap_schedule == "deo":
        # Review 2.4.9 (c): this loop must not accept a DEO schedule
        # silently.  Its event-time cycling over adjacent pairs is the
        # ASYNC ANALOG of DEO, not DEO: measured on DC2018_128 (TASK 8) it
        # completes one temperature round trip per run at 5,000 and at
        # 20,000 draws where the synchronous loop completes 2-7, so the
        # non-reversible transport DEO promises is not delivered.
        logger.warning(
            "PTDE-async: swap_schedule 'deo' is the asynchronous ANALOG of "
            "DEO and does not deliver DEO's temperature transport -- "
            "measured one round trip per run on DC2018_128 against 2-7 for "
            "the synchronous loop (review 2.4.9). For DEO transport use "
            "sampler.method: ptde, the recommended default."
        )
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

    # Per-(rung, chain) slot state. current_lp[k][i] is None until that
    # slot's first evaluation completes -- doubles as "still initializing".
    # A rung's states are ONE (n_chains, n_raw_elements) array rather than a
    # list of dicts, so the DE move is three vector operations instead of a
    # Python loop over the free RVs; _common.RawLayout owns the packing and
    # the proof that it is bit-identical (review 6.4.2).
    # Per-rung populations, each dispersed at its own temperature (8.4.7);
    # this used to replicate T=1 to every rung.
    current_state = [
        layout.pack_many([pop[i % n_chains] for i in range(n_chains)])
        for pop in rung_starts
    ]
    current_lp = [[None] * n_chains for _ in range(n_temps)]
    iter_count = [[0] * n_chains for _ in range(n_temps)]

    # DE PARTNERS COME FROM A SNAPSHOT, NOT FROM WHATEVER IS VISIBLE NOW
    # (review 2.4.20).  A chain here advances as fast as its likelihood
    # evaluates, and on this Op path evaluation cost rises steeply with
    # caustic proximity -- so a chain is slow BECAUSE of where it is, and
    # partner states drawn "as available" are weighted toward chains in
    # cheap regions.  That gives the proposal kernel a dependence on the
    # proposing chain's own cost, which the plain Metropolis ratio does not
    # correct: detailed balance breaks in a direction correlated with the
    # physics.  Refreshing one archive per rung when the SLOWEST chain in
    # that rung advances makes every chain propose from the SAME array, so
    # the kernel stops knowing anything about who is asking.  This is the
    # DEMetropolisZ construction (ter Braak & Vrugt 2008) -- difference
    # vectors from an archive rather than from live states -- and `demcz`
    # already ships it here.
    # NOTE what is NOT stale: the BASE is still current_state[k][i], the
    # point the acceptance test compares against.  Only the difference
    # vector comes from the archive.
    # The price is lag, and it is worst exactly where the population is not
    # yet stationary (burn-in).  One pathologically slow chain freezes its
    # rung's archive; that case is unbounded here by design, and a max-lag
    # forced refresh is the obvious extension if it ever bites.
    partner_snapshot = (
        [pop.copy() for pop in current_state] if de_partner_snapshot else None
    )
    snapshot_at = [0] * n_temps
    # state_gen[k][i] counts the swaps that have replaced slot (k, i)'s
    # state. Every submission is stamped with it; a result whose stamp no
    # longer matches was proposed FROM a state that a swap has since moved
    # elsewhere, so accept/rejecting it would compare apples to oranges
    # (the detailed-balance violation of review 1.15a, fixed in #71).
    # Such results are discarded and the slot resubmits from its new state.
    state_gen = [[0] * n_chains for _ in range(n_temps)]

    slot_list = [(k, i) for k in range(n_temps) for i in range(n_chains)]
    n_slots = len(slot_list)

    # Forked by prepare_ptde_run, which scored the start populations on it
    # (review 2.6.45).
    pool, actual_cores = run.pool, run.actual_cores
    logger.info(
        f"PTDE-async: {n_temps} rungs x {n_chains} chains = {n_slots} slots, "
        f"{actual_cores} cores  "
        f"T=[{', '.join(f'{t:.1f}' for t in temperatures)}]"
    )
    _common.warn_serial_eval_timeout(
        eval_timeout, pool, actual_cores, "PTDE-async", logger
    )

    swap_interval = (
        max(1, int(swap_interval)) if swap_interval else max(1, n_chains)
    )
    gamma_adapt_window = (
        int(gamma_adapt_window)
        if gamma_adapt_window
        else max(n_chains, (tune * n_chains) // 20)
    )
    # Enough swap proposals behind a per-pair rejection rate for it to mean
    # anything: ~20 per adjacent pair, floored at 200 so a short ladder still
    # accumulates a usable sample.  See the gating in the adaptation block.
    ladder_adapt_window = (
        max(1, int(ladder_adapt_window))
        if ladder_adapt_window
        else max(200, 20 * max(n_temps - 1, 1))
    )
    # One async "step" = n_slots completed evaluations, the work of one
    # synchronous ptde.py step -- so log_interval means the same thing in
    # both samplers' configs.
    # Every progress line to the file log; one per logger.INFO_PROGRESS_S
    # to the console (docs/logging.md).
    progress_cadence = ProgressCadence()
    log_every_evals = (
        max(1, int(log_interval)) * n_slots
        if log_interval
        else max(n_slots, (n_slots * (tune + draws)) // 20)
    )

    # storage: raw values from T=1 chains only.  Each chain records at most
    # `draws` samples (its own post-tune iterations), but the buffers are
    # grown in chunks rather than allocated at that cap up front: a run that
    # stops on convergence, maxtime or a user interrupt otherwise reserves
    # -- and, being np.zeros, TOUCHES -- the entire trace it will never
    # write, ~2.9 GB for a DC2018-shaped run (review 6.4.6; 6.4.5 fixed the
    # same defect in the synchronous sampler and this one was missed).
    #
    # Async chains advance independently, so a growth step is triggered by
    # whichever chain is furthest ahead while capacity stays uniform across
    # chains.  That is the intended behavior: the worst-case over-allocation
    # is one DRAW_CHUNK beyond the leading chain, independent of how far the
    # chains have spread.
    #
    # Sized in STORED draws: each chain keeps only every nthin-th of its own
    # draws (review 6.4.7).  per_chain_draws counts the draws each chain has
    # TAKEN (what `draws` caps and the stop rule reads); per_chain_stored
    # the ones it holds, which is what the buffers and the convergence
    # checks are indexed by.
    _cap0 = min(_common.n_stored_draws(draws, nthin), _common.DRAW_CHUNK)
    stored_raw = {
        k: np.zeros((n_chains, _cap0) + raw_start[k].shape) for k in model_keys
    }
    stored_lp = np.zeros((n_chains, _cap0))
    per_chain_draws = np.zeros(n_chains, dtype=int)
    per_chain_stored = np.zeros(n_chains, dtype=int)

    n_accept = np.zeros(n_temps)
    n_propose = np.zeros(n_temps)
    # Per-rung explored span: see _common.SpanTracker for what it is for
    # and the DC2018 event 128 numbers that motivate reporting it live.
    spans = _common.SpanTracker(n_temps, raw_start, layout)
    # Windowed twin, reset at every progress line.  The cumulative tracker
    # can never shed the pre-equilibration transient, so on its own it
    # answers "where has this rung ever been" and not "how far is it
    # exploring now"; both are worth a column (SpanTracker.reset).
    spans_window = _common.SpanTracker(n_temps, raw_start, layout)

    # Swap counters, in two windows because two consumers need different
    # ones.  The ADAPTATION window is zeroed by each re-spacing, because a
    # re-spaced ladder's acceptances say nothing about the ladder that
    # produced them -- and the wrap-up ladder_health_report wants exactly
    # that window too, since its claim is about the FINAL ladder.  The
    # progress line wants the opposite: a rate that does not collapse to
    # noise every time the adaptation fires.
    n_swap_accept = np.zeros(max(n_temps - 1, 1))
    n_swap_propose = np.zeros(max(n_temps - 1, 1))
    n_swap_accept_cum = np.zeros(max(n_temps - 1, 1))
    n_swap_propose_cum = np.zeros(max(n_temps - 1, 1))
    # Per-slot flag: was the in-flight proposal a gamma=1 hop?  Set when the
    # proposal is built, read when its result is scored -- safe as plain
    # state because the parent builds and scores in one thread.
    hop_flag = [[False] * n_chains for _ in range(n_temps)]
    n_hop_propose = [0]
    n_hop_accept = [0]
    n_ladder_adapts = [0]  # re-spacing MEASUREMENTS, moved or not
    n_eval_timeouts = [0]
    # Livelock guard state: consecutive recycles that swept essentially every
    # slot, and whether we have said so.  See _enforce_eval_timeout.
    n_sweeping_recycles = [0]
    warned_livelock = [False]
    n_nan_logp = [0]  # NaN logps returned, every rung (review 2.4.23)
    n_swap_discards = [0]  # in-flight proposals invalidated by a swap
    rung_times = [[] for _ in range(n_temps)]

    # DEO schedule + round-trip diagnostics. direction[k][i] tags the config
    # in slot (k, i) with the last extreme rung it visited; tags travel with
    # the state through swaps (see ptde._record_round_trips). _deo_seq is the
    # deterministic cycling order of adjacent-pair lower indices; _deo_pos
    # walks it one swap event at a time.
    direction = [[0] * n_chains for _ in range(n_temps)]
    round_trips = [0]
    n_swap_rounds = [0]
    _deo_seq = _deo_pair_sequence(n_temps)
    _deo_pos = [0]

    gamma_box = [gamma]
    gamma_frozen = [False]
    n_propose_T1_window = [0]
    n_accept_T1_window = [0]
    n_completed_total = [0]

    stop_requested = [False]
    start_time = time.time()
    forecast.t0 = start_time  # the clock maxtime is measured on

    def _stop_handler(sig, frame):
        if stop_requested[0]:
            raise KeyboardInterrupt
        stop_requested[0] = True
        logger.info(
            f"PTDE-async: stop requested ({signal.Signals(sig).name}) -- finishing "
            "in-flight evaluations (send the signal again to abort immediately)"
        )

    _sig_token = _common.install_stop_handlers(_stop_handler)

    result_q = queue.Queue()
    # One record per live submission, keyed by a unique submission id:
    # sub_id -> (k, i, prop, t_submitted, state_gen_at_submit). A result
    # whose sub_id is no longer here was written off by the eval-timeout
    # recovery below; if it arrives anyway (it raced the write-off through
    # the queue) it is dropped on the floor, so one submission can never be
    # double-processed (review 1.15b, #71).
    in_flight_meta = {}
    in_flight = [0]
    _sub_seq = [0]

    def _build_proposal(k, i):
        """The slot's next PACKED proposal (see _common.RawLayout)."""
        if current_lp[k][i] is None:
            # First evaluation for this slot: evaluate the start state itself.
            hop_flag[k][i] = False
            return current_state[k][i].copy()
        # The hop decision lives HERE rather than inside RawLayout.propose:
        # that class documents bit-identical rng draw order as a property, and
        # the caller is the only place that knows whether this proposal should
        # be a hop.  The extra draw is taken only when hops are enabled, so
        # de_mode_hop=0 leaves the stream exactly as it was.
        hop = de_mode_hop > 0.0 and rng.random() < de_mode_hop
        hop_flag[k][i] = hop
        return layout.propose(
            rng,
            current_state[k],
            i,
            1.0 if hop else gamma_box[0],
            jitter=de_jitter,
            partners=None if partner_snapshot is None else partner_snapshot[k],
        )

    def _submit(k, i):
        # The slot keeps the packed vector; the worker is handed the dict the
        # compiled logp wants.
        prop = _build_proposal(k, i)
        payload = layout.unpack(prop)
        _sub_seq[0] += 1
        sub_id = _sub_seq[0]
        in_flight_meta[sub_id] = (k, i, prop, time.time(), state_gen[k][i])
        in_flight[0] += 1
        if pool is None:
            # Serial fallback: no real concurrency, evaluate immediately.
            result_q.put((sub_id, _eval_logp(payload)))
            return

        def _cb(result, sub_id=sub_id):
            result_q.put((sub_id, result))

        def _ecb(exc, sub_id=sub_id, k=k, i=i):
            logger.error(
                f"PTDE-async: worker exception at rung {k} chain {i}: {exc}"
            )
            failure = (-np.inf, 0.0) if collect_rung_timing else -np.inf
            result_q.put((sub_id, failure))

        pool.apply_async(
            _eval_logp, (payload,), callback=_cb, error_callback=_ecb
        )

    def _attempt_swap():
        if n_temps <= 1:
            return
        if swap_schedule == "deo":
            # Deterministic cycling over adjacent pairs (event-time DEO); only
            # the pair-SELECTION order differs from the random schedule, the
            # MH test below is identical, so invariance is untouched.
            k = _deo_seq[_deo_pos[0] % len(_deo_seq)]
            _deo_pos[0] += 1
        else:
            k = int(rng.integers(n_temps - 1))
        i = int(rng.integers(n_chains))
        j = int(rng.integers(n_chains))
        lp_i, lp_j = current_lp[k][i], current_lp[k + 1][j]
        if lp_i is None or lp_j is None:
            return  # one side hasn't completed its first evaluation yet
        n_swap_propose[k] += 1
        n_swap_propose_cum[k] += 1
        log_a = (lp_j - lp_i) * (
            1.0 / temperatures[k] - 1.0 / temperatures[k + 1]
        )
        if rng.random() < np.exp(min(0.0, log_a)):
            # .copy() first: these are numpy ROWS, so the tuple form would
            # hold views and the second assignment would read the first back.
            _tmp = current_state[k][i].copy()
            current_state[k][i] = current_state[k + 1][j]
            current_state[k + 1][j] = _tmp
            current_lp[k][i], current_lp[k + 1][j] = lp_j, lp_i
            direction[k][i], direction[k + 1][j] = (
                direction[k + 1][j],
                direction[k][i],
            )
            # Invalidate any in-flight DE proposal generated from the states
            # that just moved: its accept/reject would otherwise run against
            # the swapped-in state (1.15a; see state_gen above).
            state_gen[k][i] += 1
            state_gen[k + 1][j] += 1
            n_swap_accept[k] += 1
            n_swap_accept_cum[k] += 1
        # Update round-trip tags after every swap event (idempotent): a config
        # sitting at either extreme rung is tagged accordingly and a completed
        # cold -> hot -> cold excursion is counted.
        _record_round_trips(direction, round_trips, n_temps)
        n_swap_rounds[0] += 1

    _do_convergence = (
        min_ess is not None or max_rhat is not None
    ) and n_chains >= 2
    _check_gen = (
        _common._convergence_check_schedule() if _do_convergence else None
    )
    _next_check = [next(_check_gen)] if _check_gen else [None]

    stopping = [False]
    stop_reason = [None]  # human-readable, for logging
    stop_category = [None]  # "abort" (user/maxtime) vs "complete" -- used
    # below to decide whether an empty run should
    # raise KeyboardInterrupt (user/time abort) or
    # just fall through to the "no draws" RuntimeError.

    def _maybe_stop():
        # Rebinding `tune` here moves every closure's tune -> draw boundary
        # at once (they share the cell); it only ever shrinks, and never
        # below the slowest T=1 chain's progress.
        nonlocal tune
        if stopping[0]:
            return
        if forecast.active:
            tune = forecast.check(min(iter_count[0]), time.time())
        if stop_requested[0]:
            stopping[0] = True
            stop_reason[0] = "user interrupt"
            stop_category[0] = "abort"
        elif maxtime is not None and (time.time() - start_time) > maxtime:
            stopping[0] = True
            stop_reason[0] = f"maxtime {maxtime:.0f}s reached"
            stop_category[0] = "abort"
        elif int(per_chain_draws.min()) >= draws:
            stopping[0] = True
            stop_reason[0] = "draws target reached"
            stop_category[0] = "complete"
        elif (
            _do_convergence
            and _next_check[0] is not None
            and int(per_chain_stored.min()) >= _next_check[0]
        ):
            # In STORED draws, as in ptde.py: the test runs on the thinned
            # buffers.  With nthin == 1 the two counts are the same number.
            n_check = int(per_chain_stored.min())
            converged, rhat_val, ess_val, drift = _common._check_convergence(
                stored_raw, n_check, min_ess, max_rhat, stored_lp
            )
            logger.info(
                (
                    f"PTDE-async convergence @ min {n_check} draws/chain: "
                    if nthin == 1
                    else f"PTDE-async convergence @ min "
                    f"{int(per_chain_draws.min())} draws/chain ({n_check} "
                    f"stored, nthin={nthin}): "
                )
                + f"max_rhat={rhat_val:.4f}  min_ess={ess_val:.1f}  "
                f"{convergence.format_drift(drift)}"
            )
            # GUI progress hook (bounded: fires once per geometric check).
            # Passes the live T=1 draw buffers by reference for snapshotting.
            _common._safe_progress(
                progress_callback,
                _common.progress_state(
                    n_check,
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
            _next_check[0] = next(_check_gen, None)
            if converged:
                stopping[0] = True
                stop_reason[0] = "convergence criterion met"
                stop_category[0] = "complete"

    # How often the stale scan below may run.  It is O(in-flight), so it is
    # paced by a WALL CLOCK rather than by a completion count: the run's
    # completion rate spans microseconds (a toy model) to seconds (a
    # near-caustic binary lens), and either extreme would make a
    # "scan every N results" rule either useless or expensive.
    timeout_scan_interval = (
        max(eval_timeout / 4.0, 0.05) if eval_timeout is not None else None
    )
    next_timeout_scan = [np.inf]
    if timeout_scan_interval is not None:
        next_timeout_scan[0] = time.time() + timeout_scan_interval

    # The main loop's blocking wait is ALWAYS bounded, even with no
    # eval_timeout (the default).  It used to be `timeout=None` there, so
    # the loop sat in result_q.get() until a result happened to arrive and
    # _maybe_stop ran only on the result path: a Ctrl+C, a SIGTERM from the
    # batch scheduler, or maxtime expiring were honored only when some slot
    # finished.  On a model where every remaining evaluation is slow that is
    # exactly when nothing finishes, so the user sent a SECOND signal, which
    # raises KeyboardInterrupt out of the handler and abandons every draw
    # already collected -- the abort save path is never reached (2.4.3).
    # One wakeup a second costs nothing; missing the graceful stop costs the
    # run.  A shorter eval_timeout tightens it further, since the stale scan
    # has to keep up too.
    POLL_CEILING = 1.0
    poll_timeout = (
        min(POLL_CEILING, timeout_scan_interval)
        if timeout_scan_interval is not None
        else POLL_CEILING
    )

    def _enforce_eval_timeout():
        """Write off every in-flight submission once one has gone stale.

        There is no way to kill a single hung worker in a
        multiprocessing.Pool without tearing down the whole pool (same
        limitation as ptde.py's _map_logp_timeout), so any OTHER
        legitimately-still-running slot is also abandoned and immediately
        resubmitted with a fresh proposal.

        THIS MUST BE REACHABLE WHILE THE QUEUE IS BUSY.  It used to live
        exclusively inside `except queue.Empty`, which is a state a healthy
        run essentially never reaches: with hundreds of slots resolving in
        milliseconds there is always another result waiting, so a genuinely
        hung logp -- the exact scenario eval_timeout exists for -- froze its
        slot for the whole run.  A frozen T=1 slot is worse than a lost
        proposal: its chain stops recording, so min(per_chain_draws) never
        reaches `draws`, the convergence checks stop firing, and only
        maxtime or Ctrl+C ends the run (review 1.4.1).

        No-op without a pool: in serial mode the evaluation happens inline
        in _submit, so every in_flight_meta entry is already COMPLETE and
        merely waiting to be read off the queue -- scanning their submission
        times would write off finished work and then try to recycle a pool
        that does not exist.  warn_serial_eval_timeout says so at startup.

        Returns True when anything was written off.
        """
        nonlocal pool
        if eval_timeout is None or pool is None:
            return False
        now = time.time()
        stale = [
            sid
            for sid, (_, _, _, t0, _) in in_flight_meta.items()
            if now - t0 > eval_timeout
        ]
        if not stale:
            return False
        n_eval_timeouts[0] += len(stale)
        # LIVELOCK GUARD.  eval_timeout is measured from SUBMIT (the t0 stamped
        # in _submit), not from the moment a worker picks the proposal up, and
        # this sampler keeps n_slots submissions in flight against
        # actual_cores workers.  A proposal at the back of that queue waits
        # roughly (n_slots / actual_cores) evaluations before it even starts,
        # so an eval_timeout SHORTER THAN THAT WAIT ages out every proposal
        # before it runs: the pool is recycled, all n_slots are resubmitted,
        # and they age out again, forever, with no draw ever recorded.
        # RMDC26 job 52549712 did exactly this -- 1496 slots on 32 cores (a
        # 47-deep queue) with eval_timeout=10s against a ~0.7 s logp, so
        # time-in-system was far past 10 s and the timeout rate was 100%.
        # Twelve array tasks ran 2.8 h and produced not one draw.  A genuine
        # hang -- what eval_timeout is FOR -- writes off the hang plus
        # whatever is queued behind it and then clears; only a too-short
        # timeout sweeps essentially everything over and over, which is what
        # this watches for.  Warn once rather than raise: the draws so far are
        # worth more than a clean exit, and maxtime still bounds the run.
        if len(stale) >= 0.9 * n_slots:
            n_sweeping_recycles[0] += 1
        else:
            n_sweeping_recycles[0] = 0
        if n_sweeping_recycles[0] >= 3 and not warned_livelock[0]:
            warned_livelock[0] = True
            depth = n_slots / max(actual_cores, 1)
            logger.warning(
                f"PTDE-async: eval_timeout={eval_timeout:.0f}s wrote off "
                f"{len(stale)}/{n_slots} in-flight evaluations on "
                f"{n_sweeping_recycles[0]} consecutive pool recycles -- "
                f"essentially all of them, repeatedly.  That is not a hung "
                f"worker: it is a timeout shorter than the QUEUE WAIT.  The "
                f"clock starts when a proposal is submitted, and {n_slots} "
                f"slots against {actual_cores} core(s) means one waits about "
                f"{depth:.0f} evaluations before a worker reaches it.  This "
                f"run will recycle forever and record nothing.  Raise "
                f"eval_timeout well above {depth:.0f} x (one logp call), or "
                f"cut n_temps/n_chains to shorten the queue."
            )
        # The OLDEST stale submission is the one plausibly hung; everything
        # else aged out queued behind it.  _common.log_eval_timeout says why
        # only that one is rendered and dumped.
        culprit = min(stale, key=lambda sid: in_flight_meta[sid][3])
        sk, si, stale_prop, _, _ = in_flight_meta[culprit]
        _common.log_eval_timeout(
            logger,
            "PTDE-async",
            eval_timeout,
            f"rung {sk} chain {si}",
            len(stale),
            lambda: _common.describe_proposal(
                layout.unpack(stale_prop),
                raw_to_phys,
                raw_var_names,
                out_var_names,
            ),
        )
        # Write off EVERY in-flight submission (the pool recycle kills the
        # workers running them). A written-off result that nevertheless
        # arrives (it raced us through the queue) finds its sub_id gone and
        # is dropped, so it can never be double-processed (1.15b).
        lost = list(in_flight_meta.items())
        in_flight_meta.clear()
        in_flight[0] -= len(lost)
        logger.debug(
            f"PTDE-async: recycling worker pool ({len(stale)} timeout(s))"
        )
        pool = _common.recycle_pool(pool, actual_cores)
        if not stopping[0]:
            for _, (sk, si, _, _, _) in lost:
                _submit(sk, si)
        return True

    try:
        for k, i in slot_list:
            _submit(k, i)

        while in_flight[0] > 0:
            try:
                sub_id, result = result_q.get(timeout=poll_timeout)
            except queue.Empty:
                # _enforce_eval_timeout is a no-op when eval_timeout is
                # unset, which is now a reachable state: the poll is bounded
                # either way (see POLL_CEILING).  _maybe_stop is what the
                # bounded poll is FOR -- on a quiet queue it is the only
                # place a user signal or maxtime can be noticed.  The draws
                # and convergence conditions it also tests cannot have
                # changed since the last result, since every result path
                # calls it too.
                _enforce_eval_timeout()
                if timeout_scan_interval is not None:
                    next_timeout_scan[0] = time.time() + timeout_scan_interval
                _maybe_stop()
                if stop_category[0] == "abort":
                    # Nothing completed within a whole poll, and the user (or
                    # maxtime) has asked to stop: the remaining evaluations
                    # are not coming back on any useful timescale, so stop
                    # waiting on them and go save what is already stored.
                    # The loop's normal exit is the RESULT path draining
                    # in_flight to zero, which never happens when every
                    # in-flight evaluation is wedged -- the state in which
                    # the user reaches for a second Ctrl+C, and a second
                    # signal raises straight out of the handler and throws
                    # the collected draws away.  In-flight proposals carry
                    # nothing that was recorded; the pool is torn down in
                    # the `finally`.
                    logger.info(
                        f"PTDE-async: {stop_reason[0]} -- abandoning "
                        f"{in_flight[0]} in-flight evaluation(s) that did "
                        f"not return, and saving what is stored"
                    )
                    break
                continue

            meta = in_flight_meta.pop(sub_id, None)
            if meta is None:
                # Already written off by the timeout recovery above; the
                # bookkeeping (in_flight, resubmission) happened there.
                continue
            k, i, prop, _, gen_at_submit = meta
            in_flight[0] -= 1

            # Same scan on the RESULT path, paced by the wall clock so a
            # busy queue cannot hide a hung slot (review 1.4.1).  It runs
            # AFTER the result in hand has been taken off the books, so a
            # write-off never discards an evaluation that already finished.
            # A scan that finds nothing stale touches no state and draws no
            # random numbers, so a run in which no evaluation ever times out
            # is bit-for-bit the run this sampler produced before.
            if timeout_scan_interval is not None:
                now = time.time()
                if now >= next_timeout_scan[0]:
                    next_timeout_scan[0] = now + timeout_scan_interval
                    _enforce_eval_timeout()

            if collect_rung_timing:
                lp, elapsed = result
                rung_times[k].append(elapsed)
            else:
                lp = result
            # Counted on arrival, before the swap-discard test: a discarded
            # evaluation still ran the model, and its NaN is still a bug.
            if np.isnan(lp):
                n_nan_logp[0] += 1

            if gen_at_submit != state_gen[k][i]:
                # A swap replaced this slot's state while the proposal was in
                # flight; the proposal no longer has a valid reference state
                # for an accept/reject. Discard it (1.15a) and resubmit from
                # the swapped-in state below. No counters advance: no MH
                # transition happened for this slot.
                n_swap_discards[0] += 1
            elif current_lp[k][i] is None:
                # First evaluation for this slot: the start state itself.
                current_state[k][i] = prop
                current_lp[k][i] = lp
                spans.update(k, prop)
                spans_window.update(k, prop)
            else:
                T = temperatures[k]
                n_propose[k] += 1
                accepted = np.isfinite(lp) and rng.random() < np.exp(
                    min(0.0, (lp - current_lp[k][i]) / T)
                )
                if hop_flag[k][i]:
                    n_hop_propose[0] += 1
                    if accepted:
                        n_hop_accept[0] += 1
                elif k == 0 and iter_count[k][i] < tune:
                    # NON-hop proposals only -- see de_mode_hop above.
                    n_propose_T1_window[0] += 1
                    if accepted:
                        n_accept_T1_window[0] += 1
                if accepted:
                    current_state[k][i] = prop
                    current_lp[k][i] = lp
                    n_accept[k] += 1
                    spans.update(k, prop)
                    spans_window.update(k, prop)
                    # Runaway-lp early detection (see LpPlausibilityGuard).
                    if k == 0:
                        lp_guard.check(i, lp)
                iter_count[k][i] += 1

                # Refresh this rung's partner archive when its SLOWEST chain
                # advances -- one common update for every chain in the rung.
                if partner_snapshot is not None:
                    _rung_min = min(iter_count[k])
                    if _rung_min > snapshot_at[k]:
                        snapshot_at[k] = _rung_min
                        partner_snapshot[k] = current_state[k].copy()

                # Freeze gamma the moment the first T=1 chain finishes its
                # tune phase: from here on some chain may be RECORDING, and a
                # recorded draw must come from a fixed kernel -- slower
                # chains' tune-phase proposals must not keep mutating
                # gamma_box under it (1.15c). Their remaining tune iterations
                # simply run at the frozen gamma.
                if k == 0 and not gamma_frozen[0] and iter_count[k][i] >= tune:
                    gamma_frozen[0] = True
                    if adapt_gamma:
                        logger.debug(
                            f"PTDE-async gamma: frozen at {gamma_box[0]:.4f} "
                            f"(chain {i} entered its draw phase)"
                        )

                # store T=1 post-tune draws (each chain caps at `draws`)
                if (
                    k == 0
                    and iter_count[k][i] > tune
                    and per_chain_draws[i] < draws
                ):
                    d = per_chain_draws[i]
                    # Only every nthin-th draw of this chain is held, at
                    # index d // nthin (review 6.4.7).
                    # Grow BEFORE the write: store_draw indexes into the
                    # dict this rebinds in place.  The rebinding of
                    # stored_lp happens in ptde_async_sample's own scope,
                    # so the closure cell _maybe_stop reads (it hands both
                    # buffers to _check_convergence and to the GUI progress
                    # payload) sees the new array, not a stale one.
                    if d % nthin == 0:
                        s_idx = d // nthin
                        stored_lp = _common.grow_draw_storage(
                            stored_raw, stored_lp, s_idx + 1
                        )
                        layout.store_draw(
                            stored_raw, current_state[k][i], i, s_idx
                        )
                        stored_lp[i, s_idx] = current_lp[k][i]
                        per_chain_stored[i] = s_idx + 1
                    per_chain_draws[i] = d + 1

                # Thinned hot-rung storage (see store_hot_chains).  The
                # thinning counter is THIS CHAIN's own iteration count,
                # because async chains advance independently -- that is the
                # asynchronous half; the rest is _common's.
                if iter_count[k][i] > tune:
                    hot.maybe_store(
                        k,
                        i,
                        current_state[k][i],
                        current_lp[k][i],
                        iter_count[k][i],
                    )

            n_completed_total[0] += 1

            if n_completed_total[0] % swap_interval == 0:
                _attempt_swap()

            if (
                adapt_gamma
                and not gamma_frozen[0]
                and n_propose_T1_window[0] >= gamma_adapt_window
            ):
                ar_T1 = n_accept_T1_window[0] / max(n_propose_T1_window[0], 1)
                # Skipped rather than shrunk when the window accepted
                # nothing, exactly as in ptde.py; _common.next_gamma owns
                # the rule itself.
                if ar_T1 > 0:
                    gamma_new = next_gamma(gamma_box[0], ar_T1, target_accept)
                    if abs(gamma_new - gamma_box[0]) / gamma_box[0] > 0.01:
                        logger.debug(
                            f"PTDE-async gamma: {gamma_box[0]:.4f} -> {gamma_new:.4f} "
                            f"(T=1 accept={ar_T1:.3f}, target={target_accept:.2f})"
                        )
                        gamma_box[0] = gamma_new
                n_propose_T1_window[0] = 0
                n_accept_T1_window[0] = 0

            # Communication-barrier ladder adaptation (Syed et al. 2022),
            # ported from the synchronous sampler, which had it and this one
            # did not -- so until now `ptde_async` could not reshape its
            # ladder AT ALL, only lengthen it via n_temps.
            #
            # Why it matters, measured on examples/DC2018 event 128 at
            # T_max=8500 with n_temps=48 (correctly provisioned: Lambda=18.9
            # against the 39 rungs the DEO criterion asks for, mean swap
            # acceptance 0.598 at its 0.5 target): swap acceptance was
            # strongly NON-uniform, 0.46-0.52 across the cold pairs against
            # 0.66-0.70 hot, and round trips stayed at ZERO for 21 hours.
            # The barrier concentrates where the posterior is sharp, while a
            # geometric ladder spaces rungs uniformly in ln T -- so it
            # over-resolves the easy hot end and under-resolves the stretch
            # that actually throttles a traversal.  A round trip must cross
            # EVERY pair, so the rate is set by the worst stretch, not the
            # mean, which is why adding rungs uniformly did not help.
            #
            # Gated on `not gamma_frozen[0]`, the same flag gamma uses: that
            # flips the moment the first T=1 chain enters its draw phase, and
            # re-spacing once any chain is RECORDING would break invariance.
            # `temperatures` is mutated IN PLACE because _attempt_swap closes
            # over it by reference and never rebinds it.
            # WINDOWED on the swap counters, and that gate is the whole
            # correctness of this block, not a tuning preference.  The
            # synchronous copy sits inside `if (step + 1) % log_every == 0`
            # and so is windowed by construction; this one runs per completed
            # EVALUATION, and since it zeroes the counters on the way out,
            # `n_swap_propose.sum() > 0` meant it fired again on the very next
            # proposal -- measuring a "barrier" from one or two swaps and
            # re-spacing the ladder on it.  Observed on DC2018 event 128:
            # zero re-spacing lines in 10 hours (every measurement said the
            # ladder was already equalized, because a single accepted swap
            # says every pair it touched is perfect), while the reported swap
            # acceptances read 0.11-0.18 against 0.46-0.70 for the same
            # ladder with adapt_ladder off -- the counters were being read
            # one proposal after they were cleared.
            if (
                adapt_ladder
                and not gamma_frozen[0]
                and n_temps > 2
                and n_swap_propose.sum() >= ladder_adapt_window
            ):
                n_measured = int(n_swap_propose.sum())
                n_ladder_adapts[0] += 1
                new_T = _update_ladder_barrier(
                    temperatures, n_swap_accept, n_swap_propose
                )
                if not np.allclose(new_T, temperatures):
                    # Log the MEASUREMENT next to the decision it drove.
                    # Without the per-pair acceptances this line says what
                    # the ladder became but not why, and the acceptances
                    # otherwise appear only on the progress line -- one per
                    # n_slots*(tune+draws)//20 evaluations, which on
                    # DC2018_128 is 7.1M evals against a re-spacing every
                    # ~51k.  That is ~140 adaptations per glimpse of the
                    # only data that says whether they are helping, and it
                    # made "is the adaptation working?" unanswerable for
                    # hours on a run whose whole purpose was to answer it.
                    # Full precision on T for the same reason: at %.1f,
                    # neighbouring cold rungs print identically and there is
                    # no way to tell a genuinely crowded ladder from a
                    # rounded one.
                    acc_win = n_swap_accept / np.maximum(n_swap_propose, 1)
                    logger.debug(
                        "PTDE-async ladder (barrier-equalized, from "
                        f"{n_measured} swap proposals): "
                        f"T=[{', '.join(f'{t:.4g}' for t in new_T)}]"
                    )
                    logger.debug(
                        "PTDE-async ladder measurement: swap accept="
                        f"[{', '.join(f'{r:.2f}' for r in acc_win)}]  "
                        f"mean={float(acc_win.mean()):.3f} "
                        f"spread={float(acc_win.max() - acc_win.min()):.2f} "
                        f"Lambda={float(np.sum(1.0 - acc_win)):.1f} "
                        f"(target accept 0.50, i.e. equal barrier per pair)"
                    )
                    temperatures[:] = new_T
                # Fresh measurement per adaptation window, as the sync
                # sampler does: a re-spaced ladder's acceptances say nothing
                # about the ladder that produced them.
                n_swap_accept[:] = 0
                n_swap_propose[:] = 0

            if n_completed_total[0] % log_every_evals == 0:
                ar = n_accept / np.maximum(n_propose, 1)
                # CUMULATIVE, and labelled as such below.  The adaptation
                # window would read near zero for one line after every
                # re-spacing, which is indistinguishable here from a ladder
                # that has stopped communicating.
                sr = n_swap_accept_cum / np.maximum(n_swap_propose_cum, 1)
                rt_rate = round_trips[0] / max(n_swap_rounds[0], 1)
                logger.log(
                    progress_cadence.level(),
                    f"PTDE-async: {n_completed_total[0]} evals  "
                    f"draws=[min={per_chain_draws.min()}, "
                    f"mean={per_chain_draws.mean():.0f}, "
                    f"max={per_chain_draws.max()}]/{draws}  "
                    f"accept=[{', '.join(f'{r:.2f}' for r in ar)}]  "
                    f"gamma={gamma_box[0]:.4f}  "
                    + (
                        f"swap(cum)=[{', '.join(f'{r:.2f}' for r in sr)}]  "
                        f"round_trips={round_trips[0]} "
                        f"(rate={rt_rate:.3f}/swap)"
                        if n_temps > 1
                        else ""
                    ),
                )
                # ONE variable -- whichever ranges widest at the HOT
                # rung -- measured at both ends, so top/cold is a ratio of
                # the same thing.  Each rung's own widest is generally a
                # different parameter: on event 128 this divided the hot
                # rung's log_f_total span by the cold rung's pm_ra span and
                # printed "3x", which is a ratio of nothing.
                # Largest hot/cold RATIO, not the widest absolute span:
                # the latter reports whichever variable has the broadest
                # prior and explores it at every rung, which on DC2018
                # event 128 meant star.pm_ra and star.logmass rather than
                # lens.log_s.  See SpanTracker.ratio_key.
                hot_key = spans.ratio_key(0, n_temps - 1) or spans.widest_at(
                    n_temps - 1
                )
                if hot_key is None:
                    # No accepted state at the hot rung yet, so there is no
                    # variable to measure at both ends.  Say that, rather
                    # than fall back to report(None) -- per-rung maxima are
                    # exactly the incomparable pair this block removes.
                    logger.debug(
                        "PTDE-async explored span: no states recorded at "
                        f"T={temperatures[-1]:.0f} yet"
                    )
                else:
                    cum = spans.report(hot_key)
                    win = spans_window.report(hot_key)
                    ratio = cum[-1][0] / max(cum[0][0], 1e-9)
                    logger.debug(
                        f"PTDE-async explored span (raw sigma) [{hot_key}]: "
                        f"cumulative T=1 {cum[0][0]:.1f}  "
                        f"T={temperatures[-1]:.0f} {cum[-1][0]:.1f}  "
                        f"(top/cold {ratio:.1f}x)  |  this window T=1 "
                        f"{win[0][0]:.1f}  T={temperatures[-1]:.0f} "
                        f"{win[-1][0]:.1f}"
                    )
                spans_window.reset()

            _maybe_stop()
            if not stopping[0]:
                _submit(k, i)
            elif in_flight[0] == 0:
                break

        if stop_category[0] == "abort" and int(per_chain_draws.min()) == 0:
            logger.warning(
                f"PTDE-async: stopped ({stop_reason[0]}) before any chain "
                "recorded a draw -- nothing to save"
            )
            raise KeyboardInterrupt

    finally:
        _common.restore_stop_handlers(_sig_token)
        if pool is not None:
            # terminate() (not close()) at shutdown: close() waits for any
            # in-flight eval to finish, so a worker still stuck on a slow
            # proposal when the run stops (convergence/maxtime/interrupt)
            # would hang here. Stored draws are already saved; discard the
            # in-flight result. _shutdown_pool SIGKILLs a worker that is
            # wedged past the grace period so join() cannot block forever.
            _common._shutdown_pool(pool)

    actual_draws = int(per_chain_draws.min())
    # The ladder counters below are the ADAPTATION window, deliberately: each
    # makes a claim about the ladder that is in `temperatures` NOW.  With
    # adapt_ladder off nothing ever clears them and the window is the whole
    # run (there is no global tune/draw boundary here -- chains transition
    # individually, which is why the synchronous sampler's reset-at-tune rule
    # has no analog); with it on, the window runs from the last re-spacing,
    # the only span over which the final ladder was the one being measured.
    _extras = []
    if n_swap_discards[0]:
        _extras.append(f"  swap_discards={n_swap_discards[0]}")
    if n_eval_timeouts[0]:
        _extras.append(f"  eval_timeouts={n_eval_timeouts[0]}")
    _notes = []
    if adapt_ladder and n_temps > 2 and not n_ladder_adapts[0]:
        _notes.append(
            "PTDE-async: adapt_ladder was requested but the ladder was never "
            f"re-spaced -- no {ladder_adapt_window}-swap-proposal window "
            "completed before the first T=1 chain left its tune phase. The "
            "ladder sampled is the one it started with. Lengthen tune, "
            "shorten swap_interval (currently "
            f"{swap_interval} evaluations per swap attempt), or pass a "
            "smaller ladder_adapt_window -- but note the window exists so "
            "the barrier is measured from enough swaps to mean anything, so "
            "prefer the first two."
        )
    idata = _common.finish_ptde_run(
        run,
        stored_raw,
        stored_lp,
        actual_draws,
        early_stop_detail=(
            f" ({stop_reason[0]}; some chains ran ahead: "
            f"max={per_chain_draws.max()})"
        ),
        summary_kwargs=dict(
            n_accept=n_accept,
            n_propose=n_propose,
            n_swap_accept=n_swap_accept,
            n_swap_propose=n_swap_propose,
            round_trips=round_trips[0],
            n_swap_rounds=n_swap_rounds[0],
            n_temps=n_temps,
            swap_schedule=swap_schedule,
            rate_unit="swap",
            n_nan_logp=n_nan_logp[0],
            extras=_extras,
        ),
        hop_counts=(n_hop_accept[0], n_hop_propose[0]),
        rung_times=rung_times if collect_rung_timing else None,
        notes=_notes,
    )
    forecast.stamp(idata)
    return idata
