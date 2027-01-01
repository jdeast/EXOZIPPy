# Sampler selection

`src/exozippy/samplers/`: which sampler `sampler: {method: ...}` selects, how the start
population is built, and what each method needs. PTDE (`ptde`/`ptde_async`) and the
gradient-free DE step methods (`samplers/de_metropolis.py`) share the start machinery in
`samplers/_common.py`.

Read this before adding a sampler, changing chain sizing, or declaring a method compatible
or incompatible with a component. Related: `src/exozippy/whitening.md` (where the measured
raw scales the samplers are handed come from), `src/exozippy/run.md`.

## Sampler selection (`sampler: {method: ...}`)

`method:` picks the sampler; `run.py` dispatches on it and everything else in the `sampler:` block is shared vocabulary (`KNOWN_SAMPLER_KEYS`). The values are `nuts` (PyMC NUTS), `numpyro` / `blackjax` (JAX NUTS via `sample_jax_nuts`), `nutpie`, `ptde` / `ptde_async` (EXOZIPPy's parallel-tempered differential evolution -- the recommended non-HMC default), and `demc` / `demcz`. `chain_method: parallel` (the JAX default) runs one chain per JAX device; when blackjax would get fewer devices than chains -- the JAX backend started before `pymc.sampling.jax` could raise the host device count -- `run.py` warns and runs the chains `vectorized`, because pymc's `pmap` path would otherwise crash (#506). numpyro needs no help: its MCMC already warns and runs the chains sequentially. An unrecognized value falls through to the `nuts` branch, as it always has. Omitting `method:` auto-selects from the components' `sampler_requirements()` (`recommended`, else `nuts`), and a method a component declares `incompatible` warns and names the recommendation -- microlensing's non-differentiable Op path is the one live case, and the gradient-free samplers, `demc` included, are not in its incompatible set.

**`demc` / `demcz` (`samplers/de_metropolis.py`)** are PyMC's own gradient-free differential-evolution step methods, wired to the same start machinery PTDE uses:

- `demc` is population DE-MC (ter Braak 2006): the chains **are** the DE population, so an unset `chains:` is sized by `_common.resolve_n_chains` (`2 * n_params`, the same helper and the same warnings PTDE gets per rung) rather than taking run.py's generic default of 4. `demcz` is DEMetropolisZ (ter Braak & Vrugt 2008), which draws difference vectors from each chain's own past states and so needs only a handful of chains (default 4) -- but needs **long** runs for that archive to fill: measured on `examples/kelt4` RV-only (15 params), 500 tune + 500 draws leaves it visibly unconverged (Rhat 3.9) where `demc` at the same length reaches Rhat 1.43.
- Starts come from `_common.resolve_start_population`, not from PyMC. Without it every chain starts at the identical relaxation-engine point, **every difference vector is exactly zero**, and the population can only crawl apart on the step's `scaling` jitter (0.001 raw units). Multi-seed starts and the measured whitening scales are forwarded exactly as PTDE forwards them, and `chain_seed_index` is stamped on the trace the same way.
- `maxtime:` is honored for `demcz` and **refused with a warning** for `demc`: PyMC routes population samplers through `_sample_population`, which swallows the per-draw `callback` in `**kwargs`. Silently accepting it would be the "warning says ignored about a key that is honored" failure in reverse.
- Neither step method writes an `lp` sample stat; run.py's `_compute_lp_from_model` fills it in post hoc, which is the path these fits already take.
- **PyMC's step classes are used directly -- `STEP_CLASSES` names `pm.DEMetropolis` / `pm.DEMetropolisZ`, with no local subclass.** There were two, carrying a `_fix_de_stats` coercion of the `scaling`/`lambda` sampler stats back to scalars: PyMC declared them scalar in `stats_dtypes_shapes` while `astep` returned the `np.atleast_1d` array `Metropolis.__init__` stores, and the trace backend rejected that with `ValueError: setting an array element with a sequence`. Upstream fixed it **below this project's floor** (DEMetropolisZ in pymc 5.26.0, DEMetropolis in 6.0.0; `pyproject.toml` requires `pymc>=6.0.0`), so the patch could not fire on any installable PyMC and was deleted in 2026-08. **The floor is what makes that safe** -- there is a comment on the `pymc` pin saying so; do not lower it. `tests/test_de_metropolis.py` samples both variants end to end and asserts the two stats are present and scalar in the written trace, which is exactly what the patch protected, so a re-regression fails a test rather than crashing a fit.


## NUTS options (`sampler: {nuts: {...}}`, #623)

```yaml
sampler:
  method: numpyro        # or nuts / blackjax / nutpie
  nuts:
    dense_mass: true     # default false: a diagonal metric
    max_tree_depth: 12   # default 10, every backend's own default
```

One vocabulary for all four HMC paths, validated in `samplers/nuts_options.py` before the system is built and translated at the dispatch into each backend's own spelling. An unknown key, a non-boolean `dense_mass` or a `max_tree_depth` that is not an integer >= 1 RAISES: a typo in a tuning knob would otherwise run the whole fit on the default and say nothing. Under a gradient-free `method:` the block is inert and `warn_method_only_sampler_keys` says so.

| key | numpyro | blackjax | nutpie | nuts (PyMC) |
|---|---|---|---|---|
| `dense_mass: true` | `NUTS(dense_mass=True)` | `window_adaptation(is_mass_matrix_diagonal=False)` | `adaptation: low_rank` | `pm.NUTS(potential=QuadPotentialFullAdapt)` |
| `max_tree_depth: N` | `max_tree_depth` | `max_num_doublings` | `maxdepth` | `max_treedepth` (and `early_max_treedepth = min(8, N)`) |

- **nutpie has no full dense metric.** `dense_mass: true` selects its low-rank-modified diagonal (`adaptation="low_rank"`), which is nutpie's own answer to correlated posteriors; `false` is its default `diag`.
- **PyMC's dense metric is built by hand** because `init="adapt_full"` would be ignored beside the explicit `pm.NUTS` step run.py passes (the same reason `init` is a retired key). The potential is centered on `Model.initial_point()`, the polished start, exactly where `init="adapt_full"` would center it.
- **numpyro's list-of-site-groups form of `dense_mass` is refused.** pymc hands numpyro a flat positional list of value arrays, so there are no site names for a group to name; the error says so.
- **When to use it.** The startup whitening probe (`src/exozippy/whitening.md`) is axis-wise and diagonal: it measures each coordinate's CONDITIONAL width with the others held, so it cannot remove a correlation. On a transit + RV + SED + MIST posterior (~41 dimensions, R_P vs R_* at r = 0.999, logmass vs age at -0.97) a diagonal metric left NUTS at a step size of ~0.008 and a mean tree depth of ~9.5 of 10 (#623). A dense metric learns the correlations during tuning; at that dimension its cost (one d x d solve per leapfrog step, d^2 storage) is negligible beside the model's logp. A dense metric is estimated from the tuning draws, so it needs a tuning phase long enough for the later adaptation windows to see the posterior's shape; a short `tune` gives a noisy d x d estimate. Raising `max_tree_depth` buys longer trajectories on a badly conditioned posterior at the cost of up to 2^N gradients per draw; it treats the symptom, `dense_mass` the cause. A reparameterization that removes the correlation at the source is better still (for the planet radius, #624).
- **Not done: Hessian whitening.** #623 also suggested taking the whitening scales from the inverse Hessian at the polished point (marginal widths) instead of the 0.5-nat axis-wise probe (conditional widths, 10-110x narrower on that target). The probe's scales feed the persisted whitening state, the PTDE start dispersion and the barrier scales as well as NUTS, so swapping their meaning is not a NUTS-local change; with `dense_mass` the NUTS metric adapts to the marginal covariance regardless of the starting scale. It is left for a separate change.

## The recommended default is `ptde` (2026-10-04)

`MulensEvent.sampler_requirements` recommends the SYNCHRONOUS loop, and `run.py` falls back to it when a user names an incompatible sampler. `ptde_async` was the recommendation from the day it was written, for one reason: on binary-lens, finite-source models the VBM evaluation time was heavy-tailed, and sync's gather blocks every step on the slowest of its proposals. Review 2.4.9 / TASK 8 re-measured that on the model that motivated it, `examples/DC2018_128`, at current master (the far-field guard and `vbm_direct` landed in between), with the 2026-07 protocol: 400 steps from the MAP, 8 rungs, T_max 200. The tail is gone -- 0 of 115,488 calls over 0.1 s on any rung (July: 14 on rung 6, 115 on rung 7, max 1.35 s), median call 1 ms, and the slowest call in a step is 1.7x the median on average, 3.1x at P90 -- so synchrony costs ~2 ms per step. Head to head on the same model (5000 tune, 36 chains, 64 slots, hot chains stored in BOTH loops, DEO schedule in both, matched seeds): sync gave 1.0-3.3e-2 ESS per reserved core-second against async's 1.3-2.4e-3, 36/36 chains in the good-likelihood region against 21-36, 2-7 temperature round trips against exactly one in every async arm, and no discarded swaps against 11-28 thousand; at 20,000 draws async was still at Rhat 1.14 / ESS 176 where sync was at 1.02 / 1539. Both found the same single mode with hot chains on, so a sync default costs mode discovery nothing there. The pre-registered rule (a) under 2.4.9 -- flip if sync's ESS per core-second is at least async's -- is met by 5-14x. `ptde_async` stays as the A/B control and for a model whose evaluation time is MEASURED heavy-tailed with `collect_rung_timing`; and per rule (c) it now WARNS when given `swap_schedule: deo`, which it delivers only as an asynchronous analog (one round trip per run). The synchronous loop is deterministic given `seed` (two arms with one seed reproduced every sampled row), which is also why repeats of an A/B need distinct seeds. The DC2018 sweeps have run `ptde` since 2026-09-14 on the 194 evidence that preceded this. Tests: `tests/test_mulens_review_fixes.py` (the recommendation), `tests/test_method_only_sampler_keys.py`.

## Reproducibility (`sampler: {seed: ...}`)

`seed:` is the one seed for the whole run. It reaches `pm.sample`'s
`random_seed` (NUTS and nutpie), `sample_jax_nuts`'s `random_seed`
(numpyro/blackjax), and the `seed=` argument every in-house sampler already
had -- `ptde_sample`, `ptde_async_sample`, `de_metropolis_sample`,
`nested_sample`. Until review 2.14.4 run.py passed no seed to any of them, so
a user could not reproduce their own fit.

**Absent is not the same as unseeded.** With no `seed:` key, run.py DRAWS one
from the OS entropy pool, logs it, and stamps it on the trace
(`posterior.attrs["random_seed"]`); `mkparam` copies it into the restart
file's header. So the default stays "different every run" -- which is what you
want for a fresh fit -- while the run that actually happened stays
reproducible after the fact. A hardcoded default seed would be strictly worse
than none: it would correlate every user's chains while looking responsible.

**The nested backends take the seed two different ways, and ultranest's is a
process-global one.** dynesty has an `rstate=` argument and gets
`np.random.default_rng(seed)` handed to it. ultranest (4.5.0) has no such
argument on `ReactiveNestedSampler` OR on `popstepsampler.PopulationSliceSampler`,
and draws its live-point indices and slice positions from numpy's LEGACY GLOBAL
state -- so `nested._seed_ultranest` calls `np.random.seed(seed)` immediately
before the sampler is constructed, which is ultranest's own mechanism
(`ultranest.solvecompat.solve` does exactly that). Until review 2.4.7 it did
not, so `sampler: seed:` reached the dynesty branch and nothing else while
run.py's startup line promised the user a reproducible rerun. Perturbing the
process-global generator is acceptable only because `nested_sample` owns the
process there -- one sampler is dispatched, the forked workers only evaluate a
deterministic logp, and every draw EXOZIPPy makes for itself goes through an
explicit `default_rng`. If a later ultranest grows a real seed argument, use it
and delete the global.

**`ptde_async` is the one method a seed cannot make reproducible, and that is
a trade, not a defect.** It consumes worker results through
`result_q.get(timeout=...)` -- arrival order -- and whether a proposal is
accepted depends on which partners' states happen to be visible when it lands.
A seed fixes the draws, not the trajectory. Making it reproducible would mean
buffering arrivals into a canonical order, and that IS the synchronous
sampler: determinism costs exactly the asynchrony `ptde_async` exists for.
**If you need a bit-reproducible run, use `method: ptde`.** Synchronous PTDE
is parallel but deterministic on purpose -- it fans proposals out to a shared
pool and then applies accept/reject "in the same per-seed order"
(`polish_seed_starts`), so no worker's scheduling can reach the chain state.
NUTS, numpyro, blackjax and nutpie run independent chains and reproduce
outright. run.py's startup log says which of the two sentences applies rather
than emitting one that is true for one path and false for the other.

Two things a seed does NOT cover, both deliberate: the posterior-spaghetti
draws in the model plots (`run.get_draws`, unseeded so the overlay honestly
shows spread -- see its docstring), and floating-point non-associativity
across a different core count.

## The tuning window is not the logging window (2.4.21)

`gamma` and the ladder adapt during TUNE only, at window boundaries. Those
boundaries used to BE `log_every = (tune + draws) // 20`, so the number of
adaptation windows was `20 * tune/(tune+draws)` -- **asking for more draws
bought less step-size tuning.**

A DC2018 production run (`tune 5000, draws 50000`) got **one** window. It
applied a single sqrt-damped correction, `gamma 0.2695 -> 0.1046`, and then
sampled 50,000 draws at **4.7%** T=1 acceptance against a `target_accept` of
**0.20**, with every rung at 0.030-0.050. The 27-D transport bench
(`tune 385, draws 1158`) got five windows, reached 0.210 at `gamma 0.3239`,
and looked perfectly healthy -- which is exactly how this survived: every
short test gets 6-10 windows, and only production is starved.

`adaptation_window(tune, log_every)` owns the cadence now: at most
`log_every`, so no run ever adapts LESS often than it did, and at least
`MIN_ADAPT_WINDOW` (50) steps, because both consumers read a window's
acceptance or swap rates. That floor is load-bearing -- the first cut used
`tune//20` outright, which is a 15-step window on a 300-step tune, and the
ladder began re-spacing on noise:
`test_ptde_deo.py::test_deo_achieves_higher_round_trip_rate_than_random`
went from hundreds of round trips to zero. Production moves 1 window -> 20;
short runs keep their old cadence exactly.

**What it plausibly explains, and what is not yet measured.** A chain at 3.8%
acceptance barely decorrelates between swap attempts, and production attempts
one every step (`swap_interval` defaults to 1), so a replica carries a stale
`lp` up and down the ladder -- which is the assumption DEO's transport theory
makes and the shape of the 0-1 round trips per 55,000 swap rounds seen on
every sweep event. Whether fixing the cadence restores transport is an
open measurement, not a claim. Tests: `tests/test_ptde.py`'s three
`adaptation_window` / `gamma_adapts` cases.

## `swap_schedule`: DEO, and why `random` is still here

`sampler: {swap_schedule: deo}` is the default and is what you want. It is the
non-reversible Deterministic Even-Odd schedule (Syed et al. 2022), which turns
round-trip transport across the ladder from O(n_temps^2) to O(n_temps).

`swap_schedule: random` is the legacy random-pair schedule and is **diagnostic
only**. It was measured head-to-head against DEO on a real event (review 7.4.4
leg (a), 2026-08-27):

| | round trips | draws to converge |
|---|---|---|
| `deo` | 37/41 | 3,995 |
| `random` | 0/0 | 55,648, or never |

And the failure is not merely slow. **One random arm lost a mode**: it reported
1 mode at weight 1.000, zero inter-mode transitions, 34/34 chains in one basin
-- on an event where every DEO run finds the +/-u_0 pair, and where the -u_0
solution had been seeded and was sitting in that same run's rejected-seed
ledger. A schedule that can silently return half the posterior is not a
performance choice.

**And a ladder on DEO can still make zero round trips -- but round trips are
TEMPERATURE transport, and buying more of them does not buy mode mixing.**
Two things are measured, both on the 27-D Gaussian of
`examples/DC2018/pt_transport_bench.py`, at a FIXED ladder (`n_temps = 24`,
`n_chains = 54`) and 2M evaluations per configuration.

*Round trips are controlled by the path length.* Across `T_max` 4, 16, 50,
200, 1000, 8500 they go 1774, 249, 58, 6, 0-1, 0, with Lambda 2.8, 5.6, 7.8,
10.2, 12.8, 15.8. Lambda 5.6 and 7.8 transport perfectly well, so there is no
"ceiling" in Lambda; and since a longer path at fixed rungs IS a higher
barrier, this says "shorten the path and transport returns", not "T_max is
causal".

*But mode balance does not follow.* With the target bimodal, the cold chains'
far-mode fraction (0.5 is correct) is 0.27-0.35 at a 24-nat barrier and
0.05-0.09 at a 78-nat one, **at every `T_max` from 16 to 8500** -- while an
8-nat barrier equilibrates everywhere, including at `T_max = 8500` where there
are zero round trips, because the DE proposals cross it directly. (DC2018 062
is the same story in production: 41,674 inter-mode transitions at `T=1` with
zero round trips.) A low `T_max` transports and cannot cross; a high one
crosses and cannot transport.

**And the scanned range is the optimistic end.** Those barrier heights were
chosen from the mode report's `delta vs best seed`, which is peak-to-PEAK --
the gap between two optima. Measured peak-to-VALLEY on a real event
(`examples/DC2018/dc18_barrier_profile.py`, DC2018 152, straight line between
the two modes' best draws in raw coordinates with the whitening restored):
two modes **4.3 nats apart peak-to-peak sit either side of a 655-nat
valley**, a factor of 150. A straight line is one path, so 655 is an upper
bound -- but the scan above already fails at 78, so a true barrier anywhere
near this makes the conclusion stronger, not weaker.

So `ladder_health_report`'s rung recommendation is the remedy for the
CRITERION and not for what a reader usually wants it for, and it now says so.
Where basins are far apart the traffic comes from multi-seed starts, the
hot-rung suppressed-mode search (`store_hot_chains`), per-mode evidence
weighting or explicit mode jumps. **And do not shorten the ladder to buy round
trips**: the hot-rung search's reach is `10 x T_max` (2000 nats at the default
200, 500 at 50), and it is what found DC2018 223's truth basin. Tests: `tests/test_ptde.py`'s two
`ladder_health_report` cases.

**So why keep it?** One real use, and one cheap one. The real use is as the
CONTROL for diagnosing ladder transport: review 2.4.9 (`ptde_async`'s ladder
does not transport) was diagnosable precisely because async-on-DEO behaves
like sync-on-random, and that comparison needs a known-bad schedule to point
at. The cheap one is that keeping it spares the next investigator from
re-implementing it to rediscover that it is worse.

It is nearly free to keep. Since review 7.4.4's fold, both schedules share one
Metropolis test and one state exchange and differ only in which
`(rung, chain, chain)` triples they attempt -- so PT invariance cannot differ
between them, and `random` costs one generator rather than a duplicated swap
loop. Before the fold, sync carried ~25 lines of duplicated exchange while
`ptde_async` had always shared it.

## PTDE: the proposal path is BIT-IDENTICAL by construction

A rung's population is one `(n_chains, n_raw_elements)` float64 array
(`_common.RawLayout`), not a list of per-variable dicts, and the compiled logp is
called by position with `trust_input` (`_common.PositionalLogp`) rather than
through pymc's dict wrapper. Together those took a DC2018-shaped serial step
(27 elements over 20 raw variables, 8 rungs x 54 chains) from 72 to 34
ms/step, with an identical summed lp.

Three properties make the packing bit-identical rather than merely equivalent
in distribution, and **each is load-bearing** -- `tests/test_ptde.py` pins them:

- the DE partner draw stays **per member** (`_pick_two`), because a batched
  draw consumes the bit stream in a different order and moves every later
  number;
- one `standard_normal(total)` per proposal is the same SEQUENCE as one draw
  per key in key order (numpy's generator fills sequentially);
- the arithmetic is elementwise, so concatenating the operands changes no
  float operation and no rounding.

Two traps that follow. The populations are numpy **rows**, so the tuple-swap
idiom `a[i], b[j] = b[j], a[i]` holds views and the second assignment reads the
first one back -- both samplers copy first. And `PositionalLogp` **must**
coerce with `np.asarray(v, dtype)`: `trust_input` disables filtering, and
`pop[i] + gamma*(...)` on a 0-d parameter yields a numpy SCALAR, which the
numba backend rejects outright ("Vectorized inputs must be arrays") and a wrong
dtype would silently read as raw memory.

Measuring any of this: **warm the pytensor module cache first**. The first
`compile_logp()` in a process pays `cmodule.refresh()` (~20 s), and a naive
end-to-end timing divides that by the step count and reports pure noise -- it
briefly reported a 1.7x speedup for a change that had not been applied.

Remaining headroom, measured and deliberately not taken: the IPC payload is
still a dict (36 us to pickle, 21 us to unpickle per proposal, against 4.3 and
3.1 us for one packed vector). Sending the vector and slicing it in the worker
changes the contract `polish`, `_make_starts`, `describe_proposal` and the
tests all share, so it is its own PR.

## Rung thinning waits for burn-in (`rung_thin_after`)

`rung_thin_factor` makes the rungs from `rung_thin_start` up move only every
factor-th step, to cut how often a hot rung draws an expensive, irrelevant
point (`_active_rungs`). Swaps are never thinned. During burn-in the thinned
rungs make 1/factor of the moves and lag the unthinned rung just below
them, and the swap across that boundary collapses: the acceptance is
exp(-(lp_k - lp_k+1)(1/T_k - 1/T_k+1)), and a hot side 100+ lp behind
drives it to zero. The thinned rungs lag TOGETHER, so the pairs above the
boundary still swap well and only the boundary pair shows it. Measured on a
39-rung fit (factor 4 from rung 8, ~100 free parameters): by step 1500 the
unthinned pairs swapped at 0.35-0.39, the pairs above the boundary at
0.12-0.25, and the boundary pair at 0.00. Rung 8 had made ~375 moves, while
the cold rungs needed ~1000-1500 to settle. Nothing hotter than the boundary
reached T=1.

`rung_thin_after: N` turns thinning on only at step N, so every rung burns
in at full rate. Set it to about the number of steps the cold rungs need to
settle. Thinning changes only the cost and which moves are made, not the
target, so switching it on mid-tune is valid. The default 0 thins from the
start, as before, and is bit-identical. Every progress line also prints the
per-rung median lp (`lp=[...]`), so a lagging rung shows as a step in that
list rather than only through a swap rate.

## Forked workers share the parent's heap: `fork_pool` freezes the gc across the fork

Every worker pool -- PTDE's, the start evaluator, the wrap-up draw pool (`map_draws`), the whitening probe, the seed polish -- is forked by `_common.fork_pool`. The workers inherit the compiled logp, the model and the System copy-on-write. But CPython's cyclic collector, run in a worker, writes the gc header of every tracked object it inherited, and each page it writes is copied into that worker. So without care each worker gradually took a private copy of most of the parent's Python heap: 0.30 GB per worker against a 0.81 GB parent on `examples/kelt4`, and ~2.5 GB per worker on a 108-parameter, 36k-point transit fit, which capped that fit at 4 workers on a 30 GB machine. `fork_pool` calls `gc.freeze()` just before the fork, so no collection in a child scans those objects (kelt4: 0.01 GB private per worker), and `gc.unfreeze()` right after it in the parent, so the parent's own garbage is still collected; when the parent's collector does touch the old objects it takes ONE copy of its heap, not one per worker. A worker's own evaluation buffers are private either way, and `cores:` remains the lever for those. Measured on that 108-parameter fit with 8 workers: each worker 0.011 GB private (was ~2.4 GB), the whole tree ~2.8 GB PSS. **Measure a pool's memory as PSS (or Private_Dirty), never as summed RSS**: RSS counts every shared page once per process, so summing `ps` RSS over a 9-process tree read 22 GB for that same ~2.8 GB and tripped a memory watchdog. Read `Pss` from `/proc/<pid>/smaps_rollup` for each process and sum those. Fork a pool through `fork_pool`, never `mp.get_context("fork").Pool` directly. Tests: `tests/test_fork_pool_memory.py`.

## Sync and async share a lot -- and the parity rule for what they share

`ptde.py` and `ptde_async.py` are two loops around one sampler, and the
sharing is deliberate. Two channels carry it, and the second one is
invisible if you only grep for `_common`:

- **`_common.py`** owns the non-statistical scaffolding both call: the
  packing and the DE move (`RawLayout`), the positional logp
  (`PositionalLogp`), the worker pool (`create_pool`, `recycle_pool`,
  `_shutdown_pool`, `_worker_init`, `warn_serial_eval_timeout`), the start
  population (`resolve_n_chains`, `resolve_start_population`,
  `_make_starts`, `plot_start_ensemble`), the gamma rule (`next_gamma`),
  the stop handlers, `LpPlausibilityGuard`, the draw buffers
  (`grow_draw_storage` and its hot sibling `grow_hot_draw_storage`), the
  hot-rung retention (`HotChainRecorder`), the validation of the knobs
  run.py forwards to both (`validate_shared_ptde_args`), and
  the output (`assemble_inference_data`, `stamp_and_log_run_summary`).
- **`ladder.py`** owns the temperature ladder: `_geometric_ladder`,
  `resolve_n_temps`, `ladder_health_report`, `_deo_pairs`,
  `_deo_pair_sequence`, `_record_round_trips`, `_update_ladder_barrier`.
  These lived in `ptde.py`, and `ptde_async` imported nine names from it --
  a second sharing channel that made `ptde.py` simultaneously a sampler and
  the other sampler's library. **Neither sampler imports the other now.**
  Anything one sampler needs from its sibling is a shared module that has
  not been written yet. (`_convergence_check_schedule`, `_safe_progress` and
  `_check_convergence` went to `_common` in the same move; none of the three
  has anything to do with dispatch.)

**The prologue and the epilogue ARE shared**, as of the same change:
`_common.prepare_ptde_run` validates, resolves the ladder and the chain
count, compiles the logp and the conversions, builds the rung populations,
plots the start ensemble and arms the hot recorder; `_common.finish_ptde_run`
refuses an empty run, notes an early stop, assembles the trace, attaches the
hot group and emits the ladder statistics.  Neither is a loop.  The ORDER
inside `prepare` is load-bearing -- `rng` is built and then consumed by
`build_rung_populations`, so anything that reordered it would move every
subsequent random number and break the bit-identical proposal path -- which
is exactly why there must be one copy of it rather than two.  What varies
between callers is passed in: the label, an early-stop detail string, the
summary counters, and `notes` for async's "adapt_ladder never fired"
warning.  `_common.progress_state` likewise owns the nine-key GUI payload
that used to be written out verbatim in both files.

A caution for whoever extends this: the shared wrap-up calls
`ladder.ladder_health_report` through the MODULE, not a from-import, because
`tests/test_ptde.py::test_the_wrap_up_barrier_measures_the_draw_phase_only`
spies on it by patching that attribute.  A from-import here would silently
stop the spy from intercepting and the test would pass while measuring
nothing -- the vacuity shape `docs/testing.md` is about.

**What is STILL deliberately not shared** is the loop itself, and everything
whose shape follows from it: the stop/abort path (sync breaks inline, async runs a
`_maybe_stop` closure over a category state machine), `eval_timeout`
enforcement (sync blocks on a batch `_map_logp_timeout`, async scans
in-flight submissions on a wall clock), the ladder- and gamma-adaptation
windows (sync gets its window free from `log_every`; async has to count
proposals and freeze gamma when the first chain starts recording), the
progress line. Folding those into one function would mean re-deriving the
asynchrony ptde_async exists for -- do not try.

**The hot-rung storage used to be on that list, and it did not belong
there.** `store_hot_chains` was honored by `ptde_async` and IGNORED WITH A
WARNING by `ptde`, so a `method: ptde` fit had no suppressed-mode detector at
all -- `outputs.ledger.discover_hot_modes` had nothing to read -- and a
sync-vs-async comparison was unequal in a way that had nothing to do with
scheduling. Nothing about retaining a thinned copy of the hot rungs depends
on how proposals are dispatched. `_common.HotChainRecorder` now owns the
buffers, the store predicate and the `posterior_hot` assembly, and BOTH loops
call it; the key left `run.py`'s `METHOD_ONLY_SAMPLER_KEYS` asymmetry entry
and is classified as a PTDE-family key, since a ladderless sampler still
ignores it. What legitimately differs at the two call sites is one thing:
WHICH COUNTER THINS -- each chain's own iteration count for async, whose
chains advance independently, and the draw index for sync, which is
step-synchronous. That difference IS the asynchrony; the rest was not.
`tests/test_ptde.py::test_both_samplers_store_the_hot_rungs_they_were_asked_for`
is parametrized over both.

**The rule, which is what review 6.4.6 is about.** 6.4.5 stopped the T=1
draw buffers being preallocated at the full configured `draws` -- ~1.6 GB of
resident memory reserved and touched for draws an early-stopped run never
takes -- and closed, having fixed `ptde.py` only. `ptde_async`, the
production default, kept preallocating (~2.9 GB on a DC2018-shaped run,
before the hot group) because nothing failed when only one of the two was
fixed. So: **a storage or memory fix to one PTDE sampler is not done until
the parity test covers both.** That test is
`tests/test_ptde.py::test_an_early_stop_does_not_allocate_the_draws_it_never_takes`,
parametrized over `ptde_sample` and `ptde_async_sample` -- the same "one
rule, N callers" shape `tests/test_polish.py` uses for `next_gamma`. Add the
arm before the fix, not after.

The parallel code paths most likely to drift, honestly, after the prologue,
the epilogue and the progress payload have been folded: the two
`eval_timeout` mechanisms, the ladder-adaptation blocks (async's has already
learned a windowing fix sync's has not), and the stop/abort wording. None is
a bug today; each is two copies of one intention.

And one measurement worth keeping, because it predicts where the next
duplication will come from: folding logic into `_common` does NOT
monotonically reduce the verbatim overlap between the two files. It went
127 -> 146 lines when `HotChainRecorder` landed and only back to ~129 after
`prepare`/`finish`, because a shared helper needs its full argument list
written out at each of two call sites -- the 32-line `prepare_ptde_run(...)`
call is now the single largest duplicated block. The remedy for that one is
a shared settings object, not another extraction.

**6.4.6 is not the only instance, which is the point.** Reviews 1.4.3 and
2.4.16 were the same shape in the argument surface rather than the storage:
`de_mode_hop` was validated in `ptde_async_sample` (it raises outside
`[0, 1)`) and NOT in `ptde_sample`, while `run.py` feeds the identical
config value to both -- so `de_mode_hop: 1.5` raised under one method and
was accepted as a probability above 1 under the other, in a sampler that
reads it as one. FIXED: both now call `_common.validate_shared_ptde_args`,
which also absorbed the `swap_schedule` check that had been two copies of
one `if`, and
`tests/test_ptde.py::test_both_samplers_reject_the_same_bad_shared_knob` is
parametrized over both samplers and both knobs. So the useful question is never "is this knob
validated" -- it is **"which shared knobs does exactly one of the two
samplers validate, and which shared buffers does exactly one of them
manage?"** Ask it of anything `run.py` forwards to both.

## `nthin` thins the PTDE draws IN MEMORY, not only at the save (6.4.7)

`sampler: {nthin: N}` keeps every N-th post-tune draw. For `ptde` and
`ptde_async` that now happens **in memory**: both loops write only draws
0, N, 2N, ... (counted from the first post-tune draw; for async, each
chain's own draws) into the T=1 buffers, at index `draw // N`, so a run
holds `ceil(draws / N)` draws per chain at its peak. Before review 6.4.7 the
buffers held EVERY draw and `nthin` acted only in `run._save_sampled_trace`:
measured on spectroscopic fits (`n_temps 1`, `draws 100000`, `nthin 10`,
~32-52 free parameters) the resident size grew ~190 kB per draw, and four
such fits were killed at 19-24 GB on a 30 GB machine, one in the wrap-up
after it had finished every draw. `store_hot_chains` (the hot rungs' own
thinning) and `rung_thin_factor` (hot-rung proposals) never touched the T=1
storage.

What follows from storing thinned draws, and is deliberate:

- **The saved trace is unchanged.** The draws kept are the ones save-time
  `sel(draw=slice(None, None, N))` kept, and the proposal path never reads
  the buffers, so for the same seed the saved values, `lp` and `draw`
  coordinate are identical (pinned at `cores=1` for both samplers). The
  trace's `draw` coordinate carries the TRUE draw numbers 0, N, 2N, ...
  (`_common.assemble_inference_data`), exactly as `sel` left them, so the
  trace plots in `run.py` keep plotting against the sampler's real draw
  count. `nthin: 1` is bit-identical to before, early stop and hot group
  included.
- **The save thins each group once.** The PTDE trace is stamped
  `posterior.attrs["nthin_in_memory"]` (`_common.NTHIN_IN_MEMORY_ATTR`),
  covering `posterior` and `sample_stats` (`IN_MEMORY_THINNED_GROUPS`).
  `_save_sampled_trace` thins only the groups a marked trace did not thin
  -- the hot-rung group, which the save thinned before and still does --
  and thins an UNMARKED trace whole. NUTS, numpyro, blackjax, nutpie and
  demc return no marker and are thinned at the save as before. The rule is
  keyed on what the trace says, not on the method name.
  `posterior.attrs["nthin"]` is still written by the save, as
  `outputs.modes` reads it.
- **The convergence checks count STORED draws.** The early-stop test runs
  on the thinned buffers, so the check schedule (100, 111, 123, ...) is in
  stored draws: with `nthin: 10` the first check is at 1000 sampler draws.
  Thinning a DE chain, whose autocorrelation spans many draws, lowers its
  ESS only slightly (the ESS per STORED draw goes up), and `min_ess` now
  means the ESS of the trace that will be saved -- which is what was always
  reported.  A run may therefore stop a little later than it would have. The log line names both counts when
  `nthin > 1`.
- **The GUI progress payload's `n_draws` is in stored draws**, because the
  snapshot writer (`gui/status.py`) slices the live buffers with it. It is
  therefore the size of the trace that will be saved, not the step count.
- **A value below 1 raises** (`run.py` for every method,
  `_common.validate_nthin` inside both samplers). It used to mean "no
  thinning".

The 6.4.6 rule applies: the arms are
`tests/test_ptde.py::test_both_samplers_store_only_every_nthin_th_draw`,
`::test_in_memory_thinning_keeps_the_draws_save_thinning_kept` and
`::test_convergence_checks_count_stored_draws`, each parametrized over
`ptde_sample` and `ptde_async_sample`; the save side is
`tests/test_save_thinning.py`.

## `de_partner_snapshot`: async takes DE partners from an archive, not from
## whatever is visible

`sampler: {de_partner_snapshot: true}` is the default and is a CORRECTNESS
setting, not a tuning one (review 2.4.20, JDE-proposed).

`ptde_async` chains advance as fast as their likelihood evaluates, and on the
microlensing Op path evaluation cost rises steeply with caustic proximity --
that heavy tail is the whole reason async exists. So a chain is slow BECAUSE
of where it is, and partner states taken "as available" are weighted toward
chains in cheap regions. The proposal kernel then depends on the proposing
chain's own cost, and the plain Metropolis ratio does not correct for it:
detailed balance breaks in a direction that correlates with the physics.

**Time-staleness by itself is NOT the argument**, and the module docstring's
wording invites that mistake. At stationarity `x_a(t1) - x_b(t2)` is the
difference of two draws from the same target, so the time indices do not
enter its distribution at all. What bites is the speed-POSITION correlation
above, and non-stationarity during burn-in, where "the chains represent the
posterior" is exactly what is false.

The fix is one archive per rung, refreshed when that rung's SLOWEST chain
advances, so every chain proposes from the same array. This is the
DEMetropolisZ construction (ter Braak & Vrugt 2008) -- difference vectors
from an archive rather than live states -- and `demcz` already ships it here,
so the validity argument is published rather than invented.

Three properties to preserve if you touch this:

- **The BASE stays `current_state[k][i]`.** `RawLayout.propose` returns
  `pop[i] + gamma*(partners[j1] - partners[j2])`; only the difference comes
  from the archive. Taking the base from the archive would propose from a
  position the chain is not at, against an acceptance test that compares the
  CURRENT lp.
- **The rng stream does not move.** One `_pick_two` over an equal-length
  population, one `standard_normal`, so `partners=pop` is bit-for-bit the old
  behaviour -- which the tests that pin the proposal path depend on.
  `tests/test_ptde.py::test_partners_change_the_difference_vector_but_not_the_base_or_the_stream`.
- **The key is ptde_async-ONLY, and classified as such** in run.py's
  `METHOD_ONLY_SAMPLER_KEYS`. It is the mirror of `rung_thin_factor`: `ptde`'s
  population is synchronized by construction, so there is no archive to take
  a snapshot of.

What it costs is lag, worst exactly where the population is not yet
stationary. One pathologically slow chain freezes its rung's archive; that is
unbounded today, and a max-lag forced refresh is the obvious extension.

**What the evidence does and does not say.** The testable prediction
"stranded chains are the slow ones" FAILED on ab194: the 3 good chains had
lag-1 lp autocorrelation 0.9998 against the 75 stranded ones' 0.9933 -- the
stranded chains moved faster. But lp autocorrelation is movement in lp, not
evaluation wall-time, and per-chain timing was never collected
(`collect_rung_timing` was off). So the mechanism is UNTESTED rather than
refuted, the fix rests on the correctness argument alone, and those numbers
must not be cited as support for it.

## `de_mode_hop`: the counters the adapter reads must share one window

ter Braak's gamma=1 mode hop (`sampler: {de_mode_hop: p}`, default 0.0 = off)
is deliberately over-sized and mostly rejected, so both samplers SUBTRACT the
hop accept/propose counts from the T=1 rate the gamma adapter reads. Letting
hops depress that rate would make the adapter shrink gamma, degrading
within-mode sampling as the price of attempting hops.

**A counter subtracted from a windowed counter must itself be windowed.**
`ptde` zeroed `n_accept`/`n_propose` at each `log_interval` during tune and
left the hop counters cumulative, so from the second window on the
denominator was short by every earlier window's hops: the measured rate ran
above 1.0 (1.222, gamma 0.872 -> 2.155, away from target) and, once the
numerator went negative, the `ar_T1 > 0` guard ended the adaptation for the
rest of tune in silence, freezing a garbage gamma into the draw phase
(review 1.4.3). `ptde_async` was never affected -- it keeps SEPARATE window
counters for the adapter and lets the hop counters run cumulatively for its
report. After `ptde`'s unconditional tune -> draw reset its hop counters span
the draw phase, which is the same window `n_accept`/`n_propose` report on.
Both samplers log the hop acceptance at wrap-up through one
`_common.log_mode_hop_summary`, so the message cannot drift again.

## Every pool forks explicitly, or hands its workers their state (2.6.42)

`mp.Pool(...)` takes the platform's DEFAULT start method: fork on Linux up to
Python 3.13, but **spawn on macOS and forkserver on Linux from 3.14**. A spawn
or forkserver worker re-imports the module and inherits none of the parent's
runtime globals, so a pool whose workers read the compiled logp out of a
module global (`_PTDE_LOGP_FN`, nested's `_NB`) finds nothing there: every
evaluation raises, the caller scores it -inf or floors it, and the stage
silently does nothing. That shipped twice -- the DE seed polish was a no-op for
every macOS user until #536, and the nested sampler's workers died on
`_NB["bridge"]` -- and Linux CI below 3.14 cannot see it, because there the
default IS fork.

So a pool either goes through `_common.create_pool` / `recycle_pool` (or
otherwise names `mp.get_context("fork")`), or passes everything its workers
need through `initializer` / `initargs` / task arguments, as the microlensing
grid search does. Never a bare `mp.Pool` or `ProcessPoolExecutor` whose
workers read a global the parent set at runtime. `tests/test_pool_start_method.py`
runs each pool with the process default switched to forkserver and asserts
finite results; a new pool belongs there.

## `cores`: one rule, and `None` means AUTO

`_common.default_cores()` is the single definition of "how many cores does a
parallel stage take when nobody named a number": `CORE_FRACTION` (0.75, in
`constants.py`) of the physical cores, capped at `n_phys - 1` so the OS and the
user's shell keep one. `sampler: cores: N` overrides it outright, and `run.py`
forwards whatever it resolved to every stage that forks -- sampling, the
pre-sampling seed polish, and the hot-mode candidate polish.

**`cores=None` means AUTO in every one of them, never serial. Serial is
`cores=1`.** That is not a style preference; it is review 6.11.3. The rule had
three hand-written copies -- `run.py` from the named constant, `create_pool`
hardcoding 0.75 under a comment claiming it was the "same formula", and
`nested.py` hardcoding it while dropping the `n_phys - 1` arm -- and, worse,
`polish._resolve_polish_cores` read `None` as *serial* while `create_pool` read
it as *auto*. A caller that passed nothing therefore got the whole machine in
one function and a single core in another, which is exactly how a hot-mode
polish came to hold 1 of 36 cores for 38 minutes with nothing in the log. If
you add a stage that forks, call `default_cores()` for its fallback and accept
a `cores` argument that `run.py` can fill.

**`cores <= 0` is that same automatic grant** (review 2.4.8). It is the `None`
rule's loophole: `0` is not `None`, so the three resolvers each did their own
thing with it -- `create_pool` took `min(0, total_proposals)` and ran serial,
`_resolve_polish_cores` swept it into its `n <= 1` serial arm, and `nested.py`
read it as AUTO because `cores or default_cores()` treats 0 as falsy -- so one
written number produced two different behaviors within a single run, and a
negative value produced a negative pool size in the third. `run.py`'s
`resolve_cores_setting` now normalizes `<= 0` to the `None` sentinel at the
parse boundary and **warns** rather than raising or clamping silently (rope,
not gates: `cores: 0` most plausibly means "let the machine decide", so the run
takes that reading and the message says which reading it got and that
`cores: 1` is how to ask for serial). All three resolvers carry the same arm
anyway, so a direct caller -- a test, a script, the GUI -- lands where `run.py`
would have put it.

## eval_timeout: what it does, and where it is enforced

`eval_timeout` is opt-in (default None) and exists for a logp that can HANG --
the near-caustic VBM evaluation -- not for one that is merely slow. Semantics
worth knowing before changing it:

- **It has no effect without a worker pool** (`cores <= 1`), which
  `warn_serial_eval_timeout` says at startup: there is no process to time out
  against, and in serial mode the evaluation has already completed by the time
  anything could scan for it.
- **In `ptde_async` the clock starts at SUBMIT, not at execution**, and that
  makes a too-SHORT `eval_timeout` far more destructive than a too-long one.
  The sampler keeps `n_slots = n_temps x n_chains` submissions in flight
  against `cores` workers, so a proposal at the back waits about
  `n_slots / cores` evaluations before a worker reaches it. Set `eval_timeout`
  below that wait and EVERY proposal ages out before it runs: the pool is
  recycled, all `n_slots` are resubmitted, and they age out again -- forever,
  with no draw ever recorded. RMDC26 job 52549712 did exactly this: 1496 slots
  (22 rungs x 68 chains) on 32 cores is a 47-deep queue, and against a
  measured 0.73 s logp that is ~34 s time-in-system, so `eval_timeout: 10`
  timed out 100% of proposals. Twelve array tasks ran 2.8 h and produced
  nothing. A livelock guard now warns once after three consecutive recycles
  that sweep >=90% of slots, with the measured depth and what to raise it to.
  **Pick `eval_timeout` as a multiple of `(n_slots / cores) x t_logp`, not as
  an absolute "slow call" figure** -- it exists to bound a hang, which is
  infinite, so generous costs nothing and stingy costs the whole run.
- **A timeout tears down the WHOLE pool.** There is no way to kill one hung
  worker in a `multiprocessing.Pool`, so every in-flight evaluation is written
  off and resubmitted with a fresh proposal. A written-off result that arrives
  anyway finds its submission id gone and is dropped, so nothing is ever
  processed twice.
- **A recycle logs ONE proposal dump, not one per write-off** -- and only in
  `ptde_async`. Because the whole pool goes down, the write-off set is the
  hang plus everything that aged out queued behind it; `ptde_async` picks the
  OLDEST (the plausible culprit), renders just that one, and reports the rest
  as a count, through `_common.log_eval_timeout`. It used to render all of
  them through `raw_to_phys` and write ~4 KB apiece PER RECYCLE: ~1.8 GB per
  event on an RMDC26 fit, written twice (the run log under `prefix` and the
  scheduler's stdout), which filled a 95 GB home quota in under three hours
  and killed all twelve array tasks of job 52549712 -- which then ran on for
  another one to two hours unable to write even the traceback saying why.
  **`ptde` deliberately does NOT share this**: `_map_logp_timeout` gives each
  proposal its own deadline, so every index it returns really did run long and
  is a distinct pathological point; collapsing those would discard evidence.
  Tests: `test_a_pool_recycle_dumps_one_proposal_however_many_were_written_off`.
- **ptde_async scans on BOTH the empty-queue and the result path**, paced by a
  wall clock. The scan used to live only inside `except queue.Empty`, a state a
  healthy run essentially never reaches -- so a hung slot froze for the whole
  run, and a hung T=1 slot froze the run itself, since `min(per_chain_draws)`
  never advanced (review 1.4.1). Do not move it back.
- **The async poll is bounded (1 s) even with no eval_timeout**, because
  `_maybe_stop` runs on the poll: otherwise a Ctrl+C, a scheduler SIGTERM or
  maxtime is only noticed when some slot happens to finish, and the user's
  second signal then throws away every draw already collected (2.4.3). If a
  stop finds NOTHING completing, the loop leaves the in-flight evaluations
  behind and goes to the save path rather than waiting on results that are not
  coming.
- Both samplers tear the pool down with `_common._shutdown_pool`, never
  `close()` + `join()`: the workers ignore SIGTERM by design, so `join()` on a
  wedged worker never returns (2.4.1). **`polish.polish_raw_starts` now does
  the same** -- it used to `close()` + `join()`, which was survivable only
  while nothing in that stage could wedge a worker.

**The seed polish and the whitening probe enforce it too, on every method
(reviews 3.4.4, 2.6.35, 2.6.41).** `ptde.polish_seed_starts` and
`polish.polish_raw_starts` take an `eval_timeout` with the same semantics as
above, plus a `pool_recycler` callable -- `_common.recycle_pool`, supplied by
whoever OWNS the pool, which for this stage is `polish_raw_starts`. The
recycler is not a style choice: `polish_seed_starts` is handed a pool and does
not know how many workers to fork, so the owner has to learn which object it
now owns or its own teardown closes the corpse and leaks the live one.

`run.py` passes `sampler: eval_timeout:` to the pre-sampling polish
(`polish_rounds`, which forwards it to every round and to its between-round
probe), to the startup whitening probe (`prepare_whitening`) and to the
hot-mode polish at wrap-up. It used to pass none, and OGLE-2013-BLG-0341
(cannon, ~225 s per three-lens logp, 112 cores) is why that changed: the
polish's `polish_timeout` DID fire, but the deadline only ends SEEDS -- it
cannot write off a call already inside VBM -- so one straggler held the
drain ~1 h past the budget, silent, at ~8.6 of 112 cores. With the per-call
budget the straggler is scored -inf and the pool recycled like any other.
The drain also has a heartbeat now (`PolishMonitor.heartbeat(draining=...)`):
once every seed has stopped, each interval logs "every seed has stopped;
draining N in-flight evaluation(s), the oldest running T", and says whether
an `eval_timeout` will end the wait.

**And so do the wrap-up's per-draw evaluations (review 2.6.44).** `lp`
from the model, the V_c/V_e branch weights, the evidence bridge and the
hot-chain midpoint test all take `cores` and `eval_timeout` from `run.py`;
the first three through `_common.map_draws` (ranges of draws sized to the
pool, one draw per task for a model slower than `DRAW_TASK_TARGET_S`, a
timed-out range re-run one draw per task), the last through
`StartEvaluator`.  Details and what a lost draw becomes are in `run.md`,
"The per-draw wrap-up evaluations run below one task per chain".

**The config-vocabulary ruling this needed (2.3.6's partition).** The key
stays in `run.METHOD_ONLY_SAMPLER_KEYS` as a PTDE-family key, because that is
still true of the SAMPLER: nuts/demc/nested evaluate logp in-process or
through their own machinery and cannot time a call out. But the polish and
the probe now read it under every method, so the warning a non-PTDE user gets
is narrowed through `run.METHOD_ONLY_KEYS_HONORED_ELSEWHERE`: "IGNORED by the
sampler ... but the seed polish's DE engine, the startup whitening probe
and the wrap-up's per-draw evaluations ... still bound every logp call by it,
so it is not inert." Saying "IGNORED ...
Remove it" there would be the 2.3.6 lie in reverse.

**Setting it.** `eval_timeout` is per CALL, so on a minutes-per-logp model
it must sit well above the slowest legitimate call, not above a typical one:
a call written off in the probe costs that ELEMENT its measurement (below),
and in the polish costs one proposal. On OGLE-2013-BLG-0341, ~225 s typical
calls want something like `eval_timeout: 1800`.

## A NaN logp is a model bug, not a rejection (2.4.23, 2.4.22)

`-inf` is legal -- a proposal past a hard prior wall -- and every sampler
rejects it for free. NaN is the 0*inf / where-trap class (CLAUDE.md). Every
in-house acceptance test reads `np.isfinite(lp)` first, so a NaN is still
REJECTED exactly like `-inf` (and, because that test short-circuits, draws no
random number: a model that never NaNs runs bit-identically to before). What
changed is that it is no longer silent:

- **`_common._eval_logp` passes NaN back AS NaN** and logs the first one per
  worker at ERROR with the raw proposal (`_report_logp_nan`, beside
  `_report_logp_exception`). It is deliberately NOT rewritten to `-inf` in the
  worker: a worker's log says only its first occurrence, so the COUNT has to
  be taken in the parent, which can only count what it can see.
- **Both PTDE loops count in the parent** and stamp `n_nan_logp` on
  `posterior.attrs` -- ALWAYS, zero included, so a trace says "no NaN" rather
  than leaving it to be inferred from an absent key -- and add `nan_logp=N`
  plus an ERROR to the run summary when it is nonzero. The polish counts too
  and reports at ERROR at its wrap-up. The "already reported" state is reset by
  `set_worker_globals`, i.e. before every fork, so each run's workers report
  their own first NaN.
- **`_make_starts` raises ValueError on a NaN at a seed it evaluates
  exactly**, naming the seed: `-inf` there is a seed outside the support, which
  jitter repairs, but NaN is the model failing at its own claimed start, and
  jittering away would hide the bug. NaN jitter draws are redrawn like bound
  hits but counted separately and reported at ERROR (they shape the start
  population away from the NaN region). The polish raises likewise on a NaN at
  a seed (member 0 is the unjittered seed; a NaN there would freeze the
  population, since nothing beats NaN in a Metropolis test).
- **Nested sampling** floors to `-1e300` only for a genuine `-inf` (ultranest
  asserts finite logl, and `-1e300` is dynesty's own "no likelihood"
  sentinel). A NaN or an exception is logged at ERROR once per worker, counted
  in shared counters created before the fork, floored, and stamped as
  `nested_n_nan` / `nested_n_logp_exceptions`; `+inf` raises. NS is shelved, so
  a NaN is counted rather than killing a multi-day run -- but it can no longer
  drop a region from the posterior, logZ and the mode masses unannounced.

Tests: `tests/test_nan_logp.py`.

## The seed polish is asynchronous on a pool (2.4.14)

`ptde.polish_seed_starts` is the DE engine behind `polish.polish_raw_starts`
on every model whose gradient graph does not build (finite-source and
binary-lens microlensing). It used to be a synchronous batch loop: one sweep =
one batch of `n_seeds * pop_size` proposals, one barrier. That is the defect
`ptde_async` was written to remove, and it was measured on DC2018-226 (32
workers, job 46562457): each ~23 s sweep had all 32 workers busy for ~6 s and
then drained 19, 15, 10, 8, 6, 4, 2, 1 while the batch's dearest VBM proposals
finished -- 15.3 of 32 workers computing on average, 43% per-worker CPU over
ten hours -- because a population that has partly migrated proposes a few
very expensive points per sweep and the whole node waited for them.

**On a real pool the polish now follows `ptde_async`'s procedure** (JDE
2026-09-15): every (seed, member) slot keeps ONE proposal in flight, results
are consumed in arrival order, each is accepted or rejected against its own
member's current lp, and the slot's next proposal is drawn from the population
as it is THEN. The budget is unchanged in meaning -- `n_steps` sweeps, counted
as `n_steps * pop_size` completed proposals per seed -- and the gamma
adaptation, the opt-in improvement window, the trust radius, best-visited
tracking and the wrap-up lines are shared with the synchronous engine through
`_accept` / `_end_of_sweep`, so the two cannot drift on the statistics.
`eval_timeout` is enforced the async way: stale in-flight submissions are
found on a wall clock, a stale one writes off EVERY in-flight submission (a
pool cannot lose one worker), the pool is recycled through `pool_recycler`,
and the written-off slots are resubmitted; a result that raced the write-off
finds its id gone and is dropped.

**What it costs is exactly what `ptde_async` costs under "Reproducibility"
above:** the trajectory depends on arrival order, so the DE-path START of a
pipeline run on `cores > 1` is no longer bit-identical run to run (the 44-event
survey's 150-sweep numbers for DC2018-226 were reproduced bit for bit by the
synchronous engine on a different node, and will not be by this one).
`asynchronous=False` on either function restores the synchronous engine; the
serial path and a bare-`map` pool always run it, and the L-BFGS path has no RNG
and is untouched. Nothing in the `sampler:` vocabulary selects it yet -- that
is a config-vocabulary decision like `eval_timeout`'s (2.3.6), and a caller
that needs determinism has `cores: 1`.

**Measured head to head on the event that motivated it** (DC2018-226, 32
workers, five 150-sweep restart legs from the same degenerate seed, jobs
46629651 synchronous and 46630701 asynchronous, 2026-09-15):

| leg | sync s | sync sweeps/min | async s | async sweeps/min |
|---|---|---|---|---|
| 1 | 175 | 52 | 121 | 74 |
| 2 | 533 | 17 | 50 | 180 |
| 3 | 59 | 154 | 45 | 201 |
| 4 | 103 | 87 | 38 | 236 |
| 5 | 70 | 128 | 38 | 240 |
| 750 sweeps | 940 | | 292 | |

Same lp plateau (-185.5k on both seeds either way), 3.2x less wall clock, and
the asynchronous rate CLIMBS as the population settles where the synchronous
one collapses whenever a few proposals wander into the expensive region
(legs 2 and 6 of the synchronous run: 17 and 20 sweeps/min). The expensive
proposals are still evaluated -- asynchrony removes the idling, not the cost.

The wrap-up now also reports, per seed, how many population members NEVER
accepted a move and the population's median and max distance from the best
point. At the fixed 2.38/sqrt(2D) step the T=1 acceptance is ~0.3%, so a
polish that ran for thousands of sweeps can be one migrant plus 63 members
still at their birth positions; that population proposes 70-unit throws for
the rest of the run, and until this line existed nothing said so.
Tests: `tests/test_polish.py`, the `_CallbackPool` block.

## The DE seed polish runs in rounds, with a rate stop (2.4.14)

JDE ruling 2026-09-14, three parts: raise the cap; CPU-days are the accepted
price (EXOFASTv2 precedent); iterate polish -> re-whiten -> polish
automatically. What landed, in `polish.py` and `ptde.polish_seed_starts`:

- **The cap is per engine.** `seed_polish: auto`/`on` resolves to
  `polish.ENGINE_DEFAULT`: `DEFAULT_DE_POLISH_SWEEPS = 1000` DE sweeps PER
  ROUND (the L-BFGS engine's 400-iteration cap of the time was removed on
  2026-10-07; see the next section). An integer `seed_polish: N` is the
  per-round cap on either.
- **A rate stop inside a round.** A seed leaves its round when its best point
  gained less than `polish_tol_nats(D) = max(1, D/2)` nats over the last
  `ptde.POLISH_TOL_WINDOW = 400` sweeps, and the wrap-up line says "stopped
  on rate" or "stopped on cap". D/2 is the depth of a D-dim posterior's
  typical set below its maximum: a smaller gain is invisible to the sampler.
- **Rounds** (`polish.polish_rounds`, called by `run.py`). After round 1 the
  model is re-centered and re-whitened at the polished point
  (`measure_and_whiten`, the same probe run.py runs next), every seed is
  re-derived in the new coordinates, and a FRESH population polishes again.
  The loop ends when a whole round gains less than `polish_tol_nats(D)` on
  every seed, or at `POLISH_MAX_ROUNDS = 8`. With re-whitening on, round 2
  always runs: round 1 drew its proposals in PRELIMINARY units. With
  `measure_scales: false` later rounds are plain restarts. (The L-BFGS
  engine then ran exactly one round; since 2026-10-07 it runs these same
  rounds -- next section.) run.py still re-centers and probes once more
  after the last round, and persists that.

**Why a window is safe now when it was not before.** The best-lp history is
a staircase of exactly-flat plateaus, and no threshold separates "converged"
from "has not jumped yet" (the short-window table on
`ptde.POLISH_TOL_WINDOW`). Two things changed. First, a stop no longer ends
the polish: it ends a ROUND, and the next one restarts from the best point
with a fresh population in measured coordinates, so a stop on a flat step
costs a probe and a restart, not start quality. Second, the window outlasts
every flat run of a LIVE population. On the two DC2018_128 seeds run to
15000 sweeps (`examples/DC2018/dc128_polish_traj_seed{0,1}.csv`):

| | seed 0 | seed 1 |
|---|---|---|
| longest flat run, first 1000 sweeps | 168 | 228 |
| share of the 15000-sweep gain in the first 1000 | 80% (3910 nats) | 74% (5010) |
| flat runs after sweep 1000 | 647-3328 | 323-8222 |
| sweeps accepting nothing, first 250 / after 2000 | 21% / 80-85% | 14% / 85-90% |
| first W=400 stop, tol 1 / 13.5 / 50 nats | 1493 / 1493 / 1493 | 1989 / 1989 / 1989 |

So the long plateaus belong to a FROZEN population (the fixed 2.38/sqrt(2D)
step at T=1), the threshold does not move the stop (the window length does),
and a restart is what pays: 150-sweep restart legs reached the DC2018-226
plateau ~40x faster in wall clock than one long polish.

**Measured on the new code** (4 workers, the box shared with other agents;
`old` = one 400-sweep DE polish, the previous run.py; `new` = polish_rounds;
lp after the final re-center + probe, which both arms share):

| example (D, seeds) | old: polished lp, wall | new: polished lp, rounds, wall | new - old |
|---|---|---|---|
| DC2018_128 (18, 2; polish forced -- `auto` skips this 2-seed file) | 3374.8 / 3304.5, 19 s | 3414.8 / 3413.3, 3 rounds, 68 s | +40.0 / +108.9 |
| DC2018-226 (25, 1; peak-finder seed) | 43439.8, 326 s | 44180.3, 6 rounds, 4563 s | +740.5 |
| ob140939 (17, 4; L-BFGS) | bit-identical, every seed | one round (then; see next section) | 0 |

On DC2018-226 the rounds gained 21088, 134, 453, 76, 54 and 7.6 nats; rounds
3 and 4 ran to their 1000-sweep cap and the others stopped on rate. The
re-whitened rounds accept 6-20% of proposals where round 1 accepts 1-3%:
measured scales are what the fixed 2.38/sqrt(2D) step was sized for. The
price is the one the ruling accepted -- 14x the wall clock here.

**Round 2+ trust regions are rebuilt per round, not carried over.** Each
round's multi-seed trust region (half the distance to the nearest other
seed) comes from that round's own starts, so the per-round guarantee -- no
seed crosses the midpoint toward a neighbour -- is unchanged. Carrying round
1's region forward (centred on the original seeds, re-expressed in the
re-whitened coordinates) was tried and measured wrong: the re-whitening
rescales every axis by a different factor, a Euclidean ball is not invariant
under that, and on DC2018_128 the polished seeds sat OUTSIDE their carried
regions, so round 2 refused 6030 / 6795 Metropolis-accepted proposals --
every one. Cumulative drift is reported instead: after each later round
`polish._warn_if_seeds_converged` compares the seeds' separation with their
ORIGINAL separation, both in the current coordinates, and warns below 1/4.
Every round polishes every seed (a seed polished alone would get an infinite
radius).

**Progress line.** Each heartbeat now reports the proposals each seed
ACCEPTED since the previous line and an ETA from the CURRENT sweep rate
("eta<=4.5 min (73.4 sweeps/min) ... accepted since last line=[164/1837]"),
and the wrap-up line the run's acceptance. "Flat plateau, still accepting"
and "accepting nothing" (84-88% of sweeps on ob09020) used to look the same.

**The seed-provenance gate reads `overdisperse:`.** `resolve_polish_steps`
takes the params file's declaration (`System.overdisperse`) as a REQUIRED
argument: `auto` never polishes a set declared `overdisperse: false`
(posterior draws, what mkparam writes for K > 1), even when a component also
pushed seed hints, which used to switch the polish back on and collapse the
draws. Forcing it (`on`/an integer) is honored and warned about.

Tests: `tests/test_polish.py` (the "Review 2.4.14" block).

## The seed polish: one driver, two engines (2026-10-07)

JDE: "Can we have the same code path only differing in the optimizer call to
prevent this kind of drift?" The drift: 2.4.14 gave the DE polish rounds, a
rate stop, a raised cap and a progress line, and left L-BFGS as "one round,
as before" with a hard 400-iteration cap and no rate stop or timeout. On
`examples/ob140939` (L-BFGS, 17 raw coordinates, the four literature seeds)
every seed stopped on that cap, 2.4 / 2.6 / 4.5 / 6.7 nats below the
optimum an independent L-BFGS-B run reaches from the same start (13000-29000
iterations), so the whitening was measured at an unconverged point and the
sampler started biased.

**What is shared now** (`polish.py`). `polish_rounds` runs the same loop for
both engines -- polish, re-center + re-whiten, polish, until a round gains
less than `polish_tol_nats(D)` on every seed, at most `POLISH_MAX_ROUNDS` --
and every round's stopping rule is ONE object, `PolishMonitor`: a per-round
cap (`seed_polish: N`; default none for L-BFGS, 1000 sweeps for DE), the
rate stop (gain < `polish_tol_nats(D)` over the last `POLISH_TOL_WINDOW =
400` steps), and a wall-clock budget for the whole polish
(`sampler: polish_timeout:`, below). The monitor also owns the progress line
and the stop reasons, which appear in each round's per-seed line ("Seed
polish (L-BFGS|DE): seed k lp a -> b (dlp=..., N iterations|sweeps, <reason>)")
and in the wrap-up ("last round <reason>"):

| reason | who decides |
|---|---|
| `converged: \|grad\| < 0.0001 nats/unit` | the engine (L-BFGS-B's projected-gradient test) |
| `stopped on rate: gained < T nats over the last 400 <unit>` | the driver |
| `stopped on cap: ran all N <unit>` | the driver |
| `stopped on timeout: the polish's S s wall-clock budget ran out` | the driver |
| `stopped by the optimizer: <scipy message>` | the engine (an L-BFGS-B exit that is none of the above, e.g. a failed line search) |

**The interface.** An engine is handed the round's seeds and the monitor; it
calls `monitor.begin(s, lp0)`, advances seed `s`, reports every step's best
lp to `monitor.step(s, lp)` and stops that seed the moment it returns True,
and reports its own convergence with `monitor.finish(s, "converged", why)`.
`polish._Engine` names what else differs -- the step unit and the default
cap -- and nothing more. The L-BFGS engine is ONE scipy run per seed per
round, stopped through its per-iteration callback (StopIteration), so the
quasi-Newton curvature memory is kept for the whole round; chunked restarts
would have thrown it away at every chunk boundary. scipy's own `maxiter` /
`maxfun` are out of reach; the driver owns the cap. The DE engine
(`ptde.polish_seed_starts`) reports each completed sweep from its
`_end_of_sweep`, in both the synchronous and the asynchronous loop.
`tests/test_polish.py::test_both_real_engines_report_every_step_to_one_shared_monitor`
fails if either engine stops reporting -- e.g. a private L-BFGS loop with its
own `maxiter` comes back.

**The round boundary is checked, not assumed.** Adopting the polished
points, re-centering, re-whitening and re-deriving the seeds is a
reparameterization, so round r+1 must start every seed at the lp round r
reported. `polish._check_round_boundary` holds it to that: the only terms
allowed to move are the soft-bound barriers (`low_bound.*`/`up_bound.*`),
whose steepness the probe re-measures (`whitening.md`). Anything else moving
RAISES, naming the seed -- a parameter that did not round-trip through
`apply_polished_starts -> get_raw_starts` is a bookkeeping bug, and polishing
on from the wrong point would hide it. A barrier moving by more than
`polish_tol_nats(D)` is WARNED, naming the bound: the polished start lies
outside it, the preliminary barrier was soft enough for the polish to cross
it, and the measured one (one posterior sigma wide, ~440 nats per sigma of
violation) costs the next round its budget climbing back. The case that
motivated it: a 43-parameter binary-lens fit whose flux-format light
curve had a baseline flux ~3700 in its own units, against the f_source and
f_blend upper bounds of 1000 that defaults.yaml then carried (removed since,
review 1.6.18). Round 1 left seed 6 at lp +31109; every seed started round 2
291441 nats lower (seed 6 at -255695), all of it in those two barriers, and
nothing said so. The summary's `boundary_dlps` records each boundary's
per-seed lp change. Tests: `tests/test_polish_round_boundary.py`.

**Seeds k > 0 carry their logit coordinate across, not just the physical
value.** `apply_polished_starts` writes a polished seed k > 0 back into
`config_manager.seed_resolved` as physical values, and `get_raw_starts`
re-derives its raw start from them through `Parameter.raw_from_initval`.
Near a wall that inverse is not exact: it nudges q inward to `q_floor`
(right for a start the engine or a user supplied, which may sit ON a bound),
and recovering q = (v - lower)/span from the physical value loses digits. A
polished seed whose element the optimizer drove within `q_floor` of a bound
therefore came back several nats away, per element -- KMT-2019-BLG-0253's
seed 1 failed its round-4 boundary by +30 nats this way, with the red-clump
[Fe/H] on its bound. So `apply_polished_starts` also records each logit
element's lq (`Parameter.logits_from_raw`, unchanged by re-centering and
re-whitening), and `get_raw_starts` passes it to `raw_from_initval` as
`exact_logits`. It is used only while `seed_resolved` still holds the
physical value it was stored with; anything else rewrote a polished seed,
and that raises. Seed 0 never needed this: its raw start is written
directly into `raw_initval`.

**Why 400 steps for L-BFGS too.** Measured on ob140939's round 1 (preliminary
whitening, threshold 8.5 nats): windows of 10 / 25 / 50 / 100 iterations fire
13-110 iterations in, during the climb's slow first bend, 4.8-13 nats short
with up to ~3400 still to climb; 200 and 400 fire on the crawl along the
flat direction. A window cannot fire before step 401, so a model whose
gradient test converges sooner (kelt4: 240-294 iterations) never meets it.

**Why rounds help L-BFGS.** The crawl is a scaling problem: the preliminary
whitening leaves a flat, badly scaled direction. Re-whitening at round 1's
point measures it, and round 2 climbs it in measured units. ob140939, serial,
2026-10-07 (lp in each run's own final coordinates):

| seed | start lp | old: 1 round, cap 400 | new: 2 rounds | left on the table after the new polish (independent L-BFGS-B to convergence from its point) |
|---|---|---|---|---|
| 0 | -1549.5 | -1207.4 (2.4 short) | -1204.98 (342.1 + 2.4) | 0.000 nats |
| 1 | -1538.4 | -1200.5 (2.6 short) | -1197.83 (338.0 + 2.6) | 0.000 |
| 2 | -4677.9 | -1215.4 (4.5 short) | -1211.03 (3462.5 + 4.4) | 0.10 |
| 3 | -4535.5 | -1221.5 (6.7 short) | -1215.07 (3314.0 + 6.4) | 0.31 |

Round 1 stops on rate at 410-472 iterations, round 2 at 397-401 (seed 1 on
the gradient), and round 2's gains (2.4-6.4) are under 8.5 nats, so the loop
ends. Wall clock 9 s -> 16 s (the second round plus one extra probe).

**The DE path is bit-identical.** `examples/DC2018_128` (gradient-free, 2
seeds) through `polish_rounds(cores=1, rng=default_rng(0))` -- the
synchronous engine, deterministic -- gives the same three rounds (0.0 /
2237.48, 37.14 / 123.70, 1.69 / 0.77 nats), the same final lps
(3413.5968077 / 3415.9667505) and a byte-identical sha256 of the final raw
starts on origin/master and on this branch: the rate test, the cap and the
sweep order are unchanged, only where they are evaluated moved.

**Recorded starts that did not move.** The microlensing replay fixtures
(`tests/fixtures/mulens/*.json`) store the relaxation-engine start BEFORE
any polish, so they cannot move (`scripts/make_mulens_fixtures.py --check
--only ob140939 --only ob08092`: ok). `tests/test_integration_kelt4.py`'s
golden start is unchanged to every printed digit: that fixture runs with
`measure_scales: false`, round 1 is the same scipy run (the callback does
not change L-BFGS-B's iterates) and stops on the gradient at 237 iterations,
and round 2 -- a plain restart there -- converges at its first test (0
iterations). Its log parser now reads the build lp from the first round and
the polished lp from the last.

**`sampler: polish_timeout:`** (seconds; default
`polish.DEFAULT_POLISH_TIMEOUT_S` = 86400, `null` = no budget). The
wall-clock budget for the WHOLE polish, every round and seed. It STOPS the
polish, it is not an alarm: each running seed ends its round "stopped on
timeout" with its best point so far, no further round starts, and the
wrap-up says the start may still be below its basin optimum. Checked at
step boundaries (one L-BFGS iteration, one DE sweep), never mid-evaluation
-- that is `eval_timeout`'s job, a different knob. 24 h because the slowest
polish measured end to end (DC2018-226's six DE rounds, 4563 s on 4
workers, table above) is far inside it, and the ruling that made the rounds
automatic accepted CPU-days: a budget that cut a measured run short would
change the DE defaults' meaning. 0, a negative number, a bool or a string
raise. It is an ALL-METHOD key (the polish runs before every sampler). The
hot-mode polish in `outputs/ledger.py` runs one round through the same
driver without a budget.

Tests: `tests/test_polish.py`, the "ONE driver, two engines" block (every
stop reason, the round loop and the timeout on a scripted fake engine, both
real engines through one monitor, the spent budget on both).

## A slow sampler step alarms while it runs (2.4.14 e)

`examples/ob09020`'s 2000-sweep arm spent 98,756 s on ONE synchronous PTDE
step with no `eval_timeout` message, and nothing said so until it ended --
nor whether the time went inside the parallel logp batch (at ~10 s per
evaluation and 928 proposals it cannot all have). `ptde_sample` now brackets
every step with `_common.StepAlarm`: a watchdog thread that, once the open
step has run longer than `max(STEP_ALARM_MIN_S = 600 s, STEP_ALARM_FACTOR =
20 x the median completed step)`, logs a WARNING naming the step, the phase
it is in NOW ("build proposals", "eval (parallel logp batch)", "rest
(accept/swap, storage, adaptation, convergence check)") and the time spent in
each so far, repeating at 2x, 4x ... and closing with the full split when the
step ends. Diagnostic only: it reads clocks and logs. The pool is forked
before the thread starts; only a timeout's `recycle_pool` forks with it
running, which Python 3.12 flags with a DeprecationWarning and which is safe
here (the thread holds no lock across a log call; logging re-initializes its
locks at fork). ptde_async has no step to time -- its per-evaluation stall
is `eval_timeout`'s job. Tests: `tests/test_step_alarm.py`.

## A run that cannot finish tune says so early (`tune_forecast`, 2026-10)

`maxtime:` stops a PTDE run gracefully and keeps the draws it has -- but
tune-phase states are never stored, so a run that reaches maxtime DURING
TUNE saves nothing at all (`KeyboardInterrupt`, "no draws to save"). DC2018
event 208 did exactly that: ~22 s per step against ~3 s normally, maxtime
72000 s reached at step 3250 of 13000 (tune 5000), a 20-hour allocation
with no trace and no restart file. The measured rate after 250 steps
already projected ~79 h.

`_common.TuneForecast` is the fix, shared by both loops: after
`tune_forecast_after` steps of progress (default 250), and after every tune
step from then on, it projects the end of tune from the measured rate
(elapsed time on the maxtime clock over progress; that clock includes the
start-up evaluation, so it errs slow). If that end is past maxtime,
`sampler: {tune_forecast: ...}` decides:

- **`shorten` (the default)** cuts tune so the run ends at
  `TUNE_FORECAST_SAFETY` (0.9) x maxtime, splitting the steps that still
  fit in the configured tune:draws ratio, never below the progress already
  made. It logs `TUNE SHORTENED a -> b` as a WARNING, and the trace carries
  `posterior.attrs["tune_requested"/"tune_used"/"tune_shortened"]` with a
  second WARNING at the end of sampling. On 208's numbers: tune 5000 ->
  1132, about 1800 draws.
- `abort` raises `TuneWontFitError` at the forecast, naming the projection.
- `off` keeps the old behavior.

**Why shorten is the default.** Abort saves the rest of the allocation but
nothing else: the job still has to be resubmitted with a larger maxtime,
and nothing from the first 250 steps carries over. Shortening also ends in
a resubmission when the result is not good enough, but it ends with a
trace, a mode report and a restart file whose seeds are the run's own
draws -- the next run starts where this one got to rather than from the
original start. The cost is a short adaptation (fewer gamma/ladder windows
than configured); the WARNING and the trace stamp make that visible, and
the convergence summary judges the draws on their merits as for any run.
The safety margin is what keeps a modest later slowdown from pushing the
draw phase out again; a large one is caught because the check repeats
every tune step.

**A run that still reaches maxtime in tune saves nothing, deliberately.**
That now takes `tune_forecast: off`, a rate that collapses within the last
10% of the budget, or a run shorter than the warmup window. Tune-phase
states come from a kernel that is still adapting, so they are not draws of
the posterior and must not reach the tables; and the wrap-up needs draws
(convergence, modes, the restart file's seeds), so there is no partial
product to write.

Progress means different things in the two loops, and that is the only
asymmetry: the step count in `ptde`, the SLOWEST T=1 chain's iteration
count in `ptde_async` (tune ends for the run when it ends for that chain).
Async rebinds `tune` from `_maybe_stop`; every closure reads that one cell,
so the gamma freeze and the draw recording move together. Tests:
`tests/test_tune_forecast.py` (fake clocks; the parity test is parametrized
over both samplers).

## Chain starts

`store_hot_chains` (ptde_async only) takes `auto` / true / false / an integer
thinning factor; **an integer <= 0 means OFF**, the same as `false`, and not
the maximum retention `max(1, ...)` used to produce (1.4.2). An unrecognized
STRING still raises -- a misspelled opt-in is how a mode search silently stops
running.

**The start-dispersion probe runs ONCE per run, not once per rung.** With
`measure_scales: false` there are no whitening scales to hand PTDE, so
`_make_starts` probes the start itself (`whitening.probe_scales`, ~18 logp
calls per raw element; given the sampler's cores and `eval_timeout` since
2.6.45, so it pools exactly when the whitening probe would). `build_rung_populations` called it
once per rung and each call re-derived identical scales: the probe is a
deterministic function of (seed 0, logp_fn), with no RNG and no temperature.
It now probes on the first rung and shares the result (`probe_cache`), which
leaves every population bit-identical (`tests/test_start_dispersion.py`
pins both the call count and the populations). Measured on the ob09020
integration test, 58 raw elements at 0.37 s per logp: 6.6 minutes per
probe, two of them 800 s of that fixture's 992 s locally -- and an
eight-rung run with `measure_scales: false` paid it eight times. (The default,
measured whitening, hands PTDE its scales and never probed per rung.)

**The start build runs on the sampler's pool, and the rung report evaluates
nothing** (review 2.6.45). `prepare_ptde_run` forks the pool right after
`set_worker_globals` -- before the build, not after the prologue -- and hands
it to `build_rung_populations` in a `StartEvaluator`, which scores candidates
one per worker under `eval_timeout` (a timed-out candidate is -inf, redrawn
like a bound hit, and the pool is recycled). The sampler then takes the same
pool from `run.pool`. Before this, on OGLE-2013-BLG-0341 (124 chains x 8
rungs, ~225 s per three-lens logp) two serial main-process loops stood
between the polish and the first step: the build (one call per jittered
candidate plus retries, and the seeds again on every rung) and
`report_rung_dispersion`, which re-evaluated every chain of every rung --
992 calls, ~62 h -- for a log line. Both fits spent the rest of a 72 h wall
there. The report now reads the logps each start was accepted on
(`start_lps`), and the seeds' own logps are scored once per run
(`seed_lp_cache`), so the build costs the K seeds plus one call per jittered
candidate, and the main process makes no logp call at all when there is a
pool.

**The pooled build is bit-identical to the serial one.** The jitter loop
draws from `rng` one candidate at a time and the next draw depends on
whether the last was accepted, so a batch SPECULATES: either the following
chains' first tries (assuming each succeeds) or the current chain's next
retries (assuming each fails). The rng state is saved after every draw; at
the first outcome that breaks the speculation the rest of the batch is
discarded and the rng rewound to just after the last draw used. A batch is
at most one candidate per worker, so the waste is idle-worker time, not
wall time; with no pool the width is 1 and the loop IS the old serial loop,
draw for draw. `tests/test_ptde_init_logp_calls.py` counts the calls
(serial: seeds + jittered candidates, report 0; pooled, and end to end
through both samplers: 0 in the main process) and pins pooled == serial
with retries. PTDE's own first sweep ("initial evaluation", chains x rungs)
still re-scores the starts; it was already pooled and under `eval_timeout`.

`_make_starts` measures the population it built against the probe scales and
warns when the between-chain spread is under 1.0x of them
(`warn_if_starts_underdispersed`). Rhat's between-chain term only means
something if the chains start FURTHER apart than the posterior is wide, and
`convergence.good_chain_mask`, `converged_on_tail` and the min_ess/max_rhat
early stop all inherit that assumption -- so a restart seeded from a previous
run's posterior draws can stop a fit that never mixed. It is reported, never
corrected: a run past D = 500 is under-dispersed by construction, since the
scatter factor is `min(sqrt(500/D), 3)`.

Explicit `initvals` are consumed positionally, one per chain, and a
wrong-length list RAISES (it used to be a bare `assert`, which `python -O`
compiles out, leaving chains paired with the wrong starts).

**The params file DECLARES whether its seeds want dispersing; the sampler does
not guess** (`overdisperse:`, review 8.3.3). K seeds mean one of exactly two
things and nothing at run time can tell them apart: the user is seeding at K
MODES, each of which still wants scattering, or they are iterating from a file
whose seeds are ALREADY properly dispersed -- joint posterior draws off a
finished fit, spread across its covariance by construction. So the writer says
which. `mkparam` writes `overdisperse: false` for a multi-seed restart file (a
true statement about the seeds' ORIGIN, not a claim that the fit converged) and
`true` for its default single-seed one. An **absent** key means
`true` -- the safe direction for a hand-written file, since over-dispersing a
good seed set costs some burn-in while under-dispersing a bad one makes Rhat
read ~1.00 on chains that never mixed. It is a reserved NON-parameter key and
is stripped by `ConfigManager` before anything downstream sees it
(`src/exozippy/config.md`).

`false` means "use these seeds exactly as they are": every chain starts at its
round-robin seed with no jitter, and the `max_exact = n_chains // 2` budget
does not apply. Two guards come with it, both at sampler start:

- **One seed plus `false` RAISES.** Every chain would start at the identical
  point, so every DE difference vector is exactly zero and the population can
  never move apart.
- **Few unique seeds WARN, in two tiers.** Below `2 * n_params` (the default
  chain count, and ter Braak's mixing recommendation, so the tier has headroom)
  it is a mixing complaint. Below `de_span_floor(n_params) = n_params + 2` it
  stops being one: a DE proposal for member i draws its difference vector from
  the OTHER members, so n-1 members span at most n-2 directions and it takes
  `n >= n_params + 2` to span parameter space at all. Below that the population
  sits in a proper subspace whose only escape is `DE_JITTER = 1e-4`, and
  off-hull diffusion goes as `jitter*sqrt(steps)`, so covering ONE whitened
  sigma takes ~1e8 accepted steps -- ergodic in principle, hopeless in
  practice. The escalated message says so. `de_span_floor` is the ONE owner of
  that number, shared with `warn_if_population_degenerate`, which asks the same
  question of the CHAIN count.

**The threshold check is here and not in `mkparam`**, and that is structural:
`n_params` belongs to the NEXT fit's model, which may differ from the one that
produced the seeds (added data, a changed parameterization), so the writer
cannot evaluate it. What the writer CAN do is record what it measured, and
`mkparam`'s header comment carries the min bulk-ESS and max split-Rhat of the
fit its seeds came from. Those are a RECORD and deliberately **not** a gate.
A plain "did it converge?" boolean would be the wrong gate because nobody
reruns a well-mixed fit: the population of fits `mkparam` processes is selected
for being unsatisfactory, so the flag would read False almost always and
`overdisperse: false` would be dead code. The two also gate different failures.
CONVERGENCE (max Rhat) asks whether the seeds come from the right distribution
at all; MIXING (min ESS) asks how many EFFECTIVELY INDEPENDENT seeds there are
-- K seeds off a chain with bulk-ESS `n_eff` are ~`n_eff` independent points,
so the affine-hull argument above really applies with `n_eff` and not with K,
and forty seeds off an ESS-5 chain span at most a 4-dimensional hull. And
seeds drawn from an unconverged or mode-stuck posterior are properly dispersed
with respect to what was SAMPLED while being badly under-dispersed with respect
to the TRUE posterior; no local test on the seed list can detect that, which is
exactly why the numbers are printed for a human. `warn_if_starts_underdispersed`
still runs on an `overdisperse: false` population and will usually fire: that is
correct, since Rhat is compromised either way, and it is measurement rather than
contradiction. Tests: `tests/test_overdisperse_declaration.py`.

## The early stop also requires a stationary ensemble mean (1.4.4)

`min_ess` / `max_rhat` stop a PTDE run early (both loops, through
`_common._check_convergence` -> `convergence.converged_on_tail`), and with
both unset nothing below runs: the schedule is not even built. Rhat and ESS
alone were not enough to stop on. Rhat compares the chains WITH EACH OTHER,
and a differential-evolution population is not a set of independent chains:
every proposal is built from the other members, so the population moves
along a curved ridge as one body and the between-chain variance stays ~0
the whole way. Measured on ob140939 (sync ptde, 24 rungs, 34 chains): the
stop fired at 3995 of 50000 draws with max Rhat 1.009 and the burn-in at
65% while the median lens distance was still climbing 2426 -> 2840 pc
between the halves of the tail, and no T=1 draw had beaten the polished
start. The full-length runs put the lens at 4.5-4.7 kpc (absolute-pm
prior) and 3.3-3.6 kpc (the frame-correct one); the early-stopped run
reported 2.8 kpc and 0.25 Msun with every convergence line green.

**The test (`convergence.ensemble_drift`).** For lp and every sampled
element, take the chain average `m_t = mean_c x[c, t]` over the good chains
and the same last-half tail Rhat reads, block-average it to at most 2000
points, fit a straight line, and divide the slope by its Monte Carlo error:
the OLS error with the residual variance inflated by the residuals'
integrated autocorrelation time (Geyer, `outputs.autocorr.iact`). An element
is FLAGGED when its p-value is under `DRIFT_FAMILY_ALPHA / K` (1%,
Bonferroni over the K elements) AND its fitted change across the tail is
over `DRIFT_MIN_SD` (0.1) of its pooled posterior sd. It is UNRESOLVED when
the detrended ensemble mean holds fewer than `_DRIFT_MIN_NEFF` (20)
effectively independent points. The stop needs nothing flagged and nothing
unresolved, on top of the Rhat/ESS thresholds.

Why each piece, so none is "simplified" back out:

- **The ensemble mean, not the chains.** The whole population is ONE Markov
  chain (the same argument as the mode weights, `outputs/outputs.md`,
  "Mode-weight errors: the population, not the chains"). On the ob140939
  traces each chain decorrelates in 5-10 draws while the ensemble mean's
  IACT is 300-4000 draws, so per-chain ESS overstates the population's by
  1-2 orders of magnitude, and a shared drift moves every chain mean
  together.
- **A regression on the detrended series, not two window means.** Comparing
  the means of the last two quarters against the windows' own spread or
  IACT is circular: on a series that is still moving, the move inflates both,
  and a steady ramp scores ~2-3 sigma however large it is. (The lp
  `check_equilibration` at wrap-up dodges the same trap with lag-1
  differences.) Comparing against the spread of the DRAWS instead ignores
  the autocorrelation and false-alarms on every DE run.
- **Every element, in raw coordinates.** z is dimensionless, so no whitening
  is needed to compare elements, and picking "the leading physical
  parameters" would need component knowledge the sampler must not have.
  Bonferroni is conservative for correlated elements (a ridge moves
  several at once), which errs toward stopping; the z threshold grows only
  like sqrt(2 ln K).
- **Two small-sample corrections and a resolution floor.** On a window a few
  tens of IACTs long, Geyer's truncation underestimates the IACT (at a true
  n/tau = 5 it reports n/tau ~ 12) and detrending removes low-frequency
  power, so z**2 averages `1 + 12 / (n_eff - 7.5)` instead of 1 (fitted on
  stationary AR(1), n/tau = 5..100); z is divided by its square root, and
  the reference is a Student t with `n_eff - 2` degrees of freedom. Below
  `n_eff` = 20 no correction is trustworthy, so the element is unresolved,
  which also catches a CURVED drift (its curvature stays in the residuals
  and inflates their IACT, hiding the slope).
- **The 0.1 sd floor.** Without it the test's power grows without bound with
  the run length, and a long run would be held for a statistically real but
  immaterial wander.

**Calibration** (`tests/test_ensemble_drift.py` pins the shapes):

Per-element false-alarm rate on stationary AR(1) at a nominal 1%, 1000
series per row, by window length in units of the true IACT. "Admitted" is
the rate among series with `n_eff >= 20`; the rest are unresolved, which
holds the run rather than passing it:

| n / tau | normal reference, no correction | corrected + t, admitted | unresolved |
|---|---|---|---|
| 5 | 14% | 17-22% | 88-89% |
| 10 | 8% | 6-7% | 62-68% |
| 20 | 4% | 1.6-2.0% | 15-18% |
| 50 | 1.7-2.0% | 1.3-1.5% | 0 |
| 100 | 1.1-1.4% | 1.1-1.3% | 0 |
| 300 | 1.3-1.7% | 0.6-1.1% | 0 |

A two-timescale series (half its variance at tau, half at tau/50) gives the
same picture: 1.4-2.6% admitted at n/tau >= 20, 1.0-1.6% at >= 50.

Whole check (34 chains, 17 elements + lp), family-wise at a nominal 1%:
2.5% (5/200 seeds) for a DE-like population whose ensemble mean has an
IACT of 200 and a window of 8000 draws, 3.0% (6/200) for independent chains
with IACT 100 over the same window, 1% (1/100) for the DE-like one over
30000, 0/400 for the independent one over 20000 (where the 0.1 sd floor
binds). A false alarm costs one check interval, ~11% more draws.

Run through the live check schedule with `min_ess: 1000, max_rhat: 1.01`
(20 seeds each): independent chains stop at the SAME check as before
(median 26616 draws, ratio 1.00 on every seed); the DE-like population stops
at a median of 8816 draws against 7934 before (median ratio 1.06, worst
1.69), every seed stopping. A population translating at constant speed
(24 chains, 6 elements) at 1 posterior sd per 12000 draws -- which the old
rule stopped at 4439-6089 draws -- is never stopped by 12000, |z| ~ 15; at
1 sd per 16000 it is held in 2 of 3 seeds, and at 1 sd per 24000 or slower
it stops with 0.13-0.18 sd of drift across the tail, |z| ~ 2-3. That is the
detection floor: a drift below the population's own Monte Carlo noise at
that run length cannot be told from wander by one run.

**Replays of the two ob140939 traces still on disk** (34 chains; the
20261006 traces of the measurement above were not kept):

- `ptde_async`, the absolute-pm prior (2026-09-15, early stop off): the
  median lens distance climbs 2452 -> 4287 pc over the 50000 draws and lp
  rises 6 nats. Rhat never reached 1.01 there, so the old rule never stopped
  it either; the drift test holds it at every check, flagging it at every
  check from 2123 draws on but one (unresolved there), the
  lens distance at up to z = +14 and 0.4-0.9 sd per tail.
- `ptde` sync, the frame-correct prior (2026-10-24, early stop off): the old
  rule would have stopped at 2621 draws. The new one never stops within the
  50000: every check flags 1-10 elements at 0.1-0.5 sd per tail, z 4-13, or
  finds several unresolved (n_eff 9-11). The movers are `source.u_0` -- the
  u0 > 0 occupancy wanders 0.24 -> 0.15 across the run -- and `q_source`,
  whose ensemble mean has an IACT of ~4000 draws. That is the population
  wander outputs.md describes for the mode weights (their quoted error rose
  0.003 -> 0.020 once it was counted), so holding the run is the honest
  answer: it had not sampled enough population correlation times to quote a
  converged weight.

And one live run of a shipped example, `examples/kelt4/kelt4_rvonly.yaml`
switched to `method: ptde` (30 chains, 8 rungs, tune 2000, seed 144,
2026-10-29, cut at 10364 draws by the time budget): the old rule would have
stopped at the 10312-draw check (max Rhat 1.008, min ESS 3639); the new one
held every check from 6765 draws on, always on `planet.radius_raw` (z -4.4
to -8.4, 0.2-0.4 sd per tail, n_eff 52-116). In an RV-only fit the planet
radius is pure prior (uniform in R_P/R_*), and its population mean was
still sliding down that prior. How much later it would have stopped was not
measured.

**Where it is reported.** Every live check logs it after Rhat/ESS
(`PTDE convergence @ N draws: max_rhat=... min_ess=...  ensemble ...`), with
the worst element, its z, p, change in posterior sd and n_eff. At wrap-up
`convergence.analyze_idata` runs the same test on the retained draws'
SAMPLED coordinates (`*_raw`: finite on every accepted draw, where a derived
value may be NaN on a draw the mode pass has yet to label) for every
sampler, sets `converged` False when it fails, and `log_convergence` prints
`ENSEMBLE MEAN NOT STATIONARY` as a WARNING; `<prefix>_summary.txt` carries
the same line in its header, and the modeling draft a sentence saying the
test was made and whether it passed.

**Rope, not gates.** The test changes only WHEN the early stop fires. It
never kills a run or discards draws; a run it holds simply continues to its
`draws` budget or `maxtime`, and the wrap-up reports the drift. Per sampler:
`ptde`, `ptde_async` and checkpointed `numpyro` are the callers of
`converged_on_tail` (the early stop; numpyro runs it after every chunk of
`checkpoint_every` draws, `samplers/nuts_checkpoint.py`, and not at all
with `checkpoint_every: 0`); `nuts`/`blackjax`/`nutpie`, `demc`/`demcz` and
`nested` have no early stop, so only the wrap-up report applies to them
(for independent chains the ensemble mean is just a less noisy view of each
chain's own trend, and the test is valid there too). Tests:
`tests/test_ensemble_drift.py`, `tests/test_convergence.py`.
