"""Nested sampling on the full EXOZIPPy model (sampler config `method: nested`).

Why this exists, measured on DC2018 event 128 (27 sampled elements, binary
microlensing, no usable gradients): blind nested sampling on the 7-parameter
profile likelihood found the full solution -- including the s <-> 1/s
geometry -- from generic priors at ~43 core-hours, where the PTDE run that
was seeded AT the solution cost ~1,100 core-hours and delivered mode weights
its own report flagged as initialization artifacts (PT round-trip transport
collapses for Lambda >~ 5; see samplers.md).  Nested
sampling needs no temperature transport: it sweeps one live-point population
from the prior to the posterior, discovers basins as clusters on the way,
weights them by MASS (volume included, not peak height), and its dead points
are a native record of explored-and-rejected structure.

THE BRIDGE.  A nested sampler wants a unit-cube prior transform and a
likelihood.  Every sampled element of an EXOZIPPy build is logit-bounded
("every sampled parameter must have lower and upper"), i.e.

    physical = lower + span * sigmoid(c + s * raw)

so uniform-in-physical is exactly q = u, and raw(u) = (logit(u) - c) / s.
The constants are recovered NUMERICALLY per element from the model's own
compiled raw -> physical graph -- probed out to where it saturates, one
element at a time -- never from Parameter internals, and the recovered
transform is verified by round-trip at random u before any sampling.  An
element that is not pure static-bounds logit (e.g. a dynamic linked bound,
whose interval is another parameter's value) fails that verification and
raises with the element named: such configs cannot use `method: nested` yet.

The sampler runs in u-space: prior = the unit cube, and the "likelihood" is
the u-space density of the FULL posterior kernel,

    log L_u(u) = model.logp(raw(u)) + sum_k [ -log|s_k| - log(u_k(1-u_k)) ]

(the |d raw / d u| Jacobian; the span factors are constants).  The
per-element uniform priors are the instrumental prior; everything else the
model states -- Gaussian priors, galactic-model potentials, the volume
prior, robust likelihoods -- rides along inside L_u.  That decomposition is
exact over the bounded support, so relative mode masses are the model's own,
and so is logZ once ``System.evidence_log_norm`` -- the constant the model's
unnormalized prior terms leave out, which moves with the whitening scale -- is
added to it.

BACKENDS.  `nested_backend: dynesty` (default) or `ultranest`.  dynesty uses
its own worker pool (the compiled logp is installed in module globals BEFORE
the fork, the same copy-on-write trick _common.set_worker_globals documents).
ultranest is driven in vectorized mode, with the batch fanned across the
same pool.  MultiNest is deliberately not wired: it needs a Fortran build
and offers nothing these two do not.
"""

import logging
import multiprocessing as mp
import time

import numpy as np

from . import _common

logger = logging.getLogger(__name__)

# Worker-inherited state (copy-on-write through fork; see
# _common.set_worker_globals for the pattern and why it must be set BEFORE
# the pool is created).
_NB = {}


class NestedBridgeError(RuntimeError):
    """The model has an element the unit-cube bridge cannot represent."""


class UnitCubeBridge:
    """Numeric unit-cube <-> raw bridge for an EXOZIPPy-built model."""

    def __init__(self, model, sampled_masks=None):
        (
            self._raw_to_phys,
            self.raw_to_phys_batched,
            self.raw_names,
            self.out_names,
        ) = _common.compile_conversions(model)
        ip = model.initial_point()
        self.ip_shapes = {v: np.asarray(ip[v]).shape for v in self.raw_names}
        self.sizes = [int(np.asarray(ip[v]).size) for v in self.raw_names]
        self.ndim = int(sum(self.sizes))
        self.flat_names = []
        for v, n in zip(self.raw_names, self.sizes):
            self.flat_names += [f"{v}[{j}]" for j in range(n)]

        def phys_dict(raw_flat):
            args, ofs = [], 0
            for v, n in zip(self.raw_names, self.sizes):
                args.append(
                    np.asarray(raw_flat[ofs : ofs + n], dtype=float).reshape(
                        self.ip_shapes[v]
                    )
                )
                ofs += n
            outs = self._raw_to_phys(*args)
            return dict(zip(self.out_names, outs))

        # RAW -> PHYSICAL ELEMENT MAP, probed numerically.  A raw vector
        # holds only the SAMPLED elements of its parameter; the physical
        # vector holds ALL elements (pinned, derived, inactive included), so
        # flat raw index k is NOT physical flat index k.  The first version
        # assumed it was and read back pinned Source-star constants for the
        # Lens's kinematics ("non-positive span" on star.pm_ra).  Instead:
        # kick each raw element by +3 and find which element of its base
        # physical vector moved.  A kick that moves NO element, or more than
        # one (a same-parameter ordering link), is a model this bridge
        # cannot represent -- refuse it by name.
        z0 = np.zeros(self.ndim)
        P0 = phys_dict(z0)
        self._col_map = []
        ofs = 0
        for v, n in zip(self.raw_names, self.sizes):
            base = v[:-4] if v.endswith("_raw") else v
            if base not in P0:
                base = v
            ref = np.asarray(P0[base], dtype=float).ravel()
            for j in range(n):
                e = z0.copy()
                e[ofs + j] = 3.0
                moved = np.abs(
                    np.asarray(phys_dict(e)[base], dtype=float).ravel() - ref
                )
                hits = np.where(moved > 1e-9 * np.maximum(np.abs(ref), 1.0))[0]
                if hits.size > 1 and sampled_masks and base in sampled_masks:
                    # Same-parameter derived elements (the surgical swaps:
                    # pm[lens] = pm[source] + mu_rel) legitimately co-move
                    # with the sampled element that drives them.  The raw
                    # coordinate CONTROLS its sampled element; the derived
                    # movers are reconstructed by the physical graph either
                    # way, so the map keeps the sampled one.  Role masks
                    # come from the caller (nested_sample has the System);
                    # a hand-built model without them keeps the strict
                    # exactly-one contract below.
                    mask = np.asarray(sampled_masks[base], dtype=bool).ravel()
                    sampled_hits = hits[mask[hits]]
                    if sampled_hits.size == 1:
                        hits = sampled_hits
                if hits.size != 1:
                    raise NestedBridgeError(
                        f"raw element {v}[{j}] moves {hits.size} elements "
                        f"of '{base}' (need exactly 1); this parameter has "
                        "linked or coupled elements the unit-cube bridge "
                        "cannot represent"
                    )
                self._col_map.append((base, int(hits[0])))
            ofs += n

        def phys_at(raw_flat):
            d = phys_dict(raw_flat)
            return np.array(
                [
                    float(np.asarray(d[b], dtype=float).ravel()[i])
                    for b, i in self._col_map
                ]
            )

        self._phys_at = phys_at
        z = np.zeros(self.ndim)
        p0 = phys_at(z)

        # ELEMENT CLASSIFICATION, probed numerically.  Not every sampled
        # element need be logit-bounded: one with an open bound carries a
        # raw N(0,1) prior and a physical transform that never saturates.
        # The discriminator is SATURATION, and it has to be looked for at
        # the element's OWN scale: the logit scale s is the whitening's (the
        # posterior width over the support, 1e-2 to 1e-6), so sigmoid(c + s
        # raw) is frozen only at |raw| ~ 40/s.  A fixed raw = +/-40 passed
        # every whitened element off as Normal-prior and so confined the
        # search to +/-7 raw units -- 7 posterior widths -- of the start.
        # A Normal-prior element needs NO recovered constants: its prior IS
        # the raw N(0,1), so raw = Phi^-1(u) whatever the transform is.
        self.is_logit = np.zeros(self.ndim, dtype=bool)
        lower = np.full(self.ndim, np.nan)
        upper = np.full(self.ndim, np.nan)
        c = np.zeros(self.ndim)
        s_arr = np.ones(self.ndim)

        def phys_1d(k, r):
            e = z.copy()
            e[k] = r
            return phys_at(e)[k]

        for k in range(self.ndim):
            r_sat = self._saturation_raw(lambda r, k=k: phys_1d(k, r))
            if r_sat is None:
                if phys_1d(k, -40.0) == phys_1d(k, 40.0):
                    raise NestedBridgeError(
                        f"transform is flat over raw +/-40 on "
                        f"{self.flat_names[k]}"
                    )
                continue
            self.is_logit[k] = True
            ends = (phys_1d(k, -r_sat), phys_1d(k, r_sat))
            lower[k], upper[k] = min(ends), max(ends)

            def logit_q(r, k=k):
                q = (phys_1d(k, r) - lower[k]) / (upper[k] - lower[k])
                q = np.clip(q, 1e-12, 1 - 1e-12)
                return np.log(q / (1 - q))

            # Two points on the transform give c and s.  First from the
            # start, then from q ~ 1/4 and 3/4, where the round-off of a
            # start near its bound (or of a small step) does not reach them.
            r_a, r_b = 0.0, 0.02 * r_sat
            for _ in range(2):
                l_a, l_b = logit_q(r_a), logit_q(r_b)
                s_k = (l_b - l_a) / (r_b - r_a)
                if not np.isfinite(s_k) or s_k == 0:
                    raise NestedBridgeError(
                        f"degenerate logit scale on {self.flat_names[k]}"
                    )
                c_k = l_a - s_k * r_a
                r_a = (-np.log(3.0) - c_k) / s_k
                r_b = (np.log(3.0) - c_k) / s_k
            c[k], s_arr[k] = c_k, s_k
        span = upper - lower
        self.lower, self.span, self.c, self.s = lower, span, c, s_arr
        n_logit = int(self.is_logit.sum())
        logger.debug(
            f"UnitCubeBridge: {n_logit} logit-bounded and "
            f"{self.ndim - n_logit} raw-Normal-prior element(s)"
        )

    @staticmethod
    def _saturation_raw(phys, start=40.0, doublings=40):
        """The raw value beyond which ``phys`` is frozen on both sides, or
        None when it never is (a transform with no upper or lower end)."""
        r = start
        lo, hi = phys(-r), phys(r)
        for _ in range(doublings):
            lo2, hi2 = phys(-2.0 * r), phys(2.0 * r)
            if not (np.isfinite(lo2) and np.isfinite(hi2)):
                return None
            inner = abs(hi - lo)
            if inner > 0 and abs(hi2 - hi) + abs(lo2 - lo) < 1e-9 * inner:
                return r
            r, lo, hi = 2.0 * r, lo2, hi2
        return None

    def raw_from_u(self, u):
        from scipy.special import ndtri

        u = np.clip(np.asarray(u, dtype=float), 1e-12, 1 - 1e-12)
        raw = ndtri(u)  # Normal-prior elements: raw = Phi^-1(u), exact
        m = self.is_logit
        raw[m] = (np.log(u[m] / (1 - u[m])) - self.c[m]) / self.s[m]
        return raw

    def point_from_raw(self, raw):
        point, ofs = {}, 0
        for v, n in zip(self.raw_names, self.sizes):
            point[v] = raw[ofs : ofs + n].reshape(self.ip_shapes[v])
            ofs += n
        return point

    def log_jac(self, u):
        """log |d raw / d u| at u, per element class.

        Logit: 1 / (s * u(1-u)).  Normal-prior: 1 / phi(Phi^-1(u)) =
        raw^2/2 + log sqrt(2 pi) -- exactly what cancels the raw N(0,1)
        prior inside model.logp, leaving that element's likelihood share.
        """
        u = np.clip(np.asarray(u, dtype=float), 1e-12, 1 - 1e-12)
        raw = self.raw_from_u(u)
        out = 0.5 * raw**2 + 0.5 * np.log(2 * np.pi)
        m = self.is_logit
        out[m] = -np.log(np.abs(self.s[m])) - (np.log(u[m]) + np.log1p(-u[m]))
        return float(np.sum(out))

    def verify(self, n=5, seed=1, rtol=1e-6):
        """Round-trip the LOGIT elements at random u; raise on mismatch.

        Normal-prior elements are exact by construction (raw = Phi^-1(u)
        uses no recovered constants), so only the logit elements' (c, s,
        lower, span) recovery is checkable -- and only there can a coupled
        or non-static support hide.
        """
        if not np.any(self.is_logit):
            return
        rng = np.random.default_rng(seed)
        m = self.is_logit
        for _ in range(n):
            u = rng.uniform(0.02, 0.98, self.ndim)
            got = self._phys_at(self.raw_from_u(u))[m]
            want = (self.lower + self.span * u)[m]
            # Relative to the support: a value near zero has no scale.
            rel = np.abs(got - want) / self.span[m]
            if np.max(rel) > rtol:
                k = np.where(m)[0][int(np.argmax(rel))]
                raise NestedBridgeError(
                    f"transform round-trip failed (rel err "
                    f"{np.max(rel):.2e}, worst element "
                    f"{self.flat_names[k]}); an element's support is not "
                    "static, so `method: nested` cannot sample this model "
                    "yet"
                )


def _identity_transform(u):
    return np.asarray(u, dtype=float)


# The log-likelihood both backends are handed for a point with ZERO
# posterior density.  Finite, not -inf, because the backends require it:
# ultranest ASSERTS `np.isfinite(logl).all()` on every batch (its
# integrator, "returned non-finite number") and would abort the run on the
# first prior-wall hit, and dynesty's own "no likelihood" sentinel is this
# same value (dynesty.utils._LOWL_VAL, substituted for non-finite live-point
# logl).  So both backends read -1e300 as zero density.  It is the encoding of -inf and of NOTHING else: a NaN or an exception is a model
# bug and is reported and counted below before it is floored (review
# 2.4.22).
_LOGL_FLOOR = -1e300

# Index into the shared _NB["counts"] array (see _new_counts).
_N_NAN = 0
_N_EXC = 1


def _new_counts():
    """Shared counters for the likelihood's failures, created in the parent
    BEFORE the pool forks so every worker increments the same memory --
    the parent then reads the totals for the trace attrs.  A worker's log
    says only its FIRST failure; these say how many there were."""
    # A FORK-context array, matching the fork pool that shares it.
    return mp.get_context("fork").Array("q", 2)


def _bump(idx):
    counts = _NB["counts"]
    with counts.get_lock():
        counts[idx] += 1


def _loglike_u(u):
    """u-space posterior kernel density (module-level: pool workers call it
    with the bridge + compiled logp inherited through fork).

    -inf (a hard bound) -> _LOGL_FLOOR, silently: that IS zero density.  An
    exception or a NaN is a model bug: it is logged at ERROR once per worker
    (exceptions once per type, through the same helper the PT samplers use),
    counted in the shared counters, and only then floored -- NS is shelved,
    so a multi-day run is not killed for it, but it can no longer exclude a
    region from the posterior AND from logZ and the mode masses with nothing
    in the log (review 2.4.22).  +inf is not a density at all and raises.
    """
    bridge = _NB["bridge"]
    logp_fn = _NB["logp_fn"]
    raw = bridge.raw_from_u(u)
    point = bridge.point_from_raw(raw)
    try:
        lp = float(logp_fn(point))
    except Exception as exc:
        _common._report_logp_exception(exc, point)
        _bump(_N_EXC)
        return _LOGL_FLOOR
    if np.isnan(lp):
        _common._report_logp_nan(point)
        _bump(_N_NAN)
        return _LOGL_FLOOR
    if lp == np.inf:
        raise FloatingPointError(
            f"nested: the model's logp is +inf at raw point "
            f"{_common.format_raw_proposal(point)} -- not a density; the "
            "evidence integral is meaningless past this point"
        )
    if lp == -np.inf:
        return _LOGL_FLOOR
    return lp + bridge.log_jac(u)


def _loglike_u_batch(U):
    pool = _NB.get("pool")
    rows = list(np.asarray(U, dtype=float))
    if pool is None:
        return np.array([_loglike_u(r) for r in rows])
    return np.array(pool.map(_loglike_u, rows))


def _transform_batch(U):
    return np.asarray(U, dtype=float)


def _resolve_nested_cores(cores):
    """Worker count for the nested backends' likelihood pool.

    ``default_cores()``, not a third hand-written 0.75: this copy had dropped
    the ``phys - 1`` arm, so an unconfigured nested run took every core the
    OS and the user's shell were meant to keep one of (review 6.11.3).

    ``cores <= 0`` takes that same automatic grant (review 2.4.8).  This
    branch already did the right thing for 0, but only because 0 is FALSY in
    ``cores or default_cores()`` -- right by accident, and wrong for a
    negative value, which sailed straight through into a negative pool size.
    It is spelled out, and lifted out of the middle of ``nested_sample``, so
    the next reader does not have to know that and the rule can be tested
    beside its two siblings without building a model.
    """
    phys_cores = mp.cpu_count()
    if cores is None or cores <= 0:
        grant = _common.default_cores()
    else:
        grant = int(cores)
    return max(1, min(grant, phys_cores))


def _seed_ultranest(seed):
    """Make the ultranest backend honor the run's seed (review 2.4.7).

    ultranest exposes NO seed: neither ``ReactiveNestedSampler`` nor
    ``popstepsampler.PopulationSliceSampler`` takes an ``rstate`` or ``seed``
    argument the way ``dynesty.NestedSampler`` does (checked against the
    installed 4.5.0), and both draw from numpy's LEGACY GLOBAL state --
    ``np.random.randint`` for the live point each walker starts from,
    ``np.random.uniform`` for the slice positions.  So seeding that global
    state IS ultranest's mechanism, and it is the one ultranest itself uses:
    ``ultranest.solvecompat.solve`` calls ``np.random.seed(seed)``.  Until
    this existed, ``sampler: seed:`` reached the dynesty branch and nothing
    else, while run.py's startup line promised the user a reproducible rerun.

    **This perturbs process-global numpy state**, and that is said out loud
    rather than buried: it is acceptable HERE and would not be elsewhere.
    ``nested_sample`` owns the process at this point -- run.py dispatches to
    exactly one sampler, the worker pool is already forked and its children
    only evaluate a deterministic logp, and every draw EXOZIPPy makes for
    itself goes through an explicit ``np.random.default_rng``, never the
    global generator.  If a later ultranest grows a real seed argument,
    prefer it and delete this.

    ``seed=None`` (no seed anywhere in the run) is left alone, so an unseeded
    run stays unseeded rather than being pinned to some arbitrary constant.
    """
    if seed is None:
        return
    # np.random.seed's legacy domain is [0, 2**32); the run's seed is drawn
    # well inside it, but a user may write anything in `sampler: seed:`.
    np.random.seed(int(seed) % (2**32))


def nested_sample(
    model,
    system,
    backend="dynesty",
    nlive=500,
    dlogz=0.5,
    walks=None,
    sample=None,
    bound=None,
    cores=None,
    seed=None,
    maxiter=None,
    n_pseudo_chains=4,
    checkpoint_dir=None,
):
    """Run nested sampling and return an arviz.InferenceData.

    The posterior group holds EQUAL-WEIGHT resampled draws converted to
    physical space through the same machinery the PT samplers use, arranged
    as `n_pseudo_chains` pseudo-chains so every downstream consumer (mode
    report, tables, plots, trace persistence) works unchanged.  The full
    WEIGHTED run -- u-space samples, log-likelihoods, log-weights -- is
    attached as an extra `nested` group, because the equal-weight resample
    is lossy exactly where nested sampling is strongest: dead points in
    rejected basins carry the explored-and-rejected record and the mass
    integrals.  posterior attrs carry logz/logzerr/ncall/backend.

    `system` is the System the model was built from; its
    ``evidence_log_norm()`` is added to logZ, so the reported logZ is the
    NORMALIZED log evidence, as ``estimate_mode_evidences(log_norm=...)``
    reports it.  ``None`` is for a plain PyMC model built from proper
    distributions, whose logp is normalized already (the same contract as
    ``log_norm=None`` there): nothing is added, and the posterior attr
    ``nested_log_norm`` is NaN so a caller can tell.
    """
    t0 = time.time()
    sampled_masks = None
    if system is not None:
        # Per-parameter sampled-element masks, so the raw->physical probe
        # can disambiguate same-parameter derived elements (see _col_map).
        sampled_masks = {}
        for comp in system.active_components.values():
            for pname in comp.manifest or {}:
                param = getattr(comp, pname, None)
                if param is None or not hasattr(param, "element_is_sampled"):
                    continue
                n = param._n_elements()
                sampled_masks[f"{comp.prefix}.{pname}"] = np.array(
                    [bool(param.element_is_sampled(i)) for i in range(n)]
                )
    bridge = UnitCubeBridge(model, sampled_masks=sampled_masks)
    bridge.verify()
    logp_fn = model.compile_logp()
    # Fresh counters and a fresh "already reported" state BEFORE the fork,
    # so the workers inherit both (see _new_counts / reset_logp_reports).
    _common.reset_logp_reports()
    _NB.update(bridge=bridge, logp_fn=logp_fn, pool=None, counts=_new_counts())

    actual = _resolve_nested_cores(cores)
    # Through _common.create_pool, i.e. an explicit FORK context, never
    # mp.Pool's platform default (review 2.6.42).  The workers read the
    # bridge, the compiled logp and the shared counters from _NB, which
    # only a fork child inherits: under spawn (macOS) or forkserver (Linux
    # from Python 3.14) _NB is empty in every worker and each likelihood
    # call dies on _NB["bridge"].  `actual` is already the resolved grant,
    # so it is passed as both the request and the proposal cap.
    pool, actual = _common.create_pool(actual, actual, "nested", logger)
    _NB["pool"] = pool
    logger.info(
        f"nested[{backend}]: ndim={bridge.ndim} nlive={nlive} "
        f"dlogz={dlogz} cores={actual}"
    )

    try:
        if backend == "dynesty":
            import dynesty

            # SAMPLING MODE IS DIMENSION-DEPENDENT and this used to be
            # hardcoded to "rwalk".  dynesty recommends rwalk only for
            # 10 <= ndim <= 20 and slice sampling above that, so on DC2018's
            # d=27 observable arm the hardcoded choice was outside its own
            # regime -- and it showed: the run TERMINATED in 1.6 h and landed
            # up to 40 SIGMA from truth on the light-curve observables with
            # absurdly small errors, which is a collapsed live-point set
            # rather than efficient exploration (review 8.2.3).
            #
            # `sample=None` therefore means "choose by dimension" rather than
            # "rwalk regardless".  An explicit value still wins, so a caller
            # can sweep it.
            eff_sample = sample or ("rwalk" if bridge.ndim <= 20 else "rslice")
            sampler = dynesty.NestedSampler(
                _loglike_u,
                _identity_transform,
                ndim=bridge.ndim,
                nlive=nlive,
                sample=eff_sample,
                **({"bound": bound} if bound else {}),
                walks=walks or max(25, 2 * bridge.ndim),
                rstate=np.random.default_rng(seed),
                pool=pool,
                queue_size=actual if pool is not None else None,
            )
            dy_kwargs = {}
            if checkpoint_dir:
                import os as _os
                from pathlib import Path as _Path

                _os.makedirs(str(checkpoint_dir), exist_ok=True)
                dy_kwargs = {
                    "checkpoint_file": str(
                        _Path(checkpoint_dir) / "dynesty.ckpt"
                    )
                }
            sampler.run_nested(
                **dy_kwargs, dlogz=dlogz, maxiter=maxiter, print_progress=False
            )
            logger.debug(
                "dynesty: ndim=%d nlive=%d sample=%s bound=%s walks=%s",
                bridge.ndim,
                nlive,
                eff_sample,
                bound or "multi",
                walks or max(25, 2 * bridge.ndim),
            )
            res = sampler.results
            U = np.asarray(res.samples)
            logl = np.asarray(res.logl)
            logwt = np.asarray(res.logwt)
            logz = float(res.logz[-1])
            logzerr = float(res.logzerr[-1])
            ncall = int(np.sum(res.ncall))
        elif backend == "ultranest":
            import ultranest
            import ultranest.stepsampler

            un_kwargs = {}
            if checkpoint_dir:
                # log_dir + resume makes SIGTERM survivable: a resubmitted
                # job continues from the stored live points, and a
                # truncated run still holds a valid logZ lower bound and
                # the dead-point record.  The first d=27 pilot predated
                # this and burned ~2.9 days unrecoverably.
                un_kwargs = {"log_dir": str(checkpoint_dir), "resume": True}
            # ultranest takes no rstate/seed: the ONLY way in is numpy's
            # global state, which is what it reads.  See _seed_ultranest --
            # including why a process-global side effect is acceptable here.
            _seed_ultranest(seed)
            sampler = ultranest.ReactiveNestedSampler(
                bridge.flat_names,
                _loglike_u_batch,
                transform=_transform_batch,
                vectorized=True,
                **un_kwargs,
            )
            if bridge.ndim >= 15:
                # Region sampling degrades in high d; slice stepping is
                # ultranest's own recommendation there -- but the plain
                # SliceSampler is SEQUENTIAL (each step depends on the
                # previous accept/reject), so it hands the vectorized
                # likelihood batches of size ~1 and starves the worker
                # pool: the first d=27 pilot ran at 1/64 = 1.6% CPU on a
                # 64-slot node for 2.9 days.  The population variant
                # advances popsize walkers concurrently, producing real
                # batches sized to keep every pool worker busy.
                import ultranest.popstepsampler as _pss

                sampler.stepsampler = _pss.PopulationSliceSampler(
                    popsize=max(2 * actual, 8),
                    nsteps=2 * bridge.ndim,
                    generate_direction=(
                        _pss.generate_mixture_random_direction
                    ),
                )
            res = sampler.run(
                min_num_live_points=nlive,
                dlogz=dlogz,
                max_iters=maxiter,
                show_status=False,
                viz_callback=False,
            )
            wp = res["weighted_samples"]
            U = np.asarray(wp["points"])
            logl = np.asarray(wp["logl"])
            w = np.asarray(wp["weights"])
            logwt = np.log(np.maximum(w, 1e-300))
            logz = float(res["logz"])
            logzerr = float(res["logzerr"])
            ncall = int(res.get("ncall", -1))
        else:
            raise ValueError(
                f"unknown nested_backend '{backend}' (dynesty | ultranest)"
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _NB["pool"] = None

    # The integrand is the model's logp, whose prior terms are deliberately
    # unnormalized (Parameter.evidence_log_norm_terms); the constant they are
    # short of moves with the whitening scale.  The mode-evidence report adds
    # the same one to its bridge lnZ.  A plain PyMC model (system None) is
    # normalized already and owes nothing (docstring).
    log_norm = 0.0 if system is None else float(system.evidence_log_norm())
    logz += log_norm

    wall = time.time() - t0
    n_nan = int(_NB["counts"][_N_NAN])
    n_exc = int(_NB["counts"][_N_EXC])
    logger.info(
        f"nested[{backend}]: logZ = {logz:.2f} +/- {logzerr:.2f}  "
        f"ncall={ncall}  wall={wall / 3600:.2f} h"
        + (f"  nan_logp={n_nan}" if n_nan else "")
        + (f"  logp_exceptions={n_exc}" if n_exc else "")
    )
    if n_nan or n_exc:
        logger.error(
            f"nested[{backend}]: {n_nan} logp evaluation(s) returned NaN and "
            f"{n_exc} raised; all were scored as zero likelihood, so those "
            f"regions are missing from the posterior, from logZ and from "
            f"the mode masses.  This is a model bug, not a bound (each "
            f"worker logged its first occurrence above)."
        )

    # TRUTH-FREE PEAK-MISS DIAGNOSTIC.  For any d-dimensional posterior with
    # a quadratic peak, max(logl) stands ~ H + d/2 above logZ (H = the
    # prior-to-posterior compression the run itself estimates as
    # iterations/nlive).  A gap far BELOW d/2 is impossible for a genuinely
    # explored peak: it means the live points plateaued on a shoulder, the
    # dlogz criterion saw nothing above them, and the run terminated cleanly
    # around a peak it never entered.  Measured on DC2018 event 128 at
    # d = 27: gap = 7.2 nats against a 13.5-nat floor and an ~80-nat
    # expectation -- the run had silently stopped 1,319 nats below the known
    # optimum, with a plausible-looking logZ and error bar.  The healthy
    # d = 7 benchmark gives gap = 54.8 vs H + d/2 ~ 55.
    gap = float(np.max(logl) + log_norm - logz)
    n_iter = max(len(logl) - nlive, 1)
    h_est = n_iter / max(nlive, 1)
    if gap < 0.5 * (h_est + 0.5 * bridge.ndim) or gap < 0.5 * bridge.ndim:
        logger.warning(
            f"nested[{backend}]: max(logl) - logZ = {gap:.1f} nats, far "
            f"below the ~H + d/2 = {h_est:.0f} + {bridge.ndim / 2:.1f} a "
            "resolved peak implies. The sampler most likely terminated on a "
            "SHOULDER without entering the posterior's core: treat logZ as "
            "a lower bound and the posterior moments as suspect. Remedies: "
            "a step sampler that penetrates sharp cores "
            "(nested_backend: ultranest), more walks, or larger nlive."
        )

    # Equal-weight resample -> pseudo-chains -> physical posterior group.
    rng = np.random.default_rng(seed)
    w = np.exp(logwt - logwt.max())
    w /= w.sum()
    n_eff = int(1.0 / np.sum(w**2))
    draws = max(100, n_eff // n_pseudo_chains)
    idx = rng.choice(U.shape[0], size=n_pseudo_chains * draws, p=w)
    raw_rows = np.array([bridge.raw_from_u(U[i]) for i in idx])
    jacs = np.array([bridge.log_jac(U[i]) for i in idx])
    lp_rows = logl[idx] - jacs  # back to the model's own logp scale

    stored_raw = {}
    ofs = 0
    for v, n in zip(bridge.raw_names, bridge.sizes):
        stored_raw[v] = raw_rows[:, ofs : ofs + n].reshape(
            (n_pseudo_chains, draws) + bridge.ip_shapes[v]
        )
        ofs += n
    stored_lp = lp_rows.reshape(n_pseudo_chains, draws)
    raw_start = {v: np.zeros(bridge.ip_shapes[v]) for v in bridge.raw_names}
    idata = _common.assemble_inference_data(
        stored_raw,
        stored_lp,
        draws,
        n_pseudo_chains,
        raw_start,
        bridge.raw_names,
        bridge.out_names,
        bridge.raw_to_phys_batched,
        np.zeros(n_pseudo_chains, dtype=int),
        f"nested[{backend}]",
        logger,
    )
    idata.posterior.attrs["nested_backend"] = backend
    idata.posterior.attrs["nested_logz"] = logz
    idata.posterior.attrs["nested_log_norm"] = (
        np.nan if system is None else log_norm
    )
    idata.posterior.attrs["nested_logzerr"] = logzerr
    idata.posterior.attrs["nested_ncall"] = ncall
    idata.posterior.attrs["nested_nlive"] = int(nlive)
    idata.posterior.attrs["nested_n_eff"] = n_eff
    # Stamped always, zero included (review 2.4.22).
    idata.posterior.attrs["nested_n_nan"] = n_nan
    idata.posterior.attrs["nested_n_logp_exceptions"] = n_exc

    # The full weighted run, for mass-accurate mode reporting and the
    # rejected-mode ledger (dead points ARE the explored-and-rejected set).
    import xarray as xr

    # DataTree-style group attach, same idiom as ptde_async's posterior_hot.
    idata["nested"] = xr.Dataset(
        {
            "samples_u": (("point", "dim"), U),
            "logl": (("point",), logl),
            "logwt": (("point",), logwt),
        },
        coords={
            "point": np.arange(U.shape[0]),
            "dim": bridge.flat_names,
        },
    )
    return idata
