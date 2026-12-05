"""Per-epoch transit offsets: TTV, TIV and TdeltaV (review 8.5.1).

The planet-side bookkeeping behind ``planet`` ``ttv: true`` / ``tiv: true`` /
``tdeltav: true``: which epochs get an offset, how the degenerate
combinations are removed, and the structural epoch map the transit model
reads.  The rulings, and why each one is what it is, are in
``components/planet/ttv.md``; read that before changing anything here.

Nothing in this module builds a model.  ``Planet`` calls it at stage 3 and
holds the result; ``Transit._epoch_offsets`` turns the structural map into
per-row offsets inside ``_lc_model``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

#: The three kinds of per-epoch offset, in the order they are declared.
KINDS = ("ttv", "tiv", "tdeltav")

#: What each offset IS, for messages and the prose.
KIND_DESCRIPTION = {
    "ttv": "transit timing variation",
    "tiv": "transit inclination (cos i) variation",
    "tdeltav": "transit depth variation",
}

#: How many directions are removed when EVERY observed epoch of a planet
#: carries the offset: a TTV is degenerate with the linear ephemeris (a
#: common shift is tc, a shift linear in epoch is P), a TIV and a TdeltaV
#: only with their planet-level mean (cos i, depth).  A TIV linear in epoch
#: is nodal precession and is physics, so it is kept (JDE 2026-12-04).
N_CONSTRAINTS = {"ttv": 2, "tiv": 1, "tdeltav": 1}

#: Floor on the radicand of a varied radius ratio, p_n = sqrt(p^2 + ddelta),
#: and of a varied sin i = sqrt(1 - cos_n^2).  STRICTLY positive (the
#: where-trap invariant, CLAUDE.md): the floor's clamped side has zero
#: gradient, and sqrt'(1e-12) = 5e5 is finite, where sqrt'(0) is not.
#: 1e-12 puts the floored radius ratio at 1e-6, the lower bound of a
#: sampled p (Planet.RATIO_BOUNDS).
RADICAND_FLOOR = 1e-12

#: Natural scales of the soft barriers that push a varied depth back above
#: zero and a varied cos i back inside [-1, 1] (potentials.py; the barrier's
#: transition width is 1% of the scale).  A depth of 1e-4 (100 ppm) and a
#: cos i of 1e-3 are each about the smallest variation a ground or space
#: light curve resolves, so the barrier is steep against anything a fit can
#: see and never binds inside the physical region.
DEPTH_BARRIER_SCALE = 1e-4
COSI_BARRIER_SCALE = 1e-3


def epoch_label(epoch):
    """The params-file suffix of an epoch: ``12``, or ``m3`` for -3.

    Letters and digits only, because ``Parameter.element_suffixes`` labels
    are (a ``-`` would read as a minus in a link expression, and every path
    parser splits on ``.``)."""
    epoch = int(epoch)
    return str(epoch) if epoch >= 0 else f"m{-epoch}"


def parse_flags(entry, where):
    """``{kind: (on, epochs)}`` from one planet block.

    ``<kind>`` is a boolean (the n-way-choice rule: booleans, never an
    enum); ``<kind>_epochs`` an optional list of integer epochs, relative to
    the start ``tc``, restricting the offset to those epochs.  An epoch list
    without ``<kind>: true`` raises: it would otherwise be silently
    ignored."""
    out = {}
    for kind in KINDS:
        on = entry.get(kind, False)
        if not isinstance(on, bool):
            raise ValueError(
                f"[{where}] {kind} must be true or false, got {on!r}; "
                f"restrict it to some epochs with {kind}_epochs: [...]."
            )
        epochs = entry.get(f"{kind}_epochs")
        if epochs is not None:
            if not on:
                raise ValueError(
                    f"[{where}] {kind}_epochs is set but {kind} is not "
                    f"true; set {kind}: true to fit the offsets."
                )
            if not isinstance(epochs, (list, tuple)) or not epochs:
                raise ValueError(
                    f"[{where}] {kind}_epochs must be a non-empty list of "
                    f"integer epochs (relative to tc), got {epochs!r}."
                )
            bad = [
                e
                for e in epochs
                if isinstance(e, bool) or not isinstance(e, (int, np.integer))
            ]
            if bad:
                raise ValueError(
                    f"[{where}] {kind}_epochs entries must be integers, "
                    f"got {bad!r}."
                )
            if len(set(epochs)) != len(epochs):
                raise ValueError(
                    f"[{where}] {kind}_epochs repeats an epoch: {epochs!r}."
                )
            epochs = sorted(int(e) for e in epochs)
        out[kind] = (on, epochs)
    return out


def observed_epochs(datasets, tc0, period0, half_duration):
    """The epochs (relative to ``tc0``) at which some observation falls
    within the transit: ``|t - (tc0 + E P0)| < half_duration + half its
    exposure``.  ``datasets`` is ``Component.epoch_offset_data``'s
    ``[(times, half_exposure_days), ...]``.  Sorted, unique."""
    found = set()
    for times, half_exp in datasets:
        t = np.asarray(times, dtype=float)
        if t.size == 0:
            continue
        epoch = np.round((t - tc0) / period0)
        dist = np.abs(t - (tc0 + epoch * period0))
        found.update(int(e) for e in epoch[dist < half_duration + half_exp])
    return sorted(found)


def complement_basis(epochs, n_constraints):
    """An orthonormal basis ``(K, K - n)`` of the offsets over ``epochs``
    that are orthogonal to the first ``n_constraints`` polynomials in epoch
    (1, then E): zero mean, and for a TTV zero slope as well.

    Built by Gram-Schmidt in plain arithmetic, deterministically: the
    constraint vectors first, then the unit vectors e_1, e_2, ... in epoch
    order, each orthogonalized against everything kept and kept when what
    is left of it is not negligible.  No LAPACK call decides the basis, so
    it is the same on every machine (QR's sign conventions are not), and a
    restart reproduces the same coordinates."""
    e = np.asarray(epochs, dtype=float)
    k = e.size
    centered = e - e.mean()
    rows = [np.ones(k), centered][:n_constraints]
    kept = []
    for v in rows:
        w = v.astype(float).copy()
        for q in kept:
            w = w - np.dot(q, w) * q
        kept.append(w / np.linalg.norm(w))
    n_fixed = len(kept)
    for i in range(k):
        w = np.zeros(k)
        w[i] = 1.0
        for q in kept:
            w = w - np.dot(q, w) * q
        # Twice: the classical second pass, so the kept vectors are
        # orthonormal to round-off rather than to the conditioning.
        for q in kept:
            w = w - np.dot(q, w) * q
        norm = np.linalg.norm(w)
        if norm > 1e-8:
            kept.append(w / norm)
        if len(kept) == k:
            break
    basis = np.array(kept[n_fixed:]).T
    if basis.shape != (k, k - n_fixed):
        raise RuntimeError(
            f"complement_basis: built {basis.shape} for {k} epochs and "
            f"{n_fixed} constraints"
        )
    return basis


@dataclass
class EpochSet:
    """One planet's offsets of one kind.

    ``epochs``    the epochs that carry the offset (sorted).
    ``observed``  every epoch with in-transit data (sorted).
    ``projected`` True when ``epochs == observed`` and the degenerate
                  combinations are therefore removed.
    ``basis``     ``(K, M)``: offsets = basis @ coefficients (the identity
                  when nothing is projected).
    """

    epochs: List[int]
    observed: List[int]
    projected: bool
    basis: np.ndarray = field(repr=False)

    @property
    def labels(self):
        return [epoch_label(e) for e in self.epochs]


def build_epoch_set(kind, wanted, observed, where):
    """The ``EpochSet`` of one planet and kind, or None when no epoch
    carries the offset.

    ``wanted`` is the user's ``<kind>_epochs`` (None: every observed
    epoch).  A listed epoch with no in-transit data gets no parameter and is
    named in the returned ``missing`` list for the caller to warn about.
    Returns ``(epoch set or None, missing)``.
    """
    if wanted is None:
        epochs = list(observed)
        missing = []
    else:
        epochs = [e for e in wanted if e in observed]
        missing = [e for e in wanted if e not in observed]
    if not epochs:
        return None, missing
    projected = epochs == list(observed)
    n_con = N_CONSTRAINTS[kind]
    if projected:
        if len(epochs) <= n_con:
            need = n_con + 1
            raise ValueError(
                f"[{where}] {kind}: true puts a {KIND_DESCRIPTION[kind]} on "
                f"every observed transit, which removes "
                + (
                    "the linear ephemeris (zero mean and zero slope in epoch "
                    "number, so tc and the period stay the best-fit linear "
                    "ephemeris)"
                    if kind == "ttv"
                    else "their mean (so the planet-level value stays the "
                    "mean over the transits)"
                )
                + f"; that needs at least {need} observed transits, and the "
                f"data put {len(epochs)} in transit "
                f"(epochs {epochs}, relative to tc).  Turn {kind} off, or "
                f"add transits."
            )
        basis = complement_basis(epochs, n_con)
    else:
        basis = np.eye(len(epochs))
    return EpochSet(epochs, list(observed), projected, basis), missing


@dataclass
class EpochOffsets:
    """Every planet's offsets of one kind, as the planet declares them.

    ``sets``     one ``EpochSet`` or None per planet.
    ``tc0``      per planet, the start conjunction the epochs count from.
    ``period0``  per planet, the start period.
    """

    kind: str
    sets: List[Optional[EpochSet]]
    tc0: np.ndarray
    period0: np.ndarray

    def owners(self, names):
        return [
            names[j]
            for j, es in enumerate(self.sets)
            if es is not None
            for _ in es.epochs
        ]

    def coeff_owners(self, names):
        return [
            names[j]
            for j, es in enumerate(self.sets)
            if es is not None
            for _ in range(es.basis.shape[1])
        ]

    def labels(self):
        return [lab for es in self.sets if es is not None for lab in es.labels]

    def offsets(self):
        """Per planet, the first element of its offsets in the vector."""
        out, n = [], 0
        for es in self.sets:
            out.append(n)
            if es is not None:
                n += len(es.epochs)
        return out

    def coeff_offsets(self):
        out, n = [], 0
        for es in self.sets:
            out.append(n)
            if es is not None:
                n += es.basis.shape[1]
        return out

    @property
    def n_offsets(self):
        return sum(len(es.epochs) for es in self.sets if es is not None)

    @property
    def n_coeffs(self):
        return sum(es.basis.shape[1] for es in self.sets if es is not None)

    def block_basis(self):
        """``(n_offsets, n_coeffs)``: the block-diagonal map from the
        sampled coefficients to the per-epoch offsets."""
        out = np.zeros((self.n_offsets, self.n_coeffs))
        r0, c0 = 0, 0
        for es in self.sets:
            if es is None:
                continue
            k, m = es.basis.shape
            out[r0 : r0 + k, c0 : c0 + m] = es.basis
            r0, c0 = r0 + k, c0 + m
        return out

    def lookups(self):
        """Per planet, the structural epoch map for the model, or None.

        ``(tc0, P0, base, lut)``: a row at time t belongs to epoch
        ``E = round((t - tc0) / P0)`` -- the half period either side of
        that transit -- and its offset is ``padded[lut[clip(E - base, 0,
        len(lut) - 1)]]`` where ``padded = concat([0], offsets)``.  ``lut``
        holds 0 (no offset) everywhere but the parameterized epochs, with
        a zero slot at each end for every row outside them."""
        out = []
        starts = self.offsets()
        for j, es in enumerate(self.sets):
            if es is None:
                out.append(None)
                continue
            lo, hi = es.epochs[0], es.epochs[-1]
            base = lo - 1
            lut = np.zeros(hi - lo + 3, dtype="int32")
            for i, e in enumerate(es.epochs):
                lut[e - base] = starts[j] + i + 1
            out.append(
                (float(self.tc0[j]), float(self.period0[j]), int(base), lut)
            )
        return out

    def free_epoch(self, j):
        """An epoch of planet ``j`` that carries NO offset: one past its
        last parameterized epoch.  The phased panels draw the model there,
        so the folded curve is the planet-level (mean-ephemeris) one."""
        es = self.sets[j]
        return 0 if es is None else int(es.epochs[-1]) + 1


def project_user_starts(es, values):
    """Coefficient starts for one planet from the user's per-epoch starts
    ``values`` (``{epoch: value}``; absent epochs count as 0): the
    least-squares coefficients, ``basis.T @ v`` (the basis is orthonormal),
    so a start that satisfies the constraints is reproduced exactly and one
    that does not is projected onto the nearest that does."""
    v = np.array([values.get(e, 0.0) for e in es.epochs], dtype=float)
    return es.basis.T @ v
