# Per-epoch transit offsets: TTV, TIV and TdeltaV

A planet can give each observed transit its own

- **TTV** (transit timing variation): an additive time shift;
- **TIV** (transit inclination variation): an additive offset in cos(i);
- **TdeltaV** (transit depth variation): an additive offset in depth.

Each is switched on in the planet block, as a boolean with an optional
epoch list:

```yaml
planet:
  - name: b
    ttv: true                 # every observed transit of b
    tdeltav: true
    tdeltav_epochs: [0, 3, 7] # only these epochs (relative to tc)
```

Review item 8.5.1; rulings JDE 2026-12-04. The bookkeeping lives in
`components/planet/epochs.py`, the declaration in `Planet._register_epoch_offsets`,
and the model side in `Transit._lc_model` / `Transit._epoch_offsets`. Every
paragraph below is a decision. Read it before you "simplify" anything.

## One offset per planet per observed EPOCH, not per file

EXOFASTv2 gives one offset to each transit FILE. That works only when a file
holds exactly one transit. A TESS sector holds a dozen, and two files of the
same night (two bands, two telescopes) see the SAME transit, which must get the
same TTV. The physical unit is the epoch, so EXOZIPPy keys the offset on the
planet and the epoch. Every dataset that covers that transit then shares it.

**Epoch numbering.** `E = round((t - tc) / P)`, using the planet's START tc and
period (the user's `orbit.<p>.tc`, `orbit.<p>.period`; `Orbit.seeded_timing`).
Epoch 0 is the transit at the user's tc. The element keys use this number:
`planet.b.ttv_12`, and `planet.b.ttv_m3` for epoch -3. The label has letters and
digits only, because `-` would read as a minus in a link expression.

**Which epochs.** Only epochs with in-transit data get a parameter. A data point
is in transit when `|t - (tc + E P)|` is less than half the planet's start T14
plus half the point's exposure. T14 is `T + tau` from
`Orbit.transit_shape_from_seed`, Carter et al. 2008. An epoch listed in
`<kind>_epochs` with no in-transit data gets a WARNING and no parameter. An
offset there would be constrained by nothing but its prior.

**Which datasets.** A component offers its times through
`Component.epoch_offset_data(system)`, which returns
`[(times, half_exposure_days), ...]` (see `components.md`). Transit is the one
component that does so today. RVs are NOT shifted: a TTV is a perturbation of
the transit time, not a rigid shift of the whole orbit, and the RV of a
TTV-scale perturbation is far below any measurement.

**The epoch map is structural.** It is built once, at stage 3, from the start
ephemeris. The model never re-derives an epoch from a sampled tc. If it did,
the parameter attached to a data point could jump discretely as tc moved, which
makes the likelihood discontinuous. Each epoch's window is +/- P/2 around its
start conjunction. A TTV therefore also shifts that epoch's occultation and
phase curve, which is what a timing offset on the orbit means.

## TTV: an additive time shift

Inside epoch E's window the planet's light curve is evaluated at `t - ttv_E`.
That is the planet's transit, occultation and phase-curve terms; the LTT
retarded time is computed from the shifted time too. The star's own terms
(beaming, ellipsoidal) see the same shift, because they are the planet's orbit
seen through the star. The reported transit time of epoch E is
`tc + E P + ttv_E`, per draw (`<prefix>_epochs.csv`, quantity
`transit_time`).

The sampled bounds are +/- P/2 (the window), as in EXOFASTv2
(`|ttv| < max(P)/2`). They are written by `register_parameters` as `overrides`,
since the period is per planet, and the user can tighten them. The default
`init_scale` of 0.001 d (86 s) is a typical ground-based timing precision.

## TIV: an additive offset in cos(i)

`cos i_E = cos i + tiv_E`, and `sin i_E = sqrt(max(1 - cos^2 i_E, floor))`. The
offset is in cos(i), not in i, because cos(i) is the sampled coordinate.
Additive there, the mean of the offsets is exactly the planet-level cosi. It
also matches the parameter's own prior (uniform in cos i), so the offsets do
not reshape it. EXOFASTv2 adds its `tiv` to i in radians. The converter maps
a TIV prior as `cos(i + tiv) - cos(i)` at the start inclination
(`utilities/exofast2exozippy.py`).

tc stays defined at the planet-level inclination: the conversion of tc to
the time of periastron (which includes the light travel time across the orbit,
a sin i / c) does not see a TIV. The difference is milliseconds, far below any
timing precision, and it keeps one ephemeris for the whole fit.

A soft barrier (`potentials.soft_upper_bound` / `soft_lower_bound`, scale
`COSI_BARRIER_SCALE` = 1e-3) pushes `cos i + tiv_E` back inside [-1, 1]. The
`sin i` radicand is floored at `RADICAND_FLOOR` (1e-12, strictly positive, per
the where-trap invariant in CLAUDE.md).

## TdeltaV: an additive offset in depth

`p_E = sqrt(max(p^2 + tdeltav_E, RADICAND_FLOOR))`. The offset is in depth
(p^2), not in Rp/R*, because the depth is what a chromatic or spot-crossing
variation changes, and an additive depth averages exactly to the planet-level
depth. The radicand floor is strictly positive: `sqrt'(1e-12) = 5e5` is finite,
where `sqrt'(0)` is infinite and `max(x, 0)` would make the classic
`0 * inf = NaN` gradient. A soft lower barrier on `p^2 + tdeltav_E` (scale
`DEPTH_BARRIER_SCALE` = 1e-4, 100 ppm) gives the sampler a gradient back to a
positive depth. The barrier's transition width is 1% of its scale (1 ppm), so
it is negligible at any physical depth, even an Earth analog's ~84 ppm; the
scale sets only how steep it is once the depth goes negative. The floor only keeps the model finite while it gets there. The
tests check that the gradient is finite on the floored side on both the C and
the JAX backends.

**EXOFASTv2 differs here.** Its `tdeltav` is added to Rp/R*, not the depth
(`exofast_chi2v2.pro`: `ss.planet[i].p.value + ss.transit[j].tdeltav.value`),
even though the name says depth. The converter maps a TdeltaV prior as
`(p + tdeltav)^2 - p^2` at the start p, so a converted fit means the same
thing.

## Removing the degenerate directions

If every observed epoch of a planet carries a TTV, a common shift of all of them
is exactly a shift of tc, and a shift linear in epoch is exactly a change of P.
The posterior then has two flat directions, or two directions held only by the
offsets' priors. tc and P stop meaning "the linear ephemeris". A TIV or TdeltaV
on every epoch is likewise degenerate with the planet-level cos i or depth (one
direction).

EXOFASTv2 handles this with a soft chi2 penalty on the mean (its TdeltaV) or
nothing at all. EXOZIPPy removes the directions exactly instead. When EVERY
observed epoch carries the offset, the sampled coordinate is `<kind>_coeff`, of
length K - n. The per-epoch offsets are `B @ coeff`, where B (K x (K - n)) is
an orthonormal basis of the vectors orthogonal to the constraint vectors:

- TTV: n = 2. The offsets have zero mean and zero slope in epoch. tc and P are
  then the least-squares linear ephemeris of the transit times. This needs at
  least 3 observed transits.
- TIV, TdeltaV: n = 1, zero mean, so cos i and the depth are the mean over the
  transits. This needs at least 2. A TIV linear in epoch is nodal precession,
  which is physics, so it is kept.

With fewer epochs this raises a clear error that names the epochs. If SOME
observed epochs lack the offset (`<kind>_epochs` lists a strict subset), those
epochs anchor the planet-level values. Nothing is projected out and B is the
identity.

B is built by deterministic Gram-Schmidt (`epochs.complement_basis`) in plain
arithmetic: constraint vectors first, then unit vectors in epoch order. No
LAPACK sign convention decides it, so it is the same on every machine and a
restart reproduces the same coordinates. The coefficients are uniform-bounded:
+/- P/2 for a TTV, +/- 2 for a TIV (the widest a cos i offset can be), +/- 1 for a TdeltaV. Because they have two finite bounds,
the whitening probe rescales them like any logit-bounded parameter
(`whitening.md`).

The per-epoch `<kind>` is DERIVED (`calc_epoch_offsets`, `force_node`). It is
what the tables, the restart file (`restart_as`) and the user's params file
address. A user start on an epoch (`planet.b.ttv_12: {initval: 0.003}`) is
projected onto the coefficients (`basis.T @ v`) and pushed as a start hint at
PRECEDENCE_DERIVED_USER, so a start set that satisfies the constraints comes
back exactly. A Gaussian prior (`mu`/`sigma`) on an epoch applies to the
derived value. A pin (`sigma: 0`) on an epoch RAISES. It could only be a silent
no-op on a derived element. To hold an epoch at no offset, leave it out of
`<kind>_epochs`.

## Stale epoch keys warn, they do not raise

Epoch numbers are relative to the start tc. If the user moves tc by whole
periods, or a restart file written by an older fit carries epochs the data no
longer cover, the old keys name epochs that no longer carry an offset. Those
keys are DROPPED with a WARNING that names each stale key and the current
labels (`ConfigManager._drop_stale_owned_keys`), and the fit proceeds. It does
not raise, because the usual cause is a benign renumbering, and the offsets
then start from zero, which is a valid start. Any other mis-addressed element
key still raises.

## Outputs

The per-epoch offsets are kept out of the main table (`print_to_table: false`;
a TESS fit can have hundreds). They go in their own files, written by the
planet's `write_reports` hook (`components.md`):

- `<prefix>_epochs.csv`: one row per planet, epoch and quantity (`ttv`, `tiv`,
  `tdeltav`, `transit_time`), with the median and the credible-interval errors
  at the run's width (`reporting.py`).
- `<prefix>_epochs.tex`: the same rows as a deluxetable.

The phased light-curve panels draw the model at an epoch with no offset (one
past the last parameterized epoch), so the folded curve is the planet-level
one. They fold each data point on its own epoch's shifted time.

An O-C diagram (the transit times minus the linear ephemeris, per epoch) is a
follow-up. The CSV holds everything it needs.

## The EXOFASTv2 converter

`exofast2exozippy` reads `TTVS`/`TIVS`/`TDELTAVS` (NTRANSITS x NPLANETS) and the
`ttv_N`/`tiv_N`/`tdeltav_N` priors (N = transit file). For each flagged file it
finds the planet's epochs from the file's times and the converted tc/period
starts. A file with one epoch maps 1:1. A file that spans several epochs gets
one offset per epoch, with a warning. When every file is flagged, the epoch
list is left out. A prior pinned at zero (width 0) leaves its epoch out of the
list instead.
