"""Shared scaffolding for the `mulensevent` acceptance gate (review 8.6.17).

THE GATE IS TWO TEST FILES, test_mulens_acceptance_a.py and
test_mulens_acceptance_b.py, and this module is everything they share: the
fixture directory, the tolerances, the build-and-replay helpers, and the
PARTITION of the fixture set between them (GROUP_A / GROUP_B below).

Why two files rather than one.  `--dist loadfile` pins a whole test file to
one xdist worker, so a CI shard can never finish faster than its slowest
FILE's serial time.  Measured on CI 2026-09-14 (run 34888667878, ubuntu
3.12), the single acceptance file cost 873 worker-seconds -- the heaviest
file in the suite by 280 s and, at four shards, the binding floor on the
shard that carried it (17.4 min against 11 for the lightest).  Adding shards
cannot move that floor; only splitting the file can.  Two files of ~435 s
each put the suite back below the spread-bound regime, where every shard
finishes together.  The reasoning and the numbers are in
docs/testing-cache.md ("One canonical tree, and the sharded matrix").

THE RULE FOR A NEW FIXTURE: add its name to whichever of GROUP_A / GROUP_B
is lighter in tests/durations.json (the per-file weights the CI shard split
packs from).  `test_the_two_files_partition_the_fixture_set` in file A fails
if a fixture is in neither group or in both, so forgetting is loud rather
than a silently uncollected replay.  The tests themselves are all
parametrized over fixture NAMES with no shared fixture setup (each case
loads its own recorded JSON and builds its own System), which is what makes
the split by name list free of side effects.

--------------------------------------------------------------------------

WHAT THE GATE IS FOR.  These fixtures are the refactor's measuring device,
so the gate's first job is to check the DEVICE, not the models: a
decomposition that does not sum to `compile_logp` produces confident wrong
attributions, which is worse than no attribution at all.

The fixtures themselves are recorded by `scripts/make_mulens_fixtures.py` and
hold, per shipped microlensing example, the reconciled per-term logp
decomposition at the start point.  During the split, each stage is accepted
by explaining every moved term against them -- byte-identity was NOT assumed
to be available for this review, because the split collapses parameters that
are stored per source but physically singular; for the two PSPL cases it
turned out to hold anyway (below).

STAGE-3 STATE (8.6.17).  All thirteen shipped example configs carry the
post-split spellings and every fixture replays its shipped example directly
(the stage-1b/2 converted config copies are deleted).  Twelve fixtures are
still the untouched stage-0 recordings with their LABELS translated to the
post-split naming (raw value vars and per-parameter potentials follow their
parameters' new component homes; the four event potentials follow the
build_likelihood split); every VALUE is bit-identical to the stage-0
recording.  Measured at stage 3: 0 moved / 0 appeared / 0 vanished at ZERO
tolerance on eleven of the twelve, including ob09020 (keplerian lens
orbital motion + RVs) and ob170114 (xallarap).  The twelfth, OGLE_0383LD,
moved by -1.5e-11 nats (5.4e-16 relative) in the data term alone:
localized to a 1-ulp difference in the derived companion mass ratio q under
the post-split masked-primary assembly, amplified through the binary-lens
caustic to <=1.4e-12 relative in A(t) -- the reassociation class the
design already accepts for VBM examples, and far inside TERM_RTOL.

The three KMT-2019-BLG-1806 fixtures were re-recorded for review 2.9.11
(row-less SED: errscale pinned), every move explained: +7.8287 nats total =
`logit_uniform_prior.sed.errscale` (-6.9098) and `RV:sed.errscale_raw`
(-0.9189) leaving, and `low_bound.star.loggsed` halving at the 1e-304 level
(the unread lens's barrier lifted).  Every other term is bit-identical.

The ob140939 fixture was re-recorded for the proper-motion frame fix
(mulensing/conventions.md C8.7, 2026-10-06): Yee+2015's bulge-relative
source pm prior moved from the absolute star.Source.pm_ra/pm_dec to the
derived Sgr-A*-relative pm_ra_sgra/pm_dec_sgra, so the source's absolute
pm start moved from (-5.31, -0.64) to (-8.43, -6.25) mas/yr.  Every move
explained: `gaussian_prior.star.pm_ra/pm_dec` (~1e-22, at their centres)
renamed to `gaussian_prior.star.pm_ra_sgra/pm_dec_sgra` (~1e-23, at
theirs); `galacticmodel.kinematic_prior` 10.7117 -> 9.0135 (-1.6982), the
Galactic prior at the corrected absolute source pm; the pm logit-uniform
terms at the 1e-8 level and the data term at 2e-14 relative (the moved
start, reassociated).  Every other term is bit-identical.
Then re-recorded again the same day when the example switched from
magnitude files (converted by an untracked script with an ARBITRARY zero
point of 25) to Yee et al.'s published FLUX files, read with
`data_format: flux`.  The old files' fluxes were the published ones times
1e-10 exactly, so: `RV:mulensinstrument.model` 10371.3729 -> -1509.9662
(-11881.34 = -N ln(1e10) for N = 516 points, -11881.40, plus +0.06 from the
old files' 0.001-mag rounding) -- a constant normalization, posterior
unchanged; `logit_uniform_prior.mulensinstrument.log_f_total` -4.0174 ->
-5.4976 (log_f_total moved from -7.36 to +2.64 inside the same bounds; the
implied prior is still exactly uniform); `low_bound.mulensinstrument.
f_source` -1.3863 -> ~1e-304 (at ~1e-8 fluxes the source flux sat inside
its lower-bound barrier's transition width and paid log(1/4); at the
published scale the barrier is inert).  Every other term is bit-identical.

The ob170114 fixture gained one term when the planet radius prior became
uniform in Rp/R* (components/star/star.md, "Planet radius prior"):
`POT:planet.radius_jacobian` = -log R* of the lens star, exactly 0.0 at the
stored start (R* = 1 solRad).  Every recorded value is kept bit-identical;
only that term and `n_terms` were added.

The ob07224 fixture was re-recorded when finite-source limb darkening
became per band (review 8.6.10, mulensing/mulensing.md "Limb darkening is
per band, not per instrument").  Every light curve used to take the FIRST
band's u1 (I, 0.47); SMARTS_V, the example's only V light curve (14
epochs), now takes band V's pinned 0.64.  One move, explained:
`RV:mulensinstrument.model` 23298.4498 -> 23300.7569 (+2.3071), all of it
on SMARTS_V's rows (213.4015 -> 215.7086); every other light curve, every
other term and the stored start are bit-identical.  The other multi-band
finite-source fixtures did not move beyond rounding: ob09020 by 4e-11
nats (its 5 V epochs), ob161003 not at all.

The ob07224 fixture was re-recorded again when the default backend
(`vbm_direct`) began routing EVERY finite-source single lens through
VBMicrolensing's ESPL (`VBMDirectMagOp(n_companions=0)`), linear band
included; it used to keep the MulensModel Op (mulensing/mulensing.md,
"The limb-darkening LAW reaches the magnification").  One move, explained:
`RV:mulensinstrument.model` 23300.7569 -> 23322.4157 (+21.6588).  By epoch,
+14.86 of it is at 5-10 rho t_E from t_0 and +6.07 at 10-30 rho t_E --
exactly where the MulensModel Op's `auto_vbbl` window had dropped to a
POINT source while the finite source still raises A by ~rho^2/(8 u^2) --
with +0.48 inside 1 rho t_E, -0.08 at 1-5 and +0.33 beyond 30.  Every
other term and the stored start are bit-identical, and no other fixture
moved (every other fixture is a binary or N-lens event, already on VBM).

Eight fixtures were re-recorded when every limb-darkened VBMDirectMagOp
began forcing a second annulus (`vbm.minannuli = 2`; mulensing/mulensing.md,
"VBM's limb-darkened finite source never stops after one annulus").  Every
stored start is bit-identical, and the only term the change moves is
`RV:mulensinstrument.model` (measured by replaying each start at
minannuli 1 and 2 on one machine): ob09020 +0.2534 nats, OGLE_0383LD
-0.0526, ob07224 -0.0155, ob161003 -0.0061, ob170114 +0.0051, the three
KMT-2019-BLG-1806 configs +0.0003 each.  Per epoch these are ordinary
Tol-level moves, no false convergence: at most 1.8e-4 relative in A
(OGLE_0383LD, at A ~ 1.1-1.2), 2.7e-5 (ob09020), 8.6e-6 (ob07224), and in
each case toward a Tol = 1e-5 reference (largest error vs that reference,
minannuli 1 -> 2: 2.6e-4 -> 2.0e-4, 3.8e-5 -> 2.9e-5, 1.2e-5 -> 5.2e-6).
ob09020 and OGLE_0383LD exceeded the physics tolerance, hence the
re-record; the other six were re-recorded so the strict tier stays
bit-exact.  The re-record also absorbed drift master already carried
(identical at minannuli 1): OGLE_0383LD's model term by 3.6e-7 and five
prior terms by <= 1.2e-10 nats, and KMT-2019-BLG-1806's
`up_bound.star.loggsed` from -8.0e-269 to -9.9e-305.  The other six
fixtures (DC2018_128 x3, point source; ob08092 and ob140939 x2, symbolic
PSPL) do not move at all: none has a limb-darkened finite-source VBM call.

The ob07224 fixture was re-recorded for VBMicrolensing 5.7 (the
pyproject floor; review 8.14.16).  Its ESPLMag2 fix (valboz/
VBMicrolensing#83: the u -> 0 error, NaN at u = 0 before it) moves A on
this event's finite-source peak (rho = 8.5e-4, a1 = 0.47) by up to 2.8e-5
relative inside 0.2 rho of the center and ~1e-6 elsewhere on the disk,
1e-7 at 2 rho, 1e-10 at 30 rho.  One move: `RV:mulensinstrument.model`
23322.4002 -> 23322.5090 (+0.1088); the stored start and every other term
are bit-identical.  Every other replay fixture passed the physics tier
under 5.7 unchanged, and the presplit ob161003 reconciliation accounts for
its own 5.7 shift explicitly (test_mulens_acceptance_b.py).

ob161003 (2S2L) is the ONE example whose model changes BY CONSTRUCTION
(review R1): its per-source event-level vectors collapse to scalars.  Its
replay fixture is re-recorded post-split; the stage-0 recording is kept at
presplit/ob161003.json and the collapse is reconciled ANALYTICALLY, term by
term, by the tests at the bottom of test_mulens_acceptance_b.py.

Most of the gate is marked slow: each case builds a full System and compiles
PyTensor graphs.  Two fast, deterministic PSPL examples run unmarked so the
instrument itself is exercised on every suite run.

All fourteen fixtures had their f_source/f_blend potentials removed when
those bounds were (review 1.6.18; mulensing/mulensing.md, "f_source and
f_blend carry NO bounds").  The edit was surgical -- the four terms
`low_bound`/`up_bound.mulensinstrument.f_source`/`f_blend` deleted,
`n_terms` and `total_logp` adjusted, every stored start and every other
recorded value untouched -- and the replay holds the result to the strict
tier, which is the proof that nothing else moved.  The removed values were
~1e-304 except `low_bound...f_source`, which was log(1/2) per
magnitude-format light curve: ob09020 -6.2383, ob07224 and ob161003
-4.8520, OGLE_0383LD -4.1589, the three KMT-2019-BLG-1806 configs -2.0794,
ob08092 and ob170114 -0.6931, the three DC2018_128 configs -0.1009, and
ob140939/ob140939_today ~1e-304 (flux files).  The start logp rises by
exactly that term on each.

All fourteen had their two galacticmodel terms updated when the present-day
mass function became the default (review 1.7.2; star/star.md, "The
present-day mass function").  Surgical again: `imf_prior` set to its new
value 0.0 (every star's mass prior moved inside the population mixture),
`kinematic_prior` to its new value at the stored start, `total_logp`
adjusted by their sum; every other term replayed bit-identical before the
edit.  Total moves: DC2018_128 x3 +0.2124, KMT-2019-BLG-1806 x3 +0.5202,
OGLE_0383LD +0.2139, ob07224 +0.2426, ob08092 +0.2267, ob09020 +0.4107,
ob140939 +0.2652, ob140939_today +0.3578, ob161003 +0.4590, ob170114
-0.6682.  The presplit ob161003 recording was made under the 3-population
Galactic model, removed in review 1.7.6, so its two galacticmodel terms are
accepted as moved there (test_mulens_acceptance_b.py, _GALACTIC_TERMS).

The ob09020 fixture was re-recorded when corrected RVs began carrying the
star's own light-travel time (rvinstrument.md, "Corrected velocities";
default on).  The lens orbit L is now retarded by the RVs, so its Kepler
epoch is the target frame's (`tc_target = tc + 201.9 s` at the start) and
the sampled conjunction is read as the OBSERVED one
(Orbit._ltt_reporting_mask).  Two moves, both explained:
`RV:mulensinstrument.model` 33686.1274 -> 33772.7157 (+86.5883) is that
epoch shift and nothing else -- the old model with its seed moved by the
same 201.9 s reproduces it to 7.9e-6 nats -- and `RV:rvinstrument.model`
4.9944 -> 4.9903 (-0.0041) is the epoch shift (-0.0067) plus the star's
own retardation (+0.0026).  Every other term is bit-identical.

Eight fixtures were re-recorded when the Claret limb-darkening tie began
applying to microlensing bands (components/sed/sed.md, "The tie is a
property of the BAND"; on by default): OGLE_0383LD, ob07224, ob161003,
ob170114, ob09020 and the three KMT-2019-BLG-1806 configs -- every fixture
whose example has a finite source and a band with a Claret table.  Every
stored start value is bit-identical; the new raw coordinates enter at 0.
What appeared is the tie and what it reads: `gaussian_prior.band.du1`
(OGLE_0383LD -0.18, ob07224 -0.13, ob161003 -7.35, ob170114 -5.45,
ob09020 -41.31, KMT-2019-BLG-1806 x3 -15.75 nats -- the examples' fitted
u1 against the table at a source Teff nothing else constrains), the
source's now-sampled teff and feh (their raw N(0,1) terms, -0.92 each, and
logit-uniform priors on the tables' box, -1.48 and -1.50), and the logg
barrier, -0.0 except ob170114's -49.43 (its source starts below the
tables' logg 2.0).  The tie reads the source's MASS through logg, so the
microlensing-only source's logmass pin is lifted: `logmass_raw` gains one
element (-0.92) and the logit-uniform logmass prior one term (-1.65 to
-1.77).  KMT-2019-BLG-1806's SED already sampled teff, so instead of
appearing its prior renormalizes onto the tables' 3500-10000 K (+2.82).
Everything else moved by reassociation alone: the data term by <= 1e-9
nats (3e-14 relative), the rest by <= 4.4e-16 nats.

Four fixtures were re-recorded for the source-before-lens order of the
microlensing guesses (config.md, "Source before lens"; JDE 2026-11-08).
Every stored raw start is unchanged; the solved start they are relative to
moved, so the physical point did.  OGLE_0383LD (rho seeded, no pi_E): the
source radius now keeps its 1 Rsun start and the lens absorbs rho, so the
lens moves from 7450 to 7985 pc and the source radius from 6.37 to 1.0
Rsun -- `RV:mulensinstrument.model` +13.6951, `event_rate_prior` -3.7027,
`kinematic_prior` +1.5729, `band.du1` +0.1517 (the source's Teff/logg
moved with its radius), `logit_uniform_prior.star.distance` +0.0636,
`source_behind_lens` -0.0106 (the lens now sits 15 pc in front of the
source); total +11.7700.  The three KMT-2019-BLG-1806 configs (t_E and pi_E
seeded): the pi_E gate on the galactic-model proper motions is retired, so
both stars are seeded (the source at the bulge mean, the lens turned to
pi_E's direction) instead of starting at the defaults.yaml -3.  The
relative motion is pinned by t_E and pi_E either way, so the data term
moves only by the heliocentric-to-geocentric frame shift at the new
absolute motions, +3.7e-4 nats; `kinematic_prior` +0.2691, the three
low-bound barriers (mu_rel_geo_mag, pi_rel, t_E) from up to 1e-3 to ~0,
`event_rate_prior` -1e-6; total +0.2705 each.

One fixture was re-recorded when a planet radius nothing reads became
inactive (star.md, "Which planets have a radius"; review 2.8.17, PR #608):
ob170114, the only microlensing example whose lens planet's radius was not
already pinned by hand.  `planet.radius_raw` and its two terms left
(`RV:planet.radius_raw` -0.9189, `logit_uniform_prior.planet.radius`
-4.6152; total +5.5342 to 5857.2620710116635); every stored start value and
every other term is bit-identical.  The hand-pinned fixtures (DC2018_128,
KMT-2019-BLG-1806, OGLE_0383LD) did not move.
"""

import glob
import json
import os

import pytest
import yaml
from mulens_acceptance import (
    compare,
    decompose,
    is_reference_platform,
    record_deltas,
)

from exozippy.system import System

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FIXTURES = os.path.join(HERE, "fixtures", "mulens")

# THE GATE REPLAYS THE FIXTURE'S STORED START, and that is the whole point.
#
# The first version evaluated each machine's OWN engine-solved start and
# compared the results.  Linux differed by 7.3e-12 nats (1.6e-16 relative --
# machine epsilon) but macOS by 3.2e-05 (7.1e-10), seven orders larger.  The
# reflex is to widen the tolerance; that would have buried the only
# interesting question, because those numbers can mean two very different
# things:
#
#   1. the relaxation engine's NUMERICAL solve (`sp.nsolve`, config.py:3839)
#      converged slightly differently -- harmless, a chain forgets its start;
#   2. the LIKELIHOOD FUNCTION differs by platform -- meaning the posterior
#      depends on the hardware, which is serious.
#
# Evaluating at each machine's own start cannot separate them.  Replaying the
# STORED start does: both machines then evaluate identical parameter values,
# so anything left is (2) alone and the tolerance can be tight.  Question (1)
# is answered separately and strictly by `make_mulens_fixtures.py --check`,
# which reruns on ONE machine and demands bit-identity -- the right bar for a
# same-machine tool.
#
# WHAT REPLAYING THE START ACTUALLY SHOWED, and it was not what I predicted.
# I expected macOS to match once both machines evaluated the same parameter
# values.  It did not: the deltas came back BYTE-IDENTICAL to the previous
# run (zeropoint 2.1791695985484694e-06, model 3.193063457729295e-05).  A
# quantity that does not move when the start is replaced does not depend on
# the start.
#
# The cause is `scipy.optimize.nnls` run at BUILD time
# (mulensinstrument.py:907-943) to decompose the baseline into source and
# blend flux.  NNLS is an iterative active-set method over LAPACK
# least-squares, so Accelerate (macOS) and OpenBLAS (Linux) converge slightly
# differently.  Its output feeds `f_total` and `q_source` as SEEDS, SCALES
# AND BOUNDS -- so the raw <-> value TRANSFORM is itself platform-dependent
# and the same raw point maps to a slightly different physical value.  That
# is why `POT:logit_uniform_prior.mulensinstrument.q_source`, a
# bounds-dependent jacobian term, is among the movers.
#
# The honest statement is therefore narrower and more useful than "float
# noise": the model's CONSTRUCTION is platform-dependent at the ~1e-9
# relative level, through a build-time linear solve that sets prior support.
# Statistically irrelevant, genuinely real, previously invisible.  Filed as
# its own item; fixing it would mean pinning the flux decomposition rather
# than re-solving it on every build.
#
# The tolerance is sized to THAT mechanism -- LAPACK-level disagreement in a
# build-time solve -- rather than to whatever CI happened to produce.  Worst
# observed: 6.2e-09 relative, 3.2e-05 absolute.  A real model change is
# orders away: the event-rate copy that motivated this instrument was 2.8
# nats.
TERM_RTOL = 1e-6
TERM_ATOL = 1e-3

# The STRICT tier, used only on the machine that recorded a fixture (see
# is_reference_platform).  NOT zero, and that is a measurement rather than a
# hedge: the generator's own --check is exact equality, and on this machine
# 12 of the 13 fixtures reproduce exactly while OGLE_0383LD's
# RV:mulensinstrument.model comes back 26832.036090685935 ->
# 26832.03609068592 -- 1.5e-11 absolute, 5.4e-16 relative, the same delta on
# every run.  So that one recorded value is about an ulp stale relative to
# the current code, and a zero tolerance would fail the reference platform
# against its own fixtures.
#
# 1e-14 is a few ulp at these magnitudes: still EIGHT orders tighter than
# the cross-platform tier, so it restores the regression sensitivity that a
# single loose tolerance gives up, while tolerating the last-bit drift that
# a pre-split recording legitimately carries.
REFERENCE_RTOL = 1e-14
# A denormal floor, strict tier only.  Some bound potentials sit at ~1e-220
# (CI saw POT:low_bound.mulensevent.mu_rel_mag at -2.0e-220), where a
# RELATIVE test is meaningless -- the same trap as the delta dump's 266%
# outlier, whose absolute delta was 3.5e-22.  1e-30 nats is far below
# anything physical and cannot hide a real term.
REFERENCE_ATOL = 1e-30

# Fast, deterministic, symbolic-PSPL: the instrument runs on these every time.
# Both live in GROUP_B, so the unmarked instrument tests are in file B.
UNMARKED = {"ob08092", "ob140939"}

# THE PARTITION.  Two lists of fixture NAMES (the basename of the recorded
# JSON), balanced on the per-test CI durations of run 34888667878:
#
#   GROUP_A  433 worker-s   ob09020 141, the KMT-2019-BLG-1806 family 164
#                           (95 + 34 + 34), the DC2018_128 family 128
#                           (25 + 19 single-counted, 58, 26)
#   GROUP_B  440 worker-s   ob140939 92 (48 reconcile + 25 replay + 19
#                           term names), ob161003 92 (52 replay + 24
#                           collapse + 16 scalar), ob170114 89, ob08092 78,
#                           OGLE_0383LD 46, ob07224 43
#
# Families are kept together (the three DC2018_128 configs, the three
# KMT-2019-BLG-1806 configs) so a reader looking for one example's replays
# finds them in one file; the balance came out within 2% anyway.  Every
# fixture-specific test lives in the file whose group holds its fixture.
GROUP_A = (
    "DC2018_128",
    "DC2018_128.2",
    "DC2018_128_hpc",
    "KMT-2019-BLG-1806",
    "KMT-2019-BLG-1806_nt24",
    "KMT-2019-BLG-1806_nt8long",
    "ob09020",
    "ob140939_today",
)
GROUP_B = (
    "OGLE_0383LD",
    "ob07224",
    "ob08092",
    "ob140939",
    "ob161003",
    "ob170114",
)


def fixture_files():
    # presplit/ holds the stage-0 ob161003 recording for the reconciliation
    # test in file B -- a reference, not a replay target, so the top-level
    # glob deliberately does not descend into it.
    return sorted(glob.glob(os.path.join(FIXTURES, "*.json")))


def fixture_names():
    return [os.path.splitext(os.path.basename(p))[0] for p in fixture_files()]


def load(path):
    with open(path) as fh:
        return json.load(fh)


def load_fixture(name):
    return load(os.path.join(FIXTURES, name + ".json"))


def build(fixture, extra_params=None, edit_config=None):
    """Build a fixture's example; ``edit_config(cfg)`` may adjust the parsed
    config in place first (e.g. a historical recording's model switch)."""
    cfg_path = os.path.join(ROOT, fixture["config"])
    par_path = os.path.join(ROOT, fixture["params"])
    cwd = os.getcwd()
    try:
        os.chdir(os.path.dirname(cfg_path))
        with open(cfg_path) as fh:
            cfg = yaml.safe_load(fh)
        with open(par_path) as fh:
            par = yaml.safe_load(fh) or {}
        if extra_params:
            par.update(extra_params)
        if edit_config is not None:
            edit_config(cfg)
        system = System(cfg, par)
        system.prepare()
        return system, system.build_model()
    finally:
        os.chdir(cwd)


def replay_cases(group):
    """One param per fixture in ``group`` that exists on disk.

    Restricted to the fixtures PRESENT so that a group naming a fixture
    someone deleted parametrizes nothing for it rather than failing every
    file at collection; the partition test in file A is where a mismatch
    between the groups and the directory is reported, once and by name.
    """
    present = set(fixture_names())
    return [pytest.param(name, id=name) for name in group if name in present]


def check_recorded_decomposition(name):
    """The body of the replay gate, shared by both files.

    Given a fixture recorded before the split, when the example is rebuilt
    and decomposed, every term must match.  Evaluated at the fixture's STORED
    start, not at this machine's own solved one, so a cross-machine failure
    means the likelihood function differs rather than the solver -- see
    TERM_RTOL above.
    """
    # ARRANGE
    fixture = load_fixture(name)
    system, model = build(fixture)

    # ACT -- replay the STORED start, so this machine and the recording
    # machine evaluate identical parameter values.
    parts, _, reconciles, _ = decompose(system, model, fixture["start"])
    assert reconciles, "the instrument stopped reconciling; fix it first"

    # Record EVERY term's delta, in tolerance or not, so CI on a
    # second platform can answer whether the LAPACK/nnls difference
    # behind 3.14.20 is directional or scatter.  `compare` below
    # reports only terms that EXCEED tolerance, and on macOS none
    # do -- which is precisely why it cannot answer the question.
    record_deltas(
        name,
        [
            (term, fixture["terms"][term], parts[term])
            for term in sorted(fixture["terms"])
            if term in parts
        ],
    )

    # TWO TIERS (review 3.14.20).  On the machine that RECORDED this
    # fixture, hold it to bit identity: a single tolerance sized to the
    # worst cross-platform difference (rtol 1e-6) is also blind to any
    # regression smaller than that, everywhere, permanently -- a real
    # 1e-4 nat change on the reference machine would pass.  Elsewhere,
    # hold it to the physics tolerance, because the platforms genuinely
    # differ: macOS builds on accelerate and Linux on scipy-openblas,
    # scipy.optimize.nnls disagrees between them at build time, and that
    # sets seeds, scales AND bounds.  Measured on PR #246's macOS job:
    # 786 of 925 terms bit-identical, largest absolute difference
    # 2.2e-06 nats, signs mixed 74/65 (scatter, not a directional
    # offset).  For scale, 0.1 sigma on a 1-D Gaussian is ~5e-3 nats.
    #
    # A fixture with no fingerprint predates this and takes the loose
    # tier: an old recording gets the physics bound rather than a
    # bit-identity claim nobody measured.
    reference = is_reference_platform(fixture)
    rtol, atol = (
        (REFERENCE_RTOL, REFERENCE_ATOL)
        if reference
        else (TERM_RTOL, TERM_ATOL)
    )

    moved, appeared, vanished = compare(
        fixture["terms"], parts, atol=atol, rtol=rtol
    )

    # ASSERT -- naming the TIER, because the two mean very different
    # things: a term moving by 5e-16 is a real finding on the reference
    # machine and noise anywhere else.
    tier = (
        f"the REFERENCE tolerance rtol={REFERENCE_RTOL} "
        f"(EXOZIPPY_ACCEPTANCE_STRICT is set and the fingerprint matches)"
        if reference
        else f"the physics tolerance (rtol={TERM_RTOL}, atol={TERM_ATOL})"
    )
    assert not (moved or appeared or vanished), (
        f"held to {tier}\n"
        f"moved={moved}\nappeared={appeared}\nvanished={vanished}"
    )
