# Microlensing conventions

`src/exozippy/components/mulensing/`: the sky frame, the origins, the parallax signs, and
the binary geometry -- stated once, each claim tied to the code that implements it and the
test that pins it, plus the mappings onto the conventions used by other codes and papers.

Read this before comparing an EXOZIPPy microlensing parameter to a published one, before
"fixing" a sign, and before writing a converter between EXOZIPPy and any other modelling
code. Related: `src/exozippy/skyframe.md` (the frame itself, and the one owner of the
projection onto it), `src/exozippy/components/mulensing/mulensing.md` (the flux likelihood,
the seeding, and the lens/source body rules).

## The two artifacts, and which one is normative

This file is the **normative** list. The Conventions section of paper III
(`paper3_microlensing.tex`, in the paper's own repository) carries the *same* claim list in
the paper's register, with the same identifiers. The identifiers are the anti-drift device:
a claim may be reworded in either place, but an identifier must mean the same thing in both,
and a claim added to one must be added to the other under the same identifier. There is no
generator and no test enforcing that.

The split of labour is: **this file names the code**, the paper names the
**literature**. Nothing in the paper section should assert a convention that has no
identifier here, and nothing here should be a bare claim without a file or a test beside
it.

Being a separate repository, the paper cannot ride the same commit, so the rule is simply
that **a rule is not finished until both carry it**: make the matching edit in the paper and
name that paper commit in this one. The paper is not licensed to run ahead -- it did once,
and the drift lasted exactly as long as it took somebody to notice.

## The identifiers

Each rule is `C<x>.<y>`: `x` names the TOPIC, one per numbered section below, and `y`
numbers the rules within it. A new rule joins its topic as the next `y` without renumbering
anything else; a new topic is the next `x`; a topic that outgrows one level divides as
`C<x>.<z>.<y>`. Every identifier contains a dot, so it cannot be confused with the flat
numbers used before.

Until 2026-12 the rules were numbered flat, `C1`...`C31`, in the order they were written.
Commits, PRs, issues and generated run records from before then (for example the
`comparison_alpha.csv` files under `examples/DC2018/sweep*/`) use the old numbers:

| old | new | old | new | old | new | old | new |
|---|---|---|---|---|---|---|---|
| C1 | C1.1 | C9 | C3.2 | C17 | C8.1 | C25 | C5.2 |
| C2 | C1.2 | C10 | C3.3 | C18 | C8.2 | C26 | C5.3 |
| C3 | C1.3 | C11 | C3.4 | C19 | C8.3 | C27 | C5.4 |
| C4 | C2.1 | C12 | C4.1 | C20 | C8.4 | C28 | C5.5 |
| C5 | C2.2 | C13 | C4.2 | C21 | C8.5 | C29 | C7.1 |
| C6 | C2.3 | C14 | C4.3 | C22 | C8.6 | C30 | C6.1-C6.4 |
| C7 | C2.4 | C15 | C4.4 | C23 | C4.6 | C31 | C8.7 |
| C8 | C3.1 | C16 | C4.5 | C24 | C5.1 | | |

The old C30 was split into four rules: the shift itself (C6.1), the finite-source and
multiple-lens centroid (C6.2), the blended centroid (C6.3) and catalog solutions (C6.4).
The renumbering moved no claim's content. Paper commits: `853b005` and `4debe14`
(2026-12-10, the scheme and the astrometric topic), `23bc650` and `ecb5519` (2026-12-14,
the last old-style references in the paper's prose, `273eae7`, which dropped the
review notes, and `ee6f271`, from the review). The `C<x>.<z>.<y>` subdivision is a rule for
maintaining this list; the paper does not describe it because no topic uses it yet.

## Notation used below

`N` and `E` are the North and East components of a sky-plane vector. `mu_rel` is always
the LENS relative to the SOURCE (C2.4). `theta_E` is always the angular Einstein radius of
the TOTAL lens mass (C4.2). `phi_pi = atan2(pi_E_E, pi_E_N)` is the position angle of the
relative motion, East of North.


## 1. The sky-plane frame

### C1.1 -- the axes

    +X = North      (plotted up)
    +Y = East       (plotted left)
    +Z = distance   (growing away from the observer)

This is **left-handed as a set of physical directions** (`X x Y = -Z`), deliberately. It is
the only labelling that simultaneously satisfies the textbook definitions of the Keplerian
elements and preserves the standard Euler application `Rz(bigomega) Rx(inc) Rz(omega)`:
`bigomega` comes out as the position angle of the ascending node measured East of North,
`omega` is the argument of periastron of the orbit it names, and `dZ/dt` is the radial
velocity with positive = receding. A right-handed relabelling breaks one of the three.

- Implemented in: `src/exozippy/skyframe.py` (module docstring), `Orbit.get_sky_position`,
  `Orbit.get_radial_velocity`.
- Pinned by: `tests/test_skyframe.py::test_keplerian_sky_and_rv_are_left_handed`, which
  builds the orbit from the raw Euler rotation with the axes labelled `(N, E, Z)` and
  checks all three claims; and
  `tests/test_skyframe.py::test_primary_transit_puts_the_planet_in_front`, which fixes the
  sign of `+Z`.

### C1.2 -- the positive rotation sense is North through East

Every angle on the sky in this codebase -- position angles, `bigomega`, `phi_pi`, `alpha`
(C4.4) -- increases from North toward East. On a sky plot drawn with **North up and East to
the left** that is counterclockwise, which is why the astrometry sky panels invert the
horizontal axis (`astrometryinstrument.py`, `meta["x_inverted"] = True  # East to the
left`).

Skowron+2011 Section A.6 states the same thing as "all coordinate systems are
right-handed, either in two dimensions [(N,E), ...]": `(N, E)` is a right-handed 2-D pair,
so `N -> E` is the positive sense. C1.1's left-handedness and C1.2's right-handed `(N, E)` pair
are not in conflict -- C1.1 is about the 3-D triple including the line of sight, C1.2 about the
2-D sky plane alone.

- Pinned by: the position-angle assertion inside
  `tests/test_skyframe.py::test_keplerian_sky_and_rv_are_left_handed` (at
  `omega + f = 0` the body sits at `PA = bigomega` exactly).

### C1.3 -- the basis

`skyframe.sky_basis(ra, dec)` returns the spherical tangent basis in ICRS/J2000 equatorial
XYZ, with `ra`/`dec` in radians:

    u_hat = ( cos dec cos ra,  cos dec sin ra,  sin dec)
    e_hat = (-sin ra,          cos ra,          0      )
    n_hat = (-sin dec cos ra, -sin dec sin ra,  cos dec)

This is the same basis MulensModel's `Coordinates` builds as
`east = normalize(z_hat x u_hat)`, `north = u_hat x east`, to within 1 ulp -- so the Op path
and the symbolic path share one line of sight by construction, not by coincidence.

- Pinned by: `tests/test_skyframe.py::test_sky_basis_is_the_spherical_tangent_basis`,
  `::test_cross_product_construction_agrees`.

ASCII picture of the sky plane as EXOZIPPy plots it (only the POSITIVE half-axes carry
arrowheads):

                              N (+X)
                                ^
                                |
                                |
            E (+Y) <------------o
                                |
                                |

    +Z points AWAY from the reader, into the page: the observer is in
    front of the page and the source behind it.  So the triple is
    left-handed, X x Y = -Z.

    Positive angles (PA, bigomega, phi_pi, alpha) rotate N -> E, i.e.
    counterclockwise AS DRAWN.

---

## 2. Origins, epochs, and observers

### C2.1 -- times are BJD_TDB

Every epoch entering the microlensing model -- data times, `t_0`, `t0_par` -- is BJD_TDB.
Files in another time system are converted at load by the shared `Instrument._read_data`
machinery (`time_scale:`, `time_frame:`, `time_offset:`); see
`src/exozippy/components/instrument.md`. (Microlensing used to carry one extra rule: the
MMEXOFAST hand-off, which read the raw files itself, refused to combine with a time spec.
The hand-off was removed 2026-10-01; the peak finder reads the CONVERTED times, so the rule
went with it. `examples/DC2018/convert_mmexofast_json.py` keeps the refusal for the JSONs
it converts.)

A BJD_TDB tag is the light's arrival time at the solar-system barycenter. The lens-source
motion is uniform in that clock, so the trajectory term `(t - t_0)/t_E` takes the tag as
is. The OBSERVER, however, received that light earlier, at its own coordinate time
`jd = bjd - (r_obs . n_hat)/c` (the Roemer delay, up to 8.3 min; `n_hat` toward the source),
and that is the instant its position enters the parallax terms. Every observer-position
lookup therefore goes through `ephemeris.observer_position_at_reception`, which solves that
fixed point with the observer's OWN position (a spacecraft's from its ephemeris file) and
only then calls `get_observer_position`, whose argument is the coordinate time. Placing the
Earth at the tag itself puts it 1e-4 AU too far along its orbit: 1e-4 of the parallax
signal, 2e-5 `theta_E` on a `pi_E = 0.2` event (review 1.10.13). The two time arguments are
what VBMicrolensing's `ComputeParallax` keeps apart for its BJD_TDB input (`t_in_BJD`, >= 5.7), and
what BAGLE 1.0.5 does not (it places the Earth at its geocentric tag and leaves the
trajectory on it, the opposite face, 1.4e-4 `theta_E` on the same event). Spacecraft `.eph`
files tabulate the coordinate time of the state (Horizons' `datetime_jd`), i.e. the
observer's `JD_TDB`, not a BJD.

- Pinned by: `tests/test_ephemeris_reception_instant.py` -- the reception instant against
  astropy's own barycentric light-travel time, and the delay itself against the one
  VBMicrolensing adds to its trajectory time when told its tags are JD (`t_in_BJD` off,
  `pi_E = 0`), which since VBMicrolensing 5.7 (barycentric reference table) matches
  astropy's barycentric delay, and ours, to 1 ms.

### C2.2 -- the geocentric frame, anchored at `t0_par`

Parameters live in the Skowron+2011 geocentric inertial frame: the frame moving with
Earth's **position and velocity** at the fiducial epoch `t0_par`. `t0_par` is a
configuration choice, never a fitted parameter. `MulensInstrument._resolve_t0_par_final`
picks it in the order explicit `mulensevent: t0_par:` > user `source.0.t_0` initval > seed-0
`t_0` (the peak finder's) > median data time.

`t_E` and the DIRECTION of `pi_E` are geocentric quantities and therefore depend on
`t0_par`; `|pi_E|`, `theta_E`, `s`, `q` and `rho` do not. The star components' `pm_ra` /
`pm_dec` are barycentric observables, so `physics.calc_mu_ra_rel_geo` /
`calc_mu_dec_rel_geo` apply the Gould (2004) conversion
`mu_geo = mu_helio - pi_rel * v_earth_perp(t0_par) / AU` before `t_E` and `pi_E` are formed.

The frame's anchors are built by `MulensEvent.geocentric_frame`: the Earth's barycentric
position at the instant it received the light tagged `t0_par` (C2.1), and its PHYSICAL
velocity, `d(position)/d(coordinate time)`, by a central difference of +/-0.05 d about that
instant (relative error `(omega h)^2/6 = 1.2e-7`). The step is a convention, not a
numerical detail: the velocity cancels exactly in `u(t)` (the rectilinear term and the
deviations use the same one), but it sets the reported `t_E` and the direction of `pi_E`,
and a `(t_0, u_0)` quoted by another code is comparable only in a frame spanned by the same
velocity -- a 0.5 d step (1.2e-5) was the last 7e-7 `theta_E` between EXOZIPPy and BAGLE
on the Lu et al. 2026 Figure 12 event before it was matched.

- Pinned by: `tests/test_mu_rel_geo.py::test_mu_geo_sign_matches_first_principles_trajectory`
  (the flipped sign changes `t_E` by tens of percent at `pi_rel ~ 0.35 mas`).
- Reported by: the shared `table_note` on `t_E` / `mu_*_rel_geo` in `Lens.register_parameters`.

### C2.3 -- observer positions arrive as geocentric DEVIATIONS

`MulensInstrument._abs_to_delta` converts each observer's absolute barycentric position to

    delta(t) = xyz_obs(t) - [xyz_earth(t0_par) + v_earth(t0_par) * (t - t0_par)]

in AU, ICRS/J2000 equatorial. **Both** magnification backends -- the symbolic PSPL formula
and the VBMicrolensing / MulensModel Ops -- consume exactly this array, so the two are
interchangeable on this input, and a satellite is "just another observatory"
(Yee et al. 2015 Section 3): its deviation is simply large (~1-2 AU for Spitzer) where
Earth's is small (annual parallax). Rows of zeros mean no parallax.

- Pinned by: `tests/test_pspl_symbolic_vs_op.py::test_pspl_symbolic_vs_op_with_annual_parallax`
  and `::test_pspl_symbolic_vs_op_with_satellite_offset` -- each asserts symbolic == Op to
  `1e-6` AND that the magnification actually responds to the deviations (the second half is
  the regression for the 2026-08-08 bug in which the Op subtracted the actual ephemeris and
  so deleted annual parallax entirely).

### C2.4 -- all relative motion is LENS relative to SOURCE

    mu_ra_rel  = lens_pm_ra  - source_pm_ra
    mu_dec_rel = lens_pm_dec - source_pm_dec
    pi_rel     = 1000/d_lens - 1000/d_source     (mas, with d in pc)

- Implemented in: `mulensing/symbolic_physics.py` `RELATIONS`.
- This is Skowron+2011 Section A.6's rule verbatim: "all relative motion conventions are defined by
  the motion of the lens (with the source thought of as fixed)".

---

## 3. The source trajectory and the parallax sign

### C3.1 -- the parallax vector

    pi_E = (pi_E_N, pi_E_E) = (pi_rel / theta_E) * mu_hat_rel,geo
    |pi_E| = pi_rel / theta_E
    phi_pi = atan2(pi_E_E, pi_E_N)  = the position angle of the lens's motion
                                      relative to the source, East of North

- Implemented in: `mulensing/physics.py` `calc_pi_E_N` (takes `mu_dec_rel_geo`),
  `calc_pi_E_E` (takes `mu_ra_rel_geo`); the `_geo` inputs are C2.2's conversion.
- `star.pm_ra` is `mu_alpha cos(delta)` (East-positive) throughout, so `pi_E_E` really is
  the East component and no `cos(dec)` factor is missing anywhere.

### C3.2 -- the trajectory, from first principles

Write `tau_hat = mu_hat_rel,geo` and let `beta_hat` be `tau_hat` rotated **+90 degrees in
the East-of-North sense** (C1.2). Then the LENS-minus-SOURCE angular separation, in units of
`theta_E`, is

    dtheta(t) = u_0 * beta_hat
              + [(t - t_0)/t_E] * tau_hat
              - (pi_rel/theta_E) * (delta_N, delta_E)

-- everything in `(N, E)` components, with
`(delta_N, delta_E) = observer_sky_offset(...)` in AU and `pi_rel` in mas per AU of
observer displacement (the standard microlensing shorthand; the code writes exactly
`-(pi_rel/theta_E) * delta_n` and likewise for E). Rotating that last term onto
`(tau_hat, beta_hat)` is what gives C3.3's two scalar equations. Two consequences worth
stating plainly:

- `u_0` is the coefficient of `beta_hat`, so **`u_0 > 0` means the lens passes the source on
  the lens's right** -- exactly Skowron+2011 Section A.6's sign rule.
- `A(u)` depends only on `|u|`, so the sign of `u_0` is observable only through parallax;
  see C4.6.

- Pinned by: `tests/test_skyframe.py::test_microlensing_trajectory_matches_3d_geometry`,
  which rebuilds `dtheta(t)` from raw 3-D geometry with a real Earth ephemeris and matches
  `Lens.get_magnification`'s `|u(t)|` to `1e-12`, while the MIRRORED `beta` convention is
  wrong by `O(0.1)`. Both the `tau` sign and the `beta` sign are pinned by that one
  assertion, which makes it a **handedness** test rather than a magnitude test, and it is
  the only absolute pin on the sense of `u_0` (the MulensModel parity tests pass `u_0`
  straight through to MulensModel and so cannot see an agreed-upon flip).

### C3.3 -- the parallax signs, written out BOTH ways

This is the single most-confused item in this file, and the confusion is not about the
physics: it is about **which offset the symbol `delta` names.** There are two, they are
exact negatives, and both spellings appear in the codebase because both appear in the
literature.

With `(delta_N, delta_E) = skyframe.observer_sky_offset(...)`, the **observer's own**
projected offset (what `Lens.get_magnification` uses):

    tau(t) = (t - t_0)/t_E - delta_N * pi_E_N - delta_E * pi_E_E
    u(t)   = u_0           + delta_N * pi_E_E - delta_E * pi_E_N

With `(D_N, D_E) = skyframe.parallax_factors(...) = -(delta_N, delta_E)`, the apparent
displacement **of the source** per unit parallax (what MulensModel calls `delta` and what
`op.VBMDirectMagOp._deltas` caches):

    tau(t) = (t - t_0)/t_E + D_N * pi_E_N + D_E * pi_E_E
    u(t)   = u_0           - D_N * pi_E_E + D_E * pi_E_N

The two displays are the same equations. **"Minus on the East terms" is not a
convention-free statement** and should not be repeated without saying which offset is
meant: in the first display `tau` carries a minus on BOTH N and E, in the second it carries
a plus on both. The shorthand "minus on the East terms, per Gould 2004 / Yee+2014" has
circulated in this project's notes and in review text; retire it -- it names neither offset
and is not true of `tau` under either reading. Quote one of the two displays above instead.

- Implemented in: `Lens.get_magnification` (symbolic, first display) and
  `op.VBMDirectMagOp._compute` + `_deltas` (numeric, second display).
- Byte-for-byte the same as MulensModel `Trajectory._project_delta`
  (`delta_tau = dN*pi_E_N + dE*pi_E_E`, `delta_beta = -dN*pi_E_E + dE*pi_E_N`) with
  MulensModel's `_get_delta_annual` / `_get_delta_satellite`, both of which negate the
  observer position on projection. Solutions from MMEXOFAST, which calls MulensModel (the
  DC2018 and KMT-2019-BLG-1806 configs were converted from its JSONs; EXOZIPPy no longer
  calls it), therefore carry `pi_E_N`, `pi_E_E` in this convention and drop straight in.
- Pinned by: `tests/test_pspl_symbolic_vs_op.py` (all three tests) and
  `tests/test_vbm_direct_vs_mulensmodel.py`.
- The stakes are not academic. Earth's annual deviation is `~0.003 AU`, so a sign error
  there barely moves a ground-only fit; Spitzer's projected deviation is `~0.125 AU`, where
  the same error gave `A = 1.91` against `1.77` near peak -- an 8% error, against
  photometry good to ~0.1%. So the sign is effectively untestable on ground data alone and
  immediately fatal with a satellite, which is why this is pinned by a test rather than by
  a fit looking healthy.

### C3.4 -- the two offsets differ by a sign because they are DIFFERENT QUANTITIES

`observer_sky_offset` and `parallax_factors` do not carry different conventions.
`observer_sky_offset` is where the OBSERVER moved;
`parallax_factors` is where the SOURCE appears to move, which for an observer displaced by
`R` looking at a source at distance `d` is `-R/d`. `skyframe.parallax_factors` is therefore
*defined* as the negative of the other rather than written out a second time. Microlensing
consumes the first, `astrometryinstrument` consumes the second (as `+ plx * P_E`), and that
is the whole of the apparent "sign disagreement" between the two components.

- Pinned by: `tests/test_skyframe.py::test_parallax_factors_are_the_negated_offset` (the
  exact-negative relation) and `::test_parallax_factors_match_first_principles_displacement`
  (that `parallax_factors` really is the apparent source displacement, computed in 3-D).

---

## 4. Binary and multiple lenses

### C4.1 -- the origin is the lens CENTER OF MASS

`t_0` and `u_0` are the time and separation of the source's closest approach to the lens
**center of mass**, for any number of lens bodies. `op.VBMDirectMagOp._magnify` builds the
lens positions with the primary at the origin and then shifts by `pos -= m @ pos`; the
source coordinates are not shifted, so they are COM-referenced. The single-companion branch
hands `(s, q, x, y)` to VBMicrolensing, which is COM-centred by the same convention.

Skowron+2011 Section A.6 requires the "system center" to be stated explicitly; this is ours.

### C4.2 -- lengths are in Einstein radii of the TOTAL lens mass

`theta_E**2 = kappa * M_lens,total * pi_rel`, and `t_E`, `rho`, `s` and `pi_E` all inherit
that normalization. For a multi-body lens `Lens.register_parameters` swaps `mlens_total`
(the sum of every lens body's mass) into `theta_E`'s dependency chain in place of the
primary's mass. This matches the published parameterization.

`s` itself is derived: `log_s` is the sampled coordinate and `s = 10**log_s`, which makes
the close/wide degeneracy the exact reflection `log_s -> -log_s` (`|J| = 1`).

### C4.3 -- `q = m_companion / m_primary`, and `q > 1 is LEGAL`

"Primary" is the **first entry of the lens block's `lenses:` list** -- a slot label, not a
mass ordering. `physics.calc_q` divides each companion's mass by the primary's, and
`lens.q`'s bounds are `[1e-8, 100]` with the defaults.yaml comment saying why: "q > 1 is
legal -- it is the same geometry with the two bodies relabelled."

Consequences when reading a published value:

- Most papers adopt the convention that the primary is the **more massive** body, so their
  `q <= 1`. If EXOZIPPy's `lenses:` list puts the lighter body first, the published `q`
  must be inverted before it is used as a seed -- and `alpha` shifted by 180 degrees (C8.3).
- `examples/ob161003` is the shipped case: `q = 1.188`, i.e. the "companion" (`LensB`) is
  the more massive body, matching Jung et al. (2017) Table 1 as published.
- The magnification backends do not care. MulensModel and VBMicrolensing put the body of
  mass `1/(1+q)` at negative `x` and the body of mass `q/(1+q)` at positive `x`, whichever
  is heavier.

### C4.4 -- `alpha`

**`alpha_j` is the angle from the primary-to-companion-j axis to the direction of
lens-source relative motion (`tau_hat`), measured counterclockwise (North through East).**

Operationally, in the trajectory frame whose `+x` is `tau_hat` and whose `+y` is `beta_hat`
(C3.2), with the origin at the lens center of mass:

    source:       ( -tau, -u )
    companion j:  s_j * ( cos alpha_j, -sin alpha_j )   relative to the primary

`op.VBMDirectMagOp` uses that layout directly for `n_companions >= 2`; for a single
companion it rotates by `alpha` into the lens-axis frame instead
(`x = -tau*cos a + u*sin a`, `y = -tau*sin a - u*cos a`), which is algebraically identical
and is character-for-character MulensModel's `Trajectory._get_xy`.

Note that the source *moves* along `-tau_hat`: `tau_hat` is the direction the LENS moves
relative to the source. Measuring `alpha` to the source's own direction of travel instead
is the single commonest source of a 180-degree offset in the literature (C8.5).

- Every companion's `alpha_j` is measured from the same `tau_hat`, so an N-body lens has one
  `alpha` per companion and no chained angles.
- Pinned by: `tests/test_vbm_direct_vs_mulensmodel.py::test_vbm_direct_matches_mulensmodel_binary_with_parallax_and_ld`
  and `::test_vbm_direct_matches_mulensmodel_binary_point_source` (the direct path against
  MulensModel, over randomized draws -- "any convention drift ... shows up here as a
  magnification mismatch far above floating-point noise"), plus
  `::test_multi_lens_frame_reduces_to_binary`, which is what pins the N-body layout against
  the binary rotation.

### C4.5 -- `alpha` is sampled as an unconstrained pair, unless the light curve pins it

`alpha = arctan2(yalpha, xalpha)` (`physics.calc_alpha`), with `xalpha` and `yalpha` the
sampled coordinates. The angle therefore never wraps and needs no periodic boundary. A user
seeding `lens.<name>.alpha` in degrees is propagated to the pair by the relaxation engine.
`alpha`'s user unit is degrees and its internal unit is radians; both magnification
backends take degrees, which is what `Lens._alpha_deg` converts to.

Where the light curve measures `alpha` to better than 0.1 rad (5.7 deg) at the start, the
pair's posterior is a narrow ray from the origin that a diagonal metric cannot straighten, so
`alpha` itself is sampled instead, uniform on a full turn centered on the start -- its one
boundary opposite the start, where a measured posterior has no mass. The switch is automatic
and announced with a warning; `fitalpha:` on the companion's lens block overrides it
(`src/exozippy/angles.py`; `components/parameter.md`, "A MEASURED angle is sampled
directly"). Either way this is a parameterization choice and not a convention: the prior on
`alpha` is uniform in both, and the reported `alpha` means C4.4.

### C4.6 -- the discrete degeneracies, and what they do to the signs

- **`(u_0, alpha) -> -(u_0, alpha)`** is EXACT for a static binary with no parallax
  (Skowron Eq. A12). This is why `alpha` and the sign of `u_0` can only ever be established
  together.
- **The ecliptic degeneracy**: `(u_0, pi_E_perp) -> -(u_0, pi_E_perp)` for a point lens
  (Skowron Eq. A6) and `(u_0, alpha, pi_E_perp) -> -(u_0, alpha, pi_E_perp)` for a static binary
  (Skowron Eq. A13). Approximate, but strong for bulge sources, which is why the point-lens
  `examples/ob140939` seeds all four Yee et al. (2015) basins rather than one.
- **Close/wide**: `log_s -> -log_s` (C4.2). Sampling `log_s` makes it an exact reflection of
  the domain onto itself.
- `U_0_FLOOR` is applied to `|u_0|` with the sign kept
  (`physics.apply_u_0_floor` / `floor_u_0_value`), precisely so the first of these stays
  exact.

---

## 5. Orbital motion and the Keplerian elements

### C5.1 -- lens orbital motion: `ds_dt`, `dalpha_dt`, and the gamma identities

**Every companion moves on its own orbit, or not at all** (review 8.6.33): companion `j`'s
`orbit:` names an orbit whose `type:` sets its mode, any number of companions may move, and
a companion without one is static (zero rates) beside moving ones.

**The linear mode is definitional.** Per companion `j`, with `t0_par` the same anchor the
parallax uses (C2.2; Skowron Eq. A17 recommends `t_0,kep = t_0,par`, which is what makes the
orbital and parallax terms composable):

    s_j(t)     = s_j0     + ds_dt_j     * (t - t0_par)/365.25
    alpha_j(t) = alpha_j0 + dalpha_dt_j * (t - t0_par)/365.25

`ds_dt` is in Einstein radii of the TOTAL mass (C4.2) per YEAR; `dalpha_dt`'s internal unit
is rad/yr and its user unit deg/yr -- the identity mapping to MulensModel's `ds_dt` /
`dalpha_dt` (C8.2 extends to both), and Skowron's own Section 3.3.1 parameterization up to
the sign vocabulary below.

**The straight-line mode is its first-order twin** (orbit `type: constant_velocity`).  The
same rates define, at `t0_par`, the companion's position and velocity in the trajectory
frame of C4.4, and the straight-line mode holds that velocity constant:

    r_j(t) = r_j0 + v_j * (t - t0_par)/365.25
    r_j0   = s_j0 (cos alpha_j0, -sin alpha_j0)
    v_j    = ds_dt_j (cos alpha_j0, -sin alpha_j0) - s_j0 dalpha_dt_j (sin alpha_j0, cos alpha_j0)

with `s_j(t) = |r_j(t)|` and `alpha_j(t)` the angle of `r_j(t)` in C4.4's placement.  It is
the linear mode's position and velocity AT `t0_par`, so `gamma_par`, `gamma_perp` (below),
beta (A19) and every sign rule here carry over unchanged; the two modes differ at second
order, where the linear mode keeps rotating (acceleration `-s_j0 dalpha_dt_j^2` radially and
`2 ds_dt_j dalpha_dt_j` tangentially at `t0_par`) and the straight line does not.  Neither
MulensModel nor VBMicrolensing has a straight-line mode.

**Skowron's gamma vocabulary maps onto these with ONE minus sign, and it is not optional:**

    gamma_par_j     = ds_dt_j / s_j0
    gamma_perp_j    = -dalpha_dt_j      [rad/yr]
    d(PA_axis_j)/dt = +gamma_perp_j = -dalpha_dt_j

with `PA_axis_j` the position angle of the primary -> companion `j` axis.

The identity `gamma_perp = -dalpha/dt` is Skowron+2011 Appendix A.4 verbatim, and their
Section 3.3.1 writes the linear expansion as `alpha(t) = alpha_0 - gamma_perp (t - t0_par)`.
It is also a one-line consequence of C4.4/C8.4: `alpha = phi_pi - PA(axis)` with `tau_hat`
fixed, so `alpha` runs OPPOSITE to the axis's own position angle.  `gamma_perp` is therefore
the axis's physical sky rotation rate, positive in the C1.2 sense (North through East) --
`(gamma_par, gamma_perp)` is "right-handed ... just like (N, E)" (A.4), and no handedness
correction relates it to our frame: C1.1's left-handed triple and Skowron's right-handed one
differ only in which way the THIRD axis points, and that flip cancels the handedness label
flip identically in the sky plane, the only plane `alpha` and `gamma_perp` live in.

**Never quote a sign for `dalpha_dt` or `gamma_perp` without stating `sign(u_0)`.**  The
orbiting-binary ecliptic degeneracy (Skowron Eq. A16, the C4.6 mirror extended to orbital
motion) reverses all four together:

    (u_0, alpha, pi_E_perp, gamma_perp) -> -(u_0, alpha, pi_E_perp, gamma_perp)

For OGLE-2009-BLG-020 itself (their Eq. 16, near-equinox peak) `pi_E_perp ~ pi_E_N`.  A
mirror seed must flip all four or it is a different (and usually terrible) model, not the
degenerate partner.

**The keplerian mode projects an orbit through the same definitions**: with
`delta_j(t) = (dE, dN)` companion `j`'s offset from the primary in Einstein radii
(`Orbit.state_vectors` of companion `j`'s own orbit, scaled by `a / (D_L * theta_E)`) --
which is why that orbit must pair exactly the lens primary with companion `j` (`Lens`
raises otherwise; a hierarchical orbit is 8.6.33 phase 2),

    s_j(t)      = |delta_j(t)|
    PA_axis(t)  = atan2(dE, dN)
    alpha_j(t)  = phi_pi - PA_axis(t),   phi_pi = atan2(pi_E_E, pi_E_N)

That form is ABSOLUTE, and deliberately so: **no `t0_par` anchor enters and there is no
`alpha_j0` term**, because C4.4/C8.4's `alpha` simply IS `phi_pi - PA(axis)` evaluated at
every epoch rather than once.  Its time derivative is the `d(PA_axis)/dt = -dalpha/dt`
rule above, so the linear and keplerian modes agree by construction rather than through a
fitted offset.  (An anchored spelling `alpha_j0 - [PA_axis(t) - PA_axis(t0_par)]` is
algebraically the same thing ONLY because `alpha_j0` is itself derived; this file used to
write it that way, which read as though `alpha_j0` were free.  It is not -- see the next
paragraph.)

**The keplerian mode has NO free geometry parameters at all.**  `Lens.register_parameters`
gives `companion_keplerian` neither `log_s` nor `xalpha`/`yalpha` -- only `s: from_orbit`,
`alpha: from_orbit` and `q` -- so the binary geometry entering the magnification is a
function purely of the referenced orbit's `(P, tp, ecc, omega_*, cosi, bigomega, a)` plus
the frame quantities `phi_pi`, `theta_E` and `D_L` the fit already carries.  That is the
whole point of the mode and the Skowron+2011 over-constraint `examples/ob09020` tests: the
RVs pin `P/tp/ecc/omega_*/K`, the light curve pins the projected geometry, and `bigomega`
and `sign(cos i)` -- which no RV can see -- become MEASURED.  A sampled coordinate the
likelihood never reads would be the 1.6.12 defect, which is why they are absent rather
than pinned.

The MINUS is the same `d(PA_axis)/dt = -dalpha/dt` rule; getting it wrong does not raise
chi2 -- it silently reports the wrong inclination branch (the rotation sense of the binary
axis is the ONLY thing that measures `sign(cos i)` here; Skowron Section 5.2:
`gamma_perp -> -gamma_perp` is `Omega_node -> -Omega_node, i -> pi - i`).  That is why the
sign is pinned by a synthetic orbit with KNOWN inclination rather than by a chi2
improvement.

- Implemented in: `Lens` (config key `orbit:` on the companion's entry; the referenced
  orbit's `type: uniform_rotation|constant_velocity|keplerian` selects the mode -- `uniform_rotation` was
  spelled `linear` until 2026-11, and that spelling now raises with the migration -- and a
  uniform_rotation orbit owns the rates as `orbit.<name>.ds_dt` / `orbit.<name>.dalpha_dt`
  and serves the definitional series below through `Orbit.state_vectors`),
  `mulensing/physics.py`, `MulensEvent._companion_geometry_series` (one row per
  companion), `op.VBMDirectMagOp` (per-epoch `(n_companions, n_epochs)` geometry inputs).
- Pinned by: `tests/test_lens_orbital_motion.py` -- the known-inclination sign test, the
  MulensModel linear-motion parity test, and the A16 mirror test; and
  `tests/test_nbody_lens_motion.py` for several moving companions.
- Paper III carries the per-companion form (paper commit 99133d7).

### C5.2 -- source orbital motion (xallarap): the SOURCE's offset at the parallax slot

Parallax is the OBSERVER's offset; xallarap is the SOURCE's own.  They enter the
trajectory at exactly the same slot, with the same sign discipline (C3.1/C3.2/C3.4's "which
offset does the symbol name" lesson applies verbatim).  With `dsigma = (dsigma_N,
dsigma_E)` the luminous source's sky offset from its own barycentric motion, in Einstein
radii and ANCHORED AT `t0_par` (the offset vanishes there, so `t_0`/`u_0` keep their C2.2
meaning -- one anchor for the parallax, the lens orbital motion and the source orbital
motion):

    dtau = -(dsigma_N * tau_hat_N + dsigma_E * tau_hat_E)
    du   = +(dsigma_N * tau_hat_E - dsigma_E * tau_hat_N)

added to C3.3's first display.  Both components are `-(dsigma . basis_vector)`, and the
MINUS is C2.4: the trajectory is LENS minus SOURCE, so a source displaced by `+dsigma`
moves the relative position by `-dsigma`; `tau_hat = mu_hat_rel,geo = (tau_hat_N,
tau_hat_E)` and `beta_hat = (-tau_hat_E, +tau_hat_N)` -- the +90 deg North-through-East
rotation -- are C3.2's basis, the SAME pair the parallax terms project onto (C3.3 display 1's
`u` term is `-|pi_E| (delta . beta_hat)` with exactly this `beta_hat`).  HISTORY (review
2.6.13, fixed 2026-09): the `du` line above carried a leading minus, i.e. `beta_hat =
(tau_hat_E, -tau_hat_N)`, the MINUS-90 rotation -- inconsistent with the parallax slot it
claims to share -- and the xi_* mapping below had been tuned against that inverted
projection.  The two errors cancelled in the track-level parity test and inverted the
shift actually applied to the light curve: on examples/ob170114 the built magnification
peaked at A = 8.58 where MulensModel at the published values gives 4.22, and against the
real OGLE photometry the wrong sign cost chi2 = 781,739 on 351 points where the corrected
chain gives 2,062 (MulensModel itself: 2,063).

**Each source `j` moves on its own orbit, or not at all, alone on one side of it**
(review 8.6.9).  Its offset is its own barycentric track in Einstein units:
`dsigma_j(t) = [r_j(t) - r_j(t0_par)]`, projected through the SAME kernel and
Thiele-Innes owner as everything else and scaled by `a_j / (D_S * theta_E)`, with

    a_j = +a * m_companion / m_total     (source on the orbit's PRIMARY side)
    a_j = -a * m_primary   / m_total     (source on the COMPANION side: the opposite track)

Two sources on one orbit, one per side, are the LINKED BINARY SOURCE: their offsets are
exactly opposite and in the mass ratio.  (Paper III carries the same form, paper commit
6a3e048.)  NO new sampled parameters: the orbit's period, eccentricity,
orientation and the companion mass (through the barycentric scale) are the physical
coordinates, which is Mroz et al. (2026)'s "ET" philosophy expressed through the component
graph rather than bolted on.  A LINEAR source drift is deliberately not offered: it is
EXACTLY degenerate with `(t_E, t_0, u_0, alpha)` in the light curve alone;
it becomes meaningful only where an
external dataset constrains the source's proper motion over a baseline `>> t_E`.

A xallarap orbit measures `bigomega` (the track's sky orientation enters the trajectory)
but remains NODE-DEGENERATE -- a sky track of any kind is invariant under the sky-plane
reflection `(bigomega, omega) -> (bigomega + 180, omega + 180)` -- unlike the LENS
keplerian case (C5.1), where the caustic's rotation SENSE breaks it.

**The mapping to MulensModel's `xi_*` elements (Zhai et al. 2024; the parameterization of
Mroz et al. 2026), VERIFIED at the LIGHT-CURVE level** -- the direct Op reproduces
MulensModel's full 2L1S + xallarap magnification to 4e-16 at mapped elements, and the
shift tracks agree to ~1e-9 over random draws
(`tests/test_xallarap.py::test_mm_xi_closed_form_mapping`,
`::test_binary_op_matches_mulensmodel_xallarap_lightcurve`).  Their frame's reference
direction is `tau_hat`; operationally:

    bigomega = phi_pi + xi_Omega_node + 180 deg
    i        = xi_inclination
    omega_*  = xi_omega_periapsis                  (the SOURCE's own orbit: no 180 flip)
    e        = xi_eccentricity,   P = xi_period,   t_0_xi = t0_par
    nu(t_0_xi) = xi_u - xi_omega_periapsis  ->  tp  (the standard anomaly chain)
    xi_semimajor_axis = a_1 / (D_S * theta_E)      (a_1 = a * m_companion / m_total)

A published `xi_*` solution therefore drops into an EXOZIPPy config through these six
lines; `examples/ob170114` is the shipped worked case (Mroz et al. 2026 Table B.1).

- Implemented in: `MulensEvent._source_offset_series` (config key `orbit:` on each
  source entry, naming a `type: keplerian` orbit),
  `mulensing/physics.source_offset_from_orbit` / `xallarap_trajectory_shift`,
  `Lens.get_magnification` (symbolic) and `op.VBMDirectMagOp(source_motion=True)`.
- Pinned by: `tests/test_xallarap.py` -- the C3.2 reconstruction with a displaced
  source (against an independent numpy Kepler/Thiele-Innes implementation, which is
  why that duplicate is kept), the t0_par anchor, symbolic-vs-Op equality, the
  xi_* mapping driven through the SHIPPED primitives over random draws
  (`test_mm_xi_closed_form_mapping`), the composition contract of
  `VBMDirectMagOp(source_motion=True)` against MulensModel's light curve
  (`test_binary_op_matches_mulensmodel_xallarap_lightcurve`), and -- review
  2.6.13's regression test -- the whole chain on the shipped example, params file
  included (`test_shipped_ob170114_production_track_matches_mulensmodel`).
- **Review 2.6.13 (2026-09), recorded so the shape of the failure is not lost.** The
  `du` sign above was inverted and the `xi_*` mapping had been tuned against the
  inversion. The two comparisons against MulensModel that existed both routed AROUND
  the shipped code -- one built both sides inside the test file and compared them with
  a hand-written minus (a true algebraic identity, hence unfalsifiable), the other fed
  MulensModel's own shift into the Op -- so the pair was green while the shipped
  `examples/ob170114` start fit the real OGLE photometry WORSE than no xallarap at all
  (chi2 781,739 against 548,162 with the effect off). Fixing the sign brought it to
  2,113, and a follow-up mass reseed to 2,062 against MulensModel's own 2,063 on the
  same 351 points. The rule this bought: a convention is pinned only by a test that
  calls the code the convention lives in, and a second implementation of a mapping
  sitting beside the real one is a hazard, not a cross-check.
- **The reseed, and the published trap behind it (same follow-up).** `theta_E =
  sqrt(kappa M_tot pi_rel)` with `pi_E = pi_rel/theta_E` collapses to `theta_E =
  kappa M_tot |pi_E|`, which leaves the lens DISTANCE no say in `theta_E` at all --
  and `M_tot` is the TOTAL lens mass, because a binary lens references
  `theta_E`/`t_E`/`rho`/`pi_E` to it (`mlens_total`). Mroz+26's quoted marginal medians
  (`M_h = 0.50`, `|pi_E| = 0.20980`, `theta_E = 0.86`) do not satisfy it -- they give
  `theta_E = 0.87312`, 1.5% high -- because independently quoted medians of a correlated
  posterior need not be mutually consistent. Seeding the rounded `M_h = 0.50` therefore
  dragged the derived `t_E` to 176.011 and `xi_a` to 0.19698 (+53.9 chi2 net). Any config
  that seeds a mass, a distance and a published `pi_E` together meets this; seed the mass
  the identity implies (`examples/ob170114` uses `M_h = 0.492544`) and re-measure the
  derived values rather than trusting the printed triple.

### C5.3 -- the Keplerian elements, and why `alpha` is NOT an independent convention

Everything above is in microlensing's own vocabulary, where a binary lens's orientation is
the single angle `alpha`. That is self-contained only while nothing in the model has an
orbit. Once the lens binary moves (C5.1) or the source is itself a binary (C5.2), the fit
carries the textbook elements too, and the question is how `alpha` relates to `bigomega`.

**The element set is the textbook one in C1.1's frame** (skyframe.md owns it): `inc` from the
plane of the sky, `bigomega` the position angle of the ascending node East of North (C1.2),
and `omega` = `omega_*`, the argument of periastron of the PRIMARY's orbit about the
barycenter (C5.4). The ascending node is the node at which the body RECEDES, which is what
ties `bigomega` to the sign of the radial velocity and is the only reason the node is
identifiable at all (C5.5). The projection is the standard Euler application
`Rz(bigomega) Rx(inc) Rz(omega)`, so at `omega + f = 0` the body sits at `PA = bigomega`
exactly -- the same single owner (`orbit/physics.thiele_innes_xy`) the astrometry and RV
models use.

**The reconciliation is then ONE equation.** With `delta_j(t)` companion `j`'s offset from
the primary -- the RELATIVE orbit, hence `omega_* + 180` (C5.4) -- projected through that
Euler chain and scaled into Einstein radii by `a / (D_L * theta_E)`:

    s_j(t)      = |delta_j(t)|
    PA_axis(t)  = atan2(dE, dN)
    alpha_j(t)  = phi_pi - PA_axis(t),   phi_pi = atan2(pi_E_E, pi_E_N)

which is C4.4/C8.4 evaluated at every epoch rather than once; its time derivative is C5.1's
`d(PA_axis)/dt = -dalpha/dt`, so the linear and keplerian modes agree by construction and
not through a fitted offset. Two consequences, and they are the point of this rule:

1. **`alpha` is DERIVED, and is not a convention at all.** It is a position angle
   subtracted from another position angle. A microlensing `alpha` and a Keplerian
   `bigomega` therefore can never genuinely disagree about orientation: a mismatch is
   always a disagreement about where `phi_pi` points (C3.1, hence about the C2.2 frame) or
   about which end of the binary axis a position angle names (C8.4) -- both answerable
   without reference to either code's internals. Microlensing, which looks at first as
   though it carries an orientation convention all its own, carries NONE.

2. **The keplerian mode has no free geometry parameters** (C5.1): neither `s_0` nor
   `alpha_0` is sampled, and the geometry entering the magnification is a function purely
   of `(P, tp, ecc, omega_*, cosi, bigomega, a)` plus `phi_pi`, `theta_E`, `D_L`.

`examples/ob09020` is the worked case and the reason the machinery exists in this form:
Yee+2016's Keck/Magellan RVs of the lens primary pin `P/tp/ecc/omega_*/K`, the light curve
pins the projected geometry, and `bigomega` and `sign(cos i)` -- which no RV can see --
become MEASURED. The published `s_0 = 0.4294` and `alpha_0 = 189.08` are an acceptance
check on that fit, not inputs to it.

- Implemented in: `orbit/physics.thiele_innes_xy` (the one Thiele-Innes owner),
  `Orbit.state_vectors`, `skyframe.py`, `mulensing/physics.lens_geometry_from_orbit`,
  `Lens.register_parameters` (the `companion_keplerian` manifest).
- Pinned by: `tests/test_skyframe.py::test_keplerian_sky_and_rv_are_left_handed` (the
  frame and Euler claims), `tests/test_lens_keplerian_motion.py`
  `::test_alpha_runs_opposite_the_axis_pa` and
  `::test_no_new_free_parameters_and_reported_geometry`.

### C5.4 -- which body's `omega`

A single orbit has TWO arguments of periastron, exactly 180 apart:

    omega_*     the PRIMARY's orbit about the barycenter        <- what EXOZIPPy samples
    omega_comp  the COMPANION's orbit relative to the primary   = omega_* + 180

Neither spelling is wrong and both are in common use: the RV literature reports `omega_*`
because that is the orbit the spectrograph measures, the visual-binary literature reports
the relative orbit because that is the one the eye sees. **An `omega` quoted without naming
its body is a 180-degree ambiguity and nothing more.** We sample and report `omega_*`
throughout and apply the flip internally wherever the relative orbit is the one wanted --
`Orbit.state_vectors(relative=True)` negates `cosw`/`sinw`, and
`lens_geometry_from_orbit` passes `sinw=-sinw, cosw=-cosw` into the shared kernel for
exactly this reason.

**Any radial information resolves it in one evaluation**, because a 180 shift in `omega_*`
inverts the velocity curve -- so measure it rather than assuming. Yee+2016 Table 7 tabulate
`omega_peri = 151.600` for OGLE-2009-BLG-020L. Taken as `omega_*` that puts the RV model in
antiphase with the measurements (chi2 = 2087 for 14 points); at
`omega_* = 331.600 = 151.600 + 180` the same model gives chi2 = 3.2. The published number
is the COMPANION's, as the visual-binary habit would suggest.

Note that xallarap (C5.2) inverts the usual expectation: the orbit entering a xallarap fit
is the SOURCE's own track about its barycenter, so it is `omega_*` that maps across with NO
flip (`omega_* = xi_omega_periapsis`) while the NODE acquires one
(`bigomega = phi_pi + xi_Omega_node + 180`).

- Implemented in: `Orbit.state_vectors(relative=...)`,
  `mulensing/physics.lens_geometry_from_orbit`.
- Pinned by: `tests/test_state_vectors.py::test_relative_is_the_exact_negation` (the flip
  is the exact negation of all six state components) and `::test_ascending_node_convention`.

### C5.5 -- the node degeneracy, what breaks it, and the THIRD-AXIS trap

    (bigomega, omega_*) -> (bigomega + 180, omega_* + 180),   inc UNCHANGED

with the matching shift of `tc`, is a reflection through the plane of the sky: substituted
into C5.3's Euler chain it leaves the sky coordinates `(X, Y)` identically unaltered and
reverses only `Z`. It is therefore invisible to astrometry of EVERY kind -- absolute,
relative, and C5.2's xallarap track -- and only radial information identifies which node is
the ascending one. Declared PER ORBIT, not per system: an RV-constrained orbit in a mixed
system is not degenerate at all.

**For a LENS binary there is a second breaker, and it is the one genuinely
microlensing-specific measurement here:** the rotation SENSE of the binary axis on the sky.
Once the node is fixed, that sense measures `sign(cos i)` through C5.1's minus sign
(Skowron Section 5.2: `gamma_perp -> -gamma_perp` is `Omega_node -> -Omega_node,
i -> pi - i`). It is not a goodness-of-fit question -- the wrong sign raises no chi2, it
silently reports the reflected orbit -- which is why it is pinned against a synthetic orbit
of KNOWN inclination rather than against a fit, and why the keplerian mode is validated
against first-principles synthetic orbits and never against MulensModel's keplerian branch
(the Disagreements section).

**A published `(bigomega, inc)` pair is meaningless without its frame's THIRD axis.**
Reversing that axis flips the handedness of the sky pair, sending `inc -> 180 - inc` and
reversing the sense in which `bigomega` is measured; a code reporting `inc > 90` where
another reports `inc < 90` is usually announcing its third axis, not disagreeing about the
orbit. Skowron+2011 Appendix B is the case that matters here, since it is the frame
microlensing orbital solutions are most often quoted in: its first axis is the BINARY AXIS
and its third points TOWARD the observer, opposite C1.1's `+Z`. Yee+2016 quote
OGLE-2009-BLG-020L in it, so their printed values do not drop into the sky frame -- BOTH
angles move:

    inc      = 180 - inc_B                        (129.424 -> 50.576)
    bigomega = PA_axis(t_0,kep) - bigomega_B      (their Omega_node = -7.767)

the first because of the third axis, the second because `bigomega_B` is referred to the
binary axis rather than to North. The node cannot be converted from the published table
alone: `PA_axis` is not a published quantity -- it is `phi_pi - alpha_0` by C5.3, and
`phi_pi` is an OUTPUT of the fit -- so `examples/ob09020` frame-converts it against the
BUILT MODEL rather than reading it off, and the likelihood is sharp enough in it (+/-10 deg
costs >1e6 nats) that rounding the result is not an option. See also the Disagreements section on Eq. B9's
swapped matrix labels, which is a transcription hazard in the same appendix.

- Implemented in: `Orbit._node_degenerate_orbits`, `Orbit._FOLD_FLIP` /
  `System.fold_degenerate_draws`, `Orbit._lens_keplerian_orbits`.
- Pinned by: `tests/test_node_degeneracy.py::test_the_two_labels_have_the_same_likelihood`,
  `::test_the_fold_maps_the_partner_back`,
  `::test_an_rv_constrained_orbit_is_not_degenerate`; and
  `tests/test_lens_keplerian_motion.py::test_cosi_sign_flips_the_rotation_sense` for the
  `sign(cos i)` breaker.

---

## 6. Astrometric microlensing

### C6.1 -- the astrometric centroid shift is referenced to the SOURCE's unlensed position and points AWAY from the lens

A point lens splits an unresolved source into two images on the lens-source axis. Their
flux-weighted centroid, relative to the source's UNLENSED position (what an astrometric
time series references, through `star.ra`/`dec`/`pm_*`/`parallax`), is

    delta_theta(t) = - theta_E * dtheta(t) / (|u(t)|^2 + 2)        (N, E components, mas)

with `dtheta(t)` C3.2's LENS-minus-SOURCE separation in Einstein units, so the shift is along
the lens -> source axis (away from the lens), of magnitude `theta_E u/(u^2+2)`, peaking at
`0.354 theta_E` at `u = sqrt(2)`, and decaying only as `theta_E/u` -- it has support for
years around a `t_E`-long photometric event and belongs INSIDE the five-parameter
astrometric model, never in an event-window add-on. `theta_E` enters as a linear
amplitude on a shape the light curve already fixes, which is what makes it a direct
`theta_E` measurement.

Relative to the LENS the same centroid sits at `theta_E u (u^2+3)/(u^2+2)` along the same
axis. That is what VBMicrolensing's `astrox1`/`astrox2` report (centroid from the lens, in
Einstein radii); subtract the source position `u` and it reduces to the display above
identically. The conversion is a convention entry, not a no-op.

- Implemented in: `MulensEvent.get_centroid_shift` (the shift, from the same `(tau, beta)`
  pair `get_magnification` builds, rotated onto `(N, E)` by C3.2's `tau_hat`/`beta_hat`) and
  `AstrometryInstrument._apply_lens` (the blend weighting), added onto the C3.4 lines of
  `_absolute_model` as `+ delta_E` / `+ delta_N` in mas -- the shift is itself a sky angle,
  so it takes NO further `cos(dec)` (East on those lines is already projected).
- Pinned by: `tests/test_astrometric_microlensing.py` -- the closed form against a direct
  image solve of the lens equation, and the HANDEDNESS test (a lens passing North of the
  source pushes the centroid South, East pushes West), which fails under a mirrored
  `beta_hat` or a lens-toward sign.

### C6.2 -- a finite source or a multiple lens takes its centroid from VBMicrolensing's contour integration, about the lens CENTER OF MASS

The closed form of C6.1 is the point-source, single-lens case. For a binary or N-lens
the same subtraction holds with `astrox` and the source position both in VBM's frame,
whose origin is the lens centre of mass (C4.1) -- undocumented upstream, MEASURED here
(the bullet below).

- Finite source, binary and N-lens events (and a forced `use_op`) take VBMicrolensing's
  centroid instead (review 8.10.1 stage 2): `MulensEvent.get_astrometric_terms` builds
  `VBMDirectMagOp(astrometry=True)` from the SAME parameters as the photometric Op
  (`_vbm_op_call`, one builder) and reads `astrox1`/`astrox2` after each magnification
  call -- disk-integrated and limb-darkened, so C6.1's point-source closed form does not
  apply there (the `rho ~ u` cancellation and the sign reversal are reproduced, measured
  against a direct disk integration). The Op returns the shift on `(tau_hat, beta_hat)`
  and `_shift_to_sky` is the ONE rotation onto `(N, E)` both paths share. Three measured
  facts the Op depends on: VBM's `astrox` frame has its ORIGIN AT THE LENS CENTRE OF MASS
  with the primary at `(-s q/(1+q), 0)` (pinned against a first-principles image solve,
  magnification and centroid to 1e-8 under that origin and no other); a scalar-`u` call
  leaves `astrox2` STALE, so the single-lens branch projects `astrox1` radially and never
  reads it; and `vbm.astrometry = True` moves the binary magnifications' last bit at some epochs, so the
  astrometric Op is a SEPARATE INSTANCE and the light curve stays bit-identical. Always
  VBM, whatever the photometric `backend:` (MulensModel has no centroid; C8.2 makes the
  trajectories identical). No gradient, like the photometry it rides with.

### C6.3 -- the observed centroid is the images' light diluted and dragged by every other star in the PSF

What an instrument centroids is the SUM of the images and the blend, so the modelled
offset from the source's unlensed track `x_s(t)` is

    delta_obs(t) = [A f_s / (A f_s + f_b)] * delta_theta(t)
                 + [  f_b / (A f_s + f_b)] * (x_b - x_s(t))

`f_s`/`f_b` in the ASTROMETRIC band (taken from the `photometry:` light curve the dataset
names; a lensed dataset with no light curve RAISES -- the blend fraction and the geocentric
frame anchor both come from it), `x_b` the blend photocenter (`astrometryinstrument.<name>.blend_dE`,
`blend_dN`, mas from the reference position, fixed on the sky, pinned at 0 by default).
The first bracket is dilution -- time dependent, suppressed exactly at peak; the second is
the blend dragging the centroid as the source brightens and fades, and in a bulge field it
can dominate. Unless the dataset says otherwise the lens's own flux is part of `f_b` and the
blend is fixed on the sky. The general form (review 8.10.3), with every flux relative to the
source's baseline flux `f_s` in the astrometric band, puts each MODELED star j in the PSF (the
lens, at `x_s + theta_E dtheta` by C3.2 and its own parallax; a modeled neighbor) on its own
track `x_j(t)` and the light no star models -- the sightline's unresolved background,
`src/exozippy/components/background/background.md` -- at its own photocenter
`x_bg(t) = x_s(t_ref) + d_bg + mu_bg (t - t_ref)`, with no parallax of its own:

    x_obs(t) = [A (x_s + delta_theta) + sum_j r_j x_j(t) + r_bg x_bg(t)] / (A + sum_j r_j + r_bg)

which is the display above when nothing is split out: one blend carrying all of `f_b`, held
at a fixed `x_b`.

- Implemented in: `AstrometryInstrument._apply_lens` (the blend weighting, applied to the C6.1/C6.2 shift).
- The general form is `AstrometryInstrument._apply_lens` with `psf_stars:` (members on
  `_star_track`, ratios from `_flux_ratios`) and `background:` (`Background.track`,
  `Background.flux_ratio`).

### C6.4 -- a catalog astrometric solution of a microlensing target is a projection of the model track, never a prior on the source's proper motion

A CATALOG solution (Gaia, VIRAC2) is the catalog's own weighted least-squares five-parameter
fit to C6.3's `x_obs(t)` at its epochs, never `x_s`'s parameters: at baseline
`mu_cat - mu_s = [sum_j r_j (mu_j - mu_s) + r_bg (mu_bg - mu_s)] / (1 + sum_j r_j + r_bg)`,
the lens's term being `r_L mu_rel` (C2.4), plus whatever the event inside the window maps
onto.

- The catalog observable is `mode: catalog` (`catalog_projection`). Pinned by
  `tests/test_catalog_astrometry.py` against tracks simulated from the three stars' own
  motions and an independent least-squares fit.

---

## 7. Photometry and extinction

### C7.1 -- a BAND extinction is not a number until you say which convention

`A_W149 = 2.75` is not, by itself, a quantity that can be compared to ours. There are two
inequivalent things it can mean, and for a filter as wide as Roman's W149 (`F146`, spanning
0.896 - 2.073 micron, `WidthEff` 0.789 micron) they differ by ~15%.

- **Monochromatic**: `A_band = A_V * k(lambda_band) / k(V)`, the reddening law evaluated at
  one wavelength. Ratios between bands are then fixed, independent of `A_V`.
- **Integrated** (what the BC-table generator, `models/NextGen/bolometric_correction.py`, does, and what a real measurement is): redden the
  spectrum, push it through the passband, take the magnitude difference. As `A_V` rises the
  band's blue wing is extinguished away, the band's own effective wavelength drifts red, and
  `dA_band/dA_V` therefore FALLS -- 0.272 near `A_V = 0` to 0.212 at `A_V = 10` for `F146`.
  Band ratios are functions of `A_V`.

**The 2018 Data Challenge is monochromatic, at each filter's `WavelengthEff`.** Measured, not
assumed: its `A_Z087/A_W149 = 1.9236` is reproduced by the shipped law at `WavelengthEff`
(0.86510, 1.30496 micron) to **0.1%**, and by no other wavelength definition SVO publishes --
pivot/ref 13.3% off, phot 6.0%, cen 23.6%, mean 24.7%. Inverting the data's ratio for the
W149 wavelength that would produce it gives 1.3130 micron, i.e. `WavelengthEff` to 0.6%. The
population agrees: median 1.9315 over 293 events (range 1.906 - 1.947).

**Consequence: no single `av` satisfies both truth bands in our model,** and the anchor choice
is worth 15% on event 194 -- `A_W149` gives `av = 11.75`, `A_Z087` gives 10.14, the colour
`E(Z087-W149)` gives 9.01. Anchor the COLOUR. At `av = 9.01` both bands come out -0.58 mag,
the SAME offset, and a common-mode grey offset is degenerate with distance and radius, which
the SED already fits; every other anchor pushes the residual into colour, where only
`teffsed` can absorb it (+0.81 mag at the `A_W149` anchor). This is not a law error and not a
grid error -- our law reproduces the challenge's own ratio to 0.1% -- it is the
monochromatic-vs-integrated difference, irreducible while the data are one and the model the
other.

`F146`'s tabulated centres alone span 1.305 - 1.538 micron, an 18% spread in wavelength before
any physics, mapping to 24% in `k/k_V`. So when comparing a published band extinction for a
wide filter: **ask which convention, and which wavelength.** For real Roman data the
integrated treatment is the correct one and this arithmetic does not arise. A published clump
extinction is not inverted into an `A_V` prior at all any more: it is a prior on the red
clump's own band extinction, `redclump.<name>.extinction_<k>`, which the forward model
integrates through the passband on the clump's spectrum at the fit's law
(`components/redclump/redclump.md`). The monochromatic inversions that carried the ~15% W149
error (`av_from_band_extinction`, mkticsed's `band_extinction`) were removed with it.

---

## 8. Mappings to other conventions

### C8.1 -- Skowron et al. (2011) Appendix A: IDENTICAL, as Section A.6 defines it

Section A.6 states three rules, and EXOZIPPy satisfies all three unchanged:

| Skowron Section A.6 | EXOZIPPy |
|---|---|
| "the sign of `u_0` is positive if the lens passes the source on its right" | C3.2 |
| "`phi_pi = atan2(pi_E_E, pi_E_N)` is the angle of lens motion, measured counter-clockwise relative to North" | C3.1 |
| "`alpha_0` is the angle of the lens motion, measured counter-clockwise relative to the primary-secondary axis" | C4.4 |

plus `q = m2/m1` (C4.3), `s` in Einstein radii (C4.2), and the geocentric `t0_par` framework
(C2.2, An et al. 2002; Gould 2004). So a solution reported in the Skowron reference system --
which is what that appendix exists to provide -- transfers with no transformation at all.

### C8.2 -- MulensModel: IDENTICAL for every trajectory parameter

`t_0`, `u_0`, `t_E`, `rho`, `pi_E_N`, `pi_E_E`, `t_0_par`, `s`, `q` and `alpha` all mean
the same thing. This is not an inference: the symbolic path is checked against
MulensModel's Op with real parallax (`tests/test_pspl_symbolic_vs_op.py`) and the direct
VBMicrolensing path against the MulensModel-backed binary Op
(`tests/test_vbm_direct_vs_mulensmodel.py`), and `op.py`'s trajectory rotation is
MulensModel's `Trajectory._get_xy` line for line.

**One caveat for anyone chasing a 180-degree offset.** MulensModel's `Trajectory` class
docstring says it "follows the conventions defined in Appendix A of Skowron et al. (2011)
except the definition of *alpha*, which is shifted by 180 deg", and its `_get_xy` carries
the same comment. That note does not hold. Skowron Section A.6 (arXiv:1101.3312, p. 34)
is quoted here verbatim, checked against the paper itself on 2026-08-18 rather than
paraphrased:

> All relative motion conventions are defined by the motion of the lens (with the source
> thought of as fixed). Thus, first, the sign of `u_0` is positive if the lens passes the
> source on its right. Second, `phi_pi = atan2(pi_E,E, pi_E,N)` is the angle of lens motion,
> measured counter-clockwise relative to North. And third, **`alpha_0` is the angle of the
> lens motion, measured counter-clockwise relative to the primary-secondary axis.**

and Section A.4 says the same thing with the ambiguity closed by hand: "the direction of
lens-source relative motion (i.e., **lens motion relative to the source**) with respect to
the binary axis (which points from primary toward secondary) ... (The angle `alpha_0` is
counter-clockwise.)". Against that definition: with
`alpha = 0` MulensModel's source runs from `x = +tau_E` to `x = -tau_E`, so the lens moves
relative to the source in the `+x` direction, which is primary-toward-secondary, which is
`alpha = 0` in Skowron's sense. (Verified numerically against the installed MulensModel,
and algebraically above.) The likeliest origin is reading Skowron's phrase "the direction
of lens-source relative motion" as the SOURCE's motion -- which is exactly the reading
Skowron closes off with the parenthetical quoted above. **EXOZIPPy follows Skowron
as written, which is also what MulensModel computes;** do not apply a 180-degree shift on
the strength of that docstring.

### C8.3 -- relabelling which body is the primary

Swapping the two entries of a binary `lenses:` list is a pure relabelling. The center of
mass, the trajectory and the light curve are unchanged, so

    q     -> 1/q
    alpha -> alpha + 180        (the axis reverses)
    s, t_0, u_0, t_E, rho, pi_E : unchanged

This is the transformation to apply when a paper reports `q <= 1` for a system whose
EXOZIPPy `lenses:` list is in the other order, and vice versa (C4.3).

### C8.4 -- codes that define `alpha` as a SKY POSITION ANGLE

BAGLE (Bhadra et al. 2026) defines its `alpha` as "the angle between North and the binary
axis", incrementing eastwards of North -- an absolute position angle, not an angle relative
to the trajectory. Converting requires the relative-motion direction as well:

    alpha_EXOZIPPy = phi_pi - PA(primary -> companion axis)    (mod 360)

with `phi_pi = atan2(pi_E_E, pi_E_N)` (C3.1). **Check which end of the axis the other code
means before using this**: BAGLE's Figure 7 caption says "the binary axis" while its
Appendix C says "the binary axis is a vector from M2 to M1", i.e. secondary-to-primary,
which would put another 180 degrees in. The structural point stands regardless: a
position-angle `alpha` and a trajectory-relative `alpha` are not related by any fixed
offset -- the conversion depends on `phi_pi`, i.e. on the fit.

### C8.5 -- papers that measure `alpha` to the SOURCE trajectory

Measuring the angle to the direction the SOURCE moves, rather than to the lens's motion
relative to the source, shifts it by 180 degrees: `alpha -> alpha + 180`. Measuring it in
the opposite rotation sense is a reflection, `alpha -> -alpha`. The two compose to
`alpha -> 180 - alpha`. None of the three touches `u_0`.

Two papers measured, each by the eight-combination scan below run through the shipped
`VBMDirectMagOp` AND MulensModel (the two agree to <= 4 chi2; tables in
`docs/alpha_conventions.md` secs 1-3, 2026-10-02):

- **Zang et al. (2023)**, KMT-2019-BLG-1806: `alpha_EXOZIPPy = alpha_paper + 180`, `u_0`
  and `pi_E` kept. Their Outer `u_0 > 0` solution (`alpha = 2.151 rad = 123.24 deg`) maps to
  `303.24 deg` with `u_0 > 0`, chi2 2316.6 on the shipped 2441 points; `180 - alpha` with
  `u_0` kept costs +933.8.
- **Jung et al. (2017)**, OGLE-2016-BLG-1003: `alpha_EXOZIPPy = 180 - alpha_paper`, `u_0`
  kept (chi2 7222.3 on 4300 points); Zang's rule costs +42,197.

So these two KMTNet-era papers differ by the rotation sense, and **neither paper's rule may
be applied to the other's**. Note that `(-u_0, 180 - alpha)` -- a source-trajectory shift
composed with the opposite `u_0` branch of C4.6 -- is NOT Jung's mapping: it is the exact
mirror of `(u_0, alpha + 180)`, i.e. the plain shift, and on OGLE-2016-BLG-1003 it is the
+42,197 row. Jung's `180 - alpha` keeps `u_0`; it is a different sense of rotation
(equivalently, the opposite `u_0`-sign convention).

`examples/ob161003` is the shipped worked example. Jung et al. (2017) report
`alpha = 48.243 deg` for OGLE-2016-BLG-1003; the params file carries `alpha = 131.757 deg`
with `u_0 > 0`, i.e. `180 - alpha_paper`, and the file records that it was established by a
chi2 scan over `{+/-alpha, 180 +/- alpha} x sign(u_0)`, not by assumption. Its mirror
partner `(u_0 < 0, alpha = 180 + alpha_paper = 228.243 deg)` is the same physical solution
by C4.6 and would serve equally well; the fit takes `u_0 > 0` by Skowron's recommendation
that negative `u_0` be reserved for solutions including parallax.

**There is no general rule here.** `180 - alpha_paper` is a fact about that paper's
convention, established empirically for that event, and must not be applied blind to
another paper. The reliable procedure is the one the example used: scan the eight
`(+/-u_0) x (alpha, -alpha, 180 +/- alpha)` combinations at the published values of
everything else and keep the one the light curve prefers. With measurable parallax, flip
`pi_E_perp` together with `u_0` when testing the mirror branch (C4.6's ecliptic degeneracy),
or the mirror is scored against the wrong parallax and looks worse than it is.

### C8.6 -- the 2018 Roman Data Challenge answer key measures `alpha` from the orbit's line of nodes

The master file's `alpha` maps onto ours by an **event-dependent** rule, and its `u_0` by
the identity, sign included:

    alpha_EXOZIPPy = alpha_key + 180 - theta_axis                (mod 360; u_0 kept)
    theta_axis     = atan2(sin(phase) cos(inc), cos(phase))

with `phase` and `inc` the master file's columns of those names. The key measures the
SOURCE's direction of motion (the C8.5 `+180`) against the planet orbit's **line of nodes**,
not against the binary axis -- a C8.4-class fixed-frame angle whose reference direction is
the node line rather than North. `theta_axis` is the projected planet's angle from that line
at `t_0`, the same projection that reproduces the key's `s` (event 4: `a = 49.2 AU`,
`r_E = 2.154 AU`, `phase = 270.63`, `inc = 83.80` give `s = 0.1086 a / r_E = 2.482` against
the key's 2.48124). The node angle `Omega` is not needed: `alpha_key` and `theta_axis` share
the node line, so it cancels.

**Measured** (`scripts/dc18_alpha_convention.py`, 36 events, 2026-10-02;
per-event table in `docs/alpha_conventions.md` sec 4): at the key's own `t_0`, signed `u_0`, `t_E`, `rho`, `s` and
`q`, with the fluxes fit linearly, the `alpha` the light curve itself prefers matches the
rule on **19/19 events with chi2 contrast >= 1000, to a median 0.10 deg and a maximum 1.53
deg** (circular `R = 1.000` on the 17 such events of the original 30, mean 179.95 deg for
`fit - key + theta_axis`). The only residuals above 1 deg are the shortest periods -- event
40 (`P = 1.27 yr`, -30.6 deg), 208 (1.51 yr, +4.2), 32 (3.28 yr, +2.2), 128 (1.27 yr, -1.5):
the simulator moves the lens (85 deg of orbital phase over `+/- 3 t_E` on event 128), the
key's `alpha` is the `t_0` geometry, and a static fit finds the anomaly-epoch compromise.
Events whose anomaly does not pin `alpha` (contrast < 20 chi2) scatter, as they must.

**Why it was first recorded as unmappable** (this claim as written 2026-08-18): only
GLOBAL transformations were tested against the same per-event scan, and every one
scattered --

| hypothesis | circular `R` (1.0 = it IS the rule) |
|---|---|
| `fit - alpha_DC` | 0.09 |
| `fit + alpha_DC` (reflection) | 0.10 |
| either, with the galactic -> equatorial PA removed | 0.11 - 0.19 |
| either, with `PA(mu_rel)` removed (a position-angle `alpha`, C8.4) | 0.03 - 0.19 |

-- because `theta_axis` is different for every event. It remains the best example of why
the C8.5 procedure is "scan, do not assume": the transformation here is not even a constant.

`u_0` maps by the identity. The `|u_0|` comparison the tooling used was only ever about the
no-parallax mirror `(u_0, alpha) -> -(u_0, alpha)` (C4.6), which is exact for these
`|pi_E| ~ 0.02` events (event 128: `(+0.1418, 308.15)` and `(-0.1418, 51.85)` give identical
chi2 to every digit). That mirror, and only that, stays unidentifiable: a fit in the
key's mirror branch is the same physical solution, and is reported as a tie, not a miss.

Implemented in `examples/DC2018/dc18_common.py`: `key_alpha_to_exozippy` (the rule, with the
measurement in its docstring), `mirror_branch_truth` (scores each fit against the key in the
fit's own `u_0` branch and returns a flag the comparison prints), and `compare_event`, which
reports `alpha` with a truth value and a circular pull again and flags an orbit shorter than
`SHORT_PERIOD_YR = 2` years. Pinned by `tests/test_dc18_alpha_mapping.py`. The old
sign/offset search stays deleted: it always returned its closest candidate and so could not
fail visibly (on event 128 it printed a 2034-sigma pull against an unmapped truth).

### C8.7 -- `star.pm_ra`/`pm_dec` are ABSOLUTE; a bulge-relative proper motion goes on `pm_ra_sgra`/`pm_dec_sgra`

    pm_ra   = mu_alpha* = mu_alpha cos(dec)   absolute, ICRS, heliocentric   (mas/yr)
    pm_dec  = mu_delta                        absolute, ICRS, heliocentric   (mas/yr)
    pm_ra_sgra  = pm_ra  - mu_SgrA*,E(ra, dec)                               (mas/yr)
    pm_dec_sgra = pm_dec - mu_SgrA*,N(ra, dec)                               (mas/yr)

    mu_SgrA* = (mu_l*, mu_b) = (-6.411 +/- 0.008, -0.219 +/- 0.007) mas/yr   (Reid & Brunthaler 2020)

The sampled `star.pm_ra`/`pm_dec` -- the inputs to C2.4's `mu_rel`, the Galactic kinematic
prior and absolute astrometry -- are **absolute** proper motions, the quantity Gaia and Roman
measure. `pm_ra_sgra`/`pm_dec_sgra` are the **same star's proper motion relative to Sgr
A\***: its absolute pm minus Sgr A\*'s apparent (reflex) motion, the Galactic vector above
resolved on the local East/North axes at **that star's own** `ra`/`dec` (at
OGLE-2014-BLG-0939, `(E, N) = (-3.116, -5.607)` mas/yr). Both are derived and reported on
every microlensing or Galactic-model topology, so every fit reports both frames.

**A proper motion quoted in a microlensing paper is usually NOT absolute.** OGLE and KMT
source proper motions come from relative astrometry and are relative to the mean motion of
the field stars (bulge, often the red clump); "heliocentric" (`mu_hel`) in that literature
means *not geocentric* (C2.2), not absolute. Such a prior belongs on `pm_ra_sgra`/
`pm_dec_sgra`; an absolute one (Gaia, Roman) on `pm_ra`/`pm_dec`. Writing a bulge-relative
value on the absolute pair is off by Sgr A\*'s ~6.4 mas/yr. Measured on
`examples/ob140939`: Yee et al. (2015) Eq. 8, `(N, E) = (-0.64, -5.31) +/- 0.45`, is
bulge-relative (her Eq. 9 reproduces her 53.9 deg only that way; Gaia DR3
4118632779506798848 at the event, minus the median of the surrounding field giants, gives
`(E, N) ~ (-4.65..-5.06, -0.84..-1.30)`, within ~1 sigma of hers), and its absolute
equivalent is `(pm_ra, pm_dec) = (-8.43, -6.25)`, against Gaia's absolute
`(-7.560 +/- 0.088, -5.883 +/- 0.051)`.

**Sgr A\* is the closest well-defined stand-in for "the field mean", not the same thing.**
The mean motion of the field stars differs from Sgr A\*'s by the bulge's net streaming
along that sight line: ~0.5 - 1 mas/yr in general, **0.7 mas/yr measured** at
OGLE-2014-BLG-0939 (field-giant mean `(E, N) ~ (-2.8, -5.0)` vs Sgr A\* `(-3.1, -5.6)`).
For a science fit, **add that zero-point term in quadrature** to the published sigma (e.g.
`sqrt(0.45^2 + 0.7^2) = 0.83`). `examples/ob140939` deliberately keeps Yee's 0.45 alone,
because it reproduces her analysis as a validation.

- No Jacobian: at fixed position the map is a pure translation of the sampled pm, and the
  full map `(pm_ra, pm_dec, ra, dec) -> (pm_ra_sgra, pm_dec_sgra, ra, dec)` is
  unit-triangular, so `|J| = 1` even where `ra`/`dec` are sampled (absolute astrometry).
  A `mu`/`sigma` on the derived parameter is `Parameter.build_pymc`'s ordinary
  derived-element Gaussian potential (section 7A), and with the sampled pm's logit-uniform
  support the prior is proper. A `mu` there also STARTS the sampled absolute pm at the
  converted value (`Star._seed_pm_from_sgra_prior`, a `PRECEDENCE_DERIVED_USER` hint; a
  user entry on `pm_ra`/`pm_dec` itself wins).
- The local rotation of `(mu_l*, mu_b)` is exact for any position; the frame is only
  *meaningful* toward the inner Galaxy, which is why the pair is declared only where a
  `mulensevent` or `galacticmodel` block exists.
- Implemented in: `components/star/physics.py` `sgra_pm_equatorial`, `calc_pm_ra_sgra`,
  `calc_pm_dec_sgra` (constants `SGRA_PM_L_COSB`, `SGRA_PM_B`); declared in
  `Star.register_parameters`; `star/defaults.yaml` `pm_ra_sgra`/`pm_dec_sgra`. See also
  `components/star/star.md`.
- Pinned by: `tests/test_star_pm_sgra.py` -- the rotation against astropy at the
  ob140939 field and six other positions (`1e-6` mas/yr), Sgr A\*'s own motion -> 0, Yee's
  value -> `(-8.43, -6.25)`, and the model logp differing by exactly the Gaussian on the
  derived parameter.

---

## Disagreements found while writing this, for the record

- **MulensModel's own docstring** contradicts Skowron A.6 on `alpha` (C8.2). EXOZIPPy's code
  is consistent with both Skowron-as-written and MulensModel-as-implemented; only
  MulensModel's prose is the odd one out.
- **`examples/DC2018/README.md`** described the deleted sign/offset search ("the comparison
  maps truth through a sign/offset search ... treat alpha pulls as indicative"), which
  `dc18_common.py` had already replaced with "no truth, no pull". Corrected in the same
  commit as this file.
- **RESOLVED 2026-08-18.** This document originally reported that `dc18_common.py` cited
  `examples/DC2018/dc18_alpha_convention.py` for the C8.6 measurement while no such file
  existed on any branch. PR #190 shipped it, at `scripts/dc18_alpha_convention.py`. That
  PR updated one of the two citations in `dc18_common.py` and left the other pointing at
  the old path; both now name the shipped location.
- **"Yee+2014"** in `MulensInstrument._abs_to_delta`'s docstring and in review item 3.6.1
  is Yee et al. **2015**, ApJ 802, 76 -- cited by the year of its 2014 arXiv posting
  (arXiv:1410.5429). The bib key added for this document is `Yee:2015`.
- **MulensModel 3.11.0's KEPLERIAN lens orbital motion contradicts its own linear mode**
  (found 2026-08-27, measured on the installed package).  With `dalpha_dt = +40 deg/yr`, the linear branch of
  `ModelParameters.get_alpha` returns `d(alpha)/dt = +40` at `t_0_kep` (definitional,
  correct) while every keplerian variant returns `-40` -- the composition
  `alpha + atan2(y, x)` should be `alpha - atan2(y, x)` by C5.1's
  `d(PA_axis)/dt = -dalpha/dt` rule.  The circular-from-`s_z` variant additionally corrupts
  the reference geometry (`alpha(t_0_kep)` off by ~19 deg, `ds/dt` sign flipped, plus an
  IEEE `-0.0` `atan2` edge case).  NOT contaminated, and still good references: the
  `gamma_perp` property (`-dalpha_dt`, docstring and body -- the C5.1 identity), the LINEAR
  orbital-motion branch, and every static/parallax convention C8.2's parity tests pin.
  Consequence: EXOZIPPy's keplerian mode is validated against first-principles synthetic
  orbits, never against MulensModel's keplerian mode.
- **Skowron+2011 Eq. B9 displays its two rotation matrices under swapped labels**: the
  matrix printed as `R_x(beta)` rotates about the THIRD axis and the one printed as
  `R_z(beta)` about the FIRST, while the text says "around the first and third axes
  respectively" and every use (B8, B15-B17, and `cos i = R_33` in B27) requires the
  standard z-x-z Euler composition.  A typographic swap with no propagated consequence in
  the paper -- recorded so nobody transcribes B9 literally.
- **C8.6 as first written (2026-08-18) was WRONG, and C8.5 mis-explained ob161003**
  (corrected 2026-10-02 in #372, review item 3.6.5; measurement in
  `docs/alpha_conventions.md`). C8.6 concluded "no mapping exists" from global offsets alone
  (`R <= 0.19`); the key's `alpha` is mappable by the per-event node-line rule now in C8.6,
  19/19 strong events to a median 0.10 deg. C8.5 explained ob161003's `180 - alpha` as the
  source-trajectory shift "composed with the opposite `u_0` branch (C4.6)" -- but that
  composition is `(-u_0, 180 - alpha)`, the mirror of the plain shift, and on ob161003 it is
  the +42,197 chi2 row; the measured mapping keeps `u_0` and differs from Zang et al.
  (2023)'s by the rotation sense. paper3 carried the same text and was
  corrected with it. The C8.6 rule is a TRUTH-SIDE conversion: it uses the key's
  own `phase` and `inc` and is never applied to a posterior. The key's `alpha` is not
  measurable from a static or linear-motion light curve, which constrains only the
  trajectory angle to the instantaneous binary axis (our `alpha` = MulensModel's =
  MMEXOFAST's); the phase/inclination term is invisible to such a fit and becomes (weakly)
  constrained only when the lens companion moves on a keplerian orbit, where `alpha(t)` is
  derived from the orbit. The > 1 deg short-period residuals are the axis rotating during the event: a
  static fit's `alpha` sits at an effective mean axis while the key quotes the phase at a
  reference epoch.
