# KELT-4: a hot Jupiter in a hierarchical triple

KELT-4A hosts the transiting hot Jupiter KELT-4Ab (Eastman et al. 2016,
AJ 151, 45). About 1.57" away is a close pair, KELT-4B and KELT-4C,
separated by ~48 mas (~10 AU). This directory has several configs of
increasing scope:

```
poetry run exozippy kelt4_rvonly.yaml              # RVs only
poetry run exozippy kelt4_rv+transit+sed.yaml      # RVs, TESS transit and SED
poetry run exozippy kelt4.yaml                     # the full triple
```

`kelt4.yaml` fits all three stars: the planet's orbit around A, the B-C
orbit, and the motion of the B+C pair relative to A. It uses a
three-star SED (`kelt4.sed.yaml`) and resolved astrometry.

## Orbits in `kelt4.yaml`

- **B-C is Keplerian.** Between 2012 and 2015 the position angle of B
  relative to C fell by 45 deg at a constant ~48 mas. That is ~10.6
  km/s on the sky, the circular speed at that separation for ~1.5 Msun.
  The orbit is therefore near face-on and near circular, with P ~ 29 yr,
  and retrograde (PA decreasing, cosi < 0); the params file is seeded
  that way. If B and C had swapped identities between the epochs, the
  change would be +135 deg, and that is too fast to be bound.
- **A-(B+C) is a `constant_velocity` line.** Its period is ~3900 yr.
  Over the 1972-2017 data its curvature is ~4 mas, below the errors, so
  a Keplerian orbit is not constrained. The line's two velocity terms
  (`orbit.A-BC.rel_vE`, `rel_vN`) take the Gaia DR4 relative proper
  motion as a prior.

## Data from the Keck Observatory Archive

The resolved B-C photometry and astrometry, and the NIRC2 A-(B+C)
points, are our own reduction of the raw Keck/NIRC2 narrow-camera frames
in the Keck Observatory Archive (KOA). Two nights are used:

| | 2012-05-07 (PI Crepp) | 2015-12-20 (PI Knutson) |
|---|---|---|
| frames | 5 Kp + 5 J, one pointing | 12 Ks, three dither positions |
| m_B - m_C | Kp +0.067 +/- 0.05; J +0.06 +/- 0.10 | Ks +0.082 +/- 0.05 |
| B relative to C | 47.86 +/- 0.80 mas, 324.46 +/- 1.40 deg | 48.22 +/- 0.50 mas, 279.65 +/- 0.80 deg |
| A -> B+C photocenter | 1562.58 +/- 2.50 mas, 29.323 +/- 0.050 deg (Kp) | 1565.39 +/- 1.70 mas, 29.150 +/- 0.035 deg (Ks) |

The 2015 B-C epoch is new; it was not in the discovery paper.

### Extraction

- **The model of each frame.** B and C are ~5 pixels apart and blended.
  Each is fit as a scaled, sub-pixel-shifted copy of KELT-4A's own image
  in the same frame, plus a constant background. A is a single star
  1.56" away, so it is an empirical PSF taken at the same time, through
  the same filter and the same AO correction.
- **Photometry.** m_B - m_C is the ratio of the two fitted scale factors.
  B is the fainter of the two in every K frame. The A-(B+C) contrasts
  are aperture photometry (0.4" apertures) of the same frames.
- **Astrometry.** The fitted pixel positions are corrected with the
  public NIRC2 distortion solutions (github.com/jluastro/nirc2_distortion).
  Yelda et al. 2010 applies before 2015-04-13: 9.952 mas/px, with the
  detector y axis offset 0.252 deg. Service et al. 2016 applies after:
  9.971 mas/px, 0.262 deg. The sky PA of the detector y axis is ROTPOSN -
  INSTANGL - offset (+ PARANG in vertical-angle mode). The distortion map
  is ADDED to the raw pixel positions; that is the sign that makes the
  three 2015 dither positions agree. The A -> B+C photocenter is the
  flux-weighted mean of the fitted B and C positions, using that band's
  fitted fluxes. Times are mean frame times converted from UTC to
  BJD_TDB.
- **Which star is B.** B is defined as the component at PA ~325 deg from
  C in 2012, matching Eastman et al. 2016. In 2015 it is the one at ~280
  deg.

### Where the data live

- `KELT-4_B-C.rel.dat`: B relative to C, both epochs (dataset `BC`).
- `KELT-4_A-BC.NIRC2_Kp.rel.dat` and `KELT-4_A-BC.NIRC2_Ks.rel.dat`: the
  A -> B+C photocenter, one dataset per band (`ABC_Kp`, `ABC_Ks`). The
  photocenter of an unresolved pair depends on the band, so these are kept
  out of `KELT-4_A-BC.rel.dat`, whose historical epochs are weighted in V.
- `kelt4.sed.yaml`: the resolved m_B - m_C rows (`pos: [B]`, `neg: [C]`)
  and the NIRC2 A-(B+C) contrasts (`pos: [A]`, `neg: [B, C]`).

Each file's header repeats the method and gives its own error budget.

## Error budget

The frame-to-frame scatter is 0.01-0.04 mag in photometry and 0.05-0.3
mas in astrometry. Neither is the error: the mismatch between A's image
and the true PSF at B and C is fixed for a given pointing. It averages
down over frames taken at one pointing but not between nights or
pointings.

- **Close-pair photometry (B-C): 0.05 mag in K, 0.10 in J.** The same
  two-copies-of-a-PSF fit was run on three archival NIRC2 systems shaped
  like KELT-4: 50-85 mas pairs with a single star ~1" away, 20 nights in
  total. Their nightly means scatter by 0.040 mag (68%: 0.03-0.05) beyond
  the within-night errors. So one night of K data is good to ~0.05. J
  matches the template worse (0.10 frame rms) and is given 0.10.
- **Wide-pair photometry (A-(B+C)): 0.08 mag.** The PSF changes over
  1.6". The three 2015 dither positions differ by 0.1 mag. Pairs a few
  arcseconds apart in the archive that 2MASS also resolves scatter by
  ~0.08 about 2MASS.
- **Astrometry: set by the pointing.** The three 2015 dither positions
  disagree far more than the frames at any one position. B-C differs by
  0.77 mas and 1.3 deg rms; A -> B+C by 2.3 mas and 0.043 deg. 2015 uses
  the standard error of the three per-position means. 2012 has one
  pointing and uses the full per-position rms. The plate-scale and
  north-angle calibration errors are added; they matter only for A ->
  B+C.
- **Br-gamma variability** does not enter: these are broadband filters.

## Comparison with the discovery paper

Eastman et al. 2016 reduced the same 2012 NIRC2 frames. Their values
disagree with ours by more than their quoted errors:

| 2012-05-07 | Eastman et al. 2016 | this reduction |
|---|---|---|
| B relative to C | 49.14 +/- 0.39 mas, 325.23 +/- 0.13 deg | 47.86 +/- 0.80 mas, 324.46 +/- 1.40 deg |
| A -> B+C | 1573.2 +/- 1.8 mas, 28.887 +/- 0.070 deg | 1562.58 +/- 2.50 mas, 29.323 +/- 0.050 deg (Kp photocenter) |

Two things explain the published numbers:

- **Their A-(B+C) point is A -> B, not A -> the B+C photocenter.** Moving
  our Kp photocenter to B, using the measured flux ratio and the B-C
  vector, gives 1573.3 mas at 28.51 deg. Their separation is identical.
  The photocenter is 10.6 mas closer to A than B is.
- **Their position angles are rotated by a few tenths of a degree.**
  Their A-(B+C) PA is our A -> B PA plus 0.38 deg. Their B-C PA is 0.77
  deg above ours, in the same direction. A different north angle or
  distortion convention rotates every PA by the same amount. That
  accounts for half of the B-C offset; the other 0.39 deg is well inside
  our 1.4 deg B-C error.

The discovery paper's quoted errors (1.8 mas, 0.07 deg on A-(B+C); 0.39
mas, 0.13 deg on B-C) are the frame-to-frame scatter at one pointing. The
2015 dithers show that the per-pointing systematic is larger: 2.3 mas and
0.04 deg for A-(B+C), 0.8 mas and 1.3 deg for B-C.

Gaia DR4 independently confirms this reduction. The DR4 resolved-pair
solution gives B+C a proper motion relative to A of (-0.876, +1.675) +/-
0.045 mas/yr (East, North). Our Keck photocenters from 2012 to 2015 move
by (-0.76, +1.31) +/- ~0.8 mas/yr, in agreement. Going instead from the
published 2012 point to our 2015 point implies (+0.69, -2.85) mas/yr,
which disagrees with DR4.

Both are reductions of the same photons, so only one can be used. The
data files use this reduction and record the published values in
comments.

## Gaia DR4

- `KELT-4_A-BC.GaiaDR4_G.rel.dat` (dataset `ABC_G`, band G) holds the
  separation and PA of the DR4 resolved-pair solution of A and B+C
  (`gaiadr4.nss_resolved_pair`, ResolvedPairLinear): 1567.06 mas at
  29.017 deg at J2017.5. The formal error is ~0.05 mas. The file uses 0.5
  mas because B+C is a 48 mas pair that Gaia partly resolves (RUWE 3.15).
  The 2015 Keck point, carried to J2017.5 with the DR4 relative proper
  motion, lands within 1.2 mas of it.
- The DR4 relative proper motion is the prior on the A-(B+C) velocity
  terms in `kelt4_sed.params.yaml`.
- A's DR4 parallax (4.526 +/- 0.009 mas) is 3 sigma below DR3. It is noted
  in the params file but not used until the DR4 parallax zero point is
  published. The B+C parallax is not used: the pair is partly resolved.
- DR4 has no two-body or acceleration solution for either source. Its
  epoch RVs of B+C (2-7 km/s per transit) are constant and already
  deblended from A, so they cannot give a double-lined B-C orbit.
