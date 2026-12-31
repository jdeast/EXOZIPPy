# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

It is deliberately a **trunk**: the commands, the architecture, the invariants that must survive even if you never follow a pointer, and a map of the deeper docs. Each subsystem's rulings live in a doc next to its code -- read the mapped doc BEFORE editing that subsystem. Those docs are not optional background: nearly every paragraph in them is a "this looks wrong, here is why it is deliberate, do not revert it", and losing one causes a real regression.

## Commands

```bash
# Install / update dependencies
poetry install --extras gui   # also after git pull (not `poetry update`,
                              # which rewrites poetry.lock)

# Intel (x86_64) macOS ONLY: plain `poetry install` cannot succeed there.
# This automates the one manual celerite2 step; the script's header has the
# why, MACOS_INTEL_INSTALL.md the two gaps and the same recipe by hand.
./scripts/bootstrap_intel_mac.sh

# Run all tests (runs in parallel by default: -n 6 --dist loadfile, set in
# pyproject.toml addopts). --dist loadfile pins each file to one worker so
# module/session-scoped fixtures are shared, not rebuilt per worker.
poetry run pytest

# Run a single test -- add -n0 to disable the parallel workers (faster startup
# and readable output for one test); the default -n6 otherwise spawns 6 workers.
poetry run pytest tests/test_config_healing.py::test_name -n0 -x

# Run the fitter on an example
cd examples/kelt4    && poetry run exozippy kelt4_rvonly.yaml
cd examples/ob140939 && poetry run exozippy ob140939.yaml

# Dump the full repo for AI review (see scripts/dump_code.py for flags)
poetry run python scripts/dump_code.py
```

`system.prepare()` must be called before `system.build_model()` in any script or test.

## Code style

Use plain ASCII in new code, comments, docstrings, and documentation -- avoid unicode punctuation and symbols. Use `->` not `→`, `--` or `-` not `—`/`–`, `...` not `…`, `sigma`/`Delta`/`chi2` not `σ`/`Δ`/`χ²`, `+/-` not `±`, `~` or `approx` not `≈`, `x` not `×`. Plain ASCII decorative separators (e.g. `# ---`) are fine; avoid box-drawing characters (`─` etc.) for these. This is a convention for new/edited content only -- do not go out of your way to rewrite unrelated existing unicode.

Public files never point into a developer's private notes. For provenance cite the public PR or issue that landed the work (e.g. "(#353)"); if a reader genuinely needs a measurement, table or rationale, put it in a public doc (the subsystem's `.md`, or a new file under `docs/`) and point there.

## Architecture

EXOZIPPy is a component-agnostic wrapper around PyMC. A user writes two YAML files — a system config (`*.yaml`) and a parameter override file (`*.params.yaml`) — and calls `exozippy <config.yaml>`. The high-level flow in `run.py` is:

All component-specific logic is handled within the components. The higher level codes (run, config, system, etc) rely solely on the generic component blueprint, not specific implementations.

```python
system = System(config, user_params)
system.prepare()           # I/O + registration + symbolic solving
model  = system.build_model()
pm.sample(...)
```

### The seven lifecycle stages

`System.prepare()` drives stages 1-4; `System.build_model()` drives stages 5-7.

| Stage | Method | What happens |
|-------|--------|--------------|
| 1 | `comp.load_data(system)` | File I/O; push data-derived hints to ConfigManager |
| 2 | `comp.build_maps()` | Build integer index arrays (`*_map`) linking children to parents |
| 3 | `comp.register_parameters(system)` | Declare `comp.manifest`; push component-level hints |
| 4 | `config_manager.finalize_user_params()` | Symbolic relaxation engine resolves all initvals/scales |
| 5 | `comp.build_tensor_maps()` | Auto-convert `*_map` numpy arrays → PyTensor int32 variables |
| 6 | `comp.add_parameter(model, name, system)` | Materialize PyMC nodes in topological order |
| 7 | `comp.build_likelihood(model, system)` | Add `pm.Normal`/`pm.Potential` observational constraints |

The component contract -- the four standard files per component, the auto-discovering factory, the manifest vocabulary and the build order -- is in `src/exozippy/components/components.md`.

## Invariants

These hold everywhere and are repeated here because a reader who never follows a pointer still has to know them.

- `system.prepare()` must be called before `system.build_model()` (above), and the plain-ASCII rule (above) governs everything anyone writes.
- **Never write into `config_manager.user_params` from a component.** `setdefault` there looks like it preserves user precedence, and does -- but the entry then *is* a user entry as far as everything downstream can tell: the provenance ledger, `export_solution`, `initval_source`, `probe_derivable`'s flat, `resolve`'s `user_modified`/`user_prior_modified` flags (the `*` in run.py's startup table) and the GUI all report a value the user never wrote. It also has a second effect nobody intends: `finalize_user_params` registers every unmapped `user_params` key as a **leaf symbol** in the relaxation engine, so an injected `star.av` became an engine symbol with its own ledger row, its own default-armor value and its own inject-back initval, for a parameter instance that does not exist -- the "orphaned 2-part rows" `export_solution` filters out by hand. Both remaining injections (the SED grid bounds; `AstrometryInstrument`'s `sigma: 0` pin on a `fluxfrac` the SED supplies) were removed in 2026-08 with **bit-identical start logp on all ten shipped examples** that exercise either component. Neither was ever a candidate for `add_hint`: a hint is a *ranked start value*, one scalar feeding `initval`, whereas `lower`/`upper`/`sigma` never enter the provenance ledger at all -- which is also why the fix carries no rank. Tests: `tests/test_component_override_channel.py`.
- **There are TWO conversion factors in the codebase and they are RECIPROCALS.** `Parameter._get_conversion_factors` (parameter.py) is the **internal -> user** multiplier; `ConfigManager.get_conversion_factor` (config.py, via the `unit_conversion` helper) is the **user -> internal** one. So `* factor` means opposite things in the two modules, and confusing them is silent -- `outputs/ledger.py` divided where it had to multiply and reported **every** converted parameter in `<prefix>_results.csv`, the rejected-seeds text and the rejected-modes LaTeX table wrong by `factor**2` (`examples/hd80606`'s planet mass: 1.45e-06 jupiterMass for a start of 1.596; `examples/GaiaBH1`'s `star.ra`: 0.0799 deg for 262.171). Nothing outside `Parameter` may reach for a factor: call `to_internal(val, index=None)` / `from_internal(val, index=None)` and the direction is in the name.
- **Never compose branch log-densities with `pt.where`** (the JAX where-trap): `where`'s VJP multiplies the unselected branch by zero, and `0 * NaN` or `0 * inf` poisons the gradient of the whole expression on every backend, while the C backend's finite dlogp hides it. Combine branch logps with `pt.logaddexp`, keep a floor on a radicand rather than on the result -- **and that floor must be STRICTLY POSITIVE**, because `pt.maximum(x, 0.0)` has zero gradient on the clamped side while `sqrt'(0)` is infinite, so flooring a radicand *at zero* rebuilds the very `0 * inf` this rule exists to prevent (`ECC_FLOOR`/`CHORD_RADICAND_FLOOR` in `components/orbit/physics.py` are the two worked examples; the second cost 46% of a shipped parameterization's support and froze chains at the denormal step size for a whole run, reviews 1.8.2 and 1.8.5) -- and use the soft-bound helpers in `src/exozippy/potentials.py` for a penalty that needs a gradient pointing back. A soft bound cannot rescue a NaN elsewhere in the sum: one NaN poisons the whole gradient vector, so the hard shield being finite is a *precondition* for the soft one doing anything. Likewise assemble a mixed value vector with `pt.set_subtensor`, not `pt.where`.
- **No fallbacks for internal invariants.** A code path that notices a malformed, missing or mis-shaped value the codebase ITSELF produced -- a `.get(key, default)` on an internal dict whose key must exist, a `getattr(obj, name, None)` on an internal object, an `isinstance` coercion, `np.broadcast_to` / `atleast_1d` / `nan_to_num` on an internal channel, a bare `except Exception` that logs and proceeds, a second-chance lookup under an alternate spelling -- and then repairs it and continues is not robustness. It masks an upstream bookkeeping bug and turns a loud failure into a silently wrong number, table or plot (the ob09020 start plot showed a stale q for weeks behind exactly such a path). Get the bookkeeping right at the source, and where the seam is reached anyway RAISE, naming the offender (the parameter, component, key or file). The only fallbacks that stay are the ones that sanitize UNAMBIGUOUS user input as a quality-of-life measure -- a scalar broadcast in a params file, a `~` in a path, an optional block that is legitimately absent -- and those translate to the one strict internal spelling immediately at the boundary, per the ONE-SPELLING rule in `config.md`. User-facing names are CASE-SENSITIVE and are never case-folded (filter names, magnitude systems -- SDSS g is not Gaia G; JDE 2026-10-01): a case variant raises, and may suggest the right spelling but never accepts it. Before writing a fallback ask: can a correct upstream ever produce this input? If not, raise. JDE ruling 2026-09-25 (#342).

## Subsystem map

Each line names when to read the doc. Read it first; do not reconstruct its reasoning from the code.

- Before adding a component, or touching the manifest vocabulary (`manifest.py`), the build graph (`graph.py`) or the physics registry (`physics_registry.py`), read `src/exozippy/components/components.md`.
- Before changing how a config value, hint, override, bound or link is resolved, how the relaxation engine (`src/exozippy/relaxation.py`) decides which start absorbs a discrepancy, a `defaults.yaml` `rank:` or the precedence ladder -- or the three user-facing spellings of an element name -- read `src/exozippy/config.md`.
- Before changing how a `Parameter` becomes a PyMC node (units, start values, pins, per-element roles, how a component-added prior is reported, the direction latents and the automatic direct-angle switch in `angles.py`), read `src/exozippy/components/parameter.md`.
- Before touching `init_scale`, `bound_scale`, the startup probe or the persisted whitening state, read `src/exozippy/whitening.md`.
- Before projecting anything onto the sky, or "fixing" a sign in orbit, astrometry or microlensing geometry, read `src/exozippy/skyframe.md`.
- Before changing the run flow, the restart-file writer (`mkparam.py`) or trace reuse (`trace_meta.py`), read `src/exozippy/run.md`.
- Before touching how data files are read (columns, masks), detrending, the noise model, Gaussian-process noise or robust likelihoods, read `src/exozippy/components/instrument.md`. The astronomical time systems (`time_frame`, `time_scale`, BJD_TDB conversion) are a separable mixin in `src/exozippy/components/timesystem.py`, deliberately NOT part of the field-neutral data scaffolding -- its defaults convert nothing, so a component from another field could inherit it, work, and still advertise a barycentric correction it never applies.
- Before changing what an RV file means, the RV model's time argument or the instrument offset `gamma` -- or touching the in-model barycentric correction (`data_format: raw_redshift`: raw measured redshifts, corrected from the FITTED star and orbits per Wright & Eastman 2014, `components/rvinstrument/redshift.py`) -- read `src/exozippy/components/rvinstrument/rvinstrument.md`; the recommended format for PUBLISHING raw redshifts is `docs/raw_redshift_data.md`.
- Before touching the microlensing likelihood, the seeding (the built-in peak finder; the removed MMEXOFAST keys), or the lens/source body maps, read `src/exozippy/components/mulensing/mulensing.md`.
- Before comparing a microlensing parameter to a published one, converting to or from another modelling code, or "fixing" a microlensing sign, read `src/exozippy/components/mulensing/conventions.md` -- the origins, the parallax signs, `alpha`, `q > 1`, and the mappings onto the other common literature conventions. The Conventions section of paper III carries the same numbered claims. The chi2 tables behind the `alpha` rules (C8.2, C8.5, C8.6) are in `docs/alpha_conventions.md`.
- Before giving the blended light of a microlensing target a parameter of its own, touching the unresolved-background component (its per-band flux, its light-curve tie, its photocenter and proper-motion prior), adding a prior on the background's fluxes or colors, or letting another component read it, read `src/exozippy/components/background/background.md`.
- Before changing the dust-map prior tool (`exozippy-mkdust`: which maps it reads, the default map, the Nataf+2013 conversion to A_V, the widths), read `docs/dust_maps.md`.
- Before touching the red-clump reference (`components/redclump/`), the SED flux-source seam (`Component.sed_flux_sources`) it is read through, the interim source-extinction tie, or how a published clump extinction reaches a fit, read `src/exozippy/components/redclump/redclump.md`.
- Before changing a stellar prior (IMF, the FFP mass function, distance), an empirical stellar or planetary relation, the planet mass coordinate, the planet radius coordinate (`fitp`: R_P or R_P/R_*), or the planet radius prior (uniform in R_P/R_*), read `src/exozippy/components/star/star.md`.
- Before touching the galactic model's coordinates -- the galactocentric frame, `line_of_sight_basis`, `galactic_xyz`, `polar_velocity`, the bar angle, or any sign in the velocity transform -- read `src/exozippy/components/galacticmodel/galacticmodel.md`. Positions and velocities come from ONE astropy transform, mirrored in x into genulens's orientation; building either by hand is how review 1.7.1 happened.
- Before touching the MIST evolutionary tracks, the grid loader, the systematic floors or the EEP -> age Jacobian, read `src/exozippy/components/evolutionarymodel/evolutionarymodel.md`.
- Before changing orbit topology or planet membership (a planet's orbit and host come from the orbit groups, one spelling), the orbit `type:` (Keplerian, a linear/quadratic Taylor orbit -- the RV slope/curvature and the lens's linear orbital motion -- or a `static` pairing with no dynamics), the `tc` window, or the eccentricity/inclination coordinates (`fitvcve`, `fitchord`), read `src/exozippy/components/orbit/orbit.md`.
- Before touching a planet's per-epoch transit offsets (`ttv`/`tiv`/`tdeltav`: one offset per observed epoch, the structural epoch map, the complement basis that removes the degenerate directions, the stale-epoch warning, the `<prefix>_epochs` table), read `src/exozippy/components/planet/ttv.md`.
- Before touching limb darkening, filter identity, the bolometric-correction grid, an SED flux hook, a star's extinction or the sight-line dust profile (`sed.distance_constrains_av`: one monotone A_V(d) per sight line, the near/far R_V split) or the extinction law (`sed/extinction.py`: CCM89 + O'Donnell joined to a fitted near-IR power law, `sed.nir_alpha`), read `src/exozippy/components/sed/sed.md`.
- Before adding a sampler, or changing chain sizing or start populations, read `src/exozippy/samplers/samplers.md`.
- Before adding a table column, a LaTeX macro, a prose sentence or a plot, read `src/exozippy/outputs/outputs.md`.
- Before changing the credible-interval width, the table caption, or anything that summarizes a posterior, read the "credible-interval width" section of `src/exozippy/outputs/outputs.md`. The width is ONE run-level setting (`src/exozippy/reporting.py`, `reporting: {credible_interval: ...}`), defaulting to the 1-sigma astronomy convention; median + 68% is not universal, and a component reporting for another field reports in that field's convention.
- Before touching the pharmacokinetics components, read `src/exozippy/components/pharmacokinetics/pharmacokinetics.md` -- and its `README.md` first, which states plainly that the set was written by an astronomer and an LLM with no domain reviewer and is a demonstration of the component-agnostic architecture, not a validated PK tool. That doc also records what building a non-astronomy component found about the core.
- Before writing or running tests, read `docs/testing.md`.
- Before adding or changing a log message, read `docs/logging.md`.
- The GUI (`src/exozippy/gui/`): the optional browser GUI (`exozippy-gui` console script, `gui` extra) is a component-agnostic FastAPI + React wrapper around the backend contracts (`introspect`, `utilities/registry`, `solve_api`, `chart`, `evaluator`, `gui/runner`). Its full architecture -- server modules, the HTTP/WebSocket API, the frontend tabs, the Solve-then-live-sliders interaction, and the invariants (component-agnostic, ruamel round-trip, process isolation, local-only) -- is documented in `src/exozippy/gui/gui.md`. Read that before adding a tab, endpoint, or utility to the GUI, or before changing how the GUI consumes a component.

## Tests

Conventions and the suite's runbook are in `docs/testing.md`.
