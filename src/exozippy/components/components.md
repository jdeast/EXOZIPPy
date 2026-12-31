# Components: structure, manifest, build order

What a component is, how the factory finds it, the manifest vocabulary and its single
interpreter, the physics registry, the topological build order, and how to declare a
per-instance parameterization.

Read this before adding a component, before touching the manifest vocabulary
(`src/exozippy/manifest.py`), the build graph (`src/exozippy/graph.py`) or the physics
registry (`src/exozippy/physics_registry.py`). Related: the element roles a manifest
entry can declare are in `src/exozippy/components/parameter.md`; the shared data-component
scaffolding is `src/exozippy/components/instrument.md`.

## The declared extension API

**Writing a new component is a supported extension point, and the contract is this document plus `parameter.md`.** The operative case is not a contributor who opens a pull request; it is someone who forks EXOZIPPy, writes a component for their own instrument or their own physics, and never pushes it back. That author never negotiates the contract with anyone, so it has to be written down rather than agreed. The declared surface is:

- **`Component`** (`components/component.py`) -- the seven lifecycle methods (the table in `CLAUDE.md`), `manifest`, `label`, and the `add_hint` / `add_override` channels documented in `src/exozippy/config.md`. One optional hook sits between stages 4 and 5: `revise_after_starts(system)`, for a topology decision that needs a SOLVED start (the SED's no-grid fallback, review 2.9.15). It returns `(message, param_paths)` per revision, and `System.prepare` then re-runs stages 3 and 4 once from the pre-solve inputs and logs and records each revision; see "A decision on a solved start" in `src/exozippy/config.md`. The default revises nothing. Beside it, `reread_after_starts(system)` redoes a stage-1 estimate that had to PROBE a start the solve then moved (the microlensing flux bootstrap, review 8.6.23): same `(message, param_paths)` return, same one extra pass, and a second non-empty answer raises; see "An estimate that READ a start too early" in `src/exozippy/config.md`. The extra pass does not print again what the first pass logged: `system._RepeatedRecords` drops a record identical (logger, level, text) to one the first pass emitted, so a component's stage-3 lines (a skipped Claret tie, an orbit group's links) appear once; a line whose text the second pass changes still prints (`tests/test_repeated_log_records.py`, `tests/test_orbit_star_links.py`). Another optional hook, `epochs_constraining(system, orbit)`, is how a component with time-stamped data tells `Orbit` at stage 3 which epochs it puts on which orbit and how much each tells about the orbit's conjunction time (`{orbit index: [(times, information), ...]}`, the Fisher information in 1/day^2 from the data and the stage-3 seeds, default `{}`), so the orbit can sample its conjunction at the information-weighted epoch (`src/exozippy/components/orbit/orbit.md`, "tc is SAMPLED near the data"). And `sed_flux_bands(system)` is how a component that reads the SED's predicted flux IN A BAND (a zeropoint tie, a dilution, a photocenter flux fraction) declares which `band:` blocks it reads, as a set of band names (default empty). The SED asks every component at ITS stage 1 -- its bolometric-correction grid is built there, and only a read band's filter must have a column, synthesized from the full-resolution spectra if the published tables lack one -- so the answer must come from what exists at construction (raw config, `__init__` bookkeeping, the params file), never from a stage-2 map; answer conservatively when unsure, since an undeclared band whose filter has no column is left out of the grid (`src/exozippy/components/sed/sed.md`, "Which band filters need a BC column").
- **SED flux sources and directly-read filters.** `sed_flux_sources(system)` returns `SEDFluxSource(name, paths, photometric_dof)` objects (default `[]`): something the SED evaluates exactly as it evaluates a star -- one bolometric correction per filter and a flux scale -- reading each input from the parameter PATH `paths` names (`"comp.<i>.param"` for every `SED.SOURCE_INPUTS`, plus `rv_dust` under `fit_rv_dust`), so an SED row may name it by `name` and the provider writes no SED code. A source with `extinction_anchor=True` (at most one: the red clump) is where the SED's sight-line dust profile is anchored, and its own `av` should then derive from `SED.profile_av_node` at its distance (`components/sed/sed.md`, "The sight-line dust profile"). `sed_flux_filters(system)` is a set of filter labels whose bolometric correction the component reads straight off the SED's grid (`SED.bc_node`), default empty. Both are asked at the SED's stage 1, from construction-time state, like `sed_flux_bands`. The one provider today is the red clump (`components/redclump/redclump.md`); the seam is `components/sed/sed.md`, "SED flux sources".
- **Per-epoch offsets and component reports.** `epoch_offset_data(system)` returns `[(times, half_exposure_days), ...]` (default `[]`): the observations a planet's per-epoch transit offsets (`ttv`/`tiv`/`tdeltav`) apply to. The planet asks every component at ITS stage 3 and gives an epoch a parameter only if some returned time falls in that transit at the start ephemeris; Transit is the one provider (`components/planet/ttv.md`). `write_reports(system, prefix)` writes a component's own output files after the shared tables (default: nothing; the report pipeline calls it on every active component and logs a WARNING if one raises, so a report never loses the run). The planet writes its per-epoch table there (`<prefix>_epochs.csv` / `.tex`), because hundreds of per-epoch rows do not belong in the main table.
- **Posterior warnings.** `posterior_warnings(system)` returns plain-text warnings (default `[]`) about the distributed posterior that only the component can judge -- a model sized at build time for a region of parameter space the posterior then left. `report_pipeline` calls `System.posterior_warnings()` right after `distribute_posterior` (beside the near-bound check); each message is logged at WARNING and printed as a `# WARNING:` line in run.py's results header, so a result read without the log still carries it. The one provider is `rvinstrument`: an RM file whose posterior vsini/beta passed what its Hirano+2011 quadrature resolves (`rvinstrument.md`).
- **`selected_sources(system)`** may be asked from stage 3 on (it answers from stage-2 maps): the galactic prior asks at stage 7, the red clump's source-extinction tie at stage 3.
- **`Parameter`** (`components/parameter.py`) -- its fields, units contract, and the four per-element roles. Read `parameter.md` before relying on any of it.
- **The manifest vocabulary** -- `manifest.py`'s `interpret_manifest_entry` and the entry shapes it accepts, described above.
- **The four-file component layout** and the auto-discovering factory, described immediately below: a component in a fork's own directory is found the same way a shipped one is.

These are NOT in the package root's `__all__`, and that is deliberate rather than an oversight: `exozippy.__all__` is the run-a-fit surface (`System`, `run_fit`, `__version__`), and writing a component is a different job from running a fit. Import them from their modules.

**Everything in `exozippy` outside those two surfaces is internal** -- importable, since none of this is enforcement, but free to change signature without a major version bump. That includes the GUI's backend modules (`introspect`, `solve_api`, `chart`, `evaluator`, `utilities/registry`, `gui/runner`): the GUI ships in this distribution, is versioned with it, and has no third-party consumer, so those stay refactorable as long as both sides move together (`gui/gui.md`). Review 8.13.6; tests: `tests/test_public_api.py`.

## Component structure

Each component lives in `src/exozippy/components/<name>/` and contains:
- `<name>.py` — class inheriting `Component`; implements the 7-stage methods
- `defaults.yaml` — default values, bounds, units, and expression wiring for every parameter
- `symbolic_physics.py` — SymPy `RELATIONS` (equations) and `get_symbol_map(component_config, system_config)` (maps abstract symbols → indexed YAML paths); must set `comp_key = "<yaml_key>"` to match the YAML block name. **Both arguments are required**: the second is the WHOLE parsed config, because a map builder may need another component's instances — the `mulensevent` split moves the lens and source body lists off the component whose relations reference them. There is no one-argument spelling and no signature introspection; an internal interface carries exactly one form. `get_symbol_map` may return a LIST of maps, and `RELATIONS` is instantiated once per map (identical instances dedup), which is how one config entry carries a relation set per source or per lens companion. A symbol mapped to `None` names a quantity THIS instance does not have, and every relation reading it is left out of that instance -- never bound to another instance's path, and never left as a bare symbol shared across instances. Its one user is the planet: a planet with no Keplerian orbit maps the orbit bridges (`period`, `sini`, `ecc`) to `None`, so its K, Kepler and m sin i relations do not exist (`components/orbit/orbit.md`, "Planet membership has one spelling"). A relation whose SHAPE depends on the config -- a sum over however many lens bodies there are -- cannot be a fixed `RELATIONS` entry; such a module may also define optional `get_extra_relations(component_config, system_config)`, returning equations already written in FULL-PATH symbols (`sp.Symbol("mulensevent.0.mlens_total")`), which ConfigManager registers as they are (a pathless symbol raises). Its one user is the microlensing total-mass sum (review 8.6.13).
- `physics.py` — PyTensor/numpy implementations decorated with `@register_physics`; function name must match `func_name` in `defaults.yaml`

The **factory** (`factory.py`) auto-discovers all `Component` subclasses by scanning subdirectories; the YAML key used to instantiate a component is the lowercase class name (or a `yaml_key` class attribute, which nothing in the tree sets -- three components restated the fallback as an explicit `yaml_key` until 2026-08, implying they differed from their class names when they did not; review 4.2.4). No registration step is required for new components. Abstract intermediate bases are skipped (`inspect.isabstract`), so a shared base can leave `Component`'s abstract methods unimplemented and never be instantiated. A module that fails to import is recorded rather than fatal -- **every** exception, not only `ImportError`, since a SyntaxError in one unused component used to abort discovery for every fit and every GUI open (review 2.2.3) -- and `System.__init__` consults `import_failures()` so a config that names the broken component still fails loudly.

Every component carries a **`label`**, declared on `Component` and defaulted to the class name: it is the heading of that component's block in the results table (`outputs/latex.py`'s `\sidehead`). Ten components assigned one while the base class declared nothing, so the single consumer had to `getattr`-guard -- the tell that it was not part of the contract (review 4.2.3).

## Physics registry

`@register_physics` (in `physics_registry.py`) populates `PHYSICS_REGISTRY` at import time. The `add_parameter` method in `Component` looks up `func_name` from `defaults.yaml` in this registry to wire up PyTensor expression lambdas. Any new physics function must use this decorator.

The registry is a **flat namespace keyed by bare function name** -- there is no component scoping, so two components registering the same name would shadow each other, last import wins. `register_physics` now raises on a duplicate rather than allowing that. If two components need the same physics, give it one owner and import it (see `components/planet/physics.py`'s `calc_density`). Name functions after what they *take* when the same quantity has several forms: `calc_logg_from_logmass` (star) vs `calc_logg_from_mass` (planet). These two used to collide as `calc_logg`, and planet's won -- so `star.logg` was silently computed as `LOGG_CONST + log10(logmass) - 2*log10(radius)`: wrong for every star, NaN below 1 solMass. It went unnoticed because nothing consumed `star.logg` (the SED built its own `loggsed` inline via a direct import, which is why fits were unaffected -- `loggsed` is a derived Parameter now, and reaches the same function through `func_name:`, i.e. through the registry) until `components/torres` needed it. Cover: `tests/test_physics_registry.py`. Note a direct `from ..star.physics import x` binds the function object and bypasses the registry entirely -- only `func_name:` lookups go through it.

## Graph and build order

`graph.py:determine_pymc_build_order()` reads every manifest entry's `expressions.deps` list and performs a topological sort. Dependencies referencing other components use the `"comp.param[map_name]"` syntax (e.g., `"star.mass[lens_map]"`); the brackets name the integer map attribute on the requesting component that provides the index slice.

**The manifest vocabulary has exactly one interpreter, `manifest.py` (`interpret_manifest_entry` -> `ManifestEntry`), and all three of its consumers go through it**: `graph.determine_pymc_build_order` (the build order), `Component.add_parameter` (stage 6) and `System.derived_params`. It answers three questions -- does this entry name an expression (`names_expression`), which `expressions:` block does it select given a resolved config (`expression_config`), and what deps does that expression take (`dep_names`, where a manifest `deps` list beats the block's) -- and hands back everything else as `options`. It imports nothing from the package, so any consumer can use it without a cycle, and it holds no component-specific knowledge.

**An `expr_key` the resolved config does not define RAISES** (`MissingExpressionError`, naming the component, the parameter, the missing key, the keys that are available, and the two legal spellings of a free parameter). It used to answer "free", in all three readers at once -- consistent, and silently wrong: a typo, a renamed block or a deleted `expressions:` section demoted a derived parameter to a sampled one with no message anywhere. Breaking `mulensinstrument.f_source`'s expr_key on `examples/ob08092` that way put an `f_source_raw` in `model.free_RVs` and moved the start logp from +6187.7 to -6.46e9, and the fit still ran and still reported. There is nothing legitimate to lose, because a free parameter has two explicit spellings (`None`, or an options-only dict) and neither is affected. Instrumenting the resolution across every shipped config found exactly one entry relying on the fallback -- `rvinstrument`'s `"gamma": "default"`, whose `expressions:` block was deleted in June 2026 -- and it is now `None`.

That raise is also what keeps the structural `names_expression` and the config-aware `expression_config` from disagreeing: the one state in which they could differ now raises instead of answering. `System.derived_params` asks through `expression_config` (resolving each entry, exactly as graph.py does) rather than structurally, because only the *build* path would ever reach that raise and `derived_params`' callers -- `solve_api`, the GUI's Tune tab -- never build a model. A structural answer there is precisely the silence this raise removes: `solve_api._bounds_diagnostics` skips parameters reported derived, so mislabelled `gamma` meant no RV offset was ever bounds-checked in the GUI, out-of-bounds start and all.

A manifest entry is derived **only** when it is a string or a dict carrying `expr_key` -- a dict holding just options (an `"overrides"` pin, a `shape`, a `table_note`) is a free parameter. That rule was `add_parameter`'s all along; the other two readers were hand-written copies of it and drifted. graph.py fell back to the `default` expression for *any* dict entry, which was inert only while no pinned free parameter had an **unused** `expressions:` block in its defaults.yaml, and became a hard "Dependency Error" the moment one did (Band's linear-law `u1`, whose Kipping expression the manifest deliberately ignores; planet's `beam` "off" entry, which made every orbit-less config demand an RV semi-amplitude). The fallback could only ever add edges `add_parameter` does not use, never supply a needed one -- the parameters it applied to are free by definition -- so adopting the shared reader strictly removes spurious edges. Verified: byte-identical build order and `derived_params()` on all 19 shipped example configs that build. Do not re-derive the rule at a call site; add the question to `ManifestEntry`. Tests: `tests/test_manifest_interpreter.py` (contract, the graph-level regression, and the real Band `u1` reproduction end to end).

## Building a model twice on one System

`System.build_model()` may be called more than once on a prepared System, and the second model must be a complete, independent graph. Two mechanisms make that true, and both had to be fixed for either to matter (reviews 1.5.2, 3.14.12):

- **The already-built guard is per BUILD, not per System.** `Component.add_parameter`'s "do not build this twice" check exists so a recursive dependency resolves once; a component persists on the System, so asking only "is there a `Parameter` here" handed the second build the *first* model's nodes and the second model's logp compile raised "Random variables detected in the logp graph". `Component._parameter_is_current(comp, name, model)` is the predicate every such site now asks: `add_parameter`'s own guard, the local and cross-component dependency resolvers, the user-link resolver, and the three component-side copies (`Orbit._chord_context`'s planet `p`/`ar`, `Orbit.add_parameter`'s group masses, `SED._ensure_star_nodes`). It stamps a weakref to the model in `Component._built_for_model` at `setattr` time; **absent provenance counts as current**, so a Parameter set by hand or by a test double behaves exactly as it always did. `_has_built_parameter` survives as the narrower type-only question it documents.
- **A cached node belongs to its build.** Declare its attribute name in the class-level `per_build_caches` tuple and `System.build_model` clears it before stage 5. Use this rather than another ad-hoc reset: `Instrument`'s outlier evaluators are cleared at the top of stage 7, which is early enough only because nothing reads them before then -- `SED._m_pred_matrix` is built at stage 6 (the mulensing zeropoint expression asks for it while parameters are still being materialized) and a stage-7 reset would come too late.

Tests: `tests/test_rebuild_caches.py`, whose graph walk asserts that no node of the second model descends from a random variable of the first -- the property, rather than the logp-compile symptom, so a leak that lands outside the logp graph is still caught.

## A plot never recomputes the model

**Anything a plot computes outside the model graph either reuses the compiled node or gets a numeric parity pin, including out-of-bounds and clamping behavior** (the standing rule review 7.14.1 asked to be written here; it is where every confirmed plot-vs-likelihood drift lived). For a data component the mechanism is one expression BUILDER that both `build_likelihood` and `compile_plotters` call -- a time tensor plus concrete per-file row blocks in, the model expression out -- so the plotted curve is the likelihood code run on other times (`AstrometryInstrument._rel_model`, `Transit._lc_model`, `RVInstrument._rv_model`; the contract, the drift it replaced and the plot-output consequences are in `src/exozippy/components/instrument.md`). A component that cannot yet do that (`mulensinstrument`) keeps a compiled-function parity test against the likelihood node instead. Do not add a third plot graph. The inputs of every compiled plotter are `system.plot_params`, and a parameter is one exactly when it has a SAMPLED element (the point then carries its whole Deterministic vector) or no DERIVED element at all; a vector that is inactive on one element and derived on the rest (the lens `s`/`alpha`/`q` in keplerian orbital motion) has no Deterministic and is left in the graph to be computed there. Listing it as an input fed it `initval` -- the user's seed instead of the derived value, and a TypeError when that seed was a scalar (examples/ob09020, 2026-09).

## Declaring a parameterization

The per-element roles these tables expand into are documented in
`src/exozippy/components/parameter.md`.

**Declaring a parameterization is a TABLE, not a hand-built mask** (`components/parameterization.py`). A component holds a per-instance choice read from its own config and a statement of what each choice uses; `mode_manifest(modes, table, options=...)` turns that into manifest entries, so the four consumers share one expansion instead of four hand-rolled ones. A parameter a mode does not name is inactive on that mode's elements -- that is how `linear` says it has no `q2`. Two properties make it safe to adopt: a single-mode system expands to **exactly** the manifest the component used to hand-write (bare-string `expr_key`, no `mask`, and an inert `inactive_value` dropped), and a parameter **no** instance uses is omitted entirely rather than declared wholly inactive (an all-linear band set has no `u2`, which is what its consumers' `"u2" in band.manifest` guard reads).

The sibling helper `pin_unselected(n_elements, selected)` is the **opt-in** pin, and the difference from an inactive element is the reason both exist: it pins through `"overrides"`, which layers *under* the params file, for a parameter that exists for every instance but is only wanted on some (a GP hyperparameter on the files that asked for one, an LD coefficient on the bands something reads, the BEER terms on the bands that fit them) -- so a user who explicitly wants one back still wins. An inactive element's pin is structural and unreported, because freeing it would add a dimension no likelihood term reads. `Instrument._register_gp`, `Instrument._register_robust` and `Band` (BEER terms + the unread-LD autopin) had that loop written out line for line; it is one function now (review 4.5.2, 4.5.3).

## Config flag vocabulary

Boolean config flags come in exactly three kinds, and the kinds do not share a
spelling.  Before adding a flag, pick its kind and follow that template.

- **Include-this-signal toggles, `fit<x>`** (`fitbeam`, `fitellip`, `fitthermal`,
  `fitreflect`): add a signal and its free amplitude to the model.  `finite_source`
  is this kind in spirit (physics inclusion) and is deliberately NOT spelled
  `fit_finite_source`: the finite-source effect is a direct measurement of rho and
  is always on when the physics is.
- **Coordinate choices, `fit<coord>`** (`fitvcve`, `fitchord`; `fitbigomega`,
  `fitvcvephi`, `fitalpha` -- an angle sampled directly rather than through its
  direction latents, whose ABSENT value means "the code decides from the
  polished start", `src/exozippy/angles.py`): sample in this
  parameterization rather than the default.  Only the coordinates change --
  **but that is a property the flag's owner has to PAY FOR, not one it gets.**
  Every sampled parameter carries a prior uniform over its own bounds and
  nothing generic inserts a Jacobian, so a non-linear change of coordinates
  silently changes the prior unless the component adds the term: `orbit` adds
  `vcvephi_log_prior` and minus `chord_log_jacobian` for exactly this
  reason, and `orbit.md` records that the SIGN is the term and needs its own
  test, because a finite-difference check passes under either.  A flip whose
  map has unit determinant (`pharmacokinetics`'s bases, which are linear in
  log space) owes nothing and satisfies this trivially.  A coordinate that is
  MANY-TO-ONE has no support: give it a one-to-one partner instead.  V_c/V_e
  paired with omega had two eccentricities per value, and the generic branch
  mixture written for it (a logsumexp over the roots in the likelihood, plus
  a per-draw branch assignment at wrap-up) never let HD 80606 converge; the
  ellipse angle `vcvephi` made the pair one-to-one and the mixture was
  deleted with its last user (review 2.3.40).  Differing SUPPORT
  between two parameterizations is separate and is allowed -- `planet`'s
  `linear` mass coordinate admits a negative mass and its `log_q` one cannot.
- **Tie toggles, `X_constrains_Y`** (`beam_constrains_mass`, `sed_constrains_blend`,
  `star_constrains_rho`): supply or sever a physics link between two quantities.
  The name states the INTENT -- the reason a user turns the tie on is that they
  want X's information to sharpen Y.  The mechanism is symmetric: a tie is a link
  in a joint density, not a one-way assignment, and information flows toward
  whichever side is less constrained by everything else.  That reversal is not
  hypothetical: on DC2018 event 128 the rho = theta_star/theta_E identity (the tie
  `star_constrains_rho` now controls) ran BACKWARD -- the priors on theta_E's side
  overrode the light curve's 2.5%-precise rho -- which is why each tie flag's
  severed mode reports the untied prediction (`rho_pred`) so the pull is visible.
  A `Z_links_X_and_Y` spelling would name the mechanism more honestly, but buries
  the searchable quantity mid-name and reads worse at the call site; the ruling is
  intent-named flags, mechanism documented here and in each flag's schema doc.

All three kinds are BOOLEAN, and **an n-way choice is still spelled with
booleans: one per alternative, at most one true, raising when more than one
is** (`subject.fitclv` / `fitkev` / `fitclke`, the three coordinate bases of
the pharmacokinetics model).  RULING (JDE, 2026-09-12), and it is about the
user rather than about the encoding: *"consistency is important; if the user
has two different ways to do the same thing in different contexts, it's
confusing."*  A reader who meets `fitvcve` in an orbit block and an enum in a
subject block has to learn two spellings for one idea, and that cost is paid
on every config anyone writes.

Be clear-eyed about what it costs in exchange: n booleans for n alternatives
make the illegal combinations REPRESENTABLE, so the parser owes an explicit
"more than one is set" error naming the flags -- an enum would have made that
state impossible.  That is a real trade and it was made deliberately, not
overlooked.  `band.ld_law` is NOT a counterexample: `quadratic` vs `linear` is
a different model (different parameter count), not a coordinate choice --
and neither is `orbit.type` (`keplerian` / the Taylor types / `static`), which
chooses between a Keplerian and a Taylor orbit.
`planet.mass_parameterization` WAS drift and is gone: it became the
exclusive pair `fitlogq` / `fitmsini` when the third coordinate arrived
(reviews 4.2.7 and 2.14.9), and the old key raises with its migration.

## Adding a new component

1. Create `src/exozippy/components/<name>/` with the four standard files.
2. Set `comp_key` in `symbolic_physics.py` and `prefix` property in the class to match the YAML key.
3. Declare `self.manifest` in `register_parameters()`. Manifest values: `None` (free parameter, no expression), `"default"` (use `expressions.default` from `defaults.yaml`), or a dict with `"expr_key"` and optional overrides. A dict with no `"expr_key"` is a free parameter carrying options; an `"expr_key"` naming a block the defaults.yaml does not define raises.
4. Every sampled (non-derived, non-fixed) parameter **must** have `lower` and `upper` in `defaults.yaml`, and an `init_scale` from some source -- `defaults.yaml`, a component `add_scale_hint`, or one the relaxation engine propagates through the relations; a SAMPLED element with none RAISES at build (review 3.14.22). It seeds the whitening probe, it is the prior width of an unbounded element with no `sigma`, and it is the unit the relaxation engine splits a correction in, so no constant is substituted for a missing one.
5. Say how the relaxation engine should treat its starts, in the two `defaults.yaml`/stage-3 places that exist for it (rule: `src/exozippy/config.md`, "Precedence, and which value absorbs a discrepancy"):
   - **`rank:` is a SEED key.** It sets the precedence a parameter's `defaults.yaml` start carries when that start SEEDS anything -- which it does only on a SAMPLED element (on a derived one the value is a fill and moves nothing, so a derived parameter never needs a `rank:` to keep it from pushing back on its inputs). Its value names a level of `config.PRECEDENCE_LADDER` (`rank: DEFAULT_WEAK` for a vague default that should absorb before any other; omit it for `DEFAULT`); a bare number raises. The eight old `rank: 5` entries were all of the "derived, so do not push back" kind and are gone.
   - **`declare_likelihood_backed(path)`.** If the component adds a stiff likelihood on a parameter (an evolutionary-model mass, the SED's temperature, an empirical relation's mass or radius), declare it in `register_parameters`: that parameter's start then decides at `PRECEDENCE_LIKELIHOOD_BACKED`, so poorly constrained seeds absorb a contradiction before it moves. Declare the coordinates the likelihood pins, not the quantities it merely compares.
   - **`add_constant(path, value)`.** If a relation needs an exact number the component knows only once its data are read (the microlensing event's Earth velocity at t0_par, review 8.6.23), map a symbol to an index-form path in `get_symbol_map` and supply its value with `config_manager.add_constant` -- again whenever the number changes. A constant is never a parameter, a seed or a ledger row; an unmapped path or a non-finite value raises.
6. Add the YAML key to example configs to test.
7. Declare EVERY key the component reads from its config block in `config_schema()`. The schema is enforced, not documentation: `System.__init__` calls `Component.validate_config_keys` on each block, and a key outside `config_schema()` plus `name` RAISES, naming the key and the instance and suggesting the right spelling (a parameter of the component, which belongs in the params file, or a near-miss of a known key). A key the code reads but the schema omits therefore raises too -- that is the point: a key nobody reads would otherwise be silently ignored (`docs/logging.md`, "User input is never silently ignored"; `tests/test_logging_policy.py` checks every shipped YAML). A key whose value names other instances is a `kind: "ref"` (its `accepts` lists the component yaml_keys it may point at), or, if it is an `"option"` that can also name instances (`transit.seddeblend`, `lens.orbit`, `redclump.colors`), carries `refers_to` with those yaml_keys: the GUI's rename and delete rewrite exactly the keys declared one of these two ways, so an undeclared reference keeps its old name, or index, after the edit (#688).

## Referring to a star

Every user-facing star reference -- an instrument's or a band's `star_ndx:`, an SED
`photType` entry, a relation component's `star:` key -- goes through the one translator
`components.component.resolve_star_ref(ref, star_names, where)`. It accepts an index
(`1`), a name (`"B"`) and either as a path (`"star.B"`, `"star.1"`), rejects a bool
(`star_ndx: true` is a typo, not star 1), range-checks the result, and puts the
caller-supplied `where` plus the known star names in every message.

There were three copies of this and, worse, two schemas that advertised the behaviour
without having it: `rvinstrument` and `band` both documented `star_ndx` as "Index or name"
while every consumer called `int()` on it, so a name crashed with a raw
`invalid literal for int()` (review 3.5.1). `Component.resolve_star_ndx(ref, where)` is the
component-side wrapper (`None` -> the default index), and it reads the star names off
`config_manager.system_config` rather than `system.star`, so a NAME resolves at
construction and at stage 1 -- before the Star component exists. With no system config
(a test stub) only indices resolve, which is the historical behaviour rather than a
spurious failure.
