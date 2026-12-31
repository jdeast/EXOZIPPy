"""The microlensing SOURCE component (8.6.17 stage 1).

One instance per SOURCE BODY.  Under ruling R1 every source's path is a
parallel line differing only by offset, so exactly the per-track quantities
live here: `t_0` (when that track crosses closest approach), `u_0` (its
perpendicular offset), `rho` (that source's angular size in Einstein units,
plus its `log_rho`/`rho_pred` coordinates), and the `fitu0te` coordinate
`u0te`.  Everything shared by the tracks -- t_E, theta_E, pi_E, mu_rel --
is on `mulensevent`.

Per-instance flags (the coordinate choice `fitu0te` and the tie toggle
`star_constrains_rho`) live on each source entry: per-instance flags on the
component that owns the coordinate is the established idiom (planet
`fitlogq`/`fitmsini`, orbit `fitvcve`).
"""

import logging

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from exozippy.components.component import Component
from exozippy.components.parameterization import mode_manifest

from .bodies import body_entries, derive_body_names
from .physics import _MM_NAN_ADVICE, U_0_FLOOR, floor_u_0_value

logger = logging.getLogger(__name__)


class Source(Component):
    """Per-source-body microlensing trajectory parameters.

    YAML shape::

        source:
          - body: star.SourceA
          - body: star.SourceB
            fitu0te: true
            star_constrains_rho: false

    Instances are named after their body star (``source.SourceA.t_0``), the
    Mann/Torres pattern, so the name form folds to index form at
    ConfigManager construction and the borrowed-name display machinery of
    the pre-split lens is gone (closing review 2.1.10).
    """

    @classmethod
    def normalize_config_block(cls, block):
        """Name each instance after its body BEFORE ConfigManager exists --
        the timing is the point (see StellarRelation.normalize_config_block
        for the history)."""
        return derive_body_names(block)

    def __init__(self, config, config_manager):
        # Idempotent with the hook above; kept so a direct instantiation
        # (tests, a standalone driver) still gets named instances.
        self.normalize_config_block(config)
        super().__init__(config, config_manager)
        self.label = "Source Parameters"

        sys_cfg = getattr(config_manager, "system_config", None) or {}
        self.bodies = body_entries(self.config, "source", sys_cfg)
        # Per-instance parameterization flags.
        self._fitu0te = [bool(c.get("fitu0te", False)) for c in self.config]
        self._severed = [
            not bool(c.get("star_constrains_rho", True)) for c in self.config
        ]

    @property
    def prefix(self):
        return "source"

    @classmethod
    def config_schema(cls):
        return [
            {
                "key": "body",
                "kind": "ref",
                "accepts": ["star"],
                "required": True,
                "doc": (
                    "The source star, as '<component>.<name-or-index>' "
                    "(e.g. 'star.SourceA').  A microlensing source is the "
                    "background star being monitored, so only stars are "
                    "accepted."
                ),
            },
            {
                "key": "fitu0te",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Sample the SIGNED effective timescale u0te = u_0*t_E "
                    "(days) for THIS source and derive u_0 = u0te/t_E. "
                    "Named for the product because t_eff collides with the "
                    "stellar effective temperature in the config namespace; "
                    "the LaTeX symbol stays t_eff. A coordinate choice like "
                    "fitvcve; the 1/t_E Jacobian potential is added in "
                    "build_likelihood. Default False."
                ),
            },
            {
                "key": "orbit",
                "kind": "option",
                "refers_to": ["orbit"],
                "accepts": None,
                "required": False,
                "doc": (
                    "Source orbital motion -- xallarap (conventions.md "
                    "C5.2; review 8.6.9): the orbit instance (name or index) "
                    "THIS source moves on; absent = a static source.  The "
                    "source must be alone on one side of that orbit; its "
                    "barycentric sky offset (the primary or the companion "
                    "track) enters its trajectory at exactly the parallax "
                    "slot, anchored at t0_par, with NO new sampled "
                    "parameters.  Two sources on one orbit, one per side, "
                    "are a linked binary source.  The orbit must be type: "
                    "keplerian -- a linear source drift is exactly "
                    "degenerate with (t_E, t_0, u_0, alpha) in the light "
                    "curve alone -- and must differ from any lens "
                    "companion's 'orbit:' (the lens binary)."
                ),
            },
            {
                "key": "star_constrains_rho",
                "kind": "option",
                "accepts": None,
                "required": False,
                "doc": (
                    "Default True: rho is the identity theta_star/theta_E "
                    "-- the stellar model (SED, evolutionary models, "
                    "relations, or priors) constrains rho alongside the "
                    "light curve's finite-source measurement. Set False "
                    "to sever the tie for THIS source: rho is sampled "
                    "directly (as log_rho) and the stellar prediction is "
                    "reported as rho_pred, so the pull between the two is "
                    "visible instead of silently arbitrated. Requires "
                    "finite_source (on the mulensevent block). Same "
                    "vocabulary as the planet component's "
                    "beam_constrains_mass and the instrument's "
                    "sed_constrains_blend. A tie is a physics LINK, not a "
                    "one-way assignment: information flows toward "
                    "whichever side is less constrained elsewhere "
                    "(components.md, 'Config flag vocabulary')."
                ),
            },
        ]

    # ------------------------------------------------------------------
    # Lifecycle stages
    # ------------------------------------------------------------------

    def build_maps(self):
        """Stage 2: star_map (one star index per source body) and a
        length-n event_map of zeros, so the cross-component deps on the
        one-element mulensevent vectors are PROVABLY aligned (the named map
        keeps the aligned=True fast path; a bare `mulensevent.theta_E`
        would broadcast correctly at length 1 but through the fallback path
        component.py warns about)."""
        self.star_map = np.array([ndx for (_, ndx) in self.bodies], dtype=int)
        self.event_map = np.zeros(self.n_elements, dtype=int)

    def register_parameters(self, system):
        """Stage 3: the per-source manifest, via the mode table."""
        event = getattr(system, "mulensevent", None)
        finite_source = bool(getattr(event, "finite_source", False))

        # A severed rho with no finite-source physics has nothing to sever.
        for j, severed in enumerate(self._severed):
            if severed and not finite_source:
                logger.warning(
                    f"{self.prefix}.{self.names[j]}: star_constrains_rho "
                    f"is false but finite_source is not set on the "
                    f"mulensevent block -- rho never enters the "
                    f"magnification, so there is nothing to sever; "
                    f"ignoring it."
                )

        # Per-instance modes: the (fitu0te, severed-rho) combination.  A
        # mode's table row names the parameters that instance uses; a
        # parameter no instance uses is omitted entirely (mode_manifest).
        modes = []
        for j in range(self.n_elements):
            severed = self._severed[j] and finite_source
            mode = "u0te" if self._fitu0te[j] else "plain"
            if severed:
                mode += "_sev"
            modes.append(mode)

        def row(fitu0te, severed):
            out = {"t_0": None}
            out["u_0"] = "from_u0te" if fitu0te else None
            if fitu0te:
                out["u0te"] = None
            if finite_source:
                if severed:
                    out["rho"] = "from_log_rho"
                    out["log_rho"] = None
                    out["rho_pred"] = "default"
                else:
                    out["rho"] = "default"
            else:
                # Point source: rho never enters the magnification, but
                # theta_star/theta_E is still DETERMINED by the source star's
                # radius and distance and the event's theta_E, so it is
                # reported (JDE 2026-09-14, review 2.6.14) -- which also gives
                # a point-source fit and a finite-source one a common column.
                # REPORTED, not derived: nothing may consume it, and a
                # reported element takes only the constraints the USER wrote
                # (parameter.md), so the defaults.yaml soft upper barrier on
                # rho -- a statement about finite-source magnification --
                # never becomes a logp term on a model rho is not part of.
                # report_only keeps it out of the trace enumerations (the
                # burn-in scan, the global corner) a point-source fit always
                # had.
                out["rho"] = {
                    "output_expr_key": "default",
                    "report_only": True,
                }
            return out

        table = {
            "plain": row(False, False),
            "u0te": row(True, False),
            "plain_sev": row(False, True),
            "u0te_sev": row(True, True),
        }
        # Inactive elements of a mixed vector are pinned at a bookkeeping
        # value that must sit strictly inside the hard bounds (the pinned
        # element still goes through the logit transform; design 2.2).
        # u0te = 0 is interior to [-5000, 5000]; log_rho keeps its
        # defaults.yaml initval (-2, interior) so no override is needed.
        options = {"u0te": {"inactive_value": 0.0}}
        self.manifest = mode_manifest(
            modes, table, options=options, where=self.prefix
        )

        for j, fitu0te in enumerate(self._fitu0te):
            if fitu0te:
                self.config_manager.add_scale_hint(f"source.{j}.u0te", 0.05)

    def _start_values(self, name):
        """Resolved start value of a source parameter as a 1-D float array,
        or None when it has none (unset, or a multi-seed entry that
        survived as a ragged object array)."""
        par = getattr(self, name, None)
        if par is None or par.initval is None:
            return None
        try:
            return np.atleast_1d(np.asarray(par.initval, dtype=float)).ravel()
        except (TypeError, ValueError):
            return None

    def _validate_pspl_start(self):
        """Stage 7: check the START values of the SAMPLED trajectory
        parameters, loudly and once.  The sibling of
        :meth:`Lens._validate_q_start`, and it makes the same split for the
        same reason: NaN raises (the fit cannot start), out of range warns
        (the fit begins at the floored value rather than at the seeded one
        -- the "the number I typed is not the number being fitted" case
        that goes unnoticed for months).  This is the half of the old scrub
        worth keeping, moved to where a raise is free: a check on the
        inputs at build time, not a mid-graph assert that would kill a run
        over a proposal the sampler already rejects on its own.

        **Only the SAMPLED elements of t_0, u_0 and u0te are checked, and
        that is deliberate.**  For a sampled element the ``initval`` IS the
        start: raw = 0 maps to it through the logit transform.  Under
        ``fitu0te`` a source's u_0 is DERIVED (u0te/t_E) and its u0te is
        the sampled coordinate, so the check moves to u0te for that element
        and the derived u_0 is skipped (review 2.6.8; the same
        element_is_derived split :meth:`Lens._validate_q_start` makes) --
        a NaN in that u_0's bookkeeping initval says nothing about the fit,
        and the floor warning would name a start the fit does not use.

        The other four quantities ``MulensEvent._get_safe_mm_params``
        handles -- t_E, theta_E, pi_E_N and
        pi_E_E, all on mulensevent post-split -- are DERIVED, and for a
        derived parameter ``initval`` is the relaxation engine's own
        bookkeeping, not the value the model starts at; the graph
        recomputes it from the sampled coordinates.  The two genuinely
        differ, so checking them here would be a false positive on working
        configs.  Measured on `examples/ob161003` (2S2L, two source slots,
        pre-split shapes): the engine left ``theta_E.initval =
        [nan, 0.8393]`` and ``pi_rel.initval = [nan, 0.125]`` -- it only
        ever needed to solve the second slot, both sources sharing one
        lens -- while the model started at a perfectly good
        ``theta_E = [0.8393, 0.8393]`` and a finite logp.  A NaN there says
        nothing about the fit.  (That the engine writes a NaN into a
        resolved value at all is a separate, pre-existing oddity; it is not
        this guard's business to report it.)

        The one range check is on ``|u_0| < U_0_FLOOR``: the fit will not
        start where the seed says, it will start at the floored value.
        ``u_0: 0`` -- a plausible seed for a high-magnification event -- is
        included, and it used to be the one case the floor MISSED
        (``sign(0) = 0`` made the old ``sign(u_0) * maximum(|u_0|,
        U_0_FLOOR)`` return 0 and left the peak magnification singular).
        ``physics.apply_u_0_floor`` now sends it to ``+U_0_FLOOR``; the
        warning names the value it will actually start at.  t_0 gets no
        range check -- it carries two finite hard bounds of its own -- and
        neither does u0te: the u_0 it implies divides by a DERIVED t_E.
        """
        # Per ELEMENT, not per vector: fitu0te is a per-source flag, so on a
        # mixed vector some u_0 elements are sampled and others derived
        # (review 2.6.8).  The _validate_q_start split, by role: a DERIVED
        # element's initval is engine bookkeeping and is skipped; under
        # fitu0te the coordinate that IS sampled, u0te, is checked instead.
        # INACTIVE elements (u0te on a plain source, pinned at 0) are
        # bookkeeping too.  manifest membership, not getattr: u0te exists
        # only when some source opts in.
        names = ["t_0", "u_0"] + (["u0te"] if "u0te" in self.manifest else [])
        sampled = {}
        for name in names:
            vals = self._start_values(name)
            if vals is None:
                continue
            par = getattr(self, name)
            keep = np.array(
                [
                    par.element_is_active(j) and not par.element_is_derived(j)
                    for j in range(vals.size)
                ],
                dtype=bool,
            )
            sampled[name] = vals[keep]
        nan_named = [
            f"{self.prefix}.{n} = {v.tolist()}"
            for n, v in sampled.items()
            if np.any(np.isnan(v))
        ]
        if nan_named:
            raise ValueError(
                "The lensing trajectory starts at a value that is not a "
                f"number: {'; '.join(nan_named)}.  {_MM_NAN_ADVICE}"
            )

        u_0 = sampled.get("u_0")
        if u_0 is not None and np.any(np.abs(u_0) < U_0_FLOOR):
            small = u_0[np.abs(u_0) < U_0_FLOOR]
            floored = [floor_u_0_value(v) for v in small]
            logger.warning(
                f"{self.prefix}.u_0 starts at {small.tolist()}, inside the "
                f"{U_0_FLOOR:g} floor on |u_0| (the magnification diverges "
                f"at u = 0), so the fit will actually START at {floored} -- "
                "and an exactly central trajectory has no side, so u_0 = 0 "
                f"is floored to +{U_0_FLOOR:g} by convention.  Seed the "
                "impact parameter you mean, with the sign you mean."
            )

    def build_likelihood(self, model, system):
        """Stage 7: start-value validation, and the fitu0te change-of-
        variables Jacobian -- u0te is this component's coordinate, so its
        correction lives here (design 1.4)."""
        self._validate_pspl_start()

        # fitu0te's change of variables: u_0 = u0te/t_E, so |du_0/du0te| =
        # 1/t_E and the correction is -log(t_E) per OPTED-IN source track
        # (per-instance flags; a single opted source reproduces the
        # pre-split single term).  t_E is the EVENT's -- one shared factor
        # for every track.
        n_u0te = int(sum(self._fitu0te))
        if n_u0te:
            event = system.mulensevent
            pm.Potential(
                f"{self.prefix}.fitu0te_jacobian",
                -n_u0te * pt.log(pt.maximum(event.t_E.value[0], 1e-12)),
            )
