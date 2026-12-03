"""The `sampler: {nuts: {...}}` block: NUTS options for the four HMC paths.

One small vocabulary, translated to each backend's own spelling (#623):

====================  ==========================  ===========================
key                   value                       default
====================  ==========================  ===========================
``dense_mass``        ``true`` / ``false``        ``false`` (diagonal metric)
``max_tree_depth``    integer >= 1                10 (every backend's own)
====================  ==========================  ===========================

How each backend spells them:

* ``numpyro`` -- ``NUTS(dense_mass=, max_tree_depth=)`` through
  ``sample_jax_nuts(nuts_kwargs=)``.
* ``blackjax`` -- ``window_adaptation(is_mass_matrix_diagonal=not dense)``
  and the NUTS kernel's ``max_num_doublings`` (blackjax forwards extra
  window-adaptation parameters to both the adaptation and the final kernel).
* ``nutpie`` -- ``adaptation="low_rank"`` for ``dense_mass: true`` (nutpie
  has no full dense metric; its low-rank-modified diagonal is its answer to
  correlated posteriors) and ``maxdepth``, through ``pm.sample(nuts=)``.
* ``nuts`` (PyMC) -- ``pm.NUTS(max_treedepth=)`` and, for a dense metric,
  ``potential=QuadPotentialFullAdapt`` centered on the start (PyMC's own
  ``init="adapt_full"`` builds the same potential, but ``init`` is ignored
  beside the explicit step run.py passes -- see ``RETIRED_SAMPLER_KEYS``).

numpyro also accepts a list of site-name groups for ``dense_mass``.  That
form is REFUSED here: pymc hands numpyro a flat positional list of value
arrays, so there are no site names for a group to name.

The block is validated before any work runs, and an unknown key or a
mis-typed value RAISES (a typo in a tuning knob would otherwise sample a
whole run with the default and say nothing).
"""

NUTS_OPTION_KEYS = ("dense_mass", "max_tree_depth")

# pymc's NUTS uses a shallower tree for its first 200 tuning draws
# (`early_max_treedepth`, default 8).  It is capped at the user's
# max_tree_depth, so a shallow cap is honored from the first draw.
_PYMC_EARLY_MAX_TREEDEPTH = 8


def validate_nuts_options(raw):
    """Check a ``sampler: nuts:`` block and return it as a clean dict.

    Args:
        raw: the block as read from the YAML (``None`` when absent).

    Returns:
        dict with only the keys the user set, values coerced to
        ``bool`` / ``int``.

    Raises:
        ValueError: for a non-mapping block, an unknown key, or a value of
            the wrong type or range.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"sampler: nuts: must be a mapping of NUTS options "
            f"({', '.join(NUTS_OPTION_KEYS)}), got {raw!r}."
        )
    unknown = sorted(set(raw) - set(NUTS_OPTION_KEYS))
    if unknown:
        raise ValueError(
            f"sampler: nuts: unknown key(s) {', '.join(map(repr, unknown))}. "
            f"Valid keys: {', '.join(NUTS_OPTION_KEYS)}."
        )
    out = {}
    if "dense_mass" in raw:
        dense = raw["dense_mass"]
        if not isinstance(dense, bool):
            raise ValueError(
                f"sampler: nuts: dense_mass must be true or false, got "
                f"{dense!r}. (numpyro's list-of-site-groups form cannot be "
                f"used here: pymc passes numpyro a flat list of value "
                f"arrays, so there are no site names to group.)"
            )
        out["dense_mass"] = dense
    if "max_tree_depth" in raw:
        depth = raw["max_tree_depth"]
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError(
                f"sampler: nuts: max_tree_depth must be an integer >= 1, "
                f"got {depth!r}."
            )
        out["max_tree_depth"] = depth
    return out


def numpyro_kwargs(opts):
    """``nuts_kwargs`` for ``sample_jax_nuts(nuts_sampler="numpyro")``."""
    out = {}
    if "dense_mass" in opts:
        out["dense_mass"] = opts["dense_mass"]
    if "max_tree_depth" in opts:
        out["max_tree_depth"] = opts["max_tree_depth"]
    return out


def blackjax_kwargs(opts):
    """``nuts_kwargs`` for ``sample_jax_nuts(nuts_sampler="blackjax")``."""
    out = {}
    if "dense_mass" in opts:
        out["is_mass_matrix_diagonal"] = not opts["dense_mass"]
    if "max_tree_depth" in opts:
        out["max_num_doublings"] = opts["max_tree_depth"]
    return out


def nutpie_kwargs(opts):
    """``nuts=`` for ``pm.sample(nuts_sampler="nutpie")``."""
    out = {}
    if "dense_mass" in opts:
        out["adaptation"] = "low_rank" if opts["dense_mass"] else "diag"
    if "max_tree_depth" in opts:
        out["maxdepth"] = opts["max_tree_depth"]
    return out


def pymc_nuts_step_kwargs(opts, model):
    """Keyword arguments for ``pm.NUTS`` on the plain PyMC path.

    Args:
        opts: the validated block (``validate_nuts_options``).
        model: the built model; a dense metric is sized and centered from
            its value variables at ``model.initial_point()``, the same
            vector PyMC's own ``init="adapt_full"`` centers on.
    """
    out = {}
    if "max_tree_depth" in opts:
        depth = opts["max_tree_depth"]
        out["max_treedepth"] = depth
        out["early_max_treedepth"] = min(_PYMC_EARLY_MAX_TREEDEPTH, depth)
    if opts.get("dense_mass"):
        from pymc.blocking import DictToArrayBijection
        from pymc.step_methods.hmc.quadpotential import (
            QuadPotentialFullAdapt,
        )

        point = model.initial_point()
        mean = DictToArrayBijection.map(
            {v.name: point[v.name] for v in model.value_vars}
        ).data
        out["potential"] = QuadPotentialFullAdapt(mean.size, mean)
    return out
