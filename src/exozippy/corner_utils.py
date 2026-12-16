"""Shared helpers for building corner plots from an ArviZ posterior.

Components decide *which* variables and labels go into a corner plot
(component-specific); this module only handles the generic mechanics of
flattening posterior variables into a sample matrix and rendering it.
"""

import logging
import multiprocessing as mp

import matplotlib.pyplot as plt
import numpy as np

from . import reporting
from .constants import CORNER_DPI, CORNER_MAX_PX, CORNER_THIN_SEED

logger = logging.getLogger(__name__)


def _quantile_triple():
    """``[low, 0.5, high]`` for corner's ``quantiles=``, at the reporting width."""
    low, high = reporting.quantiles()
    return [low, 0.5, high]


def _flatten_arrays(items):
    """Shared flattening core for both collectors below.

    ``items`` is a list of (arr, fallback_name, element_labels), where arr
    has the sample dimension last (ArviZ/Parameter.posterior convention);
    every other dimension is flattened into individual columns.
    """
    samples_list = []
    labels = []

    for arr, fallback_name, element_labels in items:
        arr = np.asarray(arr, dtype=float)
        n_samples = arr.shape[-1]

        if arr.ndim == 1:
            samples_list.append(arr)
            labels.append(
                element_labels[0] if element_labels else fallback_name
            )
        else:
            arr_flat = arr.reshape(-1, n_samples)
            n_elem = arr_flat.shape[0]
            if n_elem > 100:
                logger.debug(
                    f"corner_utils: {fallback_name} has {n_elem} "
                    "elements -- possible shape mismatch"
                )
            for i in range(n_elem):
                samples_list.append(arr_flat[i])
                if element_labels and i < len(element_labels):
                    labels.append(element_labels[i])
                else:
                    labels.append(f"{fallback_name}[{i}]")

    if not samples_list:
        return None, []
    return np.array(samples_list).T, labels


def collect_corner_samples(idata, var_specs):
    """Flatten posterior variables into a (n_samples, n_dims) array + labels.

    ``var_specs`` is a list of (var_name, element_labels) pairs. var_name is
    looked up in idata.posterior; missing variables are silently skipped
    (e.g. rho when the event is not finite-source). element_labels is either
    None (falls back to "var_name" / "var_name[i]") or an explicit list with
    one label per vector element.

    Note: a parameter that is a pure physics expression with no sampled
    elements and no user links never gets a pm.Deterministic node (see
    Parameter.build_pymc's ``track_node`` logic), so it never appears in
    idata.posterior at all -- e.g. microlensing's t_E is *always* in this
    category. Use collect_parameter_corner_samples for those.

    Returns (samples, labels), or (None, []) if nothing matched.
    """
    posterior = idata["posterior"]
    items = []
    for var_name, element_labels in var_specs:
        if var_name not in posterior.data_vars:
            continue
        arr = posterior[var_name].stack(sample=("chain", "draw")).values
        items.append((arr, var_name, element_labels))
    return _flatten_arrays(items)


def collect_parameter_corner_samples(param_specs):
    """Flatten Parameter.posterior arrays into a (n_samples, n_dims) array + labels.

    ``param_specs`` is a list of (Parameter, element_labels) pairs. Unlike
    collect_corner_samples (which reads idata.posterior directly), this
    reads each Parameter's already-reconstructed ``.posterior`` attribute,
    populated by System.distribute_posterior(idata) -- the mechanism that
    works for pure-expression parameters with no pm.Deterministic node (see
    collect_corner_samples' docstring) by evaluating the physics expression
    over the tracked posterior. Must be called after
    ``system.distribute_posterior(idata)``; parameters whose ``.posterior``
    is still unset are silently skipped.

    Returns (samples, labels), or (None, []) if nothing matched.
    """
    items = []
    for param, element_labels in param_specs:
        post = getattr(param, "posterior", None)
        if post is None:
            continue
        arr = getattr(post, "values", post)
        items.append((arr, param.label, element_labels))
    return _flatten_arrays(items)


# corner's own default bin count.  It is named here, and passed explicitly to
# corner.corner() below, because _drop_undrawable has to reason about the bin
# GRID corner will build -- so the two must not be allowed to drift.
CORNER_BINS = 20


def _label_at(labels, j):
    return labels[j] if j < len(labels) else f"column {j}"


def histogram_grid_degenerate(lo, hi, n_edges):
    """True when ``np.linspace(lo, hi, n_edges)`` is not a usable bin grid.

    THE ONE implementation of this test.  Two callers ask it, about two
    different grids, and they MUST agree -- one decides whether a parameter is
    given a corner column at all, the other whether a density can be drawn for
    it -- so the predicate lives here rather than being written twice:

    * ``_drop_undrawable`` below, with ``n_edges = CORNER_BINS + 1``.  corner
      builds every panel from ``np.linspace(lo, hi, n_bins + 1)`` and hands the
      resulting EDGE ARRAY to np.histogram / np.histogram2d.  A repeated edge is
      ACCEPTED there, so nothing raises; the failure is silent, most bins being
      empty by construction and the panel a full-width spike, which reads as a
      measured posterior of width ``hi - lo`` rather than as a parameter that
      never moved.
    * ``run.py``'s ``_dist_degeneracy``, with ``n_edges = _KDE_GRID_LEN + 1``
      (513, against corner's 21).  There the consequence is harsher: arviz asks
      np.histogram for a bin COUNT plus a range, and numpy rejects that outright
      with "Too many bins for data range", taking the whole trace page down.

    When the whole range spans fewer than ``n_edges - 1`` float64 steps the
    linspace cannot produce ``n_edges`` distinct, strictly increasing edges, and
    ``np.diff`` shows it as a non-positive step.  The test is therefore on
    REPRESENTABILITY, not on smallness: a well-measured parameter with a 1e-12
    posterior width has billions of float64 steps across it and is drawn
    normally.
    """
    return bool(np.any(np.diff(np.linspace(lo, hi, n_edges)) <= 0))


def _drop_undrawable(samples, labels, filename):
    """Drop what corner.corner() cannot draw, naming every omission.

    corner builds its panels from np.histogram, so it raises outright -- and
    takes the WHOLE corner plot down -- on a column with no dynamic range
    ("It looks like the parameter(s) in column(s) N have no dynamic range")
    and on one holding any non-finite value at all ("Axis limits cannot be
    NaN or Inf", since its default range is the column's raw min/max).  Both
    shapes are things a real fit produces: an element pinned with
    ``sigma: 0`` inside an otherwise sampled vector is exactly constant
    across every draw, and a short or stopped run leaves variables that never
    moved.

    Three passes, in this order so each terminates:

      1. columns with no finite draw at all -- else pass 2 would delete
         every row;
      2. rows (draws) still carrying a non-finite value -- such a draw
         cannot be placed in any 2-D panel involving that column anyway;
      3. columns whose surviving range cannot carry corner's bin grid --
         exactly constant, or spanning fewer float64 steps than there are
         bins (see histogram_grid_degenerate).

    Dropping beats passing an artificial ``range``: corner's ``range``
    argument also sets ``force_range``, which changes the axis limits of the
    panels that were fine, and a widened range around a constant would draw
    a spike that reads as a measured posterior.
    """
    finite = np.isfinite(samples)
    keep = [j for j in range(samples.shape[1]) if finite[:, j].any()]
    for j in range(samples.shape[1]):
        if j not in keep:
            logger.warning(
                f"corner plot ({filename}): omitting "
                f"{_label_at(labels, j)} (no finite draws); the remaining "
                "parameters are still plotted"
            )
    samples = samples[:, keep]
    labels = [_label_at(labels, j) for j in keep]
    if samples.shape[1] == 0:
        return samples, labels

    good_rows = np.isfinite(samples).all(axis=1)
    n_bad = int((~good_rows).sum())
    if n_bad:
        logger.warning(
            f"corner plot ({filename}): dropping {n_bad} of "
            f"{samples.shape[0]} draws that hold a non-finite value"
        )
        samples = samples[good_rows]
    if samples.shape[0] == 0:
        return samples, labels

    keep = []
    for j in range(samples.shape[1]):
        col = samples[:, j]
        lo, hi = float(col.min()), float(col.max())
        if lo == hi:
            # DEBUG: a constant column is a pinned (sigma: 0) element or a
            # stuck chain, and the convergence summary reports the latter.
            logger.debug(
                f"corner plot ({filename}): omitting {labels[j]} (constant "
                f"at {lo:.10g}); the remaining parameters are still plotted"
            )
        elif histogram_grid_degenerate(lo, hi, CORNER_BINS + 1):
            logger.debug(
                f"corner plot ({filename}): omitting {labels[j]} (range "
                f"{hi - lo:.3g} around {lo:.10g} spans fewer than "
                f"{CORNER_BINS} float64 steps, so it cannot be binned); the "
                "remaining parameters are still plotted"
            )
        else:
            keep.append(j)
    return samples[:, keep], [labels[j] for j in keep]


def save_corner_plot(samples, labels, filename, max_samples=1000):
    """Render a corner plot of ``samples`` (n_samples, n_dims) to ``filename``.

    Thins to at most ``max_samples`` rows (1000 is enough for visual quality
    and keeps corner.corner()'s memory use bounded). No-op if there is
    nothing to plot.
    """
    if samples is None or samples.shape[0] == 0 or samples.shape[1] == 0:
        logger.warning(
            f"save_corner_plot: no samples to plot for {filename}; skipping"
        )
        return

    if samples.shape[0] > max_samples:
        rng = np.random.default_rng(seed=CORNER_THIN_SEED)
        idx = rng.choice(samples.shape[0], size=max_samples, replace=False)
        idx.sort()
        samples = samples[idx]

    samples, labels = _drop_undrawable(samples, labels, filename)
    if samples.shape[0] == 0 or samples.shape[1] == 0:
        logger.warning(
            f"save_corner_plot: nothing left to plot for {filename} after "
            "dropping flat / non-finite parameters and draws; skipping"
        )
        return

    err = _render_in_child(samples, labels, filename)
    if err is not None:
        logger.warning(
            f"Corner plot failed (sample size {samples.shape[0]}, "
            f"file {filename}): {err}"
        )


def corner_dpi(fig_inches, max_px=CORNER_MAX_PX, dpi=CORNER_DPI):
    """The dpi for a corner figure of ``fig_inches`` (its larger side).

    corner sizes its figure in proportion to the number of columns (~2.1
    inches each), so at a fixed dpi the Agg pixel buffer grows as the
    SQUARE of the column count: ~28,500 px a side and several GB of RGBA
    for 90 columns, on top of the axes themselves.  Capping the larger side
    at ``max_px`` leaves every corner of up to ~50 columns exactly as it was
    and bounds the buffer of a wider one.
    """
    return min(float(dpi), float(max_px) / float(fig_inches))


def _render(samples, labels, filename):
    import corner

    fig = corner.corner(
        samples,
        labels=labels,
        bins=CORNER_BINS,
        # The reporting interval, from the ONE setting in reporting.py
        # -- the same width the tables and the caption use, so a run at
        # 95% cannot show 95% intervals in the table and 68% ones in the
        # corner plot.  This used to recompute 0.5 -/+ erf(1/sqrt(2))/2
        # inline (review 4.2.6), then read the SIGMA_1_* constants; the
        # constants are still the DEFAULT, reporting.py just makes the
        # width one question instead of a convention copied per site.
        quantiles=_quantile_triple(),
        show_titles=True,
        title_kwargs={"fontsize": 12},
    )
    # PNG (Agg) rasterizes to a fixed pixel buffer bounded by DPI x size,
    # unlike the PDF vector backend which holds every scatter marker path
    # in memory during serialization.
    fig.savefig(filename, dpi=corner_dpi(max(fig.get_size_inches())))
    plt.close(fig)


def _render_in_child(samples, labels, filename):
    """Draw the corner in a forked child; return None or the error text.

    A corner's memory grows as the square of its column count (~4 GB of
    axes for 90 columns before the pixel buffer), and the parent does not
    get it back: the figure is cyclic garbage that outlives plt.close until
    a gc pass, and even then the allocator keeps about half.  A wrap-up
    draws the global corner and then one per mode, so in-process each one
    stacked on the last: 3.4 -> 12.9 GB at the global corner of a ~90-column
    two-star fit, then +1.5 GB/min through the per-mode corners until the
    box ran out.  A child returns all of it to the OS when it exits.  The
    caller already dropped the undrawable columns, so the warnings about
    those stay in the parent's log.
    """
    ctx = mp.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)

    def child():
        try:
            _render(samples, labels, filename)
            send.send(None)
        except Exception as e:  # reported by the parent, as it always was
            send.send(f"{type(e).__name__}: {e}")
        finally:
            send.close()

    proc = ctx.Process(target=child, name="corner-plot")
    proc.start()
    send.close()
    try:
        msg = recv.recv()
    except EOFError:
        msg = None
        died = True
    else:
        died = False
    proc.join()
    if died or proc.exitcode != 0:
        return (
            f"the plotting process died (exit code {proc.exitcode}); "
            "a corner this wide may have run out of memory"
        )
    return msg
