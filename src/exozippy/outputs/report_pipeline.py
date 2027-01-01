"""Shared post-sampling reporting pipeline: mode identification ->
posterior distribution -> LaTeX/CSV table generation.

This is the block that used to live inline in run.run_fit() right after
sampling finished.  Its one production caller is run._wrap_up; the
exozippy-modes CLI reprocesses a saved trace by running that same wrap-up
(`recompute_trace: false`, review 1.3.9), not by calling this directly.
"""

import logging
from pathlib import Path

from .. import reporting
from .latex import build_csv_output, build_latex_output
from .modes import (
    DEFAULT_MAX_INVALID_FRAC,
    MODE_NO_VALID_DRAWS,
    MODE_OK,
    NoValidDrawsError,
    check_invalid_frac,
    identify_modes,
    mode_status_to_text,
)
from .texutils import latex_escape

logger = logging.getLogger(__name__)


def _declare_evidence_prose(system):
    """Declare the bridge-sampling method, at the site that opts into it.

    Same rule as ``add_prior_contribution``: the feature's own code path
    emits the feature's sentence, so the draft cannot claim a method the run
    did not use, or omit one it did.  ``prose.add`` is idempotent by key, so
    a second report on one System replaces rather than duplicates.

    Config facts only, per the prose contract -- which method was used and
    what it does.  The lnZ values and weights are fitted numbers and belong
    to the mode table.
    """
    prose = getattr(system, "prose", None)
    if prose is None:
        return
    prose.add(
        "The relative weight of each posterior mode was estimated from its "
        "local marginal likelihood by bridge sampling "
        r"\citep{Meng:1996}, using the optimal bridge against a "
        "multivariate Gaussian proposal fitted to that mode's own draws in "
        "the unconstrained sampling space. Each estimate carries a "
        "relative mean-squared-error diagnostic "
        r"\citep{FruhwirthSchnatter:2004}, and a mode whose diagnostic "
        "cannot support a confident answer is refused rather than reported.",
        section="evidence",
        key="report_pipeline.evidence.method",
        rank=10,
    )


def _declare_evidence_outcome_prose(system, applied, failed=False):
    """Say whether the evidence weights were actually adopted.

    A run diagnostic, not a fitted value -- the same category as the
    convergence and burn-in numbers the wrap-up prose already interpolates.
    It has to be said: the method sentence above describes an estimator that
    is allowed to refuse, and a draft that describes bridge sampling without
    saying the run fell back to occupancy would misreport the weights in the
    table next to it.
    """
    prose = getattr(system, "prose", None)
    if prose is None:
        return
    if applied:
        text = (
            "The bridge-sampling estimates were accepted for every mode, and "
            "the mode weights reported here are those evidence weights."
        )
    elif failed:
        text = (
            "The evidence estimation did not complete, so the mode weights "
            "reported here are draw-count occupancies."
        )
    else:
        text = (
            "The bridge-sampling estimate was refused for at least one mode, "
            "so the mode weights reported here are draw-count occupancies "
            "rather than evidence weights."
        )
    prose.add(
        text,
        section="evidence",
        key="report_pipeline.evidence.outcome",
        rank=20,
    )


def build_mode_reports(
    system,
    idata,
    prefix,
    min_weight=None,
    max_modes=None,
    feature_vars=None,
    seed=None,
    model=None,
    trace_path=None,
    max_invalid_frac=DEFAULT_MAX_INVALID_FRAC,
    force=False,
    raise_on_invalid=True,
    evidence_weights=False,
    seed_ledger=None,
    hot_status=None,
    mode_status=None,
    cores=None,
    eval_timeout=None,
):
    """Identify posterior modes, distribute the posterior, write tables.

    Writes ``<prefix>_modes.txt``, ``<prefix>_definitions.tex``,
    ``<prefix>_table.tex``, ``<prefix>_results.csv`` and, for a system
    with planets, ``<prefix>_nea.csv`` (``outputs/nea.py``).

    A mode-pass failure PROPAGATES (review 2.11.8).  It used to be caught
    and logged, and the tables then described the POOLED posterior of a
    possibly multimodal fit with no caveat in any artifact.  This runs after
    the trace is saved, so under the three-phase ruling (review 2.14.12) the
    recovery is the code fix plus a `recompute_trace: false` rerun.  The one
    designed failure is ``NoValidDrawsError`` -- every draw rejected by the
    numerical-validity filter -- which is not a broken mode pass but a
    broken trace, and is routed to ``check_invalid_frac``.

    Parameters
    ----------
    system : exozippy.system.System
        Must already have had ``prepare()`` and ``build_model()`` called
        (so every Parameter has its expression/metadata wired up) --
        ``distribute_posterior`` and the table builders below need that.
    idata : arviz.InferenceData
        Must have a posterior group (and ideally sample_stats["lp"]).
        Mutated in place: identify_modes attaches an integer 'mode'
        variable to idata.posterior.
    prefix : str or pathlib.Path
        Output files are written as '<prefix>_modes.txt', etc.
    min_weight, max_modes, feature_vars, seed : optional
        Passed through to identify_modes when not None; identify_modes's
        own defaults apply otherwise.
    model : pymc.Model, optional
        Required only when ``evidence_weights=True`` (bridge-sampling
        evidence estimation evaluates the model's logp).
    trace_path : optional
        Included in the ``check_invalid_frac`` error message (the trace and
        mode report are already written to disk by the time it can raise,
        so this just tells the caller where to look).
    max_invalid_frac, force : passed through to check_invalid_frac.
    raise_on_invalid : bool
        Live fits (run.py) must not silently emit final tables from a
        numerically broken run, so this defaults to True; the override is
        `modes: {force: true}`.  A caller passing False reports
        invalid-draw problems itself.
    evidence_weights : bool
        Opt-in per-mode evidence weighting (bridge sampling, a fallback /
        cross-check path -- see outputs.evidence). On success it replaces
        the occupancy weights and provenance on ``mode_report`` in place, so
        the LaTeX/CSV output below picks the new weights up automatically.
        Self-diagnosing: a single refused mode falls back to occupancy.
        Its logp evaluations run on a pool of at most ``cores`` workers
        (the sampler's grant; None is the AUTO grant), each call under
        ``eval_timeout`` (``sampler: eval_timeout:``; review 2.6.44).
    seed_ledger : list of outputs.ledger.SeedRecord, optional
        The multi-seed "considered and rejected" ledger built by run.py
        after the seed polish (outputs.ledger.build_seed_ledger). When
        given, each record is matched to a surviving posterior mode or
        marked rejected; the ledger section is appended to
        <prefix>_modes.txt, rejected solutions get Laplace rows in the
        CSV and a standalone <prefix>_rejected_modes.tex table. Absent for
        single-seed fits and for the trace-reprocessing CLI (the seeds no
        longer exist there).
    hot_status : dict, optional
        Outcome of the hot-chain suppressed-mode search
        (outputs.ledger.discover_hot_modes / hot_status_to_text), as built
        by run.py.  Rendered into <prefix>_modes.txt INDEPENDENTLY of
        ``seed_ledger``: "never searched" and "search failed" are exactly
        the states in which no ledger records exist, and they are precisely
        the states the report must not render as silence.
    mode_status : dict, optional
        In/out: filled in with the machine-readable outcome of the mode
        pass -- a ``state`` from the outputs.modes MODE_* vocabulary plus
        the invalid-draw bookkeeping -- following the status-dict pattern
        of outputs/ledger.py's hot-chain search and outputs/evidence.py's
        per-mode results.  A returned None always means "the draws are
        unusable" (MODE_NO_VALID_DRAWS): any other mode-pass failure
        raises (review 2.11.8), so MODE_FAILED is no longer produced here.
        A fresh dict is used when none is passed.

    Returns
    -------
    outputs.modes.ModeReport, or None when the mode pass found NO VALID
    DRAWS (``mode_status['state'] == MODE_NO_VALID_DRAWS``), which reaches
    the tables only past the invalid-draw gate (``force``).
    """
    prefix = Path(prefix)
    mode_kwargs = {}
    if min_weight is not None:
        mode_kwargs["min_weight"] = min_weight
    if max_modes is not None:
        mode_kwargs["max_modes"] = max_modes
    if feature_vars is not None:
        mode_kwargs["feature_vars"] = feature_vars
    if seed is not None:
        mode_kwargs["seed"] = seed

    # Identify posterior modes and label every draw: idata gains an integer
    # posterior['mode'] variable (-1 = invalid/unassigned) that
    # distribute_posterior and the table builders below key off of.
    mode_report = None
    modes_path = None
    if mode_status is None:
        mode_status = {}
    # A trace can arrive carrying labels from an EARLIER mode pass (one
    # persisted by an old exozippy-modes run).  They describe a different
    # pass, and distribute_posterior would apply them if this pass does not
    # attach its own (the no-valid-draws path): drop them first, so the only
    # labels anything below can see are this pass's (review 2.11.8).
    if "mode" in idata.posterior.data_vars:
        logger.debug(
            "Dropping the trace's stale posterior['mode'] labels from an "
            "earlier mode pass; this pass relabels every draw."
        )
        del idata.posterior["mode"]
    try:
        mode_report = identify_modes(idata, **mode_kwargs)
        mode_status.update(
            state=MODE_OK,
            n_draws=int(mode_report.labels.size),
            n_invalid=int(mode_report.n_invalid),
            invalid_frac=float(mode_report.invalid_frac),
            reasons=dict(mode_report.invalid_reason_counts or {}),
        )
        modes_path = Path(str(prefix) + "_modes.txt")
        modes_path.write_text(mode_report.to_text(), encoding="utf-8")
        if mode_report.n_modes > 1:
            logger.info(
                f"Posterior is multimodal: {mode_report.n_modes} modes, "
                f"weights {', '.join(f'{w:.3f}' for w in mode_report.weights)} "
                f"({'weights validated' if mode_report.weights_reliable else 'weights UNRELIABLE'}); "
                f"see {modes_path}"
            )
    except NoValidDrawsError as exc:
        # EVERY draw failed the numerical-validity filter.  This is the one
        # mode-pass failure that IS a statement about the draws, so it gets
        # its own state and is handed to the gate below -- catching it in
        # the broad clause is what let a 100%-invalid trace emit a clean
        # -looking table while a 1.1%-invalid one refused (review 3.17).
        mode_status.update(
            state=MODE_NO_VALID_DRAWS,
            n_draws=exc.n_draws,
            n_invalid=exc.n_invalid,
            invalid_frac=exc.invalid_frac,
            reasons=exc.reason_counts,
            per_chain_invalid=exc.per_chain_invalid,
            detail=str(exc),
        )
        logger.warning(
            "Mode identification found NO VALID DRAWS: %s. Nothing computed "
            "from this trace describes a posterior.",
            exc,
        )
        # Leave the forensic record in the file the user is pointed at.
        # Written before the gate raises (the raise is the point, but the
        # evidence has to survive it) and before the hot-status/ledger
        # sections append -- otherwise, on the non-raising paths, the only
        # <prefix>_modes.txt a user gets is one whose visible content reads
        # entirely normal.
        try:
            modes_path = Path(str(prefix) + "_modes.txt")
            modes_path.write_text(
                mode_status_to_text(mode_status), encoding="utf-8"
            )
        except Exception as write_exc:
            modes_path = None
            logger.warning(
                "Could not write the no-valid-draws mode report (%s: %s); "
                "the failure is reported here and by the check below",
                type(write_exc).__name__,
                write_exc,
            )
            logger.debug("No-valid-draws report traceback", exc_info=True)

    if raise_on_invalid:
        # The trace and mode report are already written at this point, so
        # evidence survives this raise; override via config
        # `modes: {max_invalid_frac: ..., force: true}` for forensic
        # re-processing of old/known-bad traces.  mode_status is what makes
        # the all-invalid case (no report at all) reach this gate instead
        # of slipping through the None check.
        check_invalid_frac(
            mode_report,
            max_invalid_frac=max_invalid_frac,
            force=force,
            trace_path=trace_path,
            modes_path=modes_path,
            status=mode_status,
        )

    # Optional per-mode evidence weighting (fallback / cross-check path).
    # On success it replaces the occupancy weights and provenance in place,
    # so the LaTeX weight row and CSV weight column below pick the evidence
    # weights up automatically.
    if (
        evidence_weights
        and mode_report is not None
        and mode_report.n_modes > 1
    ):
        _declare_evidence_prose(system)
        try:
            from .evidence import (
                apply_evidence_weighting,
                estimate_mode_evidences,
            )

            # The normalization constant is read at the whitening now in
            # place, which is the one the trace was sampled (or restored)
            # under -- see evidence.py, "Normalization".
            log_norm, norm_rows = system.evidence_log_norm(breakdown=True)
            logger.debug(
                "Evidence normalization: %+.3f nat over %d prior term(s) "
                "added to every mode's bridge lnZ",
                log_norm,
                len(norm_rows),
            )
            evidences = estimate_mode_evidences(
                model,
                idata,
                mode_report,
                log_norm=log_norm,
                cores=cores,
                eval_timeout=eval_timeout,
            )
            # idata= keeps posterior['mode'].attrs in step with the rewritten
            # weights/provenance instead of leaving the occupancy values
            # attached to the trace that ships to disk.
            applied = apply_evidence_weighting(
                mode_report, evidences, idata=idata
            )
            # Refresh the human-readable mode report with the new weights.
            modes_path.write_text(mode_report.to_text(), encoding="utf-8")
            logger.info(
                "Evidence weighting %s: weights %s (%s)",
                "applied" if applied else "refused (kept occupancy)",
                ", ".join(f"{w:.3f}" for w in mode_report.weights),
                mode_report.provenance,
            )
            _declare_evidence_outcome_prose(system, applied)
        except Exception as exc:
            logger.warning(
                "Evidence weighting failed (%s: %s); the mode weights are "
                "occupancy weights. The traceback is in the log file.",
                type(exc).__name__,
                exc,
            )
            logger.debug("Evidence weighting traceback", exc_info=True)
            _declare_evidence_outcome_prose(system, False, failed=True)

    # Hot-chain suppressed-mode search outcome.  Written whether or not a
    # ledger exists: the states worth distinguishing most ("never searched",
    # "search failed") are the ones that produce no ledger records at all,
    # so gating this on `seed_ledger` would silence exactly the cases it is
    # here to surface.
    if hot_status:
        try:
            from .ledger import hot_status_to_text

            if modes_path is None:
                modes_path = Path(str(prefix) + "_modes.txt")
            with open(modes_path, "a", encoding="utf-8") as f:
                f.write(hot_status_to_text(hot_status))
        except Exception as exc:
            logger.warning(
                "Hot-chain status reporting failed (%s: %s); the modes report "
                "lacks the suppressed-mode search outcome. The traceback is "
                "in the log file.",
                type(exc).__name__,
                exc,
            )
            logger.debug("Hot-chain status reporting traceback", exc_info=True)

    # Seeded-solution ledger: match every (polished) seed to a surviving
    # mode or mark it rejected, and report the rejected ones -- the
    # "considered and rejected" record that pure T=1 occupancy loses.
    # Appended AFTER any evidence-weighting rewrite of the mode report.
    if seed_ledger and mode_report is None:
        # No mode report means there is nothing to classify the seeds
        # AGAINST (review 1.11.5): with no surviving modes every seed would
        # read "REJECTED", in the modes file, the rejected-modes table and
        # the CSV -- the false statement the ledger exists to prevent.  The
        # only way here is MODE_NO_VALID_DRAWS past the gate (`force`).
        if modes_path is None:
            modes_path = Path(str(prefix) + "_modes.txt")
        with open(modes_path, "a", encoding="utf-8") as f:
            f.write(
                f"\nSeeded-solution ledger: {len(seed_ledger)} seed(s) NOT "
                f"classified -- mode identification produced no report "
                f"({mode_status.get('state')}), so no seed can be said to "
                f"have survived or been rejected.\n"
            )
        logger.warning(
            "Seed ledger: %d seed(s) NOT classified (no mode report: %s); "
            "no rejected-seed rows are written.",
            len(seed_ledger),
            mode_status.get("state"),
        )
    elif seed_ledger:
        try:
            from .ledger import (
                ledger_to_text,
                match_ledger_to_modes,
                rejected_records,
                write_rejected_latex,
            )

            match_ledger_to_modes(seed_ledger, mode_report)
            text = ledger_to_text(seed_ledger)
            if modes_path is None:
                modes_path = Path(str(prefix) + "_modes.txt")
            with open(modes_path, "a", encoding="utf-8") as f:
                f.write(text)
            n_rej = len(rejected_records(seed_ledger))
            if n_rej:
                write_rejected_latex(
                    seed_ledger,
                    str(prefix) + "_rejected_modes.tex",
                    hot_status=hot_status,
                )
                logger.info(
                    f"Seed ledger: {n_rej} seeded solution(s) rejected by "
                    f"the posterior; Laplace characterization in "
                    f"{modes_path} and {prefix}_rejected_modes.tex"
                )
        except Exception as exc:
            logger.warning(
                "Seed-ledger reporting failed (%s: %s); the modes report and "
                "the rejected-modes table lack the seeded-solution ledger. "
                "The traceback is in the log file.",
                type(exc).__name__,
                exc,
            )
            logger.debug("Seed-ledger reporting traceback", exc_info=True)

    # populate the parameters with the posteriors
    system.distribute_posterior(idata)

    # Every sampled element against a hard bound, with the component's own
    # remedy (review 8.2.2).  Here and not in run.py's wrap-up loop because
    # this is the first point at which every Parameter carries its
    # posterior, and a check that reads the trace directly would have to
    # re-derive the bounds the frozen transform already owns.
    try:
        from ..diagnostics import warn_posterior_near_bounds

        # Kept, not discarded: the warning goes to a log nobody re-reads
        # (on DC2018 062 it fired correctly on a source temperature pinned
        # to the BC grid's floor, 2.1 MB into the run log, and no artifact
        # ever mentioned it).  run.py's summary header prints these, which
        # is where results are actually read from.
        system._near_bound_hits = warn_posterior_near_bounds(system)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Near-bound posterior check failed (%s: %s); no parameter was "
            "checked against its bounds. The traceback is in the log file.",
            type(exc).__name__,
            exc,
        )
        logger.debug("Near-bound posterior check traceback", exc_info=True)

    # The components' own posterior checks (Component.posterior_warnings):
    # a model sized at build time for a region the posterior then left.
    # Kept for run.py's results header, like the near-bound hits above.
    system._posterior_warnings = system.posterior_warnings()

    # The ledger's rejected-seed rows are mode-keyed ('rejected-seed<k>'),
    # so the CSV must carry the mode columns even when the surviving
    # posterior is unimodal -- otherwise a 4-column header would sit over a
    # mix of 4- and 7-column rows.  Decided with the same predicate
    # append_ledger_csv uses, so the two can never disagree.
    ledger_rows = False
    if seed_ledger and mode_report is not None:
        from .ledger import rejected_records

        ledger_rows = bool(rejected_records(seed_ledger))

    # latex.py already appends an invalid-draw note to \tablecomments, but
    # it reads it off the mode report -- which does not exist when EVERY
    # draw was invalid, so the one table that is entirely untrustworthy was
    # the one table carrying no note at all (the same inversion as the gate
    # itself).  Supply it from the status instead.  Only reachable on the
    # non-raising paths (exozippy-modes, or `modes: {force: true}`): a live
    # fit has already refused above.  The percentage MUST carry \%, or the
    # bare % comments out the rest of the \tablecomments{} line.
    table_comments = None
    if mode_status.get("state") == MODE_NO_VALID_DRAWS:
        table_comments = (
            rf"ALL {mode_status.get('n_invalid', 0)} draws "
            rf"({100 * mode_status.get('invalid_frac', 0.0):.2f}\%) in this "
            "trace were rejected as numerically invalid, so no posterior "
            "mode could be identified: every value in this table summarizes "
            "REJECTED draws and none of it is meaningful. This indicates a "
            "model or sampler bug."
        )

    # Generate latex table and machine-readable CSV.  prefix.stem is a user
    # string on its way into \tablecaption{}: 'DC2018_128' and
    # 'KMT-2019-BLG-1806_nt8long' are both real prefixes here, and a raw
    # underscore is a LaTeX compile error at the end of a long fit.
    build_latex_output(
        system,
        var_filename=str(prefix) + "_definitions.tex",
        table_filename=str(prefix) + "_table.tex",
        # The width is a run-level setting (exozippy.reporting), so the
        # caption is GENERATED from it.  It was the literal "Median and 68\%"
        # until 2026-09-11, which is the astronomy convention and was the only
        # one any shipped component wanted; a caption that disagrees with the
        # numbers beside it is the worst of the available failures.
        caption=reporting.caption_phrase(capitalized=True)
        + " for "
        + latex_escape(prefix.stem),
        tablecomments=table_comments,
        mode_report=mode_report,
    )
    build_csv_output(
        system,
        csv_filename=str(prefix) + "_results.csv",
        mode_report=mode_report,
        mode_columns=ledger_rows,
    )
    # A component's own result files (Component.write_reports): results with
    # a row structure of their own, such as the planet's per-epoch transit
    # offsets.  Caught per component, as the ledger rows are: a failure here
    # loses that component's extra file, never the main table or the CSV.
    for comp in system.get_all_components():
        try:
            comp.write_reports(system, Path(str(prefix)))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[%s] writing its result files failed (%s: %s); the main "
                "table and results CSV are unaffected. The traceback is in "
                "the log file.",
                comp.prefix,
                type(exc).__name__,
                exc,
            )
            logger.debug("write_reports traceback", exc_info=True)
    # The NASA Exoplanet Archive delivery template (outputs/nea.py), as
    # EXOFASTv2 writes one at the end of every fit.  Caught like the
    # per-component files: a failure loses this file, never the table or CSV.
    try:
        from .nea import build_nea_output

        run_name = (system.config_manager.system_config.get("run") or {}).get(
            "name"
        )
        written = build_nea_output(
            system,
            str(prefix) + "_nea.csv",
            system_name=run_name or Path(str(prefix)).name,
        )
        if (
            written is not None
            and mode_report is not None
            and mode_report.n_modes > 1
        ):
            logger.warning(
                "%s quotes the COMBINED posterior of %d modes; the per-mode "
                "values are in %s_results.csv.\nEdit it to the values of "
                "the mode the paper reports.",
                written,
                mode_report.n_modes,
                prefix,
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Writing %s_nea.csv failed (%s: %s); the main table and results "
            "CSV are unaffected. The traceback is in the log file.",
            prefix,
            type(exc).__name__,
            exc,
        )
        logger.debug("NEA export traceback", exc_info=True)
    if ledger_rows:
        try:
            from .ledger import append_ledger_csv

            append_ledger_csv(seed_ledger, str(prefix) + "_results.csv")
        except Exception as exc:
            logger.warning(
                "Seed-ledger CSV rows failed (%s: %s); the results CSV lacks "
                "the rejected-seed rows. The traceback is in the log file.",
                type(exc).__name__,
                exc,
            )
            logger.debug("Seed-ledger CSV traceback", exc_info=True)

    return mode_report
