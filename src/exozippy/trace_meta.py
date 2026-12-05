"""Staleness metadata for saved traces (``<prefix>_trace.nc``).

A trace only means anything under the model it was sampled from: its raw
draws decode to physical values through THIS build's bounds, links and
whitening.  Reloading one -- ``sampler: {recompute_trace: false}`` with an
existing trace, or the ``exozippy-modes`` reprocessing CLI -- under an
edited config therefore does not fail; it silently relabels the old draws
with the new parameter names and regenerates every report (posteriors,
LaTeX tables, plots) from them.  Nothing downstream can notice, because
everything downstream succeeds.

So the structural fingerprint of the config + params that produced a trace
is stamped into the file's root attrs when it is written, and checked on
every reload.  The fingerprint is :func:`exozippy.evaluator.structural_hash`
-- the same function the GUI uses to decide "the config changed, re-Solve"
-- covering the component set, per-parameter bounds / fixed-ness / link
wiring, and the data file list.  A second attr carries the payload the hash
was taken over, so a mismatch can name WHAT changed, not only that
something did.

Policy:

  * hash matches       -> silent.
  * hash mismatches    -> :class:`StaleTraceError`.  The trace cannot be
    repaired at load time, and the project is under active development, so
    "probably stale" is in practice "broken"; re-sampling is cheap
    (``recompute_trace: true``) and regenerating a report from foreign
    draws is not recoverable after the fact.
  * hash absent        -> one warning, worded as UNVERIFIABLE (not stale),
    and the load proceeds.  Traces written before this check existed are
    legitimate and must keep working.

The neighboring reload in ``whitening`` splits along the same line, and for
the same reason.  On a run that is about to sample, a whitening mismatch
merely costs a probe (``load_whitening`` warns and re-measures): the
coordinates are still a free choice.  On the REUSE path they are not -- the
draws being decoded were sampled in the old coordinates -- so
``whitening.restore_whitening_for_trace`` raises ``StaleWhiteningError``,
exactly as this module raises here.  The draws are already drawn either way.

The code that produced the trace is recorded alongside the fingerprint (the
package version, and the git commit / describe / dirty flag of the source
tree it ran from), purely so a StaleTraceError can say WHICH code made those
draws and print the git incantation to get back to it.  It is DIAGNOSTIC
ONLY: nothing here ever compares versions, and a version or commit
difference never raises.  A user on newer code whose model is structurally
unchanged must keep being able to reuse a trace -- only the structural hash
decides staleness.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ._version import __version__

logger = logging.getLogger(__name__)

# Root-group attrs on the InferenceData.  Prefixed so they can never
# collide with ArviZ's or a sampler's own metadata.
HASH_ATTR = "exozippy_structural_hash"
PAYLOAD_ATTR = "exozippy_structural_payload"
VERSION_ATTR = "exozippy_version"
COMMIT_ATTR = "exozippy_git_commit"
DESCRIBE_ATTR = "exozippy_git_describe"
DIRTY_ATTR = "exozippy_git_dirty"
# Per-element role masks of the parameters whose vectors are NOT uniform in a
# role (see element_roles).  Read by mkparam, which has no System; absent on
# every trace written before per-element roles existed, and on every model whose
# vectors are uniform -- so a reader must treat "missing" as "all sampled",
# which is what it always meant.
ROLES_ATTR = "exozippy_element_roles"
# {label: [owning instance name per element]} for the vectors whose elements
# are not one per instance (Parameter.element_owners; detrend_coeffs, one
# element per column).  Read by mkparam, which has no System, so it writes
# those elements as comp.<owner>.param_<k> -- the name form would name
# instance i, i.e. another file (#440).  Absent on a trace written before
# owners were stamped, and on a model with no such vector.
OWNERS_ATTR = "exozippy_element_owners"
# {label: [suffix per element]} for the owned vectors whose elements carry a
# label of their own in place of their position (Parameter.element_suffixes;
# a planet's per-epoch offsets, `planet.<name>.ttv_<epoch>`).  Read by
# mkparam beside OWNERS_ATTR.  Absent on a trace written before suffixes
# existed and on a model with no such vector -- which then has none.
SUFFIXES_ATTR = "exozippy_element_suffixes"

# The posterior variables that are Deterministics ONLY so the trace carries a
# reported derived quantity through a wrap-up that dies (review 2.6.14;
# Parameter.report_only_node).  Read by mkparam's burn-in scan, which has no
# System, so it leaves them out exactly as run.py's does.  Absent on every
# trace written before those nodes existed -- which therefore has none of them.
REPORT_ONLY_ATTR = "exozippy_report_only_vars"

# {sampled variable: derived variable} for the SAMPLED parameters a restart
# file writes as a derived sibling instead (defaults.yaml `restart_as:`;
# orbit.tc_sampled -> orbit.tc, the conjunction at the user's epoch).  Read
# by mkparam, which has no System.  Absent on a trace with no such
# parameter, and on every trace written before they existed -- which has no
# such variable to alias, so "absent" is the truth about it.
RESTART_AS_ATTR = "exozippy_restart_as"

# Which unit system the posterior's sampled variables are stored in.  run.py
# runs _convert_posterior_to_user_units on the way to netCDF, so every trace
# this code writes says "user" -- but a trace written before that conversion
# existed holds INTERNAL-unit draws that are numerically plausible and
# indistinguishable from user-unit ones (radians against degrees, solar
# against jupiter masses).  Nothing downstream can detect that, so the stamp
# is what makes the difference statable at all.
UNITS_ATTR = "exozippy_posterior_units"
POSTERIOR_UNITS = "user"
# The stamp a FRESH trace is first written with (review 2.14.12, JDE ruling
# 2026-09-25).  run.py writes the draws to disk the moment sampling returns,
# BEFORE any post-processing -- computing lp from the model and converting to
# user units are steps that can fail, and nothing that can fail may stand
# between the sampler and the save, because a raise there loses the trace.
# The post-save step (run._finish_saved_trace) then computes lp, converts,
# restamps POSTERIOR_UNITS and rewrites the file.  A trace still carrying
# this stamp is one whose post-processing did not finish: it is recognized,
# never guessed at, and only the run.py reuse path (`recompute_trace: false`)
# may read it, because that path finishes it through the same code.
POSTERIOR_UNITS_UNFINISHED = "internal-unfinished"

# The pre-sampling seed ledger (outputs/ledger.py build_seed_ledger), as JSON.
# Measured while the polished seeds exist, which a REUSED trace's run never
# rebuilds (the polish is skipped there), so it has to travel with the draws
# or a `recompute_trace: false` rerun would report "no rejected seeds" for a
# fit that had some (review 2.14.12 prerequisite 2).  "null" means no ledger
# was built (single seed, or `modes: {ledger: false}`); an ABSENT attr means
# the trace predates the persistence.
SEED_LEDGER_ATTR = "exozippy_seed_ledger"

# The hot-chain suppressed-mode search (outputs/ledger.py
# run_hot_mode_discovery) -- the ledger it extended plus its status dict --
# as JSON, stamped IN PLACE on the trace the moment the search completes.
# The search clusters the retained hot-rung draws and polishes every
# candidate basin, which on a gradient-free (VBM) microlensing fit is the
# single most expensive wrap-up stage: 41 of the 47 minutes of a
# `recompute_trace: false` replot of examples/KMT-2021-BLG-1122L on 16
# cores (2026-10-20).  It reads only the saved hot draws, so a rerun on the
# same trace would recompute the same answer; the reuse path reads this
# stamp instead and skips the search (`modes: {rerun_hot_search: true}`
# asks for a fresh one).  Only a COMPLETED search is stamped: a failed one
# (HOT_FAILED) is not, so the next rerun tries again.  Absent on a trace
# whose wrap-up never reached the search, and on every trace written before
# the stamp existed.
HOT_SEARCH_ATTR = "exozippy_hot_search"

# Which angle elements were sampled DIRECTLY instead of through their
# direction latents, and each one's window (src/exozippy/angles.py): JSON
# {"<prefix>.<angle>": {"elements", "center", "halfwidth", "scale", "sigma",
# "forced"}}, internal units.  The automatic switch is decided from the
# polished start, so a rebuild from the same config cannot re-derive it, and a
# raw draw decodes only through the window it was sampled in -- the same
# reason whitening.json carries the anchor.  The reuse path applies it BEFORE
# building (angles.restore_from_trace).  Absent when nothing was direct, which
# is every trace written before the switch existed: those sampled latents.
ANGLES_ATTR = "exozippy_direct_angles"

# The data-dependent build choices the run settled (System.build_choices):
# {"<prefix>": {"ninterp": {"<file>": n}}} -- today the automatic exposure
# node counts (components/instrument.md, "Choosing ninterp"), which the
# post-polish check may have RAISED, so a rebuild from the same config at
# the build start cannot re-derive them.  They change no coordinate, only
# the likelihood the draws were scored under; the reuse path applies them
# BEFORE building (restore_build_choices).  Absent when nothing was chosen.
BUILD_CHOICES_ATTR = "exozippy_build_choices"

# The payload is a debugging aid, not the check itself; a pathological
# config (thousands of per-parameter entries) should not bloat the trace
# file.  Past this many characters only the hash is stored, and a mismatch
# reports "no detail available".
_MAX_PAYLOAD_CHARS = 200_000

_BANNER = "!" * 70


class StaleTraceError(RuntimeError):
    """A saved trace was sampled under a structurally different model."""


class UnfinishedTraceError(RuntimeError):
    """A saved trace's post-save processing (lp, user units) never finished."""


def _attrs(idata) -> Dict[str, Any]:
    """Root-group attrs of an InferenceData, or an empty dict."""
    attrs = getattr(idata, "attrs", None)
    return attrs if isinstance(attrs, dict) else {}


def _fingerprint_of(source) -> tuple:
    """Accept a System (anything with ``structural_fingerprint()``) or a ready
    ``(hash, payload)`` pair.

    The pair form exists for a caller that has NO System.  Its one user is
    ``mkparam.write_param_file``, which recomputes the pair from the same two
    inputs its output is built from -- the config dict and the params on disk
    -- via ``evaluator.structural_hash``/``structural_payload``.

    That caller is deliberately not handed run.py's live fingerprint, and the
    reasoning is recorded at both ends (``run.py``'s call to
    ``write_param_file``; the long comment at mkparam's own
    ``check_trace_freshness`` call).  In short: what mkparam merges the MAP
    into IS that config and those params, so if they are not what was fitted
    the restart file is wrong whatever the trace says -- and the recomputation
    is measured to reproduce ``System``'s snapshot exactly, because the config
    is mutated only inside ``System.__init__`` (which is why the snapshot is
    taken at the END of it) and zero times by stages 1-7.  Do not "fix" run.py
    to pass its fingerprint down; that would undo the check.  mkparam also has
    two standalone entry points with no live System at all.
    """
    if hasattr(source, "structural_fingerprint"):
        return source.structural_fingerprint()
    fingerprint, payload = source
    return fingerprint, payload


# ---------------------------------------------------------------------------
# Code provenance (diagnostic only -- never a staleness criterion)
# ---------------------------------------------------------------------------

_provenance_cache: Optional[Dict[str, Any]] = None


def _git(args: List[str], cwd) -> Optional[str]:
    """Run a git command, returning its stripped stdout or None.

    Never raises and never blocks: git may be absent (installed wheel, slim
    container), the source may not be in a repo, or the repo may be on a
    stalled network mount.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(cwd)] + args,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def code_provenance(refresh: bool = False) -> Dict[str, Any]:
    """Identify the code that is running, as far as it can be identified.

    Returns ``{version, commit, describe, dirty}``.  ``commit``/``describe``
    are None when the package is not running from a git checkout (an
    installed wheel, or git unavailable) -- that is a normal, supported
    state, not an error.  ``dirty`` reports UNCOMMITTED TRACKED changes: a
    dirty tree means the commit alone does not reproduce the code that ran.
    Untracked files are ignored on purpose -- example data, scratch outputs
    and notes sit untracked in a working EXOZIPPy tree and would otherwise
    flag every run dirty.

    Cached: the git calls run once per process.
    """
    global _provenance_cache
    if _provenance_cache is not None and not refresh:
        return _provenance_cache

    src_dir = Path(__file__).resolve().parent
    commit = _git(["rev-parse", "HEAD"], src_dir)
    describe = (
        _git(["describe", "--tags", "--always", "--dirty"], src_dir)
        if commit
        else None
    )
    dirty = describe.endswith("-dirty") if describe else None
    _provenance_cache = {
        "version": __version__,
        "commit": commit,
        "describe": describe,
        "dirty": dirty,
    }
    return _provenance_cache


def _repo_root() -> Optional[str]:
    """Top level of the git checkout this code is running from, if any."""
    return _git(
        ["rev-parse", "--show-toplevel"], Path(__file__).resolve().parent
    )


def describe_trace_provenance(attrs: Dict[str, Any]) -> List[str]:
    """Say which code produced a trace, and how to get back to it.

    Degrades in three steps: full detail for a trace stamped from a git
    checkout; version-only for one stamped from an installed package; and a
    plain "not recorded" statement -- never a broken git command -- for a
    trace written before this metadata existed.
    """
    version = attrs.get(VERSION_ATTR)
    commit = attrs.get(COMMIT_ATTR)
    describe = attrs.get(DESCRIBE_ATTR)
    dirty = str(attrs.get(DIRTY_ATTR, "")).lower() == "true"

    if not version and not commit:
        return [
            "The trace records no exozippy version or commit (it predates "
            "that metadata), so the code that produced it cannot be "
            "identified from the file."
        ]

    who = (
        f"exozippy {version}" if version else "an unrecorded exozippy version"
    )
    if describe:
        who += f" (git {describe})"
    lines = [f"The trace was produced with {who}."]

    if not commit:
        lines.append(
            "No git commit was recorded -- it ran from an installed package, "
            "not a checkout -- so that exact source cannot be checked out."
        )
        return lines

    root = _repo_root() or "/path/to/your/EXOZIPPy"
    short = commit[:12]
    lines.append("To run that exact code without disturbing your tree:")
    lines.append(
        f"    git -C {root} worktree add ../exozippy-{short} {commit}"
    )
    lines.append(f"    cd ../exozippy-{short} && poetry install")
    if dirty:
        lines.append(
            "    CAVEAT: that tree had uncommitted changes when the trace was "
            "written, so the commit alone does not reproduce the code that ran."
        )
    return lines


def element_roles(system) -> Dict[str, Dict[str, List[bool]]]:
    """Per-element role masks of every built Parameter, as plain JSON types.

    ``{label: {"sampled": [...], "derived": [...], "active": [...]}}``, and only
    for parameters whose vector is not uniform in a role -- a fully sampled
    vector says nothing a reader cannot infer.

    This exists for ``mkparam``, which writes the next params.yaml from a trace
    plus a config and deliberately never builds a System (see its module
    docstring).  Without the roles it cannot tell WHICH elements of a partially
    derived vector are sampled: the raw variable's length says how many, not
    which, so it would emit a start value for an element whose value is an
    expression -- a redundant constraint on the next fit, which is exactly what
    its "only include physically sampled variables" filter exists to prevent.
    """
    out: Dict[str, Dict[str, List[bool]]] = {}
    get_params = getattr(system, "get_all_parameters", None)
    if not callable(get_params):
        return out
    for p in get_params():
        roles = {}
        for key, attr, default in (
            ("sampled", "is_sampled", True),
            ("derived", "is_derived", False),
            ("active", "is_active", True),
        ):
            mask = np.atleast_1d(getattr(p, attr, default))
            if mask.dtype != bool or mask.size <= 1:
                continue
            if bool(np.all(mask)) or not bool(np.any(mask)):
                continue  # uniform: nothing a reader needs told
            roles[key] = [bool(b) for b in mask]
        if roles:
            out[p.label] = roles
    return out


def element_owners(system) -> Dict[str, List[str]]:
    """``{label: element_owners}`` for every built Parameter that has them
    (see ``Parameter.element_owners``), as plain JSON types."""
    out: Dict[str, List[str]] = {}
    get_params = getattr(system, "get_all_parameters", None)
    if not callable(get_params):
        return out
    for p in get_params():
        if p.element_owners is not None:
            out[p.label] = [str(o) for o in p.element_owners]
    return out


def element_suffixes(system) -> Dict[str, List[str]]:
    """``{label: element_suffixes}`` for every built Parameter that has them
    (see ``Parameter.element_suffixes``), as plain JSON types."""
    out: Dict[str, List[str]] = {}
    get_params = getattr(system, "get_all_parameters", None)
    if not callable(get_params):
        return out
    for p in get_params():
        if p.element_suffixes is not None:
            out[p.label] = [str(x) for x in p.element_suffixes]
    return out


def trace_element_suffixes(idata) -> Dict[str, List[str]]:
    """The ``SUFFIXES_ATTR`` stamp, or ``{}`` for a trace without one.  A
    stamp that does not parse is this code's own output gone wrong, and
    raises."""
    blob = _attrs(idata).get(SUFFIXES_ATTR)
    if blob is None:
        return {}
    try:
        suffixes = json.loads(blob)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trace attr {SUFFIXES_ATTR!r} is not a JSON object of "
            f"per-element suffixes: {blob!r}"
        ) from exc
    if not isinstance(suffixes, dict):
        raise ValueError(
            f"trace attr {SUFFIXES_ATTR!r} is not a JSON object: {blob!r}"
        )
    return {str(k): [str(x) for x in v] for k, v in suffixes.items()}


def trace_element_owners(idata) -> Dict[str, List[str]]:
    """The ``OWNERS_ATTR`` stamp, or ``{}`` for a trace without one (see the
    attr's comment).  A stamp that does not parse is this code's own output
    gone wrong, and raises."""
    blob = _attrs(idata).get(OWNERS_ATTR)
    if blob is None:
        return {}
    try:
        owners = json.loads(blob)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trace attr {OWNERS_ATTR!r} is not a JSON object of per-element "
            f"owner names: {blob!r}"
        ) from exc
    if not isinstance(owners, dict):
        raise ValueError(
            f"trace attr {OWNERS_ATTR!r} is not a JSON object of per-element "
            f"owner names: {blob!r}"
        )
    return {str(k): [str(o) for o in v] for k, v in owners.items()}


def report_only_vars(idata) -> frozenset:
    """The trace's report-only Deterministics (see ``REPORT_ONLY_ATTR``).

    Empty for a trace with no stamp: every trace written before review
    2.6.14 has none of these nodes, so "absent" is the truth about it, not a
    default.  A stamp that does not parse is this code's own output gone
    wrong, and raises rather than silently re-admitting the nodes.
    """
    blob = _attrs(idata).get(REPORT_ONLY_ATTR)
    if blob is None:
        return frozenset()
    try:
        names = json.loads(blob)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trace attr {REPORT_ONLY_ATTR!r} is not a JSON list of variable "
            f"names: {blob!r}"
        ) from exc
    if not isinstance(names, list):
        raise ValueError(
            f"trace attr {REPORT_ONLY_ATTR!r} is not a JSON list of variable "
            f"names: {blob!r}"
        )
    return frozenset(str(n) for n in names)


def restart_aliases(idata) -> Dict[str, str]:
    """The trace's ``{sampled: derived}`` restart aliases (``RESTART_AS_ATTR``).

    Empty for a trace with no stamp (see the attr's comment).  A stamp that
    does not parse is this code's own output gone wrong, and raises.
    """
    blob = _attrs(idata).get(RESTART_AS_ATTR)
    if blob is None:
        return {}
    try:
        aliases = json.loads(blob)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"trace attr {RESTART_AS_ATTR!r} is not a JSON object of "
            f"variable names: {blob!r}"
        ) from exc
    if not isinstance(aliases, dict):
        raise ValueError(
            f"trace attr {RESTART_AS_ATTR!r} is not a JSON object of "
            f"variable names: {blob!r}"
        )
    return {str(k): str(v) for k, v in aliases.items()}


def structural_metadata(source) -> Dict[str, Any]:
    """The root attrs :func:`stamp_structural_metadata` writes, as a dict.

    ``source`` is a System (or a ``(hash, payload)`` pair).  A value of None
    means "remove this attr" (an optional attr that does not apply).

    Split out so run.py can build the whole stamp BEFORE sampling and only
    apply it to the draws afterwards: everything here reads the System, not
    the draws, and computing it can fail (a payload, a role mask, the source
    provenance), which is allowed before sampling and not between the
    sampler and the save (review 2.14.12).
    """
    fingerprint, payload = _fingerprint_of(source)
    out: Dict[str, Any] = {HASH_ATTR: fingerprint}
    out[UNITS_ATTR] = POSTERIOR_UNITS
    roles = element_roles(source)
    out[ROLES_ATTR] = json.dumps(roles, sort_keys=True) if roles else None
    owners = element_owners(source)
    out[OWNERS_ATTR] = json.dumps(owners, sort_keys=True) if owners else None
    suffixes = element_suffixes(source)
    out[SUFFIXES_ATTR] = (
        json.dumps(suffixes, sort_keys=True) if suffixes else None
    )
    report_only = getattr(source, "report_only_labels", None)
    if callable(report_only):
        out[REPORT_ONLY_ATTR] = json.dumps(list(report_only()))
        aliases = source.restart_aliases()
        out[RESTART_AS_ATTR] = (
            json.dumps(aliases, sort_keys=True) if aliases else None
        )
    direct = getattr(source, "direct_angles", None)
    out[ANGLES_ATTR] = json.dumps(direct, sort_keys=True) if direct else None
    build_choices = getattr(source, "build_choices", None)
    if callable(build_choices):
        chosen = build_choices()
        out[BUILD_CHOICES_ATTR] = (
            json.dumps(chosen, sort_keys=True) if chosen else None
        )
    blob = json.dumps(payload, sort_keys=True, default=str)
    out[PAYLOAD_ATTR] = blob if len(blob) <= _MAX_PAYLOAD_CHARS else None

    # Diagnostic context for a future mismatch; never compared on load.
    prov = code_provenance()
    out[VERSION_ATTR] = str(prov["version"])
    if prov["commit"]:
        out[COMMIT_ATTR] = prov["commit"]
        out[DESCRIBE_ATTR] = prov["describe"] or ""
        out[DIRTY_ATTR] = "true" if prov["dirty"] else "false"
    return out


def apply_metadata(idata, metadata: Dict[str, Any]) -> None:
    """Write a :func:`structural_metadata` dict onto ``idata``'s root attrs.

    Pure dict bookkeeping that cannot fail on a well-formed dict, which is
    what lets run.py call it between the sampler and the save.
    """
    attrs = _attrs(idata)
    for key, value in metadata.items():
        if value is None:
            attrs.pop(key, None)
        else:
            attrs[key] = value


def stamp_structural_metadata(idata, source) -> None:
    """Record the structural fingerprint + code provenance in root attrs.

    ``source`` is a System (or a ``(hash, payload)`` pair).  Stamps the
    posterior as USER units: run.py's save path builds the same dict with
    :func:`structural_metadata` before sampling and stamps
    ``POSTERIOR_UNITS_UNFINISHED`` instead until its post-save step has
    converted the draws.
    """
    apply_metadata(idata, structural_metadata(source))


def _diff_mapping(old: dict, new: dict, label: str) -> List[str]:
    """Human-readable added/removed/changed lines for two flat-ish dicts."""
    lines = []
    for key in sorted(set(new) - set(old)):
        lines.append(f"{label} added: {key}")
    for key in sorted(set(old) - set(new)):
        lines.append(f"{label} removed: {key}")
    for key in sorted(set(old) & set(new)):
        if old[key] != new[key]:
            lines.append(
                f"{label} changed: {key}: {old[key]!r} -> {new[key]!r}"
            )
    return lines


def describe_structural_diff(
    old_payload: Optional[dict], new_payload: dict, max_lines: int = 12
) -> List[str]:
    """Describe how two structural payloads differ, as short text lines.

    Returns a "no detail" line when the saved payload is unavailable (an
    over-size payload was dropped at save time, or the attr was lost).
    """
    if not isinstance(old_payload, dict):
        return [
            "(the trace stores no structural detail, only its hash, so the "
            "specific difference cannot be shown)"
        ]

    lines: List[str] = []
    lines += _diff_mapping(
        old_payload.get("components", {}) or {},
        new_payload.get("components", {}) or {},
        "component",
    )
    old_files = set(old_payload.get("files", []) or [])
    new_files = set(new_payload.get("files", []) or [])
    for path in sorted(new_files - old_files):
        lines.append(f"data file added: {path}")
    for path in sorted(old_files - new_files):
        lines.append(f"data file removed: {path}")
    lines += _diff_mapping(
        old_payload.get("params", {}) or {},
        new_payload.get("params", {}) or {},
        "parameter",
    )

    if not lines:
        # The hashes disagree but every section compares equal: the payload
        # was written by a different version of structural_payload.
        lines = [
            "(the hashes disagree but the stored detail compares equal -- the "
            "trace was written by a different exozippy version)"
        ]
    if len(lines) > max_lines:
        extra = len(lines) - max_lines
        lines = lines[:max_lines] + [f"... and {extra} more difference(s)"]
    return lines


def check_posterior_units(attrs, trace_path) -> str:
    """Report which unit system a reloaded trace's posterior is stored in.

    Returns ``"user"``, ``"unverifiable"`` (no stamp) or ``"unknown"`` (a
    stamp this code does not recognize).  Warns for the latter two; never
    raises, and never converts.

    **Warn, not raise, and deliberately not the same call as staleness.** A
    stale trace is a DETECTED mismatch and cannot be repaired, so it raises.
    A missing units stamp is the ``trace_meta`` unverifiable case: it means
    the trace predates the stamp, and the overwhelming majority of those are
    perfectly fine -- the posterior conversion is older than the stamp, so
    only a genuinely pre-2026 trace holds internal-unit draws. Refusing them
    all would invalidate working traces to catch a shrinking population.

    **And never convert.** Multiplying by the conversion factor on a guess
    would corrupt every trace whose draws were already in user units, which
    is nearly all of them; there is no way to tell the two apart from the
    numbers (radians against degrees, solar against jupiter masses are all
    plausible), which is precisely why the stamp had to exist.  The remedy
    is re-sampling, and the warning says so.
    """
    stamped = attrs.get(UNITS_ATTR)
    if stamped == POSTERIOR_UNITS:
        return POSTERIOR_UNITS
    if stamped == POSTERIOR_UNITS_UNFINISHED:
        # Known and exact (internal units, lp possibly absent), so no
        # warning here: check_trace_freshness refuses it unless the caller
        # is the one path that finishes it.
        return POSTERIOR_UNITS_UNFINISHED
    if stamped:
        logger.warning(
            f"UNKNOWN POSTERIOR UNITS: {trace_path} declares its posterior "
            f"is stored in '{stamped}' units, which this version of EXOZIPPy "
            f"does not know how to read (it writes '{POSTERIOR_UNITS}'). "
            f"Every reported value may be wrong by a unit conversion factor. "
            f"Upgrade EXOZIPPy, or re-sample with "
            f"'sampler: {{recompute_trace: true}}'."
        )
        return "unknown"
    logger.warning(
        f"UNVERIFIABLE POSTERIOR UNITS: {trace_path} carries no unit stamp, "
        f"so it cannot be confirmed to hold USER-unit draws. Traces written "
        f"before the posterior conversion existed (pre-2026) hold INTERNAL-"
        f"unit draws -- radians rather than degrees, solar rather than "
        f"jupiter masses -- which are numerically plausible and cannot be "
        f"told apart from the numbers, so nothing here converts or refuses. "
        f"This is NOT a detected mismatch -- proceeding. If the reported "
        f"values look wrong by a unit conversion factor, re-sample with "
        f"'sampler: {{recompute_trace: true}}'."
    )
    return "unverifiable"


def check_trace_freshness(
    idata, source, trace_path, allow_unfinished=False
) -> str:
    """Verify a reloaded trace was sampled from this model.

    ``source`` is a System (or a ``(hash, payload)`` pair).  Returns
    ``"match"`` or ``"unverifiable"``; raises :class:`StaleTraceError` when
    the stored fingerprint disagrees with the current config + params.  Only
    that fingerprint is compared -- the recorded version/commit are printed
    in the error but never tested, so newer code with an unchanged model
    reloads its trace silently.

    Also runs :func:`check_posterior_units`, whose result is advisory and
    does not change the return value: which units the draws are stored in is
    a different question from whether they came from this model, it can only
    ever warn, and every reload should ask it -- which is what makes this
    single choke point the right place for it.

    The one units verdict that DOES raise is an UNFINISHED trace
    (``POSTERIOR_UNITS_UNFINISHED``): the draws were saved but the post-save
    step that computes lp and converts to user units never completed.  That
    is not a guess about units -- the stamp says exactly what the draws are
    -- and only run.py's ``recompute_trace: false`` path, which finishes the
    trace through the same code a live fit uses, may read it
    (``allow_unfinished=True``).  Every other reader raises
    :class:`UnfinishedTraceError` naming that remedy, rather than reporting
    or seeding from internal-unit draws.
    """
    fingerprint, payload = _fingerprint_of(source)
    attrs = _attrs(idata)
    stored = attrs.get(HASH_ATTR)
    units = check_posterior_units(attrs, trace_path)
    if units == POSTERIOR_UNITS_UNFINISHED and not allow_unfinished:
        raise UnfinishedTraceError(
            f"{trace_path} was saved straight from the sampler, but its "
            f"post-save processing (lp from the model, conversion to user "
            f"units) never finished -- the run that wrote it raised during "
            f"wrap-up. Its posterior is still in INTERNAL units. Finish it "
            f"by rerunning the fit with 'sampler: {{recompute_trace: "
            f"false}}' (no re-sampling): that path completes the trace and "
            f"the whole wrap-up through the code a live fit uses."
        )

    if not stored:
        logger.warning(
            f"UNVERIFIABLE TRACE: {trace_path} carries no structural "
            f"fingerprint, so it cannot be checked against the model this "
            f"config builds. It predates the check (or was written by "
            f"another tool). This is NOT a detected mismatch -- proceeding. "
            f"If the config or parameter file has been edited since the "
            f"trace was sampled, re-sample with "
            f"'sampler: {{recompute_trace: true}}'."
        )
        return "unverifiable"

    if stored == fingerprint:
        logger.debug(
            f"Trace {trace_path} matches the current model "
            f"(structural hash {fingerprint[:12]})."
        )
        return "match"

    try:
        old_payload = json.loads(attrs.get(PAYLOAD_ATTR, "null"))
    except (TypeError, ValueError):
        old_payload = None
    detail = "\n".join(
        f"  - {line}"
        for line in describe_structural_diff(old_payload, payload)
    )
    provenance = "\n".join(describe_trace_provenance(attrs))
    raise StaleTraceError(
        f"{_BANNER}\n"
        f"STALE TRACE: {trace_path} was sampled under a structurally "
        f"DIFFERENT model than the one this config builds.\n"
        f"  trace structural hash:  {stored}\n"
        f"  current model's hash:   {fingerprint}\n"
        f"What changed since the trace was sampled:\n{detail}\n"
        f"Reusing it would relabel those draws with the current parameter "
        f"names and regenerate every posterior, LaTeX table and plot from "
        f"them -- silently wrong numbers. The draws cannot be repaired at "
        f"load time.\n"
        f"{provenance}\n"
        f"REMEDY: re-sample with 'sampler: {{recompute_trace: true}}' in the "
        f"config (or revert the config/parameter-file edits listed above to "
        f"match the trace).\n{_BANNER}"
    )


def check_trace_coordinates(idata, model, trace_path) -> None:
    """Refuse a reloaded trace that lacks one of this model's SAMPLED variables.

    The structural hash covers the config and the params file, never the
    code, so newer code can choose different sampled coordinates for the same
    files -- the one case so far is the conjunction sampled near the data
    (orbit.md, "tc is SAMPLED near the data"), which turns an orbit's sampled
    ``orbit.tc`` into ``orbit.tc_sampled``.  Such a trace has nothing to
    decode this model's raw draws from, and every later step would fail far
    from the cause (or worse, regenerate the deterministics from start
    values).  Raised here, naming what is missing and the remedy.
    """
    have = set(idata.posterior.data_vars)
    missing = sorted(rv.name for rv in model.free_RVs if rv.name not in have)
    if missing:
        raise StaleTraceError(
            f"{_BANNER}\n"
            f"STALE TRACE: {trace_path} has no draws of {missing}, which "
            f"this model SAMPLES. It was written by code that sampled "
            f"different coordinates for the same config and params file "
            f"(e.g. an orbit's conjunction, now sampled near the data's time "
            f"center as `tc_sampled`).\n"
            f"REMEDY: re-sample with 'sampler: {{recompute_trace: true}}'."
            f"\n{_BANNER}"
        )


def read_trace_root_attr(trace_path, name: str) -> Optional[str]:
    """ONE root attribute of a saved trace, or None when it is absent.

    The reader twin of :func:`stamp_trace_attr`, for a stamp a caller needs
    BEFORE it can build the model that would decode the trace (the direct-
    angle choices, ANGLES_ATTR): opening the whole InferenceData for one
    string is a lazy DataTree with an HDF5 handle to manage, and h5py reads
    the attribute in O(1).  A file h5py cannot open propagates, as there.
    """
    import h5py

    with h5py.File(str(trace_path), "r") as f:
        if name not in f.attrs:
            return None
        value = f.attrs[name]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return str(value)


def stamp_trace_attr(trace_path, name: str, value: str) -> None:
    """Set ONE root attribute of a saved trace in place, without rewriting it.

    ``<prefix>_trace.nc`` is HDF5 (arviz writes it through h5netcdf, the
    declared netCDF engine), and an HDF5 root attribute can be added to a
    closed file in O(1) through h5py -- where ``idata.to_netcdf`` would copy
    every draw again (the KMT-2021-BLG-1122L trace is 1.3 GB, two minutes).
    Used for the stamps a wrap-up learns AFTER the trace is on disk and a
    reuse run must find there (HOT_SEARCH_ATTR today).  ``value`` is a
    string (JSON), like every other exozippy stamp, so a reload sees it
    exactly as ``idata.attrs[name]``.

    A file h5py cannot open is a file this code did not write (the save
    path is HDF5 by construction), so the OSError propagates: the wrap-up
    runs after the save and raises on what it cannot do (run.md, the
    three-phase ruling).
    """
    import h5py

    if not isinstance(value, str):
        raise TypeError(
            f"trace attribute {name!r} must be a str (JSON), got "
            f"{type(value).__name__}"
        )
    with h5py.File(str(trace_path), "a") as handle:
        handle.attrs[name] = value


def restore_build_choices(system, trace_path):
    """Apply the build choices a saved trace recorded
    (``BUILD_CHOICES_ATTR``) to ``system``, BEFORE ``build_model``.  A trace
    without the attr chose nothing (or predates it, when nothing was
    chosen automatically).  Returns the choices applied."""
    text = read_trace_root_attr(trace_path, BUILD_CHOICES_ATTR)
    if text is None:
        return {}
    try:
        choices = json.loads(text)
    except ValueError as exc:
        raise ValueError(
            f"trace attr {BUILD_CHOICES_ATTR!r} of {trace_path} is not JSON: "
            f"{text!r}"
        ) from exc
    system.restore_build_choices(choices)
    return choices
