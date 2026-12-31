"""Convert an EXOFASTv2 driver .pro file into EXOZIPPy YAML inputs.

This is the importable home of the former scripts/exofast2exozippy.py,
installed as the ``exozippy-exofast2exozippy`` command; scripts/
exofast2exozippy.py is now a thin wrapper that calls main().

Reads the IDL procedure that calls ``exofastv2, ...``, translates the call's
keywords, the ``priorfile=`` and the ``sedfile=``/``mistsedfile=`` into the
EXOZIPPy config trio, and copies the referenced data files, so that

    cd examples/gj1214
    exozippy-exofast2exozippy ~/modeling/gj1214/fitclass.pro
    exozippy gj1214.yaml

runs a comparable fit. Generated files (base name defaults to the .pro
file's parent directory name, override with --name):

    <name>.yaml            system config
    <name>.params.yaml     parameter overrides (from priorfile=)
    <name>.sed.yaml        SED photometry (from sedfile=)
    <data files>           copied next to the YAMLs

Sampling controls (maxsteps/nthin/ntemps/nthreads/...) are deliberately NOT
carried over: the emitted sampler block follows EXOZIPPy's HMC best
practices instead of EXOFASTv2's DE-MCMC settings. Every EXOFASTv2 feature
that has no EXOZIPPy equivalent yet produces a WARNING (collected at the
end and embedded as comments in the generated config).

Two EXOFASTv2 indexing conventions matter for the params file and are
reproduced here exactly (see mkss.pro):
  * transit files are numbered in sorted-filename order (variance_N, f0_N,
    exptime[N], ninterp[N]);
  * bands are numbered by SORTED unique band name (u1_N, u2_N), not by the
    order the files introduce them.

Relative paths are resolved against the directory the shell was in ($PWD)
when that differs from the process cwd: ``poetry -C <project> run ...``
chdir()s into the project first, which would otherwise send a bare
``./fit.pro`` and the default ``-o .`` to the EXOZIPPy checkout.

The path idiom of EXOFASTv2's own example drivers is evaluated:
``path = filepath('', root_dir=getenv('EXOFAST_PATH'), subdir=[...])``,
``path+'n*.dat'`` concatenation, ``if n_elements(x) eq 0 then x = ...``
defaults, and arrays of globs (``tranpath=['n20*.dat']``). A prefix that
resolves to an absolute path (the EXOFASTv2 run's own output directory) is
reduced to its stem under ``fitresults/``.
"""

import argparse
import glob
import math
import os
import re
import shutil
import sys
from pathlib import Path

from exozippy.components.planet.epochs import epoch_label
from exozippy.config import unit_conversion

# solMass -> jupiterMass, the SAME ratio the Parameter layer reads
# planet.mass's jupiterMass with (astropy: the IAU 2015 Resolution B3
# nominal GM_sun/GM_jup = 1.3271244e20 / 1.2668653e17 = 1047.5655).  It was
# the hand-written 1047.348644, the IAU 2009 Sun/Jupiter-SYSTEM mass ratio,
# so an imported EXOFASTv2 `mpsun` prior landed at 0.99979 x its mass
# (review 1.9.13).
MSUN_PER_MJUP = unit_conversion("solMass", "jupiterMass", "mpsun")
RAD_TO_DEG = 180.0 / math.pi

# ----------------------------------------------------------------------
# Warning / info collection
# ----------------------------------------------------------------------

WARNINGS = []
INFOS = []


def warn(msg):
    WARNINGS.append(msg)


def info(msg):
    INFOS.append(msg)


# ----------------------------------------------------------------------
# IDL .pro parsing
# ----------------------------------------------------------------------


def _strip_idl_comment(line):
    """Remove an IDL ``;`` comment, ignoring semicolons inside quotes."""
    out = []
    quote = None
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == ";":
            break
        else:
            out.append(ch)
    return "".join(out)


def _logical_lines(text):
    """Yield comment-stripped IDL lines with ``$`` continuations joined."""
    pending = ""
    for raw in text.splitlines():
        line = _strip_idl_comment(raw).rstrip()
        if not line.strip():
            continue
        if line.rstrip().endswith("$"):
            pending += line.rstrip()[:-1]
            continue
        yield (pending + line).strip()
        pending = ""
    if pending.strip():
        yield pending.strip()


def _split_top_level(s, sep=","):
    """Split on ``sep`` outside quotes and brackets/parens."""
    parts, depth, quote, cur = [], 0, None, []
    for ch in s:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            cur.append(ch)
        elif ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            cur.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


_IDL_NUM = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([deDE][+-]?\d+)?$")


def _parse_idl_value(tok, variables):
    """Parse an IDL expression token into a Python value."""
    tok = tok.strip()
    if not tok:
        return None
    if tok[0] in ("'", '"') and tok[-1] == tok[0] and len(tok) >= 2:
        return tok[1:-1]
    if tok.startswith("[") and tok.endswith("]"):
        return [
            _parse_idl_value(t, variables) for t in _split_top_level(tok[1:-1])
        ]
    if _IDL_NUM.match(tok):
        num = tok.lower().replace("d", "e")
        return float(num) if ("." in num or "e" in num) else int(num)
    low = tok.lower()
    if low in ("!values.d_infinity", "!values.f_infinity"):
        return math.inf
    if low in variables:
        return variables[low]
    # String concatenation, e.g. path+'n*.dat' -- the idiom every
    # EXOFASTv2 example driver uses to locate its data.
    parts = _split_top_level(tok, sep="+")
    if len(parts) > 1:
        vals = [_eval_quiet(t, variables) for t in parts]
        # A driver keyword left unset has no value at conversion time
        # (_PassThrough), so it cannot be part of a path.
        if all(
            isinstance(v, str) and not isinstance(v, _PassThrough)
            for v in vals
        ):
            return "".join(vals)
    call = _idl_call(tok, variables)
    if call is not None:
        return call
    warn(f"could not evaluate IDL expression '{tok}'; keeping it as a string")
    return tok


class _Unevaluable(Exception):
    pass


class _PassThrough(str):
    """A driver keyword (``pro fit, maxsteps=maxsteps``) forwarded to
    exofastv2 unevaluated: its name, standing in for a run-time value."""


def _eval_quiet(tok, variables):
    """_parse_idl_value without the warning, raising instead, so a failed
    sub-expression aborts the enclosing one and it is warned about once."""
    before = len(WARNINGS)
    val = _parse_idl_value(tok, variables)
    if len(WARNINGS) > before:
        del WARNINGS[before:]
        raise _Unevaluable(tok)
    return val


def _idl_call(tok, variables):
    """Evaluate the IDL builtins a driver uses to build paths:
    getenv('NAME') and filepath(name, root_dir=..., subdir=[...]).
    Returns None for anything else (or if an argument cannot be
    evaluated, or the environment variable is unset)."""
    m = re.match(r"^(\w+)\s*\((.*)\)$", tok, re.S)
    if not m:
        return None
    fn = m.group(1).lower()
    pos, kw = [], {}
    try:
        for a in _split_top_level(m.group(2)):
            k = re.match(r"^(\w+)\s*=(.*)$", a, re.S)
            if k and not a.lstrip().startswith(("'", '"')):
                kw[k.group(1).lower()] = _eval_quiet(k.group(2), variables)
            else:
                pos.append(_eval_quiet(a, variables))
    except _Unevaluable:
        return None
    if fn == "getenv" and len(pos) == 1 and not kw:
        val = os.environ.get(str(pos[0]))
        if not val:
            warn(f"environment variable {pos[0]!r} (getenv) is not set")
            return None
        return val
    if fn == "filepath" and len(pos) == 1:
        root = kw.get("root_dir", "")
        sub = kw.get("subdir", [])
        sub = sub if isinstance(sub, list) else [sub]
        # IDL: filepath('', root_dir=R, subdir=[a, b]) is 'R/a/b/'.
        path = os.path.join(str(root), *[str(x) for x in sub], str(pos[0]))
        return path if pos[0] else path.rstrip(os.sep) + os.sep
    return None


def parse_pro_file(path):
    """Return the keyword dict of the ``exofastv2, ...`` call in ``path``."""
    text = Path(path).read_text()
    variables = {}
    call_args = None
    for line in _logical_lines(text):
        low = line.lower()
        if low.startswith("pro ") or low.startswith("pro\t"):
            # The driver's own keywords (pro fit, maxsteps=maxsteps, ...)
            # are run-time pass-throughs, not expressions to evaluate:
            # register the variable names so a later `maxsteps=maxsteps`
            # in the exofastv2 call keeps the name without a warning.
            for tok in _split_top_level(line[4:])[1:]:
                if "=" in tok:
                    var = tok.split("=", 1)[1].strip()
                    if re.match(r"^\w+$", var):
                        variables[var.lower()] = _PassThrough(var)
            continue
        if low.startswith("exofastv2"):
            rest = line[len("exofastv2") :].lstrip()
            if rest.startswith(","):
                rest = rest[1:]
            call_args = rest
            continue
        # `if n_elements(x) eq 0 then x = <expr>`: the value x takes when
        # the driver is run without that keyword, i.e. the conversion's.
        m = re.match(
            r"^if\s+n_elements\(\s*(\w+)\s*\)\s+eq\s+0\s+then\s+"
            r"(\w+)\s*=\s*(.+)$",
            line,
            re.I,
        )
        if m and m.group(1).lower() == m.group(2).lower():
            if call_args is None:
                variables[m.group(2).lower()] = _parse_idl_value(
                    m.group(3), variables
                )
            continue
        m = re.match(r"^(\w+)\s*=\s*(.+)$", line)
        if m and call_args is None:
            variables[m.group(1).lower()] = _parse_idl_value(
                m.group(2), variables
            )
    if call_args is None:
        sys.exit(f"ERROR: no 'exofastv2, ...' call found in {path}")

    keywords = {}
    for tok in _split_top_level(call_args):
        if tok.startswith("/"):
            keywords[tok[1:].lower()] = True
        elif "=" in tok:
            key, val = tok.split("=", 1)
            keywords[key.strip().lower()] = _parse_idl_value(val, variables)
        else:
            warn(f"ignoring positional argument '{tok}' in exofastv2 call")
    return keywords


# ----------------------------------------------------------------------
# EXOFASTv2 prior file parsing
# ----------------------------------------------------------------------


def _prior_float(tok):
    t = tok.lower().replace("d", "e")
    if t in ("inf", "+inf", "infinity"):
        return math.inf
    if t in ("-inf", "-infinity"):
        return -math.inf
    return float(t)


def _reindex_from_section(p, axis, transits, bands, rvs):
    """Point prior ``p`` at the instance its section header names.

    Returns False when the prior must be DROPPED (its header names a
    dataset this conversion does not have), True otherwise, re-pointing
    ``p["index"]`` in place -- loudly -- where the header and the ``_N``
    index disagree.  See ``_section_matches``.

    A header can name more than one instance: two transit files from one
    telescope, night and band (``n20190101.Sloanz.FLWO.a.dat`` and
    ``...b.dat``) share a label.  The user cannot fix that short of
    renaming their EXOFASTv2 data files, so it does not raise: the prior
    keeps its own ``_N`` where that is one of the candidates and takes the
    first candidate otherwise, a WARNING names every candidate, and
    ``p["alternates"]`` lists the others so the params file can carry them
    as commented-out entries to switch to.
    """
    p["alternates"] = []
    matches = _section_matches(p, axis, transits, bands, rvs)
    if matches is None:
        return True
    label = f"{p['name']}_{p['index']}"
    if not matches:
        warn(
            f"prior '{label}' sits under '# {p['section']}', which names no "
            f"{axis} of this conversion (the priorfile was written for "
            "another set of data files); dropped"
        )
        return False
    idx = p["index"] if p["index"] in matches else matches[0]
    if len(matches) > 1:
        names = _axis_instance_names(axis, transits, bands, rvs)
        others = [i for i in matches if i != idx]
        warn(
            f"prior '{label}' sits under '# {p['section']}', which names "
            f"{len(matches)} {axis}s of this conversion; assigned to "
            f"{axis} {idx} ({names[idx]}); other candidate(s): "
            + ", ".join(f"{axis} {i} ({names[i]})" for i in others)
            + ". Each other candidate is written commented out after the "
            "active entry in the params file; to switch, comment out the "
            "active entry and uncomment the one you want"
        )
        p["alternates"] = others
    if idx != p["index"]:
        info(
            f"prior '{label}' re-pointed to {axis} {idx} by its "
            f"'# {p['section']}' header (the _N index was written for "
            "another set of data files)"
        )
        p["index"] = idx
    return True


def _axis_instance_names(axis, transits, bands, rvs):
    """The instance names along a section-header axis, by index."""
    if axis == "transit":
        return [t["name"] for t in transits]
    if axis == "band":
        return list(bands)
    if axis == "telescope":
        return [r["name"] for r in rvs]
    raise ValueError(f"no section-header axis named {axis!r}")


def parse_priorfile(path):
    """Parse an EXOFASTv2 prior file.

    Each line: ``name value [width [lower [upper [start]]]]``.
      width  > 0 -> Gaussian prior (center=value, sigma=width)
      width == 0 -> parameter fixed at value
      width  < 0 or absent -> starting value only
      start (5th number) -> starting value distinct from the prior center

    A name with no ``_N`` suffix is instance 0 (findvariable.pro:
    ``if n_elements(varnames) eq 1 then varnames = [varnames,'0']``), so
    ``variance`` is transit 0 and ``u1`` is band 0 -- never "all instances".

    A whole-line comment is kept as the SECTION of the priors after it:
    EXOFASTv2's own ``<prefix>priors.final`` (mkprior.pro) heads each
    instance's block with its label (``# TRES``, ``# i'``, ``# KeplerCam UT
    2022-04-28 (i')``), which names the instance independently of the
    ``_N`` index -- see ``_section_matches``.

    A VALUE that is another parameter's name LINKS the two (mkss.pro:
    ``prior.value = findvariable(ss, entries[1])``): ``dilute_1 dilute_0 0``
    fixes dilute_1 to dilute_0 at every step, a positive width is a
    Gaussian tie, no width a starting value only.  Such a line comes back
    with ``value`` None and ``link`` = ``(name, index)`` of the target.

    A blank line ENDS a section: mkprior.pro writes the instance blocks
    first and the linked/extra priors after a blank line, and those must
    not be re-pointed by the last block's header.

    Returns a list of dicts with keys name, index, value, width, lower,
    upper, start, section, link.
    """
    priors = []
    section = None
    for raw in Path(path).read_text().splitlines():
        stripped = raw.strip()
        if stripped.startswith("#"):
            section = stripped[1:].strip() or None
            continue
        line = raw.split("#", 1)[0].strip()
        if not line:
            if not stripped:
                section = None
            continue
        toks = line.split()
        name = toks[0].lower()
        link = None
        if len(toks) > 1 and re.match(r"^[a-z_]\w*$", toks[1], re.I):
            try:
                _prior_float(toks[1])
            except ValueError:
                target = toks[1].lower()
                tm = re.match(r"^(.*)_(\d+)$", target)
                link = (tm.group(1), int(tm.group(2))) if tm else (target, 0)
                toks = [toks[0], "nan"] + toks[2:]
        try:
            vals = [_prior_float(t) for t in toks[1:6]]
        except ValueError:
            warn(f"priorfile line not understood, skipped: '{raw.strip()}'")
            continue
        if link is not None:
            vals[0] = None
        if not vals:
            warn(f"priorfile line has no value, skipped: '{raw.strip()}'")
            continue
        index = 0
        m = re.match(r"^(.*)_(\d+)$", name)
        if m:
            name, index = m.group(1), int(m.group(2))
        vals += [None] * (5 - len(vals))
        value, width, lower, upper, start = vals
        if lower is not None and math.isinf(lower) and lower < 0:
            lower = None
        if upper is not None and math.isinf(upper) and upper > 0:
            upper = None
        priors.append(
            dict(
                name=name,
                index=index,
                value=value,
                width=width,
                lower=lower,
                upper=upper,
                start=start,
                section=section,
                link=link,
            )
        )
    return priors


# EXOFASTv2's band labels (mkss.pro allowedbands -> prettybands), which head
# each band's block in a priors.final.
_EXOFAST_PRETTY_BANDS = {
    "Sloanu": "u'",
    "Sloang": "g'",
    "Sloanr": "r'",
    "Sloani": "i'",
    "Sloanz": "z'",
    "Spit36": "$3.6\\mu m$",
    "Spit45": "$4.5\\mu m$",
    "Spit58": "$5.8\\mu m$",
    "Spit80": "$8.0\\mu m$",
}

# readtran.pro's transit label: '<TELESCOPE> UT <YYYY-MM-DD> (<band>)'.
_TRANSIT_LABEL = re.compile(r"^(\S+) UT (\d{4})-(\d{2})-(\d{2}) \((.+)\)$")


def _section_matches(p, axis, transits, bands, rvs):
    """The instances a prior's SECTION header names; None if it names none.

    EXOFASTv2 numbers transits by sorted filename and bands by sorted name
    (see the module docstring), so a ``_N`` index is only meaningful for the
    file set it was written against.  A priors.final from a run on a
    DIFFERENT set of files -- common, since the driver keeps evolving after
    the run -- silently re-points every transit and band prior at the wrong
    instance.  Its section headers do not drift, so where one parses as a
    label of this prior's axis it decides.  Returns the list of matching
    instance indices, EMPTY when the header IS such a label but names no
    instance of this conversion (a dataset not in this fit).  A transit
    header is matched on its band as well as its telescope and night: two
    filters observed simultaneously by one telescope (LCO-SAAO-1m0 in g'
    and i') share the other two.  Two transit files that share all three
    both match, and ``_reindex_from_section`` chooses between them.
    """
    sec = p.get("section")
    if not sec:
        return None
    if axis == "transit":
        m = _TRANSIT_LABEL.match(sec)
        if not m:
            return None
        tel, date = m.group(1), m.group(2) + m.group(3) + m.group(4)
        band = m.group(5)
        return [
            i
            for i, t in enumerate(transits)
            if t.get("telescope") == tel
            and t.get("date") == date
            and band in (t["band"], _EXOFAST_PRETTY_BANDS.get(t["band"]))
        ]
    if axis == "band":
        hits = [
            i
            for i, b in enumerate(bands)
            if sec in (b, _EXOFAST_PRETTY_BANDS.get(b))
        ]
        known = set(_EXOFAST_PRETTY_BANDS.values()) | set(
            _EXOFAST_PRETTY_BANDS
        )
        return hits if hits or sec in known else None
    if axis == "telescope":
        hits = [i for i, r in enumerate(rvs) if sec == r["name"]]
        return hits or None
    return None


# ----------------------------------------------------------------------
# EXOFASTv2 -> EXOZIPPy prior name mapping
# ----------------------------------------------------------------------

# axis: which instance list the (optional) _N index runs over.
#   star | planet | band | transit | telescope | sed
# scale: multiply value/width/lower/upper/start by this on the way over.
PRIOR_MAP = {
    # --- star ---
    "mstar": ("star", "star.{n}.mass", 1.0),
    "logmstar": ("star", "star.{n}.logmass", 1.0),
    "rstar": ("star", "star.{n}.radius", 1.0),
    "rstarsed": ("star", "star.{n}.radiussed", 1.0),
    "teff": ("star", "star.{n}.teff", 1.0),
    "teffsed": ("star", "star.{n}.teffsed", 1.0),
    "feh": ("star", "star.{n}.feh", 1.0),
    "logg": ("star", "star.{n}.logg", 1.0),
    "rhostar": ("star", "star.{n}.density", 1.0),  # both g/cm3
    "age": ("star", "star.{n}.age", 1.0),
    "initfeh": ("star", "star.{n}.initfeh", 1.0),
    "eep": ("star", "star.{n}.eep", 1.0),
    "av": ("star", "star.{n}.av", 1.0),
    "distance": ("star", "star.{n}.distance", 1.0),
    "parallax": ("star", "star.{n}.parallax", 1.0),
    "fbol": ("star", "star.{n}.fbol", 1.0),
    "errscale": ("sed", "sed.errscale", 1.0),
    # --- orbit (planet-indexed) ---
    "period": ("planet", "orbit.{n}.period", 1.0),
    "logp": ("planet", "orbit.{n}.logP", 1.0),
    "tc": ("planet", "orbit.{n}.tc", 1.0),
    "tp": ("planet", "orbit.{n}.tp", 1.0),
    "cosi": ("planet", "orbit.{n}.cosi", 1.0),
    "ideg": ("planet", "orbit.{n}.inc", 1.0),
    "b": ("planet", "orbit.{n}.b", 1.0),
    "e": ("planet", "orbit.{n}.ecc", 1.0),
    "omega": ("planet", "orbit.{n}.omega", RAD_TO_DEG),
    "omegadeg": ("planet", "orbit.{n}.omega", 1.0),
    "secosw": ("planet", "orbit.{n}.secosw", 1.0),
    "sesinw": ("planet", "orbit.{n}.sesinw", 1.0),
    "ecosw": ("planet", "orbit.{n}.ecosw", 1.0),
    "esinw": ("planet", "orbit.{n}.esinw", 1.0),
    "vcve": ("planet", "orbit.{n}.vcve", 1.0),
    "k": ("planet", "orbit.{n}.K", 1.0),
    # --- planet ---
    "p": ("planet", "planet.{n}.p", 1.0),
    "rp": ("planet", "planet.{n}.radius", 1.0),
    "mp": ("planet", "planet.{n}.mass", 1.0),
    "mpsun": ("planet", "planet.{n}.mass", MSUN_PER_MJUP),
    "ar": ("planet", "planet.{n}.ar", 1.0),
    # --- band ---
    "u1": ("band", "band.{n}.u1", 1.0),
    "u2": ("band", "band.{n}.u2", 1.0),
    "thermal": ("band", "band.{n}.thermal", 1.0),
    # --- per transit file ---
    "variance": ("transit", "transit.{n}.jitter_variance", 1.0),
    "f0": ("transit", "transit.{n}.baseline", 1.0),
    "dilute": ("transit", "transit.{n}.dilute", 1.0),
    # --- per RV telescope ---
    "gamma": ("telescope", "rvinstrument.{n}.gamma", 1.0),
    "jittervar": ("telescope", "rvinstrument.{n}.jitter_variance", 1.0),
    "jitter": ("telescope", "rvinstrument.{n}.jitter", 1.0),
    # --- RV trend (/fitslope, /fitquad -> a Taylor orbit) ---
    "slope": ("trend", "orbit.{n}.gammadot", 1.0),
    # EXOFASTv2's QUAD is the coefficient of (t - RVEPOCH)**2; gammaddot is
    # the second DERIVATIVE, twice that.
    "quad": ("trend", "orbit.{n}.gammaddot", 2.0),
}


def _link_target(p, axis_names, repointed, name, scale):
    """The EXOZIPPy path a linked prior's VALUE names, or None (warned).

    The target's ``_N`` is the priorfile's; if the target's own prior line
    was re-pointed by its section header, the link follows it.  A link
    across a unit conversion (scale) is refused rather than rescaled:
    EXOZIPPy reads a link in the TARGET's unit.
    """
    tname, tidx = p["link"]
    label = f"{name}_{p['index']} {tname}_{tidx}"
    if tname not in PRIOR_MAP:
        warn(
            f"linked prior '{label}': '{tname}' is not a parameter this "
            "converter maps; dropped -- add the link by hand"
        )
        return None
    taxis, ttemplate, tscale = PRIOR_MAP[tname]
    if tscale != scale:
        warn(
            f"linked prior '{label}' links parameters in different units; "
            "dropped -- add the link by hand"
        )
        return None
    tidx = repointed.get((tname, tidx), tidx)
    tnames = axis_names[taxis]
    if tidx >= len(tnames):
        warn(
            f"linked prior '{label}': '{tname}_{tidx}' indexes past the "
            f"last {taxis} instance; dropped"
        )
        return None
    return ttemplate.format(n=tnames[tidx])


# Priors EXOFASTv2 accepts but EXOZIPPy has no home for (yet).
# Priors that only exist on a star fitted with an evolutionary model
# (star.mist: True materializes them); dropped under /nomist.
MIST_PRIORS = ("initfeh", "eep", "age")

# EXOFASTv2's /longcadence exposure time (mkss.pro), in minutes.
LONGCADENCE_EXPTIME_MIN = 29.425

PRIOR_UNSUPPORTED = {
    "alpha": "MIST alpha enhancement is not a fitted parameter in EXOZIPPy "
    "(evolutionarymodel 'alpha:' selects a grid instead)",
    "vsini": "map it to orbit.<planet>.vsini by hand if fitting RM",
    "reflect": "reflected-light phase curves are not implemented",
    "chord": "the chord parameterization is not used; set orbit cosi/b",
    "sign": "the vcve sign parameter is not used",
    "logk": "put a prior on orbit.<planet>.K instead",
    "msini": "put a prior on planet.<planet>.mass instead",
    "absks": "put the constraint on mann ks/ks_err instead",
    "phottobary": "photocenter-to-barycenter priors are not implemented",
}


# ----------------------------------------------------------------------
# Per-epoch transit offsets (TTVS / TIVS / TDELTAVS)
# ----------------------------------------------------------------------

# EXOZIPPy offset kind -> EXOFASTv2 driver keyword.  The prior names are the
# kinds themselves (ttv_N, tiv_N, tdeltav_N, N the transit FILE index).
EPOCH_OFFSET_KINDS = {"ttv": "ttvs", "tiv": "tivs", "tdeltav": "tdeltavs"}


def _epoch_flag_matrix(val, keyword, ntran, nplanets):
    """EXOFASTv2's NTRANSITS x NPLANETS byte array as ``flags[planet][file]``.

    mkss.pro accepts a scalar (every transit, every planet) or exactly
    ntran*nplanets entries.  An IDL literal lists the FIRST index fastest,
    so ``[[t0, t1, ...], [t0, t1, ...]]`` is one inner list per PLANET, and a
    flat list of ntran entries is the one-planet case.  Anything else RAISES,
    as EXOFASTv2 itself refuses to start.
    """
    if val is None:
        return [[False] * ntran for _ in range(nplanets)]
    if not isinstance(val, list):
        return [[bool(val)] * ntran for _ in range(nplanets)]
    if all(isinstance(v, list) for v in val):
        rows = val
    elif nplanets == 1:
        rows = [val]
    else:
        flat = list(val)
        rows = [flat[j * ntran : (j + 1) * ntran] for j in range(nplanets)]
        if len(flat) != ntran * nplanets:
            rows = None
    if (
        rows is None
        or len(rows) != nplanets
        or any(len(r) != ntran for r in rows)
        or any(isinstance(v, str) for r in rows for v in r)
    ):
        raise ValueError(
            f"{keyword}={val!r}: EXOFASTv2 needs an NTRANSITS x NPLANETS "
            f"({ntran} x {nplanets}) array of 0/1 or a scalar"
        )
    return [[bool(v) for v in r] for r in rows]


def _entry_start(param_entries, path):
    """The numeric start the converted params give ``path``, else None."""
    for p, fields, _ in param_entries:
        if p != path:
            continue
        v = fields.get("initval")
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _planet_ephemeris(param_entries, pn):
    """(tc, period) starts of planet ``pn`` from the converted priors."""
    tc = _entry_start(param_entries, f"orbit.{pn}.tc")
    period = _entry_start(param_entries, f"orbit.{pn}.period")
    if period is None:
        logp = _entry_start(param_entries, f"orbit.{pn}.logP")
        period = None if logp is None else 10.0**logp
    return tc, period


def _file_times(path):
    """The first (time) column of an EXOFASTv2 transit file."""
    times = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            times.append(float(line.split()[0]))
        except ValueError:
            continue
    return times


def _translate_epoch_offsets(
    flag_values, epoch_priors, transits, bands, rvs, planet_names, entries
):
    """EXOFASTv2's per-FILE ttv/tiv/tdeltav onto EXOZIPPy's per-EPOCH ones.

    EXOFASTv2 gives each flagged transit FILE one offset; EXOZIPPy gives each
    flagged planet one offset per observed EPOCH (planet ``ttv: true`` plus
    an optional ``ttv_epochs:`` list, epochs counted from the planet's tc).
    The map is 1:1 when a file's times fall in one epoch of that planet,
    which is how EXOFASTv2 fits are set up; a file that spans several epochs
    gets one offset PER epoch here, with a warning.  When every transit file
    is flagged, the epoch list is left out (every observed epoch carries
    the offset, and EXOZIPPy then projects out the degenerate directions).

    Priors convert to the EXOZIPPy coordinate: ``ttv_N`` is already a time
    shift in days; ``tiv_N`` is added to the inclination in RADIANS by
    EXOFASTv2 but to cos(i) here, so it becomes cos(i + tiv) - cos(i) at the
    planet's cosi (or inclination) start; ``tdeltav_N`` is added to Rp/R*
    by EXOFASTv2 (exofast_chi2v2.pro: ``p + tdeltav``) but to the depth
    here, so it becomes (p + tdeltav)^2 - p^2 at the planet's p start.
    Widths propagate to first order.  A prior that cannot be placed (no
    single epoch, no start to convert at) is dropped with a warning.

    Returns ``{planet: {kind: [epochs] or None}}`` for the planet blocks.
    """
    ntran, nplanets = len(transits), len(planet_names)
    out = {}
    if not ntran or not nplanets:
        for kind, keyword in EPOCH_OFFSET_KINDS.items():
            if flag_values.get(kind) is not None:
                info(f"'{keyword}' is moot: no transit data or no planet")
        for p in epoch_priors:
            warn(f"prior '{p['name']}_{p['index']}' dropped: no transit data")
        return out
    flags = {
        kind: _epoch_flag_matrix(flag_values.get(kind), kw, ntran, nplanets)
        for kind, kw in EPOCH_OFFSET_KINDS.items()
    }
    ephem = {pn: _planet_ephemeris(entries, pn) for pn in planet_names}
    times = {}

    def file_epochs(i, pn):
        tc, period = ephem[pn]
        if tc is None or period is None:
            return None
        if i not in times:
            f = transits[i]["file"]
            times[i] = _file_times(f) if Path(f).exists() else []
        return sorted({round((t - tc) / period) for t in times[i]})

    # (kind, file index) -> (planet, epoch) for the prior translation
    placed = {}
    all_epochs = {}  # (kind, planet) -> every epoch its flagged files hold
    for kind in EPOCH_OFFSET_KINDS:
        for j, pn in enumerate(planet_names):
            row = flags[kind][j]
            if not any(row):
                continue
            epochs, unplaced = set(), []
            for i, on in enumerate(row):
                if not on:
                    continue
                es = file_epochs(i, pn)
                if not es:
                    unplaced.append(transits[i]["name"])
                    continue
                if len(es) > 1:
                    warn(
                        f"{EPOCH_OFFSET_KINDS[kind]}: transit file "
                        f"{transits[i]['name']} spans epochs {es} of planet "
                        f"{pn}; EXOFASTv2 gave the file ONE {kind}, EXOZIPPy "
                        "gives each observed epoch its own"
                    )
                else:
                    placed[(kind, i)] = (pn, es[0])
                epochs.update(es)
            if unplaced:
                warn(
                    f"{EPOCH_OFFSET_KINDS[kind]}: no epoch of planet {pn} "
                    f"for transit file(s) {unplaced} (no tc/period start or "
                    f"no readable file); planet {pn} gets {kind}: true on "
                    "EVERY observed epoch -- check it, or add "
                    f"{kind}_epochs: [...] by hand"
                )
                out.setdefault(pn, {})[kind] = None
                continue
            listed = None if all(row) else sorted(epochs)
            all_epochs[(kind, pn)] = sorted(epochs)
            out.setdefault(pn, {})[kind] = listed
            info(
                f"{EPOCH_OFFSET_KINDS[kind]} for planet {pn} -> {kind}: true"
                + ("" if listed is None else f", {kind}_epochs: {listed}")
            )

    emitted = {}  # params path -> the prior that wrote it
    for p in epoch_priors:
        kind = p["name"]
        label = f"{kind}_{p['index']}"
        if not _reindex_from_section(p, "transit", transits, bands, rvs):
            continue
        i = p["index"]
        if i >= ntran or (kind, i) not in placed:
            warn(
                f"prior '{label}' dropped: transit file {i} has no single "
                f"epoch of a planet with {EPOCH_OFFSET_KINDS[kind]} set"
            )
            continue
        pn, epoch = placed[(kind, i)]
        if p.get("link"):
            warn(f"linked prior '{label}' dropped: add the tie by hand")
            continue
        start = p["start"] if p["start"] is not None else p["value"]
        value, width = p["value"], p["width"]
        comment = f"{label} (transit {transits[i]['name']}, epoch {epoch})"
        if kind == "tiv":
            cosi = _entry_start(entries, f"orbit.{pn}.cosi")
            if cosi is None:
                inc = _entry_start(entries, f"orbit.{pn}.inc")
                cosi = None if inc is None else math.cos(math.radians(inc))
            if cosi is None:
                warn(
                    f"prior '{label}' dropped: EXOFASTv2's tiv is in i "
                    "(radians), EXOZIPPy's in cos(i), and planet "
                    f"{pn} has no cosi/inclination start to convert at"
                )
                continue
            inc0 = math.acos(cosi)

            def conv(x, inc0=inc0, cosi=cosi):
                return math.cos(inc0 + x) - cosi

            deriv = abs(math.sin(inc0 + value))
            comment += f"; EXOFASTv2 di = {value:.6g} rad -> dcos(i)"
        elif kind == "tdeltav":
            p0 = _entry_start(entries, f"planet.{pn}.p")
            if p0 is None:
                warn(
                    f"prior '{label}' dropped: EXOFASTv2's tdeltav is "
                    "added to Rp/R*, EXOZIPPy's to the depth, and planet "
                    f"{pn} has no p start to convert at"
                )
                continue

            def conv(x, p0=p0):
                return (p0 + x) ** 2 - p0**2

            deriv = abs(2.0 * (p0 + value))
            comment += f"; EXOFASTv2 dp = {value:.6g} -> d(depth)"
        else:

            def conv(x):
                return x

            deriv = 1.0
        fields = {}
        if width is not None and width > 0:
            fields["mu"] = conv(value)
            fields["sigma"] = width * deriv
            fields["initval"] = conv(start)
        elif width is not None and width == 0:
            # A pinned offset: EXOZIPPy has no per-epoch pin (planet.py
            # raises on sigma: 0); a pin at ZERO is the epoch left out of
            # <kind>_epochs, which is written so.  A nonzero pin has no
            # equivalent.
            if value != 0 or (kind, pn) not in all_epochs:
                warn(
                    f"prior '{label}' dropped: it pins the offset at "
                    f"{value!r}, and EXOZIPPy cannot pin one epoch's {kind}"
                )
                continue
            kept = [e for e in all_epochs[(kind, pn)] if e != epoch]
            all_epochs[(kind, pn)] = kept
            out[pn][kind] = kept
            info(
                f"prior '{label}' pins the offset at 0 -> epoch {epoch} "
                f"left out of planet {pn}'s {kind}_epochs"
            )
            continue
        else:
            fields["initval"] = conv(start)
        path = f"planet.{pn}.{kind}_{epoch_label(epoch)}"
        if path in emitted:
            warn(
                f"prior '{label}' dropped: transit {transits[i]['name']} "
                f"sees the same epoch {epoch} of planet {pn} as "
                f"{emitted[path]}, which EXOZIPPy gives ONE {kind}; the "
                "first prior is kept"
            )
            continue
        emitted[path] = label
        entries.append((path, fields, comment))
    return out


# ----------------------------------------------------------------------
# Filter-name translation (EXOFASTv2/Keivan -> SVO) via the alias table
# ----------------------------------------------------------------------


def _load_filter_aliases():
    try:
        from exozippy.components.sed.bc_grid import _load_alias_table

        return _load_alias_table()
    except Exception as exc:  # pragma: no cover - env without exozippy
        warn(
            f"could not load the EXOZIPPy filter alias table ({exc}); "
            "SED filter names are copied verbatim"
        )
        return None


def _to_svo(name, alias_df):
    """Translate an EXOFASTv2 band name to its canonical SVO name."""
    if alias_df is None:
        return name, True
    hit = alias_df[alias_df.eq(name).any(axis=1)]
    if len(hit) == 0:
        return name, False
    svo = str(hit.iloc[0]["SVO"]).strip()
    if svo.lower() == "unsupported":
        return name, False
    return svo, True


# ----------------------------------------------------------------------
# Data-file discovery
# ----------------------------------------------------------------------


def _resolve_glob(pattern, pro_dir):
    """Expand an EXOFASTv2 path glob -- or an array of them, which
    exofastv2 also accepts (tranpath=['n20*.dat']) -- relative to the .pro
    file's directory. Returns the matches sorted, the order exofastv2
    numbers the files in."""
    patterns = pattern if isinstance(pattern, list) else [pattern]
    files = set()
    for pat in patterns:
        pat = str(Path(str(pat)).expanduser())
        if not Path(pat).is_absolute():
            pat = str(pro_dir / pat)
        matched = glob.glob(pat)
        if not matched:
            warn(f"no files match '{pat}'")
        files.update(matched)
    return [Path(f) for f in sorted(files)]


def _transit_meta(path):
    """EXOFASTv2 transit filename convention: nYYYYMMDD.FILTER.TELESCOPE.*"""
    parts = path.name.split(".")
    if len(parts) >= 4 and parts[0].startswith("n"):
        date, band, telescope = parts[0][1:], parts[1], parts[2]
        name = f"{telescope}_UT{date}"
    else:
        warn(
            f"transit file '{path.name}' does not follow the "
            "nYYYYMMDD.FILTER.TELESCOPE.* convention; band unknown -- "
            "edit the generated transit/band blocks by hand"
        )
        name, band = path.stem.replace(".", "_"), "UNKNOWN"
    return name, band


def _rv_meta(path):
    """EXOFASTv2 RV filename convention: <target>.<INSTRUMENT>.rv"""
    parts = path.name.split(".")
    return parts[-2] if len(parts) >= 3 else path.stem


# ----------------------------------------------------------------------
# YAML emission helpers (hand-rolled so we can write comments)
# ----------------------------------------------------------------------


def _fmt(v):
    # repr() is right for every float, so there is no int(v) round trip here.
    # There used to be one, guarding two identical branches, and it raised
    # OverflowError on inf and ValueError on nan -- both reachable, since a
    # priorfile may spell a one-sided bound as +/-inf.
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (int,)):
        return str(v)
    return f'"{v}"'


def _emit_params_yaml(entries, header_lines, alternates=None):
    """entries: list of (path, {field: value}, comment_or_None).

    alternates: {path: (section, [alternate path, ...])} -- a prior whose
    section header named several instances (``_reindex_from_section``).
    The same fields are written for each alternate path as COMMENTED-OUT
    lines directly after the active entry, so the user switches by
    swapping which one is commented.
    """
    alternates = alternates or {}
    out = [f"# {h}" for h in header_lines]
    out.append("")
    for path, fields, comment in entries:
        if comment:
            for c in comment.splitlines():
                out.append(f"# {c}")
        body = [
            f"  {key}: {_fmt(fields[key])}"
            for key in ("initval", "mu", "sigma", "lower", "upper")
            if key in fields
        ]
        out.append(f"{path}:")
        out.extend(body)
        if path in alternates:
            section, alt_paths = alternates[path]
            out.append(
                f"# AMBIGUOUS: '# {section}' also names the instance(s) "
                "below; to use one instead, comment out the entry above "
                "and uncomment it"
            )
            for alt in alt_paths:
                out.append(f"# {alt}:")
                out.extend(f"# {line}" for line in body)
        out.append("")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------
# The converter
# ----------------------------------------------------------------------

SAMPLER_BLOCK = """\
# Sampling controls are deliberately NOT translated from EXOFASTv2
# (maxsteps/nthin/ntemps are DE-MCMC knobs); this block follows EXOZIPPy's
# HMC best practices instead.
sampler:
  method: numpyro      # nuts, numpyro, blackjax, nutpie, ptde, ptde_async
  tune: 2000
  draws: 4000
  target_accept: 0.95
  recompute_trace: True   # if False and a prefix.nc file exists, load it instead of re-sampling
"""

# exofastv2 keywords that only steer its own MCMC/outputs: silently ignored.
IGNORED_KEYWORDS = {
    "maxsteps",
    "nthin",
    "ntemps",
    "nthreads",
    "nthread",
    "maxgr",
    "mintz",
    "dontstop",
    "ntry",
    "stretch",
    "randomfunc",
    "seed",
    "debug",
    "verbose",
    "plotonly",
    "bestonly",
    "skiptt",
    "nprint",
    "stopnow",
    "maxtime",
}

# keywords that pick a sampling parameterization exofastv2-side; EXOZIPPy
# always samples cosi/secosw/sesinw, so these change nothing.
NOOP_KEYWORDS = {"nochord", "novcve", "noyy", "notorres", "nomistsed"}

UNSUPPORTED_KEYWORDS = {
    "fehsedfloor": "EXOZIPPy's SED reads star.feh directly -- there is no "
    "separate SED metallicity for a floor to tie back to it",
    "fitreflect": "reflected-light phase curves are not implemented",
    "fitbeam": "Doppler beaming is not implemented",
    "fitellip": "ellipsoidal variations are not implemented",
    "fitphase": "phase-curve fitting is not implemented",
    "fitlogmp": "log-mass sampling is not a user knob in EXOZIPPy",
    "fluxfile": "EXOFASTv2 flux files are not supported; convert the "
    "photometry to a .sed.yaml by hand",
    "dtpath": "Doppler tomography is not implemented",
    "yy": "Yonsei-Yale tracks are not implemented",
    "parsec": "PARSEC tracks are not implemented",
    "rejectflatmodel": "no EXOZIPPy equivalent (start-value sanity check)",
    "earth": "observer-frame keywords are not applicable",
    "bjd": "observer-frame keywords are not applicable",
}


def _bool_array(val, n, keyword):
    """Normalize an exofastv2 per-star flag (scalar or array) to n bools.

    One value covers every star, as in mkss.pro ("if set as a keyword,
    disable for all stars").
    """
    if val is None:
        return [False] * n
    flags = [bool(v) for v in val] if isinstance(val, list) else [bool(val)]
    if len(flags) == 1:
        return flags * n
    if len(flags) < n:
        flags += [False] * (n - len(flags))
    elif len(flags) > n:
        warn(
            f"{keyword} has {len(flags)} entries but only {n} star(s); "
            "extra entries ignored"
        )
        flags = flags[:n]
    return flags


def _exptime_minutes_to_seconds(v, val):
    """One EXOFASTv2 ``exptime`` entry (MINUTES) as EXOZIPPy's
    ``exptime_s`` (SECONDS).  A value that is not a number RAISES: it is an
    IDL expression the converter could not evaluate, and guessing would
    smear every point over a made-up exposure."""
    if isinstance(v, (bool, str)) or not isinstance(v, (int, float)):
        raise ValueError(
            f"exptime={val!r}: cannot convert {v!r} to a number of minutes. "
            "Set it to a literal value in the driver (e.g. exptime=30) and "
            "convert again"
        )
    return 60.0 * float(v)


def convert(pro_path, outdir, base, priorfile_override=None):
    pro_path = Path(pro_path).expanduser().resolve()
    pro_dir = pro_path.parent
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    kw = parse_pro_file(pro_path)
    consumed = set()

    def take(key, default=None):
        consumed.add(key)
        return kw.get(key, default)

    # ---- model dimensions and instance names -------------------------
    nplanets = int(take("nplanets", 1))
    nstars = int(take("nstars", 1))
    star_names = [chr(ord("A") + i) for i in range(nstars)]
    planet_names = [chr(ord("b") + i) for i in range(nplanets)]

    # ---- data files ---------------------------------------------------
    transits = []  # dicts: name, file(Path), band
    bands = []  # ordered unique band names (exofastv2 band index)
    tranpath = take("tranpath")
    if tranpath:
        for f in _resolve_glob(tranpath, pro_dir):
            name, band = _transit_meta(f)
            parts = f.name.split(".")
            transits.append(
                dict(
                    name=name,
                    file=f,
                    band=band,
                    telescope=parts[2] if len(parts) >= 4 else None,
                    date=parts[0][1:] if len(parts) >= 4 else None,
                )
            )
        # Two files from one telescope on one night (a multi-band imager
        # such as MuSCAT2) share a <TELESCOPE>_UT<date> name: tell them
        # apart by band, and only then by position.
        counts = {}
        for t in transits:
            counts[t["name"]] = counts.get(t["name"], 0) + 1
        for t in transits:
            if counts[t["name"]] > 1:
                t["name"] = f"{t['name']}_{t['band']}"
        seen = set()
        for i, t in enumerate(transits):
            if t["name"] in seen:
                t["name"] = f"{t['name']}_{i}"
            seen.add(t["name"])
        # exofastv2 numbers bands by SORTED unique name (mkss.pro:
        # bands[uniq(bands, sort(bands))]), NOT by first appearance, and
        # u1_N/u2_N index that order. IDL's sort is bytewise, as Python's
        # is on these ASCII names, so e.g. 'Sloang' < 'TESS'.
        bands = sorted({t["band"] for t in transits})

    # TTVS/TIVS/TDELTAVS: NTRANSITS x NPLANETS flags (mkss.pro), translated
    # with the priors (_translate_epoch_offsets), which need the starts.
    epoch_flag_values = {
        kind: take(keyword) for kind, keyword in EPOCH_OFFSET_KINDS.items()
    }

    rvs = []  # dicts: name, file(Path)
    rvpath = take("rvpath")
    if rvpath:
        for f in _resolve_glob(rvpath, pro_dir):
            name = _rv_meta(f)
            if any(r["name"] == name for r in rvs):
                warn(
                    f"duplicate RV instrument label '{name}' from "
                    f"'{f.name}'; suffixing"
                )
                name = f"{name}_{len(rvs)}"
            rvs.append(dict(name=name, file=f))

    # /fitslope, /fitquad: EXOFASTv2's RV trend is the reflex of a companion
    # too long-period to resolve, which EXOZIPPy writes as what it is -- a
    # Taylor orbit (type: constant_acceleration / constant_jerk) whose primary is the observed
    # star.  RVEPOCH is its epoch (EXOFASTv2's default, the midpoint of the
    # RV span, is also EXOZIPPy's, so it is written only when given).
    fitslope = bool(take("fitslope"))
    fitquad = bool(take("fitquad"))
    rvepoch = take("rvepoch")
    trend = None
    if fitslope or fitquad:
        if not rvs:
            info("'/fitslope'/'/fitquad' are moot: no RV data")
        else:
            trend = dict(
                name="trend",
                type="constant_jerk" if fitquad else "constant_acceleration",
                epoch=None if rvepoch is None else float(rvepoch),
            )
            info(
                f"/fit{'quad' if fitquad else 'slope'} -> orbit 'trend' "
                f"(type: {trend['type']}), primary {star_names[0]}"
            )
    elif rvepoch is not None:
        info(f"'rvepoch={rvepoch}' is moot without /fitslope or /fitquad")

    # per-planet switches: fitrv/fittran have no per-planet equivalent (a
    # planet is in every dataset's model); circular pins the sqrt(e) pair.
    circular = take("circular")
    if nplanets > 1 and not isinstance(circular, (list, type(None))):
        # mkss.pro resets anything but an NPLANETS array to all-eccentric.
        if circular:
            warn(
                f"circular={circular} is not an NPLANETS ({nplanets}) array, "
                "so EXOFASTv2 ignored it and fit every eccentricity; "
                "translated the same way"
            )
        circular = None
    circular = _bool_array(circular, nplanets, "circular")
    for key, have, what in (
        ("fitrv", rvs, "RV"),
        ("fittran", transits, "transit"),
    ):
        val = take(key)
        if val is None:
            continue
        flags = val if isinstance(val, list) else [val] * nplanets
        off = [
            planet_names[i] for i, v in enumerate(flags[:nplanets]) if not v
        ]
        if off and have:
            warn(
                f"{key}=0 for planet(s) {off}: EXOZIPPy has no per-planet "
                f"switch, every planet enters the {what} model"
            )
        elif off:
            info(f"'{key}={val}' is moot: no {what} data")
        else:
            info(f"'{key}={val}' is the default (all planets modeled)")

    # per-file cadence smearing.  EXOFASTv2's exptime is in MINUTES;
    # EXOZIPPy's exposure time is `exptime_s:`, in SECONDS (instrument.md,
    # "Exposure smearing"), so it is converted HERE, at the boundary, and no
    # minutes value ever reaches an emitted config.
    exptime = take("exptime")
    ninterp = take("ninterp")
    # Kepler long cadence (mkss.pro): a scalar covers every transit, an array
    # is per transit, and either is read only without exptime/ninterp.
    longcadence = take("longcadence")
    if (
        transits
        and longcadence is not None
        and exptime is None
        and ninterp is None
    ):
        flags = (
            longcadence
            if isinstance(longcadence, list)
            else [longcadence] * len(transits)
        )
        if len(flags) == 1:
            flags = flags * len(transits)
        if len(flags) != len(transits):
            raise ValueError(
                f"longcadence={longcadence!r} has {len(flags)} entries for "
                f"{len(transits)} transit files; give one 0/1 per transit "
                "file (sorted-filename order) or a scalar"
            )
        for t, on in zip(transits, flags):
            if on:
                t["exptime_s"] = _exptime_minutes_to_seconds(
                    LONGCADENCE_EXPTIME_MIN, longcadence
                )
                t["ninterp"] = 10
        names = [t["name"] for t, on in zip(transits, flags) if on]
        if names:
            info(
                f"longcadence -> exptime_s: {60.0 * LONGCADENCE_EXPTIME_MIN:g} "
                f"({LONGCADENCE_EXPTIME_MIN:g} min), ninterp: 10 on {names}"
            )
    for key, val in (("exptime", exptime), ("ninterp", ninterp)):
        if val is None:
            continue
        vals = val if isinstance(val, list) else [val] * len(transits)
        if len(vals) != len(transits):
            warn(
                f"{key} has {len(vals)} entries for {len(transits)} "
                "transit files; ignored"
            )
            continue
        for t, v in zip(transits, vals):
            if key == "exptime":
                t["exptime_s"] = _exptime_minutes_to_seconds(v, val)
            else:
                t[key] = v

    # per-file Kepler-spline detrending (mkss.pro: a scalar applies to every
    # transit, an array is per transit in the sorted-filename order above).
    # A value we cannot read RAISES rather than warns: an unresolved
    # fitspline=dofit would otherwise become the truthy string 'dofit' and
    # turn the spline on everywhere, and the user meant *something* -- they
    # should fix the driver before hours of fitting a model they did not ask
    # for.
    for key in ("fitspline", "splinespace"):
        val = take(key)
        if val is None:
            continue
        vals = val if isinstance(val, list) else [val] * len(transits)
        if len(vals) != len(transits):
            raise ValueError(
                f"{key}={val!r} has {len(vals)} entries for "
                f"{len(transits)} transit files; give one value per "
                "transit file (sorted-filename order) or a scalar"
            )
        for v in vals:
            # bool is an int subclass, so /fitspline (1 or True) passes;
            # a string here is an IDL expression the converter could not
            # evaluate (or a driver keyword unset at conversion time).
            if isinstance(v, str) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"{key}={val!r}: cannot convert {v!r} to a number. "
                    "Set it to a literal value in the driver (e.g. "
                    f"{key}=1 or {key}=[0,1,0]) and convert again"
                )
        for t, v in zip(transits, vals):
            if key == "fitspline":
                t[key] = bool(v)
            elif t.get("fitspline"):
                t[key] = float(v)
        if key == "splinespace" and not any(
            t.get("fitspline") for t in transits
        ):
            info(f"'splinespace={val}' is moot: no transit sets fitspline")

    # ---- dilution (FITDILUTE / SEDDEBLEND, mkss.pro) -------------------
    # FITDILUTE: a scalar applies to every transit, an array is per transit
    # (sorted-filename order).  SEDDEBLEND: an NTRAN x NSTARS byte array,
    # which an IDL literal writes one STAR per inner list
    # ([[t0, t1, ...], [t0, t1, ...]] is seddeblend[transit, star]); a
    # scalar applies to every transit and star.  SEDDEBLEND implies
    # FITDILUTE.  Both default off, in EXOFASTv2 and EXOZIPPy alike.
    fitdilute = take("fitdilute")
    seddeblend = take("seddeblend")
    vals = fitdilute if isinstance(fitdilute, list) else [fitdilute]
    if fitdilute is not None and all(isinstance(v, str) for v in vals):
        # FITDILUTE as band names (an older spelling): the intent is the
        # dilution of the transits in those bands.  mkss.pro instead reads a
        # one-element value as the /fitdilute flag (keyword_set(['TESS'])
        # is 1) and fits EVERY transit's -- a bug, not translated.
        names = set(vals)
        unknown = names - {t["band"] for t in transits}
        if unknown:
            warn(
                f"fitdilute names band(s) {sorted(unknown)} that no transit "
                f"file is in; ignored"
            )
        for t in transits:
            if t["band"] in names:
                t["fitdilute"] = True
        info(
            f"fitdilute={fitdilute!r} -> fitdilute: true on the "
            f"{'/'.join(sorted(names))} transits only (EXOFASTv2 would "
            "fit every transit's dilution: keyword_set(['TESS']) is 1)"
        )
        fitdilute = None
    if fitdilute is not None and transits:
        vals = (
            fitdilute
            if isinstance(fitdilute, list)
            else [fitdilute] * len(transits)
        )
        if len(vals) != len(transits) or not all(
            isinstance(v, (int, float)) for v in vals
        ):
            raise ValueError(
                f"fitdilute={fitdilute!r}: give one 0/1 per transit file "
                f"({len(transits)}, sorted-filename order) or a scalar"
            )
        for t, v in zip(transits, vals):
            if v:
                t["fitdilute"] = True
    if seddeblend is not None and transits:
        if isinstance(seddeblend, list):
            rows = (
                seddeblend if isinstance(seddeblend[0], list) else [seddeblend]
            )
            if len(rows) != nstars or any(
                len(r) != len(transits) for r in rows
            ):
                raise ValueError(
                    f"seddeblend={seddeblend!r} must be NTRAN x NSTARS "
                    f"({len(transits)} x {nstars}): one inner list per star"
                )
            for i, t in enumerate(transits):
                stars = [star_names[j] for j in range(nstars) if rows[j][i]]
                # One star is no blend: nothing for the SED to deblend.
                if len(stars) > 1:
                    t["seddeblend"] = stars
        elif seddeblend:
            for t in transits:
                t["seddeblend"] = list(star_names)
        if kw.get("mistsedfile") and not kw.get("sedfile"):
            warn(
                "seddeblend is set but the fit used mistsedfile=, which "
                "EXOFASTv2 refuses with SEDDEBLEND (sedfile= only); "
                "translated anyway -- EXOZIPPy deblends from its own SED"
            )

    # ---- SED ----------------------------------------------------------
    sed_yaml_name = None
    sedfile = take("sedfile")
    mistsedfile = take("mistsedfile")
    if mistsedfile:
        if sedfile:
            warn(
                f"both sedfile='{sedfile}' and mistsedfile='{mistsedfile}' "
                "given; translating sedfile only"
            )
        else:
            # Same "band mag used_err [catalog_err]" layout, MIST band
            # names (the alias table's MIST column resolves them).
            sedfile = mistsedfile
            info(
                f"mistsedfile='{mistsedfile}' translated as the SED; "
                "EXOZIPPy computes the bolometric corrections from its own "
                "NextGen grid rather than the MIST tables"
            )
    # EXOFASTv2's fractional SED systematic floors map one-to-one onto
    # the sed: block's keys (same meaning, same defaults).
    sed_floors = {}
    for key in ("teffsedfloor", "fbolsedfloor"):
        val = take(key)
        if val is not None:
            sed_floors[key] = float(val)
    sed_lines = []
    alias_df = _load_filter_aliases()
    if sedfile:
        sed_src = (
            (pro_dir / Path(str(sedfile)).expanduser())
            if not Path(str(sedfile)).expanduser().is_absolute()
            else Path(str(sedfile)).expanduser()
        )
        if not sed_src.exists():
            warn(f"sedfile '{sed_src}' not found; skipping SED translation")
        else:
            sed_yaml_name = f"{base}.sed.yaml"
            sed_lines = _translate_sedfile(
                sed_src, alias_df, nstars, star_names
            )

    # ---- empirical relations -------------------------------------------
    mann_mass = _bool_array(take("mannmass"), nstars, "mannmass")
    mann_rad = _bool_array(take("mannrad"), nstars, "mannrad")
    mann_syn_mass = _bool_array(take("mannsynmass"), nstars, "mannsynmass")
    mann_syn_rad = _bool_array(take("mannsynrad"), nstars, "mannsynrad")
    torres_flags = _bool_array(take("torres"), nstars, "torres")

    # ---- MIST / Claret defaults ----------------------------------------
    # exofastv2 fits every star to the MIST tracks unless /nomist (scalar
    # or per-star). EXOZIPPy: star.mist (default True) materializes
    # initfeh/eep/age, and an evolutionarymodel block ties feh/radius/teff/
    # age to the tracks interpolated at (logmass, initfeh, eep).
    mist_flags = [not v for v in _bool_array(take("nomist"), nstars, "nomist")]
    if all(mist_flags):
        info("MIST tracks -> star.mist: True + an evolutionarymodel block")
    elif any(mist_flags):
        info(
            "per-star nomist -> mist: False on "
            f"{[s for s, m in zip(star_names, mist_flags) if not m]}"
        )
    else:
        info("/nomist -> mist: False; no evolutionarymodel block")
    # EXOFASTv2 ties every transit band's limb darkening to the Claret
    # tables unless /noclaret; so does EXOZIPPy (band.star_constrains_ld, on
    # by default).  The conversion writes the choice out either way.
    # /noclaret is a scalar or per transit file; a band keeps the tie when
    # any of its files does (exofast_chi2v2.pro).
    noclaret = take("noclaret")
    if not transits:
        claret = set()
    else:
        if not isinstance(noclaret, list):
            noclaret = [noclaret]
        if len(noclaret) == 1:
            noclaret = noclaret * len(transits)
        if len(noclaret) != len(transits):
            raise ValueError(
                f"noclaret={noclaret!r} has {len(noclaret)} entries for "
                f"{len(transits)} transit files; give one 0/1 per transit file "
                "(sorted-filename order) or a scalar"
            )
        claret = {t["band"] for t, off in zip(transits, noclaret) if not off}

    # ---- thermal emission ----------------------------------------------
    fitthermal = take("fitthermal") or []
    if not isinstance(fitthermal, list):
        fitthermal = [fitthermal]
    for b in fitthermal:
        if b not in bands:
            warn(
                f"fitthermal band '{b}' does not match any transit band "
                f"({bands}); ignored"
            )

    # ---- prefix ---------------------------------------------------------
    prefix = take("prefix", f"fitresults/{base}")
    prefix = str(Path(str(prefix).rstrip("."))).rstrip("/")
    if Path(prefix).is_absolute():
        # An absolute prefix is the EXOFASTv2 run's own output directory
        # (typically a driver's `outpath` default); writing EXOZIPPy's
        # results there would mix them into the EXOFASTv2 fit's files.
        local = f"fitresults/{Path(prefix).name}"
        info(
            f"absolute prefix '{prefix}' -> '{local}' (EXOZIPPy results go "
            "next to the converted config, not into the EXOFASTv2 fit's "
            "directory)"
        )
        prefix = local

    # ---- priors ----------------------------------------------------------
    priorfile = take("priorfile")
    if priorfile_override is not None:
        if priorfile:
            info(
                f"priorfile='{priorfile}' from the driver replaced by "
                f"--priorfile {priorfile_override}"
            )
        priorfile = str(Path(priorfile_override).expanduser().resolve())
    priors = []
    if priorfile:
        prior_src = (
            (pro_dir / Path(str(priorfile)).expanduser())
            if not Path(str(priorfile)).expanduser().is_absolute()
            else Path(str(priorfile)).expanduser()
        )
        if not prior_src.exists():
            warn(f"priorfile '{prior_src}' not found")
        else:
            priors = parse_priorfile(prior_src)

    axis_names = {
        "star": star_names,
        "planet": planet_names,
        "band": bands,
        "transit": [t["name"] for t in transits],
        "telescope": [r["name"] for r in rvs],
        "sed": [None],
        "trend": [trend["name"]] if trend else [],
    }

    param_entries = []  # (path, fields, comment)
    mann_ks = {}  # star index -> (ks, ks_err, ks_offset_initval)
    ld_priors = {}  # band name -> {"u1": prior, "u2": prior}
    epoch_priors = []  # ttv_N / tiv_N / tdeltav_N, translated after the loop

    # Links go last, so a target's own prior has been re-pointed (by its
    # section header) before a link to it is resolved.
    priors = [p for p in priors if not p.get("link")] + [
        p for p in priors if p.get("link")
    ]
    repointed = {}  # (name, priorfile index) -> instance index
    alternates = {}  # path -> (section, [path]) of an ambiguous header

    for p in priors:
        name = p["name"]
        if p.get("link") and name in ("u1", "u2", "appks"):
            warn(
                f"linked prior '{name}_{p['index']}' -> "
                f"'{p['link'][0]}_{p['link'][1]}' not translated: {name} has "
                "no single EXOZIPPy parameter to link; add it by hand"
            )
            continue
        # u1/u2 need special handling: EXOZIPPy samples Kipping q1/q2 and
        # derives u1/u2, so start values must be inverted onto q1/q2
        # (initvals on derived parameters are ignored). Collect per band
        # and translate after the loop.
        if name in ("u1", "u2"):
            if not bands:
                warn(
                    f"prior '{name}' needs a band instance but none "
                    "exists; dropped"
                )
                continue
            if not _reindex_from_section(p, "band", transits, bands, rvs):
                continue
            if p["index"] >= len(bands):
                warn(
                    f"prior '{name}_{p['index']}' indexes past the last "
                    "band; dropped"
                )
                continue
            ld_priors.setdefault(bands[p["index"]], {})[name] = p
            continue
        # appks feeds the mann relation's Ks pathway, not a params entry
        if name == "appks":
            idx = p["index"]
            if p["width"] and p["width"] > 0:
                off = None
                if p["start"] is not None:
                    off = (p["start"] - p["value"]) / p["width"]
                mann_ks[idx] = (p["value"], p["width"], off)
            else:
                warn(
                    "appks prior has no width; mann needs ks + ks_err -- "
                    "falling back to ks: synthetic"
                )
            continue
        if name in EPOCH_OFFSET_KINDS:
            # Per-transit-FILE in EXOFASTv2, per-EPOCH in EXOZIPPy: these
            # need the file's epoch and the planet's start ephemeris, so
            # they are translated after the loop (_translate_epoch_offsets).
            epoch_priors.append(p)
            continue
        if name in PRIOR_UNSUPPORTED:
            warn(f"prior '{name}' dropped: {PRIOR_UNSUPPORTED[name]}")
            continue
        if name in MIST_PRIORS and not all(mist_flags):
            star_ok = p["index"] < nstars and mist_flags[p["index"]]
            if not star_ok:
                warn(
                    f"prior '{name}' dropped: it only exists on a star "
                    "fitted with MIST (mist: True), and this star has "
                    "/nomist"
                )
                continue
        if re.match(r"^[cm]\d+$", name):
            # The columns themselves ARE detrended: a transit file's
            # columns past the error are additive detrend columns by
            # default, as in EXOFASTv2.  Only this prior on the coefficient
            # is lost -- harmless for a start value, a real loss for a
            # Gaussian.
            msg = (
                f"detrending-coefficient prior '{name}_{p['index']}' "
                "dropped (the file's extra columns are still detrended; "
                "only this value on the coefficient is not carried over)"
            )
            if p["width"] is not None and p["width"] >= 0:
                warn(msg)
            else:
                info(msg + " -- it was a start value only")
            continue
        if name not in PRIOR_MAP:
            warn(
                f"prior '{name}' not recognized; add it to the generated "
                "params file by hand"
            )
            continue

        axis, template, scale = PRIOR_MAP[name]
        orig_index = p["index"]
        if not _reindex_from_section(p, axis, transits, bands, rvs):
            continue
        repointed[(name, orig_index)] = p["index"]
        names = axis_names[axis]
        if not names:
            warn(
                f"prior '{name}' needs a {axis} instance but none exists; "
                "dropped"
            )
            continue
        if p["index"] >= len(names):
            warn(
                f"prior '{name}_{p['index']}' indexes past the last "
                f"{axis} instance; dropped"
            )
            continue

        n = names[p["index"]]
        path = template.format(n=n)
        if p["alternates"]:
            alternates[path] = (
                p["section"],
                [template.format(n=names[i]) for i in p["alternates"]],
            )
        if name == "dilute":
            t = transits[p["index"]]
            if not (t.get("fitdilute") or t.get("seddeblend")):
                warn(
                    f"prior '{name}_{p['index']}' dropped: transit "
                    f"{t['name']} does not fit its dilution (fitdilute=0), "
                    "so EXOFASTv2 ignored it too"
                )
                continue
        fields = {}
        width = None if p["width"] is None else p["width"] * abs(scale)
        start = None if p["start"] is None else p["start"] * scale
        if p.get("link"):
            target = _link_target(p, axis_names, repointed, name, scale)
            if target is None:
                continue
            fields["initval"] = target
            if width is not None and width >= 0:
                fields["sigma"] = width
            if p["lower"] is not None:
                fields["lower"] = p["lower"] * abs(scale)
            if p["upper"] is not None:
                fields["upper"] = p["upper"] * abs(scale)
            kind = (
                "hard link (width 0)"
                if width == 0
                else "soft link (Gaussian tie)"
                if width is not None and width > 0
                else "start value only"
            )
            tname, tidx = p["link"]
            param_entries.append(
                (
                    path,
                    fields,
                    f"{name}_{orig_index} {tname}_{tidx}: {kind}",
                )
            )
            continue
        value = p["value"] * scale
        if width is not None and width > 0:
            fields["mu"] = value
            fields["sigma"] = width
            fields["initval"] = start if start is not None else value
        elif width is not None and width == 0:
            fields["initval"] = value
            fields["sigma"] = 0.0
        else:
            fields["initval"] = start if start is not None else value
        if p["lower"] is not None:
            fields["lower"] = p["lower"] * abs(scale)
        if p["upper"] is not None:
            fields["upper"] = p["upper"] * abs(scale)
        comment = None
        if name == "mpsun":
            comment = f"mpsun {p['value']:.10g} Msun -> {value:.10g} Mjup"
        elif name == "omega":
            comment = "omega converted rad -> deg"
        param_entries.append((path, fields, comment))

    _translate_ld_priors(ld_priors, param_entries)
    planet_epoch_flags = _translate_epoch_offsets(
        epoch_flag_values,
        epoch_priors,
        transits,
        bands,
        rvs,
        planet_names,
        param_entries,
    )

    # circular=[..]: a circular orbit is spelled as BOTH secosw and sesinw
    # pinned at zero (sigma: 0, initval: 0); that supersedes any start the
    # priorfile gave them.
    for i, pinned in enumerate(circular):
        if not pinned:
            continue
        pn = planet_names[i]
        paths = {f"orbit.{pn}.secosw", f"orbit.{pn}.sesinw"}
        param_entries[:] = [e for e in param_entries if e[0] not in paths]
        comment = f"circular=1 for planet {pn}: eccentricity pinned at zero"
        for path in sorted(paths):
            param_entries.append(
                (path, {"initval": 0.0, "sigma": 0.0}, comment)
            )
            comment = None
        info(f"circular planet {pn} -> secosw/sesinw pinned at 0")

    static_pairs = _static_orbits_from_links(param_entries, star_names)

    # thermal priors imply fitthermal on that band
    for path, fields, _ in param_entries:
        m = re.match(r"^band\.(.+)\.thermal$", path)
        if m and m.group(1) not in fitthermal:
            fitthermal.append(m.group(1))
            info(f"thermal prior on band '{m.group(1)}' -> fitthermal: true")

    # ---- mann config entries ---------------------------------------------
    mann_entries = []
    for i, sname in enumerate(star_names):
        constrain = []
        syn = False
        if mann_mass[i] or mann_syn_mass[i]:
            constrain.append("mass")
        if mann_rad[i] or mann_syn_rad[i]:
            constrain.append("radius")
        if not constrain:
            continue
        syn = (mann_syn_mass[i] or mann_syn_rad[i]) or i not in mann_ks
        entry = dict(star=sname, constrain=constrain)
        if syn:
            if i not in mann_ks and not (mann_syn_mass[i] or mann_syn_rad[i]):
                if sedfile:
                    warn(
                        f"mann relation for star {sname} has no appks "
                        "prior; using ks: synthetic (needs the SED)"
                    )
                else:
                    warn(
                        f"mann relation for star {sname} has no appks "
                        "prior and no SED; supply ks/ks_err by hand"
                    )
            entry["ks"] = "synthetic"
        else:
            ks, ks_err, off = mann_ks[i]
            entry["ks"] = ks
            entry["ks_err"] = ks_err
            if off is not None and abs(off) > 1e-12:
                param_entries.append(
                    (
                        f"mann.{sname}.ks_offset",
                        {"initval": off},
                        "start value of the appks prior, as a non-centered "
                        "offset from its center in units of ks_err",
                    )
                )
        mann_entries.append(entry)

    torres_entries = [
        dict(star=star_names[i], constrain=["mass", "radius"])
        for i in range(nstars)
        if torres_flags[i]
    ]

    # ---- leftover keywords ------------------------------------------------
    for key, val in kw.items():
        if key in consumed:
            continue
        if key in IGNORED_KEYWORDS:
            info(f"'{key}={val}' ignored (EXOFASTv2 MCMC/output control)")
        elif key in NOOP_KEYWORDS:
            info(
                f"'/{key}' is a no-op: EXOZIPPy always samples "
                "cosi/secosw/sesinw"
            )
        elif key in UNSUPPORTED_KEYWORDS:
            warn(f"'{key}' not translated: {UNSUPPORTED_KEYWORDS[key]}")
        else:
            warn(
                f"exofastv2 keyword '{key}={val}' is not handled by this "
                "converter; check whether EXOZIPPy has an equivalent"
            )

    # ---- Claret limb-darkening tie ------------------------------------------
    claret_bands = _claret_bands(claret, bands, transits, param_entries)

    # ---- copy data files ---------------------------------------------------
    copied = []
    for entry in transits + rvs:
        src = entry["file"]
        dst = outdir / src.name
        if src.exists():
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            copied.append(src.name)
        else:
            warn(f"data file '{src}' not found; not copied")

    # ---- write the files -----------------------------------------------------
    config_text = _emit_config(
        base=base,
        prefix=prefix,
        star_names=star_names,
        planet_names=planet_names,
        transits=transits,
        rvs=rvs,
        bands=bands,
        fitthermal=fitthermal,
        claret_bands=claret_bands,
        sed_yaml_name=sed_yaml_name,
        sed_floors=sed_floors,
        mann_entries=mann_entries,
        torres_entries=torres_entries,
        mist_flags=mist_flags,
        pro_path=pro_path,
        trend=trend,
        static_pairs=static_pairs,
        planet_epoch_flags=planet_epoch_flags,
    )
    (outdir / f"{base}.yaml").write_text(config_text)

    if param_entries:
        header = [
            f"Generated by exozippy-exofast2exozippy from "
            f"{Path(str(priorfile)).name} (via {pro_path.name})",
            "EXOFASTv2 semantics: width>0 -> Gaussian prior (mu/sigma), "
            "width=0 -> fixed (sigma: 0),",
            "no width -> starting value only; a 5th column overrides the "
            "starting value.",
            "A parameter NAME as the value links the two: width 0 -> hard "
            "link, width>0 -> Gaussian tie.",
        ]
        (outdir / f"{base}.params.yaml").write_text(
            _emit_params_yaml(param_entries, header, alternates)
        )

    if sed_lines:
        (outdir / sed_yaml_name).write_text("\n".join(sed_lines) + "\n")

    # ---- report ---------------------------------------------------------------
    print(f"wrote {outdir / (base + '.yaml')}")
    if param_entries:
        print(f"wrote {outdir / (base + '.params.yaml')}")
    if sed_lines:
        print(f"wrote {outdir / sed_yaml_name}")
    for f in copied:
        print(f"copied {f}")
    if INFOS:
        print("\nnotes:")
        for m in INFOS:
            print(f"  - {m}")
    if WARNINGS:
        print(
            "\nWARNINGS (also embedded at the top of the config):",
            file=sys.stderr,
        )
        for m in WARNINGS:
            print(f"  - {m}", file=sys.stderr)
    print(f"\nnext: cd {outdir} && exozippy {base}.yaml")


# ----------------------------------------------------------------------
# Limb-darkening prior translation
# ----------------------------------------------------------------------


# The star parameters an orbit group links to its anchor (orbit.md, "A star
# in an orbit group shares its system's distance, proper motion, systemic
# radial velocity, initfeh, age and av"), those EXOFASTv2 priors can carry.
STATIC_ORBIT_LINKS = ("distance", "initfeh", "age", "av")


def _static_orbits_from_links(param_entries, star_names):
    """Turn EXOFASTv2's bound-companion links into static orbits.

    EXOFASTv2 says "star i is bound to star j" by hard-linking its distance
    (``distance_1 distance_0 0``), usually with initfeh, age and Av beside it.
    EXOZIPPy spells a bound pair as a ``type: static`` orbit, whose groups
    link exactly those parameters (orbit.md), so for every star whose
    distance is hard-linked to another star's this returns the pair
    ``(anchor, star)`` and removes the hard links the orbit now makes from
    ``param_entries`` (in place).  A tie the orbit adds that the EXOFASTv2
    fit did NOT have (an initfeh, age or Av left free) is warned about.
    Links on stars whose distance is not hard-linked are left as written.
    """
    hard = {}
    for path, fields, _comment in param_entries:
        m = re.fullmatch(r"star\.([^.]+)\.([^.]+)", path)
        if not m or m.group(2) not in STATIC_ORBIT_LINKS:
            continue
        target = fields.get("initval")
        if not isinstance(target, str) or fields.get("sigma") != 0.0:
            continue
        if set(fields) - {"initval", "sigma"}:
            continue
        t = re.fullmatch(r"star\.([^.]+)\." + re.escape(m.group(2)), target)
        if t:
            hard[(m.group(1), m.group(2))] = t.group(1)

    pairs = []
    drop = set()
    for star in star_names:
        anchor = hard.get((star, "distance"))
        if anchor is None:
            continue
        pairs.append((anchor, star))
        for param in STATIC_ORBIT_LINKS:
            if hard.get((star, param)) == anchor:
                drop.add(f"star.{star}.{param}")
            else:
                warn(
                    f"star {star} is bound to star {anchor} (distance "
                    f"hard-linked), so it is written as a static orbit, which "
                    f"also ties star.{star}.{param} to star.{anchor}.{param}; "
                    f"the EXOFASTv2 fit left {param} free"
                )
        info(
            f"star {star}: EXOFASTv2's links to star {anchor} -> a static "
            f"orbit {anchor}{star}"
        )
    param_entries[:] = [e for e in param_entries if e[0] not in drop]
    return pairs


def _translate_ld_priors(ld_priors, param_entries):
    """Translate EXOFASTv2 u1/u2 priors onto EXOZIPPy's sampled q1/q2.

    EXOZIPPy samples the Kipping (2013) q1/q2 and derives u1/u2, so:
      - start values must be inverted onto q1/q2 (an initval on a derived
        parameter is ignored): q1 = (u1+u2)^2, q2 = u1 / (2*(u1+u2));
      - Gaussian priors (width > 0) stay on u1/u2 -- a sigma on a derived
        parameter is applied as a Gaussian potential on its value;
      - fixed values (width == 0) can only be honored exactly when BOTH
        u1 and u2 are fixed (then q1/q2 are fixed at the inversion).
    """
    for band, pri in ld_priors.items():
        u1p, u2p = pri.get("u1"), pri.get("u2")

        def _val(p):
            if p is None:
                return None
            return p["start"] if p["start"] is not None else p["value"]

        u1v, u2v = _val(u1p), _val(u2p)

        # Gaussian priors ride on the derived u1/u2 directly.
        for uname, p in (("u1", u1p), ("u2", u2p)):
            if p is None:
                continue
            if p["lower"] is not None or p["upper"] is not None:
                warn(
                    f"bounds on '{uname}' (band {band}) dropped: bounds "
                    "on the derived u1/u2 are not enforced (the Kipping "
                    "q1/q2 sampling already guarantees physical LD)"
                )
            if p["width"] is not None and p["width"] > 0:
                param_entries.append(
                    (
                        f"band.{band}.{uname}",
                        {"mu": p["value"], "sigma": p["width"]},
                        "Gaussian prior applied as a potential on the derived "
                        f"{uname}",
                    )
                )

        # Start values / fixed values invert onto q1/q2.
        if u1v is None or u2v is None:
            if u1v is not None or u2v is not None:
                warn(
                    f"band {band}: only one of u1/u2 has a value; cannot "
                    "invert to the sampled q1/q2 -- LD starts at the "
                    "component defaults"
                )
            continue
        both_fixed = u1p["width"] == 0 and u2p["width"] == 0
        if (u1p["width"] == 0) != (u2p["width"] == 0):
            warn(
                f"band {band}: only one of u1/u2 is fixed (width 0); "
                "EXOZIPPy can only fix the q1/q2 pair together -- both "
                "left free, seeded at the requested values"
            )
        usum = u1v + u2v
        q1 = usum**2
        q2 = u1v / (2.0 * usum) if usum != 0 else None
        if q2 is None or not (0 <= q1 <= 1 and 0 <= q2 <= 1):
            warn(
                f"band {band}: u1={u1v}, u2={u2v} falls outside the "
                "Kipping q1/q2 domain; LD start values dropped"
            )
            continue
        comment = (
            f"u1={u1v:.6g}, u2={u2v:.6g} inverted onto the sampled "
            "Kipping q1/q2"
        )
        for qname, qval in (("q1", q1), ("q2", q2)):
            fields = {"initval": qval}
            if both_fixed:
                fields["sigma"] = 0.0
            param_entries.append((f"band.{band}.{qname}", fields, comment))
            comment = None


def _claret_bands(claret, bands, transits, param_entries):
    """{band: (star_constrains_ld or None, comment)} for the band blocks.

    ``claret`` is the set of bands EXOFASTv2 tied to the tables.

    EXOFASTv2 applies the Claret prior to every transit band unless
    /noclaret, and so does EXOZIPPy's default; the choice is written out
    either way, so a converted config says what the EXOFASTv2 fit did
    (``true``, or ``false`` for /noclaret).  A band the tie cannot serve is
    written ``false`` with the reason, rather than emitting a config that
    raises at startup: a host star whose start lies outside the tables' box
    (EXOFASTv2 rejected such steps too, which is why it needed /noclaret
    there).  Every EXOFASTv2 band name is a Claret quadratic table, and the
    translator writes quadratic bands only.
    """
    from exozippy.models.Claret.claret_tables import BOX

    untied = [b for b in bands if b not in claret]
    if untied:
        info(
            "/noclaret: limb darkening fitted from the transit data alone "
            f"(star_constrains_ld: false written on band(s) {untied})"
        )

    # The host's starting (teff, feh): every band's limb darkening belongs
    # to the first star, the one the translator makes every planet's host.
    starts = {}
    for path, fields, _comment in param_entries:
        m = re.match(r"^star\.([^.]+)\.(teff|feh)$", path)
        if m and m.group(2) not in starts:
            starts[m.group(2)] = fields.get("initval", fields.get("mu"))
    outside = [
        f"{ax} = {starts[ax]:g}"
        for ax in ("teff", "feh")
        if starts.get(ax) is not None
        and not BOX[ax][0] <= starts[ax] <= BOX[ax][1]
    ]

    out = {b: (False, "EXOFASTv2's /noclaret") for b in untied}
    for b in bands:
        if b in out:
            continue
        if outside:
            why = (
                f"EXOFASTv2 used the Claret prior, but the host starts at "
                f"{', '.join(outside)}, outside the tables' range"
            )
            warn(f"band '{b}': {why}; star_constrains_ld: false written")
            out[b] = (False, why)
            continue
        out[b] = (True, "EXOFASTv2's Claret limb-darkening prior")
        n_files = sum(t["band"] == b for t in transits)
        if n_files > 1:
            info(
                f"band '{b}': EXOFASTv2 applied its Claret prior once per "
                f"transit file ({n_files} files), a bug (jdeast/EXOFASTv2#9) that "
                f"shrinks the prior's width with the number of files; "
                f"EXOZIPPy applies it once per band, so the limb-darkening "
                f"posteriors will be wider than EXOFASTv2's"
            )
    return out


# ----------------------------------------------------------------------
# SED file translation
# ----------------------------------------------------------------------


def _translate_sedfile(path, alias_df, nstars, star_names):
    """EXOFASTv2 sed file (band mag used_err [catalog_err [starndx]]) ->
    EXOZIPPy .sed.yaml lines."""
    lines = [
        f"# Generated by exozippy-exofast2exozippy from {path.name}.",
        "# err is EXOFASTv2's used_errors column (3rd column); the catalog",
        "# error (4th column, if present) is kept as a comment.",
        "",
        "model: NextGen",
        f"nstars: {nstars}",
        "filters:",
    ]
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) < 3:
            warn(f"sed line not understood, skipped: '{raw.strip()}'")
            continue
        band = toks[0]
        try:
            mag = float(toks[1])
            err = float(toks[2])
            cat = float(toks[3]) if len(toks) > 3 else None
        except ValueError:
            warn(f"sed line not understood, skipped: '{raw.strip()}'")
            continue
        # optional per-row star list (multi-star EXOFASTv2 sed files):
        # readsedfile.pro's 'a,b' is a blend of stars a and b, and 'a,b-c'
        # a differential magnitude, -2.5 log10((F_a + F_b) / F_c).  A row
        # whose list cannot be read is DROPPED: written without its
        # photType it would be fitted as a blend of every star, so a
        # contrast (I -3.3 ... 0-1) would become an apparent magnitude.
        phot = None
        if len(toks) > 4:
            try:
                sides = toks[4].split("-")
                if len(sides) > 2:
                    raise ValueError(toks[4])
                phot = [
                    [star_names[int(i)] for i in side.split(",")]
                    for side in sides
                ]
            except (ValueError, IndexError):
                warn(
                    f"sed star-index column '{toks[4]}' not understood; "
                    f"row dropped: '{raw.strip()}'"
                )
                continue
        svo, ok = _to_svo(band, alias_df)
        if not ok:
            warn(
                f"SED filter '{band}' not found in the alias table; "
                "copied verbatim -- fix the name if the fit rejects it"
            )
        lines.append(f'    - name: "{svo}"')
        lines.append(f"      mag: {mag}")
        suffix = f"   # catalog err {cat}" if cat is not None else ""
        lines.append(f"      err: {err}{suffix}")
        if phot is not None:
            lines.append("      photType:")
            lines.append(f"        pos: [{', '.join(phot[0])}]")
            if len(phot) == 2:
                lines.append(f"        neg: [{', '.join(phot[1])}]")
        lines.append("")
    return lines


# ----------------------------------------------------------------------
# Config emission
# ----------------------------------------------------------------------


def _emit_config(
    base,
    prefix,
    star_names,
    planet_names,
    transits,
    rvs,
    bands,
    fitthermal,
    claret_bands,
    sed_yaml_name,
    sed_floors,
    mann_entries,
    torres_entries,
    mist_flags,
    pro_path,
    trend=None,
    static_pairs=(),
    planet_epoch_flags=None,
):
    L = []
    # File NAMES, as the params and sed headers already write them: the
    # generated files are often shipped, and an absolute path is the
    # converting machine's layout, not provenance anyone else can follow.
    L.append(f"# Generated by exozippy-exofast2exozippy from {pro_path.name}")
    if WARNINGS:
        L.append("#")
        L.append(
            "# Conversion warnings (features of the EXOFASTv2 fit that "
            "did not translate):"
        )
        for m in WARNINGS:
            for i, chunk in enumerate(_wrap(m, 72)):
                L.append(f"#   {'- ' if i == 0 else '  '}{chunk}")
    L.append("")
    L.append("run:")
    L.append(f'  name: "{base}"')
    L.append("")
    L.append(f'prefix: "{prefix}"')
    L.append("logger_level: INFO   # DEBUG, INFO, or WARNING")
    L.append("")

    L.append("star:")
    for s, m in zip(star_names, mist_flags):
        L.append(f'  - name: "{s}"')
        L.append(f"    mist: {'True' if m else 'False'}")
    L.append("")

    if any(mist_flags):
        L.append("# MIST tracks interpolated at (logmass, initfeh, eep); each")
        L.append("# constrained quantity gets a Gaussian potential toward the")
        L.append("# track value with EXOFASTv2's systematic floor as sigma.")
        L.append("evolutionarymodel:")
        for s, m in zip(star_names, mist_flags):
            if m:
                L.append(f'  - star: "{s}"')
                L.append("    constrain: [feh, radius, teff, age]")
        L.append("")

    if sed_yaml_name:
        L.append("sed:")
        L.append(f'  file: "{sed_yaml_name}"')
        for key, val in sed_floors.items():
            L.append(f"  {key}: {_fmt(val)}")
        L.append("")

    for comp, entries in (("mann", mann_entries), ("torres", torres_entries)):
        if not entries:
            continue
        L.append(f"{comp}:")
        for e in entries:
            L.append(f'  - star: "{e["star"]}"')
            L.append(f"    constrain: [{', '.join(e['constrain'])}]")
            if "ks" in e:
                if e["ks"] == "synthetic":
                    L.append("    ks: synthetic")
                else:
                    L.append(f"    ks: {e['ks']}")
                    L.append(f"    ks_err: {e['ks_err']}")
        L.append("")

    L.append("planet:")
    # Each planet's orbit and host come from the orbit blocks' groups below
    # (one spelling); the planet carries no index of its own.
    for p in planet_names:
        L.append(f'  - name: "{p}"')
        for kind, epochs in (planet_epoch_flags or {}).get(p, {}).items():
            L.append(f"    {kind}: true")
            if epochs is not None:
                L.append(
                    f"    {kind}_epochs: [{', '.join(str(e) for e in epochs)}]"
                )
    L.append("")

    L.append("orbit:")
    for p in planet_names:
        L.append(f'  - name: "{p}"')
        L.append(f'    primary: ["{star_names[0]}"]')
        L.append(f'    companion: ["{p}"]')
    if trend:
        L.append(
            f"  # EXOFASTv2's /fit{'quad' if trend['type'] == 'constant_jerk' else 'slope'}: "
            "the reflex of a companion too long-period"
        )
        L.append(
            "  # to resolve, as a Taylor orbit: orbit.trend.gammadot is the "
            "RV slope"
        )
        if trend["type"] == "constant_jerk":
            L.append(
                "  # and orbit.trend.gammaddot its curvature (TWICE "
                "EXOFASTv2's QUAD)."
            )
        L.append(f'  - name: "{trend["name"]}"')
        L.append(f"    type: {trend['type']}")
        L.append(f'    primary: ["{star_names[0]}"]')
        if trend["epoch"] is not None:
            L.append(f"    epoch: {trend['epoch']!r}   # EXOFASTv2's RVEPOCH")
    for primary, companion in static_pairs:
        L.append(
            f"  # EXOFASTv2 tied star {companion}'s distance to star "
            f"{primary}'s: a bound pair, spelled"
        )
        L.append(
            "  # as a static orbit, which links distance, initfeh, age, av "
            "(and pm, rv)."
        )
        L.append(f'  - name: "{primary}{companion}"')
        L.append("    type: static")
        L.append(f'    primary: ["{primary}"]')
        L.append(f'    companion: ["{companion}"]')
    L.append("")

    if transits:
        L.append("transit:")
        for t in transits:
            L.append(f'  - name: "{t["name"]}"')
            L.append(f'    file: "{t["file"].name}"')
            L.append(f'    band: "{t["band"]}"')
            if "exptime_s" in t:
                L.append(
                    f"    exptime_s: {t['exptime_s']:g} # seconds "
                    f"({t['exptime_s'] / 60.0:g} min)"
                )
            if "ninterp" in t:
                L.append(f"    ninterp: {int(t['ninterp'])}")
            if t.get("fitspline"):
                L.append("    fitspline: true")
            if "splinespace" in t:
                L.append(f"    splinespace: {t['splinespace']:g} # days")
            if t.get("fitdilute"):
                L.append("    fitdilute: true")
            if t.get("seddeblend"):
                stars = ", ".join(f'"{x}"' for x in t["seddeblend"])
                L.append(f"    seddeblend: [{stars}]")
        L.append("")

    if bands:
        L.append("band:")
        for b in bands:
            L.append(f'  - name: "{b}"')
            L.append(f'    filter: "{b}"')
            if b in fitthermal:
                L.append("    fitthermal: true")
            tie, why = claret_bands[b]
            if tie is None:
                continue
            if why:
                L.append(f"    # {why}")
            L.append(f"    star_constrains_ld: {'true' if tie else 'false'}")
        L.append("")

    if rvs:
        L.append("rvinstrument:")
        for r in rvs:
            L.append(f'  - name: "{r["name"]}"')
            L.append(f'    file: "{r["file"].name}"')
        L.append("")

    L.append(f'parameter_file: "{base}.params.yaml"')
    L.append("")
    L.append(SAMPLER_BLOCK)
    return "\n".join(L)


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _shell_cwd():
    """The directory the user's shell was in, when it is not the cwd.

    ``poetry -C <project> run python ...`` chdir()s into the project before
    the script starts, so a relative path typed at the prompt no longer
    points where the user meant. bash leaves $PWD at the shell's directory,
    which is the best record of the intent; None when it agrees with the
    cwd (the normal case) or is unusable.
    """
    pwd = os.environ.get("PWD")
    if not pwd:
        return None
    pwd = Path(pwd)
    try:
        if pwd.is_dir() and pwd.resolve() != Path.cwd().resolve():
            return pwd
    except OSError:
        pass
    return None


def main(argv=None):
    """CLI entry point. Parses argv (or sys.argv) and runs the conversion."""
    parser = argparse.ArgumentParser(
        prog="exozippy-exofast2exozippy",
        description="Convert an EXOFASTv2 driver .pro file into EXOZIPPy "
        "YAML inputs (config, params, sed) plus copied data "
        "files.",
        epilog="Run from the directory where the EXOZIPPy fit should live, "
        "e.g. cd ~/modeling/gj1214 && exozippy-exofast2exozippy "
        "~/idl/gj1214/fitclass.pro",
    )
    parser.add_argument("profile", help="EXOFASTv2 driver .pro file")
    parser.add_argument(
        "-o", "--outdir", default=".", help="output directory (default: cwd)"
    )
    parser.add_argument(
        "--priorfile",
        default=None,
        help="use this EXOFASTv2 prior file instead of the driver's "
        "priorfile= (e.g. the run's <prefix>priors.final; its section "
        "headers re-point priors written for a different set of data "
        "files)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="base name for the generated YAML files "
        "(default: the .pro file's parent directory "
        "name)",
    )
    args = parser.parse_args(argv)

    pro_path = Path(args.profile).expanduser()
    outdir = Path(args.outdir).expanduser()
    shell_cwd = _shell_cwd()
    if shell_cwd is not None:
        if not pro_path.is_absolute():
            pro_path = shell_cwd / pro_path
        if not outdir.is_absolute():
            outdir = shell_cwd / outdir
        print(
            f"note: the process cwd is {Path.cwd()} but the shell was in "
            f"{shell_cwd} (e.g. `poetry -C ... run`); relative paths are "
            "resolved against the shell's directory"
        )
    if not pro_path.exists():
        sys.exit(f"ERROR: {pro_path} not found")
    base = args.name or pro_path.resolve().parent.name
    priorfile = args.priorfile
    if priorfile is not None:
        priorfile = Path(priorfile).expanduser()
        if shell_cwd is not None and not priorfile.is_absolute():
            priorfile = shell_cwd / priorfile
        if not priorfile.exists():
            sys.exit(f"ERROR: --priorfile {priorfile} not found")
    convert(pro_path, outdir, base, priorfile_override=priorfile)


if __name__ == "__main__":
    main()
