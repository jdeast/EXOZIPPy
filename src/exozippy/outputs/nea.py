"""``<prefix>_nea.csv``: a fit's results in the NASA Exoplanet Archive's
delivery template for transit and RV planets.

Ported from EXOFASTv2's ``csv2nea.pro`` + ``nea_map.txt``.  The mapping is
DATA (``nea_map.yaml``, next to this file); this module names no component.
Which objects exist -- each planet and star, the vector element of every
label prefix that belongs to it, and a planet's host -- comes from the
components' ``archive_objects`` hook, so the planet -> orbit pairing is the
planet component's own (``orbit_ndx``), never re-derived here.

Two defects of the IDL original are deliberately NOT reproduced, and
``tests/test_nea_export.py`` pins both:

- ``csv2nea`` matched a results row to a map entry with
  ``where((exofast_name eq parbase[i]) and (parndx eq j))``, AND-ing an array
  over the map with one over the results file -- arrays of different
  lengths, so IDL truncated to the shorter and rows matched essentially at
  random.  Here every cell is read from ONE Parameter at ONE element: the
  element the object declares for that label prefix.
- A conversion-0 map row that was not the one special case it handled kept
  the PREVIOUS row's value and errors.  Here a cell is built from its own
  Parameter or left blank (with a WARNING where the fit has the quantity
  but no usable value); there is no carried state between rows.

The values are the median and the 1-sigma (68.27%) credible interval whatever
the run's ``reporting: credible_interval`` is: the template states that its
uncertainties are 1-sigma, so the summaries are taken at that width here.
"""

import csv
import dataclasses
import io
import logging
from importlib import resources
from pathlib import Path

import astropy.units as u
import numpy as np

from .. import reporting
from ..components.parameter import PosteriorSummary
from ..yamlio import load_yaml, load_yaml_text

logger = logging.getLogger(__name__)

NEA_MAP_FILE = "nea_map.yaml"

#: The archive object kinds, in the order the template lists them.
KINDS = ("planet", "star")

_ENTRY_KEYS = {"column", "parameter", "unit", "label"}

#: Significant figures of the errors; the value is rounded to match, exactly
#: as the results table rounds it (``PosteriorSummary.format``).
SIGFIGS = 2


@dataclasses.dataclass(frozen=True)
class MapEntry:
    column: str
    parameter: str
    unit: u.UnitBase
    label: dict

    @property
    def prefix(self):
        return self.parameter.split(".")[0]


@dataclasses.dataclass
class NeaCell:
    """One NEA column of one object.  ``err1``/``err2`` are blank for a
    value the fit held fixed; a ``text`` cell (st_metratio) has no error
    rows at all."""

    column: str
    value: str
    err1: str = ""
    err2: str = ""
    fixed: bool = False
    text: bool = False


def load_map(path=None):
    """The map, ``{kind: [MapEntry, ...]}``, validated.

    ``path`` defaults to the shipped ``nea_map.yaml``.  An unknown kind, an
    unknown or missing key, an unparseable unit or a column listed twice
    raises, naming the entry.
    """
    if path is None:
        text = resources.files(__package__).joinpath(NEA_MAP_FILE).read_text()
        source = NEA_MAP_FILE
        raw = load_yaml_text(text, source=source)
    else:
        source = str(path)
        raw = load_yaml(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: expected a mapping of object kinds.")
    unknown = sorted(set(raw) - set(KINDS))
    if unknown:
        raise ValueError(
            f"{source}: unknown object kind(s) {unknown}; the kinds are "
            f"{list(KINDS)}."
        )
    out = {}
    for kind in KINDS:
        entries = []
        seen = set()
        for item in raw.get(kind) or []:
            if not isinstance(item, dict):
                raise ValueError(
                    f"{source} [{kind}]: {item!r} is not a mapping."
                )
            missing = {"column", "parameter", "unit"} - set(item)
            extra = set(item) - _ENTRY_KEYS
            if missing or extra:
                raise ValueError(
                    f"{source} [{kind}] {item!r}: missing {sorted(missing)}, "
                    f"unknown {sorted(extra)}; the keys are "
                    f"{sorted(_ENTRY_KEYS)}."
                )
            column = item["column"]
            if column in seen:
                raise ValueError(
                    f"{source} [{kind}]: column {column!r} is listed twice."
                )
            seen.add(column)
            if len(item["parameter"].split(".")) != 2:
                raise ValueError(
                    f"{source} [{kind}] {column}: parameter "
                    f"{item['parameter']!r} must be <prefix>.<name>."
                )
            entries.append(
                MapEntry(
                    column=column,
                    parameter=item["parameter"],
                    unit=u.Unit(item["unit"]),
                    label=dict(item.get("label") or {}),
                )
            )
        out[kind] = entries
    return out


def _element_unit(param, index):
    """Element ``index``'s user unit: ``Parameter.unit`` is one unit for
    every element or one per element."""
    units = param.unit
    n = param._n_elements()
    if len(units) == 1:
        return units[0]
    if len(units) != n:
        raise ValueError(
            f"Parameter '{param.label}': {len(units)} units for {n} elements."
        )
    return units[index]


def _element_summary(param, index):
    """Element ``index``'s PosteriorSummary at the current width, or None
    for a Parameter with no posterior (held fixed)."""
    summary = param.ensure_summary()
    if summary is None:
        return None
    n = param._n_elements()
    if isinstance(summary, list):
        if len(summary) != n:
            raise ValueError(
                f"Parameter '{param.label}': {len(summary)} summaries for "
                f"{n} elements."
            )
        return summary[index]
    if n != 1:
        raise ValueError(
            f"Parameter '{param.label}': one summary for {n} elements."
        )
    return summary


def _fixed_value(param, index):
    """Element ``index``'s fixed value in user units, or None if it has
    none."""
    if param.initval is None:
        return None
    vals = np.atleast_1d(
        np.asarray(param.from_internal(param.initval), dtype=float)
    )
    n = param._n_elements()
    if len(vals) != n:
        raise ValueError(
            f"Parameter '{param.label}': {len(vals)} start values for {n} "
            f"elements."
        )
    return float(vals[index])


def _format_fixed(value):
    # 12 significant figures: the user's number survives, the float noise of
    # a unit conversion does not.
    return f"{value:.12g}"


def nea_cell(param, index, entry):
    """The NEA cell for ``entry`` read from ``param``'s element ``index``.

    Returns a ``NeaCell``, or None (with a WARNING naming the element) when
    the fit has the element but no usable number for it.
    """
    key = param.get_display_label(index)
    n = param._n_elements()
    if not 0 <= index < n:
        raise IndexError(
            f"Parameter '{param.label}' has {n} element(s); the archive "
            f"object asked for element {index} ({entry.column})."
        )
    source_unit = _element_unit(param, index)
    summ = _element_summary(param, index)
    if summ is None:
        value = _fixed_value(param, index)
        if value is None:
            logger.warning(
                "NEA export: Parameter '%s' has neither a posterior nor a "
                "fixed value, so %s is left blank.",
                key,
                entry.column,
            )
            return None
        bounds = np.array([value, value, value])
    else:
        bounds = np.array(
            [
                summ.median - summ.err_minus,
                summ.median,
                summ.median + summ.err_plus,
            ],
            dtype=float,
        )
    try:
        lo, med, hi = source_unit.to(entry.unit, bounds)
    except u.UnitConversionError as exc:
        raise ValueError(
            f"NEA export: Parameter '{key}' is in {source_unit}, which does "
            f"not convert to {entry.column}'s unit {entry.unit} ({exc})."
        ) from exc
    if not np.all(np.isfinite([lo, med, hi])):
        logger.warning(
            "NEA export: Parameter '%s' is not finite in %s (%s, interval "
            "%s to %s), so %s is left blank.",
            key,
            entry.unit,
            med,
            lo,
            hi,
            entry.column,
        )
        return None
    if not lo <= med <= hi:
        # Every conversion the map declares is monotone increasing; one that
        # reversed the interval would swap err1 and err2 silently.
        raise ValueError(
            f"NEA export: converting Parameter '{key}' to {entry.unit} for "
            f"{entry.column} reversed its interval ({lo}, {med}, {hi})."
        )
    if summ is None or (lo == med == hi):
        return NeaCell(entry.column, _format_fixed(med), fixed=True)
    med_s, em_s, ep_s = PosteriorSummary(
        median=float(med), err_minus=float(med - lo), err_plus=float(hi - med)
    ).format(sigfigs=SIGFIGS)
    return NeaCell(entry.column, med_s, err1=ep_s, err2="-" + em_s)


@dataclasses.dataclass
class ArchiveObject:
    kind: str
    name: str
    cells: list
    host: bool = False


def collect(system, nea_map=None):
    """Every archive object of ``system`` with its filled cells.

    Called after ``System.distribute_posterior``.  A map entry whose
    Parameter this fit does not have, does not report (``print_to_table``
    False), or holds INACTIVE on the object's element is left out silently:
    the fit did not measure it.  An object with no element for the entry's
    prefix (a planet on no orbit has no ``orbit`` element) likewise.
    """
    nea_map = load_map() if nea_map is None else nea_map
    lookup = system.get_parameter_lookup()
    declared = []
    for comp in system.active_components.values():
        declared.extend(comp.archive_objects(system))
    hosts = {o["host"] for o in declared if o.get("host") is not None}
    star_names = {o["name"] for o in declared if o["kind"] == "star"}
    unknown_hosts = sorted(hosts - star_names)
    if unknown_hosts:
        raise ValueError(
            f"NEA export: planet host(s) {unknown_hosts} are not among the "
            f"declared stars {sorted(star_names)}."
        )

    objects = []
    with reporting.use_credible_interval(reporting.SIGMA_WIDTHS[1]):
        for obj in declared:
            kind = obj["kind"]
            if kind not in nea_map:
                raise ValueError(
                    f"NEA export: archive object {obj['name']!r} has kind "
                    f"{kind!r}; the kinds are {list(nea_map)}."
                )
            elements = obj["elements"]
            cells = []
            for entry in nea_map[kind]:
                if entry.prefix not in elements:
                    continue
                param = lookup.get(entry.parameter)
                if param is None or not param.print_to_table:
                    continue
                index = int(elements[entry.prefix])
                if not param.element_is_active(index):
                    continue
                cell = nea_cell(param, index, entry)
                if cell is None:
                    continue
                cells.append(cell)
                for col, text in entry.label.items():
                    cells.append(NeaCell(col, text, text=True))
            objects.append(
                ArchiveObject(
                    kind=kind,
                    name=obj["name"],
                    cells=cells,
                    host=kind == "star" and obj["name"] in hosts,
                )
            )
    return objects


PREAMBLE = """\
######### PREAMBLE #########
# NASA Exoplanet Archive template for reporting planet parameters for confirmed or validated planets detected by transit and/or radial velocity
# Template Version 1.0 2025-08-12
# This template was prepared by: EXOZIPPy {version}

# NOTES:
# Values are the posterior median; err1 and err2 are the upper and lower 1-sigma (68.27%) credible-interval offsets.
# A value with no uncertainties was held fixed in the fit.
# Planet and star names are placeholders built from the fit's object names: replace them with the accepted catalog names.

# FILE PREPARATION:
# Format: csv
# # indicates a comment
# * indicates a required row; other rows can be removed or commented out as necessary
# Each file represents one gravitationally-bound system (which can include multiple stars and planets)
# All parameters under a 'st_name' or 'pl_name' row are considered to belong to the named object, until a different name is reached (or the end of the file).
# Users are expected to take note of the units anticipated by this template
# Set host_star to 1 for the star/s that host the planets (two stars can have host_star = 1 for circumbinary planets)

# NAMING CONVENTIONS
# Names for planets provided in this template must adhere to the accepted catalogs in the NASA Exoplanet Archive (see link below)
# Accepted Catalogs: https://exoplanetarchive.ipac.caltech.edu/applications/Inventory/search.html
# Planets requiring new catalog names to be defined (i.e. the first confirmed planet from a new survey) cannot be submitted using this template

# PARAMETER DEFINITIONS
# Uncertainties are assumed to be 1-sigma uncertainties
# No specific planet parameter is required but at least one planet parameter must be specified
# Planet parameters must be published in an accepted and refereed journal to be submitted with this template
# Values, uncertainties, and precisions provided in this file MUST match the values, uncertainties, and precisions published in the accepted paper
# Stellar and planet parameters delivered in this file MUST appear in the accepted paper; do not include additional parameters here which are not in the paper

# GET HELP
# Please submit a helpdesk ticket for assistance with this template: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/Helpdesk/nph-genTicketForm
"""


def object_label(system_name, obj, n_of_kind):
    """The placeholder name written for ``obj``: ``<system> <planet>`` for a
    planet; the system name for the only star, ``<system> <star>`` for one
    of several."""
    if obj.kind == "star" and n_of_kind == 1:
        return system_name
    return f"{system_name} {obj.name}"


def render(objects, system_name, version=None):
    """The file's text for ``objects`` (``collect``'s output)."""
    if version is None:
        from .. import __version__ as version
    buf = io.StringIO()
    buf.write(PREAMBLE.format(version=version))
    writer = csv.writer(buf, lineterminator="\n")
    counts = {k: sum(o.kind == k for o in objects) for k in KINDS}

    def write_cells(obj):
        for cell in obj.cells:
            if cell.fixed:
                buf.write(f"# {cell.column} was held fixed in the fit\n")
            writer.writerow([cell.column, cell.value])
            if cell.text:
                continue
            writer.writerow([cell.column + "err1", cell.err1])
            writer.writerow([cell.column + "err2", cell.err2])

    buf.write("\n######### PLANET PARAMETERS #########\n")
    for obj in (o for o in objects if o.kind == "planet"):
        writer.writerow(
            [
                "pl_defaultname",
                object_label(system_name, obj, counts["planet"]),
            ]
        )
        write_cells(obj)
    buf.write("\n######### STELLAR PARAMETERS #########\n")
    for obj in (o for o in objects if o.kind == "star"):
        writer.writerow(
            ["st_name", object_label(system_name, obj, counts["star"])]
        )
        writer.writerow(["tic_id", ""])
        writer.writerow(["host_star", "1" if obj.host else "0"])
        write_cells(obj)
    return buf.getvalue()


def build_nea_output(system, filename, system_name, nea_map=None):
    """Write ``filename`` for ``system`` and return its Path, or None when
    the system declares no planet (the template is a planet delivery).

    ``system_name`` is the placeholder the object names are built from.
    Called after ``System.distribute_posterior``.
    """
    objects = collect(system, nea_map=nea_map)
    if not any(o.kind == "planet" for o in objects):
        logger.debug("NEA export: no planet in this system; no file written.")
        return None
    path = Path(filename)
    path.write_text(render(objects, system_name))
    logger.info("NEA delivery template written: %s", path)
    return path
