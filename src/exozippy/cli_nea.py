"""Console entry point: exozippy-nea <config.yaml>

Writes a finished fit's results in the NASA Exoplanet Archive's delivery
template for transit and RV planets (``<prefix>_nea.csv``), from the config
it ran with and its saved ``<prefix>_trace.nc``, without re-sampling.  Every
fit with a planet already writes the file at wrap-up; this is for a fit that
predates it, or to rename the objects (``--system-name``).  The writer and
its mapping are ``outputs/nea.py`` and ``outputs/nea_map.yaml``.

Logging goes to the console only: ``setup_logging`` would open
``<prefix>.log`` for writing, and that file is the fit's own log.
"""

import contextlib
from pathlib import Path

import click

from .cli_summary import _console_logging
from .outputs.nea import build_nea_output
from .outputs.summary_plot import load_finished_fit


def write_nea(config_file, output=None, system_name=None):
    """Write ``config_file``'s fit as an NEA delivery file; return its path.

    ``output`` defaults to ``<prefix>_nea.csv``; ``system_name`` to the
    config's ``run: name:``, else the prefix's file name.  Raises if the
    system has no planet.
    """
    config_path = Path(config_file).expanduser().resolve()
    out = None if output is None else Path(output).expanduser().resolve()
    with contextlib.chdir(config_path.parent):
        config, prefix, system, _posterior = load_finished_fit(
            config_path.name, "NEA file is written"
        )
        if system_name is None:
            system_name = (config.get("run") or {}).get("name") or prefix.name
        if out is None:
            out = Path(f"{prefix}_nea.csv").resolve()
        written = build_nea_output(system, out, system_name=system_name)
    if written is None:
        raise click.ClickException(
            f"{config_path.name}: this system has no planet, so there is "
            f"nothing to deliver to the NASA Exoplanet Archive."
        )
    return written


@click.command()
@click.argument("config_file")
@click.option(
    "--output",
    "-o",
    default=None,
    help="Output file (default <prefix>_nea.csv).",
)
@click.option(
    "--system-name",
    default=None,
    help="Name the planet and star names are built from (default: the "
    "config's run: name:, else the prefix).",
)
@click.option(
    "--logger-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING"], case_sensitive=False),
    help="Console logging level.",
)
def main(config_file, output, system_name, logger_level):
    """Write a finished fit's NASA Exoplanet Archive delivery file.

    CONFIG_FILE is the same system YAML passed to `exozippy`; its `prefix:`
    locates the saved trace (<prefix>_trace.nc).
    """
    _console_logging(logger_level)
    out = write_nea(config_file, output=output, system_name=system_name)
    click.echo(f"Wrote {out}")


if __name__ == "__main__":
    main()
