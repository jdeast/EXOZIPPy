"""One extinction law and one magnitude constant for every path that
reddens a spectrum (sed/extinction.py, "ONE LAW, ONE CONSTANT").

The BC tables, the column synthesis, the PHOENIX LD tables, the SED figure
and Mann's A_Ks all use TABLE_LAW (CCM89 + O'Donnell 94 with a near-IR
power law at R_V = 3.1, alpha = 1.85); the fitted-R_V mode starts on it.
A product of any other law is recomputed (generator) or refused (reader),
never mixed in.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from exozippy.components.sed import bc_grid
from exozippy.components.sed import extinction as ext

SRC = Path(ext.__file__).resolve().parents[2]


def test_the_tables_law_is_the_fitted_mode_at_its_start():
    """
    Given sed/defaults.yaml,
    When its rv_dust start and its nir_alpha prior center are read,
    Then they are the tables' (R_V, alpha): a fitted-R_V run starts on the
      law the tables were computed with.
    """
    with open(SRC / "components" / "sed" / "defaults.yaml") as fh:
        sed = yaml.safe_load(fh)["sed"]

    assert sed["rv_dust"]["initval"] == ext.TABLE_RV
    assert sed["nir_alpha"]["mu"] == ext.TABLE_NIR_ALPHA


def test_the_tables_law_is_ccm_in_the_optical_and_the_power_law_redward():
    """
    Given the tables' law,
    When it is evaluated blueward and redward of the 0.909 micron join,
    Then it is CCM89 + O'Donnell at R_V = 3.1 blueward and the family's
      alpha = 1.85 power law redward, with Gordon et al. 2021's mid-IR shape
      past 2.2 micron (A_Ks/A_V = 0.0951, where CCM's 1.61
      gives 0.117 and the older extinction_law.ascii 0.125).
    """
    blue = np.array([0.36, 0.44, 0.55, 0.65, 0.8])
    np.testing.assert_allclose(
        ext.a_lambda_over_av_table(blue),
        ext.a_lambda_over_av_ccm(blue, 3.1),
        rtol=1e-12,
    )
    red = np.array([1.235, 1.662, 2.159, 4.6, 22.0])
    np.testing.assert_allclose(
        ext.a_lambda_over_av_table(red),
        ext.a_lambda_over_av_nir(red, 3.1, 1.85),
        rtol=1e-12,
    )
    assert float(ext.a_lambda_over_av_table(2.159)) == pytest.approx(
        0.09513, abs=5e-6
    )


def test_mag_per_tau_is_exact_and_no_rounded_1086_remains():
    """
    Given the package source,
    When it is searched for a division or multiplication by 1.086,
    Then there is none: every magnitude <-> optical depth conversion goes
      through MAG_PER_TAU = 2.5 / ln 10 (review 2.9.26).
    """
    assert ext.MAG_PER_TAU == 2.5 / np.log(10.0)
    pattern = re.compile(r"[/*]\s*1\.086\b")
    hits = [
        f"{p.relative_to(SRC)}:{i}"
        for p in SRC.rglob("*.py")
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


def test_the_bc_reddening_is_the_tables_law_on_the_filter_grid():
    """
    Given one filter's set data,
    When the A_lam/A_V it reddens with is read,
    Then it is the tables' law at the filter grid's wavelengths, in micron.
    """
    from exozippy.models.NextGen.bolometric_correction import _filter_set_data

    d = _filter_set_data(("2MASS/2MASS.Ks",), "detector")
    wave_um = d["filter_wavelengths"][0] * 1e-4
    np.testing.assert_allclose(
        d["a_lambda_over_av"], ext.a_lambda_over_av_table(wave_um), rtol=1e-12
    )


def test_a_column_of_another_law_is_never_reused_by_the_generator():
    """
    Given a column's provenance with the current generator, spectra and
      normalization,
    When its extinction law is missing (every column before the one-law
      change) or different,
    Then the generator does not reuse it (and the synthesis cache, which
      asks the same question, recomputes it).
    """
    from exozippy.models.NextGen import generate_NextGen_BC_Tables as gen
    from exozippy.models.NextGen.bolometric_correction import (
        EXTINCTION,
        NORMALIZATION,
    )

    meta = {
        "generator": gen.GENERATOR,
        "spectra": gen.SPECTRA_TAG,
        "normalization": NORMALIZATION,
        "extinction": EXTINCTION,
    }
    assert gen._reusable(meta)
    assert not gen._reusable(
        {k: v for k, v in meta.items() if k != "extinction"}
    )
    assert not gen._reusable(
        {**meta, "extinction": "models/extinction_law.ascii"}
    )


def test_a_published_table_of_another_law_is_refused(monkeypatch, tmp_path):
    """
    Given a table whose columns carry no extinction law (published before
      the one-law change) or another one,
    When table mode asks for a column,
    Then it raises naming the file and the column, rather than mixing that
      column's A_V axis with columns on the tables' law.
    """
    path = tmp_path / "X.bc.parquet"
    metas = {
        "old": {"filters": {"Ks": {"svo_id": "2MASS/2MASS.Ks"}}},
        "other": {"filters": {"Ks": {"extinction": "something else"}}},
        "this": {"filters": {"Ks": {"extinction": ext.TABLE_LAW}}},
    }
    for kind in ("old", "other"):
        monkeypatch.setattr(
            bc_grid, "read_bc_meta", lambda p, k=kind: metas[k]
        )
        with pytest.raises(ValueError, match=r"X\.bc\.parquet.*Ks"):
            bc_grid.require_table_law(path, ["Ks"])
    monkeypatch.setattr(bc_grid, "read_bc_meta", lambda p: metas["this"])
    bc_grid.require_table_law(path, ["Ks"])


def test_the_phoenix_pipeline_refuses_to_extend_another_laws_product(tmp_path):
    """
    Given a PHOENIX table or intensities intermediate with no extinction law
      recorded (written on the older law),
    When the pipeline would extend, refit or hole-fill from it,
    Then it raises, naming the file, so every node is on one law.
    """
    from exozippy.models.PHOENIX import generate_PHOENIX_LD_Tables as ph

    path = tmp_path / "feh+0.0.intensities.parquet"
    with pytest.raises(ValueError, match="intensities.parquet"):
        ph._require_this_law(path, {"Rv": 3.1})
    ph._require_this_law(path, {"extinction": ph.EXTINCTION})
