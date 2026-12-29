"""Mann+ empirical mass/radius relations (components/mann)."""

import numpy as np
import pytensor.tensor as pt
import pytest

from exozippy.components.mann import physics
from exozippy.components.mann.mann import Mann


def _call(fn, absks, feh=None):
    """Evaluate a relation on float64 symbolic inputs.

    Deliberately not pt.as_tensor_variable(<python float>): pytensor autocasts
    a bare Python float to the smallest dtype that represents it, so a round
    value silently becomes a float32 constant. These relations are pure
    polynomials and would upcast anyway, but the model always feeds float64
    nodes, so the tests do too (see tests/test_torres.py, where the same
    shortcut cost ~1e-7 through pt.log10).
    """
    ks = pt.dscalar("absks")
    point = {ks: float(absks)}
    if feh is None:
        out = fn(ks, None)
    else:
        f = pt.dscalar("feh")
        point[f] = float(feh)
        out = fn(ks, f)
    return float(out.eval(point))


# Masses are the values produced by the numpy translation of EXOFASTv2's
# massradius_mann.pro that used to live in
# exozippy/evolutionary_model/massradius_mann.py, captured before that
# orphan was removed in favour of the PyTensor implementation here.
#
# The eq-5 radii are hand-computed from Mann+2015 Table 1 with the [Fe/H]
# term applied multiplicatively, (a + b*Mks + c*Mks^2)*(1 + f*[Fe/H]) -- the
# form Table 1's note specifies.  Both codes used to add f*[Fe/H] instead;
# see physics.py for the sign provenance (f = +0.04458) and the review note.
# (absks, feh, expected_mass, expected_radius)
_REFERENCE = [
    (7.5, None, 0.2280342072000418, 0.2565000000000003),
    (7.5, -0.116, 0.22551544332725632, 0.2561062186050001),
    (6.0, 0.0, 0.43662992768383013, 0.4438199999999999),
    (9.0, 0.3, 0.11597242841928908, 0.1471115035799998),
]


@pytest.mark.parametrize("absks,feh,exp_mass,exp_radius", _REFERENCE)
def test_relations_match_the_idl_translation(absks, feh, exp_mass, exp_radius):
    """
    Given an absolute Ks (and optionally [Fe/H]) inside the calibration range,
    When the Mann mass/radius relations are evaluated on PyTensor nodes,
    Then they reproduce the IDL-derived reference values.
    """
    # Act
    mass = _call(physics.calc_mann_mass, absks, feh)
    radius = _call(physics.calc_mann_radius, absks, feh)

    # Assert
    assert mass == pytest.approx(exp_mass, rel=1e-12)
    assert radius == pytest.approx(exp_radius, rel=1e-12)


def test_feh_and_nofeh_forms_differ():
    """
    Given the same absolute Ks,
    When the [Fe/H]-dependent and [Fe/H]-free forms are evaluated,
    Then they give different answers (i.e. the feh switch is actually wired).
    """
    # Act
    m_nofeh = _call(physics.calc_mann_mass, 7.0)
    m_feh = _call(physics.calc_mann_mass, 7.0, 0.3)
    r_nofeh = _call(physics.calc_mann_radius, 7.0)
    r_feh = _call(physics.calc_mann_radius, 7.0, 0.3)

    # Assert
    assert m_nofeh != pytest.approx(m_feh, rel=1e-6)
    assert r_nofeh != pytest.approx(r_feh, rel=1e-6)


@pytest.mark.parametrize("absks", [5.0, 6.5, 9.0])
def test_feh_term_is_multiplicative_and_positive(absks):
    """
    Given Mann+2015 eq 5, whose [Fe/H] term multiplies the Ks polynomial,
    When the relation is evaluated at +/-[Fe/H] against its own solar-value,
    Then the offsets are *fractional* (not absolute) and metal-rich is larger.
    """
    # Arrange
    feh = 0.3

    # Act
    r_solar = _call(physics.calc_mann_radius, absks, 0.0)
    r_rich = _call(physics.calc_mann_radius, absks, feh)
    r_poor = _call(physics.calc_mann_radius, absks, -feh)

    # Assert -- an additive term would make these differences independent of
    # r_solar, so pinning the ratio is what rules the old form out.
    f = physics._R_COEFF_FEH[3]
    assert r_rich / r_solar == pytest.approx(1.0 + f * feh, rel=1e-12)
    assert r_poor / r_solar == pytest.approx(1.0 - f * feh, rel=1e-12)
    assert r_rich > r_solar > r_poor


def test_relations_are_differentiable():
    """
    Given the relations sit inside a NUTS gradient graph,
    When d(mass)/d(absks) and d(radius)/d(absks) are taken,
    Then both are finite and negative (fainter star -> smaller mass/radius).
    """
    # Arrange
    ks = pt.dscalar("absks")
    feh = pt.dscalar("feh")
    point = {ks: 6.5, feh: -0.1}

    # Act
    dm = pt.grad(physics.calc_mann_mass(ks, feh), ks)
    dr = pt.grad(physics.calc_mann_radius(ks, feh), ks)
    dm_val = float(dm.eval(point))
    dr_val = float(dr.eval(point))

    # Assert
    assert np.isfinite(dm_val) and dm_val < 0
    assert np.isfinite(dr_val) and dr_val < 0


def test_published_scatter_floors():
    """
    Given the relations' published fractional scatter,
    When the floors are read,
    Then they match EXOFASTv2's rstaremfloor/mstaremfloor defaults.
    """
    # Assert
    assert physics.MSTAR_FLOOR[False] == 0.020
    assert physics.MSTAR_FLOOR[True] == 0.021
    assert physics.RSTAR_FLOOR[False] == 0.0289
    assert physics.RSTAR_FLOOR[True] == 0.027


# ----------------------------------------------------------------------
# Config parsing / validation
# ----------------------------------------------------------------------


class _FakeStar:
    names = ["A", "B", "C"]
    n_elements = 3


class _FakeSystem:
    star = _FakeStar()


def _mann(cfg):
    comp = Mann(cfg, config_manager=None)
    comp.load_data(_FakeSystem())
    return comp


def test_instances_resolve_stars_and_default_to_synthetic():
    """
    Given mann blocks naming stars by bare name and by star.X path,
    When the component loads,
    Then both resolve to star indices and default to the synthetic pathway.
    """
    # Arrange / Act
    comp = _mann([{"star": "B"}, {"star": "star.C"}])

    # Assert
    assert comp.star_indices == [1, 2]
    assert comp.names == ["B", "C"]  # named after their star
    assert comp.ks_synthetic == [True, True]
    assert comp.ks_err == [0.02, 0.02]  # EXOFASTv2's synthetic floor
    assert comp.constrain == [{"mass", "radius"}, {"mass", "radius"}]
    assert comp.use_feh == [True, True]


def test_observed_pathway_reads_ks_and_err():
    """
    Given a mann block with a numeric ks and a ks_err,
    When the component loads,
    Then it takes the observed pathway with those values.
    """
    # Arrange / Act
    comp = _mann([{"star": "B", "ks": 12.7, "ks_err": 0.03}])

    # Assert
    assert comp.ks_synthetic == [False]
    assert comp.ks_observed == [12.7]
    assert comp.ks_err == [0.03]


def test_floors_default_per_relation_form_and_can_be_overridden():
    """
    Given blocks that do and do not override the scatter floors,
    When the component loads,
    Then defaults follow the feh switch and overrides win.
    """
    # Arrange / Act
    comp = _mann(
        [
            {"star": "B"},
            {"star": "C", "feh": False, "mstar_floor": 0.05},
        ]
    )

    # Assert
    assert comp.mstar_floor == [0.021, 0.05]
    assert comp.rstar_floor == [0.027, 0.0289]


@pytest.mark.parametrize(
    "cfg,match",
    [
        ([{"ks": "synthetic"}], "'star:' key is required"),
        ([{"star": "Z"}], "unknown star"),
        ([{"star": "B", "ks": 12.7}], "'ks_err:' is required"),
        ([{"star": "B", "ks": "sed"}], "must be either the string"),
        (
            [{"star": "B", "constrain": ["mass", "teff"]}],
            "unknown 'constrain:'",
        ),
        ([{"star": "B", "constrain": []}], "is empty"),
        ([{"star": "B"}, {"star": "B"}], "Duplicate names"),
    ],
)
def test_config_errors_are_actionable(cfg, match):
    """
    Given a malformed mann block,
    When the component loads,
    Then it raises a ValueError naming the problem.
    """
    with pytest.raises(ValueError, match=match):
        _mann(cfg)


def test_ks_extinction_ratio_matches_the_tables_law():
    """
    Given the extinction law the SED's BC grids are generated from,
    When A_Ks / A_V is computed at Ks (2.159 um) against V (0.55 um),
    Then it equals the KS_AV_RATIO Mann dereddens with.

    The dereddening exists because the apparent Ks entering the relations is
    EXTINCTED in both pathways -- predict_star_appmag interpolates
    BC(teff, logg, feh, AV), so the av axis folds A_lambda into the synthetic
    magnitude, and an observed Ks is extincted by nature -- while
    Mann+2015/2019 calibrate on true M_Ks of nearby, essentially unreddened
    M dwarfs.  Subtracting only the distance modulus handed the relations
    M_Ks + A_Ks: mass and radius biased LOW by ~5-8% at bulge extinctions
    (A_V ~ 2), several times the relations' own scatter.  Pinning the ratio
    to the TABLES' law (not a literature value) is the point of this test:
    what the BC grid adds is exactly what mann.py removes, and if the law
    ever changes, this fails instead of silently splitting the two.
    """
    from exozippy.components.mann.mann import KS_AV_RATIO
    from exozippy.components.sed.extinction import a_lambda_over_av_table

    ratio = float(a_lambda_over_av_table(2.159))
    assert KS_AV_RATIO == pytest.approx(ratio, abs=5e-5)


def test_dereddening_term_is_wired_into_build_likelihood():
    """The absks fed to the relations subtracts KS_AV_RATIO * av.

    Source-level because Mann's build_likelihood needs a full System; the
    physics (ratio value) is pinned against the law file above, and this
    pins that the subtraction actually happens where the relations read
    their input.
    """
    import inspect

    src = inspect.getsource(Mann.build_likelihood)
    assert "KS_AV_RATIO * star.av.value" in src
    assert "calc_absmag(appks, distance) - a_ks" in src


@pytest.mark.parametrize("av", [None, 2.0])
def test_an_observed_ks_needs_no_sed(av):
    """
    Given `ks: 9.0, ks_err: 0.02` and no sed: block, the documented way to use
      the relations without one, with and without a star.av entry,
    When the model is built,
    Then it builds, and the relations read Ks - 5 log10(d/10) - A_Ks with
      A_Ks = 0 where the fit has no extinction.  It used to raise
      AttributeError: 'Star' object has no attribute 'av'.
    """
    from exozippy.system import System

    config = {
        "star": [{"name": "A", "mist": False}],
        "mann": [{"star": "A", "ks": 9.0, "ks_err": 0.02}],
    }
    params = {
        "star.A.mass": {"initval": 0.4},
        "star.A.radius": {"initval": 0.4},
        "star.A.distance": {"initval": 50.0},
    }
    if av is not None:
        params["star.A.av"] = {"initval": av, "sigma": 0}
    system = System(config, params)
    system.prepare()
    model = system.build_model()

    fn = model.compile_fn(
        model.replace_rvs_by_values([model["mann.absks"]]),
        inputs=model.value_vars,
        on_unused_input="ignore",
        point_fn=True,
    )
    (absks,) = fn(system.get_raw_start(model))
    expected = 9.0 - 5.0 * np.log10(50.0 / 10.0) - 0.09513 * (av or 0.0)
    assert absks == pytest.approx([expected], abs=1e-9)
