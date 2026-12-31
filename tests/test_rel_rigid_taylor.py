"""A `rel` dataset beside a Taylor orbit that carries its whole pair.

A Taylor orbit moves each of its groups rigidly, so the separation of two
bodies inside ONE of its groups does not see it: the B-C pair of a
hierarchical triple whose outer A-(B+C) orbit is a constant_velocity line.
Such a rel dataset is legal (``Orbit._moves_rigidly``; orbit.md "Taylor
orbits", the refusal list), and its likelihood term does not depend on the
outer orbit's coefficients.  A Taylor orbit that moves only part of the
pair is still refused.
"""

import numpy as np
import pytest

from exozippy.system import System

_SEP_ERR = 0.5  # mas


def _write_rel(path, sep0, pa0, dsep, dpa, n=6):
    """n sep/PA epochs on a slow linear drift (mas, deg)."""
    t = np.linspace(2456000.0, 2460000.0, n)
    frac = (t - t[0]) / (t[-1] - t[0])
    sep = sep0 + dsep * frac
    pa = (pa0 + dpa * frac) % 360.0
    err_pa = np.degrees(_SEP_ERR / sep)
    np.savetxt(
        path, np.column_stack([t, sep, np.full(n, _SEP_ERR), pa, err_pa])
    )


def _triple_config(tmp, outer_primary=("A",), outer_companion=("B", "C")):
    _write_rel(tmp / "bc.rel", 48.0, 320.0, 0.5, -60.0)
    _write_rel(tmp / "abc.rel", 1565.0, 29.3, 2.0, -0.4)
    config = {
        "name": "rigid",
        "star": [
            {"name": "A", "mist": False},
            {"name": "B", "mist": False},
            {"name": "C", "mist": False},
        ],
        "orbit": [
            {"name": "BC", "primary": ["C"], "companion": ["B"]},
            {
                "name": "ABC",
                "type": "constant_velocity",
                "primary": list(outer_primary),
                "companion": list(outer_companion),
            },
        ],
        "astrometryinstrument": [
            {
                "name": "BC",
                "file": str(tmp / "bc.rel"),
                "mode": "rel",
                "orbit": "BC",
                "sep_unit": "mas",
            },
            {
                "name": "ABC",
                "file": str(tmp / "abc.rel"),
                "mode": "rel",
                "orbit": "ABC",
                "sep_unit": "mas",
            },
        ],
    }
    up = {}
    for s, m in (("A", 1.2), ("B", 0.7), ("C", 0.75)):
        up[f"star.{s}.mass"] = {"initval": m, "sigma": 0.05}
        up[f"star.{s}.radius"] = {"initval": m, "sigma": 0.1}
        up[f"star.{s}.teff"] = {"initval": 5000, "sigma": 100}
        up[f"star.{s}.feh"] = {"initval": 0.0, "sigma": 0.1}
        up[f"star.{s}.distance"] = {"initval": 220.0}
    up["orbit.BC.period"] = {"initval": 10000.0}
    return config, up


@pytest.fixture(scope="module")
def triple(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rigid")
    config, up = _triple_config(tmp)
    system = System(config, user_params=up)
    system.prepare()
    model = system.build_model()
    start = system.get_raw_starts(model)[0][0]
    return system, model, start


def test_a_pair_carried_whole_by_a_taylor_orbit_is_legal(triple):
    """
    Given a triple: B on a Keplerian orbit about C, and B+C on a
      constant_velocity line relative to A, each read by its own rel
      dataset,
    When the system is built,
    Then it builds, the outer orbit carries its four rel_* coefficients,
      and the start logp is finite.
    """
    # Arrange
    system, model, start = triple

    # Act
    logp = model.compile_logp()(start)

    # Assert
    assert {"rel_dE", "rel_dN", "rel_vE", "rel_vN"} <= set(
        system.orbit.manifest
    )
    assert np.isfinite(logp)


def test_the_inner_pair_does_not_see_the_outer_line(triple):
    """
    Given the triple at its start,
    When every raw value of the outer orbit's rel_* coefficients is moved,
    Then the B-C dataset's likelihood terms are unchanged to the bit and the
      A-(B+C) dataset's terms change.
    """
    # Arrange
    _system, model, start = triple
    outer = [
        k
        for k in start
        if k.startswith("orbit.") and any(c in k for c in ("rel_d", "rel_v"))
    ]
    assert len(outer) == 4, outer
    moved = dict(start)
    for k in outer:
        moved[k] = np.asarray(start[k]) + 0.3

    # Act
    before = model.point_logps(start)
    after = model.point_logps(moved)

    # Assert
    inner = [k for k in before if "model_BC_" in k]
    outer_terms = [k for k in before if "model_ABC_" in k]
    assert inner and outer_terms, sorted(before)
    for k in inner:
        assert after[k] == before[k], k
    assert any(after[k] != before[k] for k in outer_terms)


def test_a_taylor_orbit_moving_part_of_the_pair_is_refused(tmp_path):
    """
    Given the B-C rel dataset and a constant_velocity orbit whose groups
      split the pair -- C with A on one side, B on the other,
    When the system is prepared,
    Then it raises naming the Taylor orbit: B-C's separation would see it.
    """
    # Arrange
    config, up = _triple_config(
        tmp_path, outer_primary=("A", "C"), outer_companion=("B",)
    )
    config["astrometryinstrument"] = config["astrometryinstrument"][:1]
    config["orbit"][1]["name"] = "AC-B"

    # Act / Assert
    with pytest.raises(NotImplementedError, match="AC-B"):
        System(config, user_params=up).prepare()
