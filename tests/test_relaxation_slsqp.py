"""The relaxation engine's SLSQP settle on an overdetermined set of checks.

scipy 1.18's C SLSQP does not raise when it is given more equality
constraints than variables: it corrupts its heap and aborts the whole
process ("double free or corruption").  An n-body lens system reached that
with 22 checks on 4 movable values once the V_c/V_e ellipse relations were
added, and took a CI worker down with it.  The Gauss-Newton answer is
already the least-squares one there, so the settle keeps it.
"""

import numpy as np
import scipy.optimize

from exozippy.relaxation import Engine


def test_more_checks_than_values_keeps_gauss_newton_and_never_calls_slsqp(
    monkeypatch,
):
    """
    Given 5 checks on 2 movable values,
    When the SLSQP settle runs,
    Then it returns the Gauss-Newton answer unchanged without calling
      scipy's minimize.
    """

    # Arrange
    def refuse(*args, **kwargs):
        raise AssertionError("SLSQP called with more checks than values")

    monkeypatch.setattr(scipy.optimize, "minimize", refuse)
    a = np.array([1.0, 2.0, 3.0])
    reach = np.array([True, True, False])

    def resid(x):
        return np.array([x[0], x[1], x[0] - x[1], x[0] + x[1], x[2]]), None

    x_gn = a + 0.1
    r_gn = resid(x_gn)[0]

    # Act
    x, r = Engine._settle_slsqp(
        x_gn,
        r_gn,
        a.copy(),
        a,
        np.ones(3),
        reach,
        np.full(3, -10.0),
        np.full(3, 10.0),
        np.ones(5),
        resid,
    )

    # Assert
    assert x is x_gn and r is r_gn


def test_a_square_or_underdetermined_set_still_settles_by_slsqp():
    """
    Given 1 check (x0 + x1 = 1) on 2 movable values,
    When the SLSQP settle runs from a Gauss-Newton answer that misses it,
    Then SLSQP solves it at the minimum-norm move.
    """
    # Arrange
    a = np.array([0.0, 0.0])

    def resid(x):
        return np.array([x[0] + x[1] - 1.0]), None

    x_gn = np.array([5.0, 5.0])

    # Act
    x, r = Engine._settle_slsqp(
        x_gn,
        resid(x_gn)[0],
        a.copy(),
        a,
        np.ones(2),
        np.array([True, True]),
        np.full(2, -10.0),
        np.full(2, 10.0),
        np.ones(1),
        resid,
    )

    # Assert
    np.testing.assert_allclose(x, [0.5, 0.5], atol=1e-6)
    assert abs(r[0]) < 1e-6
