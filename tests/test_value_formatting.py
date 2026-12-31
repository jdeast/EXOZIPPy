"""No 'e' notation reaches math mode in the results table."""

import pytest

from exozippy.components.parameter import PosteriorSummary


@pytest.mark.parametrize(
    "summary, expected",
    [
        # A period: its error is written out.
        (
            (2.8997363, 3.2e-7, 3.4e-7),
            "2.8997363^{+0.00000034}_{-0.00000032}",
        ),
        # A bolometric flux in cgs: one power of ten for all three.
        (
            (5.81e-10, 2.1e-11, 2.2e-11),
            r"(5.81^{+0.22}_{-0.21})\times10^{-10}",
        ),
        ((-2.7e-7, 1.1e-8, 1.1e-8), r"(-2.7\pm0.11)\times10^{-7}"),
        # Zero median with tiny errors: still one power of ten.
        ((0.0, 2.1e-11, 2.2e-11), r"(0.0^{+2.2}_{-2.1})\times10^{-11}"),
        # A BJD with a tiny error: median is large, error is written out.
        (
            (2458000.123456, 3.2e-7, 3.4e-7),
            "2458000.123456^{+0.00000034}_{-0.00000032}",
        ),
        # Fixed tiny and large values.
        ((5.8e-10, 0.0, 0.0), r"\equiv 5.8\times10^{-10}"),
        ((3.828e33, 0.0, 0.0), r"\equiv 3.828\times10^{33}"),
        # An ordinary value is what it was.
        ((0.93, 0.021, 0.034), "0.93^{+0.034}_{-0.021}"),
    ],
)
def test_no_e_notation_reaches_math_mode(summary, expected):
    """
    Given a posterior summary with small numbers in it,
    When its LaTeX cell is written,
    Then it holds decimals or powers of ten: '3.2e-07' in math mode is an
      italic e minus 7.
    """
    assert PosteriorSummary(*summary).latex_value() == expected
