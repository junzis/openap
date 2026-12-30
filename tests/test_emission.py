"""Tests for the emission model."""

import pytest

from openap import Emission


def test_fuel_flow_method_2():
    """Fuel flow factor and ratio follow NASA CR-4700, Appendix D, Eq. 1 to 3."""
    # A320 at 450 kt and 35000 ft: theta = 0.75935, delta = 0.23530, M = 0.78068
    ff_sl, ratio = Emission("A320")._fl2sl(ffac=1.0, tas=450, alt=35000)

    # 0.5 * theta**3.8 / delta * exp(0.2 * M**2)
    assert ff_sl == pytest.approx(0.84327, rel=1e-4)
    # theta**3.3 / delta**1.02, without the Mach number
    assert ratio == pytest.approx(1.76361, rel=1e-4)
