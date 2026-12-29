"""Tests for openap.mass."""

import pytest

from openap import mass, prop

KM_PER_NM = 1.852


@pytest.mark.parametrize("typecode", ["A320", "B738", "A388"])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.9])
def test_from_range_takes_nautical_miles(typecode, fraction):
    """A part of the cruise range, which is in km, needs that part of the fuel."""
    ac = prop.aircraft(typecode)
    max_fuel = ac["mfc"] * 0.8025
    payload = (ac["mtow"] - max_fuel - ac["oew"]) * 0.8
    distance = fraction * ac["cruise"]["range"] / KM_PER_NM

    assert mass.from_range(typecode, distance) == pytest.approx(
        ac["oew"] + fraction * max_fuel + payload
    )


def test_from_range_a320():
    """1500 NM are 2778 km, or 0.5556 of 5000 km: 42600 + 10794.5 + 12777.2 kg."""
    assert mass.from_range("A320", 1500) == pytest.approx(66171.7, abs=1)
    assert mass.from_range("A320", 1500, fraction=True) == pytest.approx(
        0.84835, abs=1e-4
    )


def test_from_range_limits():
    """The fuel stays between a fifth and all of the tank capacity."""
    # A fifth of 5000 km is 540 NM, all of it is 2700 NM
    for distance in (0, 539):
        assert mass.from_range("A320", distance) == pytest.approx(59262.9, abs=1)
    for distance in (2701, 5000):
        assert mass.from_range("A320", distance) == pytest.approx(74805.7, abs=1)
    assert mass.from_range("A320", 541) > mass.from_range("A320", 539)
    assert mass.from_range("A320", 2699) < mass.from_range("A320", 2701)
