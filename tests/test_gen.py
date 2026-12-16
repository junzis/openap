"""Tests for openap.gen FlightGenerator."""

import pytest

from openap.gen import FlightGenerator


@pytest.fixture(scope="module")
def fgen():
    return FlightGenerator("A320")


def assert_covers_distance(df, distance, dt):
    """The last recorded point is before the target; the loop stops right after it."""
    speed = df["v"].iloc[0]  # m/s
    assert len(df) > 10
    assert distance - speed * dt - 1.0 <= df["s"].iloc[-1] < distance
    assert abs(df["t"].iloc[-1] - distance / speed) <= dt


def test_cruise_range_cr_is_in_kilometers(fgen):
    # 1000 km at cruise speed should take roughly 4000 seconds, not 60 seconds.
    dt = 60
    df = fgen.cruise(dt=dt, range_cr=1000, alt_cr=35000, mach_cr=0.78)
    assert_covers_distance(df, 1_000_000, dt)


def test_cruise_random_with_explicit_range_cr_is_in_kilometers():
    fgen = FlightGenerator("A320")
    dt = 60
    df = fgen.cruise(dt=dt, random=True, range_cr=1500)
    assert_covers_distance(df, 1_500_000, dt)


def test_cruise_default_range_unchanged(fgen):
    df = fgen.cruise(dt=60, alt_cr=35000, mach_cr=0.78)
    assert_covers_distance(df, fgen.wrap.cruise_range()["default"] * 1000, 60)
