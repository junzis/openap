import os

import pytest

import numpy as np
import pandas as pd
from openap import FlightPhase

root = os.path.dirname(os.path.realpath(__file__))
df = pd.read_csv(os.path.join(root, "..", "test", "data", "flight_phase_test.csv"))


def labels(ts, alt, spd, roc):
    fp = FlightPhase()
    fp.set_trajectory(ts, alt, spd, roc)
    return fp.phaselabel()


reference = labels(*(df[c].to_numpy(dtype=float) for c in ("ts", "alt", "spd", "roc")))


def test_lists():
    assert labels(*(df[c].tolist() for c in ("ts", "alt", "spd", "roc"))) == reference


def test_series():
    assert labels(df.ts, df.alt, df.spd, df.roc) == reference


def test_pyarrow_backed():
    pytest.importorskip("pyarrow")
    # integer columns, as pandas 3 reads them with the pyarrow backend
    arrow = df.round().astype("int64").astype("int64[pyarrow]")
    expected = labels(
        *(arrow[c].to_numpy(dtype=float) for c in ("ts", "alt", "spd", "roc"))
    )
    assert labels(arrow.ts, arrow.alt, arrow.spd, arrow.roc) == expected
    assert labels(*(arrow[c].values for c in ("ts", "alt", "spd", "roc"))) == expected


def test_missing_values():
    pytest.importorskip("pyarrow")
    alt = pd.array([0, None, 1000], dtype="int64[pyarrow]")
    fp = FlightPhase()
    fp.set_trajectory([0, 1, 2], alt, [0, 0, 0], [0, 0, 0])
    assert np.isnan(fp.alt[1])
