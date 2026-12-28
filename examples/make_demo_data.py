"""Write a small synthetic dataset in the format main.py expects.

This checks that the code runs. The orbital elements are simple periodic
signals, and the anomalies are plain offsets, not the SACM-based injection
used in the manuscript, so scores on this data have no scientific meaning.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 6000


def elements(start, rng):
    """One-minute orbital elements around a 7,066 km sun-synchronous orbit."""
    t = np.arange(ROWS)
    phase = 2 * np.pi * t / 98.5
    return pd.DataFrame({
        "timestamp": pd.date_range(start, periods=ROWS, freq="min").astype(str),
        "Semi_major_axis": 7066 + 8 * np.sin(2 * phase) + rng.normal(0, 0.05, ROWS),
        "Eccentricity": 0.0012 + 0.0006 * np.sin(phase) + rng.normal(0, 5e-6, ROWS),
        "Inclination": 98.13 + 0.004 * np.sin(2 * phase) + rng.normal(0, 5e-5, ROWS),
        "RAAN": (100 + t * 0.9856 / 1440) % 360,
        "Argument_of_perigee": 90 + 40 * np.sin(phase),
        "Mean_anomaly": np.degrees(phase) % 360,
    })


def add_anomalies(df, rng):
    """Shift short segments. 1: along-track (a), 2: in-plane (a, e), 3: out-of-plane (i)."""
    label = np.zeros(ROWS, dtype=int)
    for k, start in enumerate(range(150, ROWS - 200, 300)):
        kind = k % 3 + 1
        rows = slice(start, start + int(rng.integers(5, 11)))
        sign = rng.choice([-1, 1])
        label[rows] = kind
        if kind in (1, 2):
            df.iloc[rows, df.columns.get_loc("Semi_major_axis")] += sign * 14
        if kind == 2:
            df.iloc[rows, df.columns.get_loc("Eccentricity")] += 0.002
        if kind == 3:
            df.iloc[rows, df.columns.get_loc("Inclination")] += sign * 0.05
    df["Anomaly"] = label
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/demo")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    elements("2019-01-01", rng).to_csv(out / "kompsat3a_train_multiclass.csv", index=False)
    add_anomalies(elements("2020-01-01", rng), rng).to_csv(out / "kompsat3a_test_multiclass.csv", index=False)
    print(f"Demo data written to {out}")


if __name__ == "__main__":
    main()
