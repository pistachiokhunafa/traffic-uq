"""Load the processed San Diego dataset and cut it into multi-year experiment splits.

A sample is identified by its forecast origin `i` (the last observed step):
  input  x = flow[i - in_len + 1 : i + 1]      (in_len steps, default 12 = 3 h)
  target y = flow[i + 1 : i + out_len + 1]     (out_len steps, default 12 = 3 h; h = 1..12)
A sample belongs to a period when **all of its target steps** fall inside that period. Inputs may
reach back into the previous period (that data is already observed), except that training inputs
never precede the start of the dataset. Missing values stay NaN; models and metrics mask them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

IN_LEN = 12


def holiday_days(start="2016-12-01", end="2022-01-31") -> set:
    """Days with holiday-like traffic: US federal holidays (observed dates, as in calendar.csv) plus the day
    after Thanksgiving, Christmas Eve and New Year's Eve (added 2026-12-05 for the seasonal inputs)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    fed = USFederalHolidayCalendar().holidays(start=start, end=end)
    days = set(fed.date)
    for y in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        nov = pd.date_range(f"{y}-11-01", f"{y}-11-30")
        thanks = nov[nov.day_of_week == 3][3]                       # 4th Thursday of November
        days |= {(thanks + pd.Timedelta(days=1)).date(), pd.Timestamp(f"{y}-12-24").date(),
                 pd.Timestamp(f"{y}-12-31").date()}
    return days


def holiday_flags(time: pd.DatetimeIndex) -> np.ndarray:
    """(T,) float32, 1 on holiday_days()."""
    days = holiday_days(str(time[0].date()), str(time[-1].date()))
    return np.isin(time.normalize().date, list(days)).astype(np.float32)


OUT_LEN = 12


@dataclass(frozen=True)
class Split:
    """Inclusive date ranges (YYYY-MM-DD) for one experiment."""
    name: str
    train: tuple[str, str]
    val: tuple[str, str]
    calib: tuple[str, str]
    test: tuple[str, str]


# From docs/01_research_and_plan.md §5.3. Test periods are evaluated month by month.
SPLITS: dict[str, Split] = {
    # E1 forward decay: fit on 2017, test every month of 2018-2021
    "E1": Split("E1", ("2017-01-01", "2017-10-31"), ("2017-11-01", "2017-11-30"),
                ("2017-12-01", "2017-12-31"), ("2018-01-01", "2021-12-31")),
    # E2 COVID break: fit on 2019, test 2020-2021
    "E2": Split("E2", ("2019-01-01", "2019-10-31"), ("2019-11-01", "2019-11-30"),
                ("2019-12-01", "2019-12-31"), ("2020-01-01", "2021-12-31")),
    # E4 more history: fit on 2017-2019 (same val/calib/test as E2), compare with E2
    "E4": Split("E4", ("2017-01-01", "2019-10-31"), ("2019-11-01", "2019-11-30"),
                ("2019-12-01", "2019-12-31"), ("2020-01-01", "2021-12-31")),
    # E3 yearly retrain: the same Jan-Oct / Nov / Dec pattern on 2018 and 2020; each model serves the next
    # year (E1 model 2018, R18 2019, E2 model 2020, R20 2021)
    "R18": Split("R18", ("2018-01-01", "2018-10-31"), ("2018-11-01", "2018-11-30"),
                 ("2018-12-01", "2018-12-31"), ("2019-01-01", "2019-12-31")),
    "R20": Split("R20", ("2020-01-01", "2020-10-31"), ("2020-11-01", "2020-11-30"),
                 ("2020-12-01", "2020-12-31"), ("2021-01-01", "2021-12-31")),
}


@dataclass
class SDData:
    flow: np.ndarray          # (T, N) float32, NaN = missing (memory-mapped)
    n_obs: np.ndarray         # (T, N) uint8
    time: pd.DatetimeIndex    # (T,)
    cal: pd.DataFrame         # (T, ...) year, month, day, tod, dow, holiday
    adj: np.ndarray           # (N, N) float32
    meta: pd.DataFrame        # (N, ...)
    panel: np.ndarray         # (N,) bool, stable sensors
    info: dict

    @property
    def n_nodes(self) -> int:
        return self.flow.shape[1]


def load_sd(processed_dir: str | Path, mmap: bool = True) -> SDData:
    d = Path(processed_dir)
    mode = "r" if mmap else None
    return SDData(
        flow=np.load(d / "flow.npy", mmap_mode=mode),
        n_obs=np.load(d / "n_obs.npy", mmap_mode=mode),
        time=pd.DatetimeIndex(np.load(d / "time.npy")),
        cal=pd.read_csv(d / "calendar.csv"),
        adj=np.load(d / "adj.npy"),
        meta=pd.read_csv(d / "meta.csv"),
        panel=np.load(d / "panel.npy"),
        info=json.loads((d / "build_info.json").read_text()),
    )


def period_bounds(time: pd.DatetimeIndex, start: str, end: str) -> tuple[int, int]:
    """[a, b) step indices of the inclusive date range start..end (whole days)."""
    a = int(time.searchsorted(pd.Timestamp(start)))
    b = int(time.searchsorted(pd.Timestamp(end) + pd.Timedelta(days=1)))
    return a, b


def origins(time: pd.DatetimeIndex, start: str, end: str, in_len: int = IN_LEN,
            out_len: int = OUT_LEN, inputs_inside: bool = False) -> np.ndarray:
    """Forecast origins i whose targets i+1..i+out_len all lie in start..end.

    With inputs_inside=True (used for training), inputs i-in_len+1..i must also lie in the period.
    """
    a, b = period_bounds(time, start, end)
    lo = a + in_len - 1 if inputs_inside else max(a - 1, in_len - 1)
    hi = b - out_len - 1          # last origin with i + out_len <= b - 1
    return np.arange(lo, hi + 1, dtype=np.int64)


def split_origins(time: pd.DatetimeIndex, split: Split, in_len: int = IN_LEN,
                  out_len: int = OUT_LEN) -> dict[str, np.ndarray]:
    return {
        "train": origins(time, *split.train, in_len, out_len, inputs_inside=True),
        "val": origins(time, *split.val, in_len, out_len),
        "calib": origins(time, *split.calib, in_len, out_len),
        "test": origins(time, *split.test, in_len, out_len),
    }


def windows(flow: np.ndarray, idx: np.ndarray, in_len: int = IN_LEN,
            out_len: int = OUT_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Gather inputs (B, in_len, N) and targets (B, out_len, N) for origins idx."""
    xi = idx[:, None] + np.arange(-in_len + 1, 1)[None, :]
    yi = idx[:, None] + np.arange(1, out_len + 1)[None, :]
    return np.asarray(flow[xi]), np.asarray(flow[yi])


@dataclass(frozen=True)
class Scaler:
    """Global z-score over observed training values (LargeST convention: one mean/std for all nodes)."""
    mean: float
    std: float

    @classmethod
    def fit(cls, flow: np.ndarray, a: int, b: int, chunk: int = 8192) -> "Scaler":
        s = s2 = n = 0.0
        for k in range(a, b, chunk):
            x = np.asarray(flow[k:min(k + chunk, b)], dtype=np.float64)
            x = x[~np.isnan(x)]
            s += x.sum()
            s2 += (x * x).sum()
            n += x.size
        mean = s / n
        return cls(float(mean), float(np.sqrt(s2 / n - mean * mean)))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean
