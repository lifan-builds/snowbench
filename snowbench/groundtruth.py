"""SnowBench-GT v0.1: turn raw SNOTEL hourly sensors into QC'd 24/48/72 h snowfall truth.

Inputs are the raw hourly AWDB series (SNWD ultrasonic depth in, WTEQ pillow SWE in,
TOBS air temp degF, PREC accumulated precip in) in station *standard* time.

Window convention: a window "starting on D" covers D 13:00Z -> (D + hours) 13:00Z
(05:00 PST / synoptic 12:00Z-13:00Z morning boundary), aligning directly with
public federal NOAA/NCEP synoptic forecast windows.

The standard has five stages; every stage is a pure function so it can be unit tested.

1. Range gate      physically impossible values -> NaN
2. Despike         Hampel filter (+-3 h, 4 sigma-MAD, 1 in floor) removes ultrasonic echo
                   spikes and single-hour pillow glitches
3. Boundary sample median of >=3 valid readings within +-2 h of each 6-hourly boundary,
                   requiring depth AND SWE (a missing reading is never treated as zero)
4. Mass gate       per 6 h step: new snow = min(depth gain, 26 x SWE gain), and zero if the
                   pillow gained < 0.02 in. Depth gain without mass is wind drift / sensor
                   creep / settling noise, not snowfall.
5. Window flags    implausible implied SLR, depth-without-SWE, SWE-without-depth (rain on
                   snow), melt loss, coverage. Windows with any hard flag are qc_ok=False and
                   must be left unscored (never imputed).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

GT_VERSION = "snowbench-gt-0.1"
SLR_CAP = 26.0
MIN_SWE_STEP_IN = 0.02
STEP_H = 6
RANGES = {"snwd": (0.0, 400.0), "wteq": (0.0, 250.0), "tobs": (-60.0, 120.0)}
HARD_FLAGS = {"missing_boundary", "depth_without_swe", "slr_implausible"}


def load_raw(path: str, tz_hours: float) -> pd.DataFrame:
    """Raw AWDB JSON -> UTC-indexed hourly frame with snwd, wteq, tobs, prec."""
    with open(path) as stream:
        entry = json.load(stream)[0]
    cols = {}
    for el in entry["data"]:
        code = el["stationElement"]["elementCode"].lower()
        rows = el["values"]
        idx = pd.to_datetime([r.get("dateTime") or r["date"] for r in rows])
        s = pd.Series([r.get("value") for r in rows], index=idx, dtype="float64")
        # Station standard time -> UTC. dataTimeZone is the offset in hours (e.g. -8).
        s.index = s.index - pd.Timedelta(hours=tz_hours)
        cols[code] = s[~s.index.duplicated(keep="first")]
    df = pd.DataFrame(cols).sort_index()
    full = pd.date_range(df.index.min().floor("D"), df.index.max().ceil("D"), freq="h")
    return df.reindex(full).rename_axis("utc")


def range_gate(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, (lo, hi) in RANGES.items():
        if col in out:
            out.loc[(out[col] < lo) | (out[col] > hi), col] = np.nan
    return out


def hampel(s: pd.Series, k: int = 3, nsig: float = 4.0, floor: float = 1.0) -> pd.Series:
    """Replace isolated outliers by NaN. Window is 2k+1 hours, centred."""
    w = 2 * k + 1
    med = s.rolling(w, center=True, min_periods=k + 1).median()
    mad = (s - med).abs().rolling(w, center=True, min_periods=k + 1).median()
    thresh = np.maximum(nsig * 1.4826 * mad, floor)
    bad = (s - med).abs() > thresh
    return s.mask(bad)


def clean_hourly(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Stages 1-2. Returns the cleaned frame and a per-hour spike-removal count."""
    g = range_gate(df)
    out = g.copy()
    out["snwd"] = hampel(g["snwd"], floor=1.0)
    out["wteq"] = hampel(g["wteq"], floor=0.3)
    spikes = (g["snwd"].notna() & out["snwd"].isna()).astype(int) + (
        g["wteq"].notna() & out["wteq"].isna()
    ).astype(int)
    return out, spikes


def boundary_samples(df: pd.DataFrame, end: pd.Timestamp, steps: int):
    """Median depth/SWE at end, end-6h, ..., end-6*steps h. None where < 3 valid readings."""
    pts = []
    for k in range(steps + 1):
        t = end - pd.Timedelta(hours=STEP_H * k)
        win = df.loc[t - pd.Timedelta(hours=2) : t + pd.Timedelta(hours=2)]
        d = win["snwd"].dropna()
        w = win["wteq"].dropna()
        if len(d) < 3 or len(w) < 3 or len(win) < 5:
            return None
        pts.append((float(d.median()), float(w.median())))
    return pts


@dataclass
class Window:
    snow_in: float
    swe_gain_in: float
    naive_net_in: float
    flags: list[str]

    @property
    def qc_ok(self) -> bool:
        return not (set(self.flags) & HARD_FLAGS)


def score_window(df: pd.DataFrame, spikes: pd.Series, end: pd.Timestamp, hours: int) -> Window | None:
    """Stages 3-5 for one window ending at `end`. None when boundary data are missing."""
    steps = hours // STEP_H
    pts = boundary_samples(df, end, steps)
    if pts is None:
        return Window(np.nan, np.nan, np.nan, ["missing_boundary"])
    snow = swe = 0.0
    for k in range(steps):
        ds = pts[k][0] - pts[k + 1][0]
        dw = pts[k][1] - pts[k + 1][1]
        if dw >= MIN_SWE_STEP_IN:
            snow += min(max(0.0, ds), SLR_CAP * dw)
        swe += max(0.0, dw)
    net_depth = pts[0][0] - pts[-1][0]
    net_swe = pts[0][1] - pts[-1][1]
    naive = max(0.0, net_depth)
    flags: list[str] = []
    start = end - pd.Timedelta(hours=hours)
    if spikes.loc[start:end].sum() > 0:
        flags.append("spike_removed")
    # Depth rose a lot but the pillow saw almost no mass: drift, creep or pillow bridging.
    gross_depth = sum(max(0.0, pts[k][0] - pts[k + 1][0]) for k in range(steps))
    if gross_depth >= 4.0 * hours / 24 and swe < 0.06 * hours / 24:
        flags.append("depth_without_swe")
    if snow >= 2.0:
        slr = snow / max(swe, 1e-6)
        if slr < 2.0 or slr > 35.0:
            flags.append("slr_implausible")
    if swe >= 0.3 and net_depth <= 0.0:
        flags.append("rain_on_snow")
    if net_depth <= -3.0 and net_swe <= -0.3:
        flags.append("melt_loss")
    temp = df.loc[start:end, "tobs"]
    if temp.notna().sum() >= hours // 2 and temp.mean() > 36.0 and snow > 0:
        flags.append("warm_window")
    return Window(round(snow, 2), round(swe, 2), round(naive, 2), flags)


def build_station_truth(
    df_raw: pd.DataFrame,
    first_day: str,
    last_day: str,
    boundary_hour: int = 13,
) -> pd.DataFrame:
    """All 24/48/72 h windows (one per day) for one station."""
    df, spikes = clean_hourly(df_raw)
    rows = []
    for d in pd.date_range(first_day, last_day, freq="D"):
        for hours in (24, 48, 72):
            end = d + pd.Timedelta(hours=boundary_hour + hours)
            if end > df.index[-1] - pd.Timedelta(hours=3):
                continue
            win = score_window(df, spikes, end, hours)
            start = d + pd.Timedelta(hours=boundary_hour)
            t = df.loc[start:end, "tobs"]
            rows.append(
                dict(
                    window_start=d.strftime("%Y-%m-%d"),
                    hours=hours,
                    snow_in=win.snow_in,
                    swe_gain_in=win.swe_gain_in,
                    naive_net_depth_in=win.naive_net_in,
                    tobs_mean_f=round(float(t.mean()), 1) if t.notna().sum() >= hours // 2 else np.nan,
                    snwd_end_in=float(df["snwd"].loc[end - pd.Timedelta(hours=1) : end].median()),
                    qc_ok=win.qc_ok,
                    qc_flags="|".join(win.flags),
                )
            )
    return pd.DataFrame(rows)
