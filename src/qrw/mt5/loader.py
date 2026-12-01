from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray


@dataclass(frozen=True)
class OHLCVSeries:
    timestamps: NDArray[np.datetime64]
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume: NDArray[np.float64]

    def slice(self, start: int, end: int) -> OHLCVSeries:
        return OHLCVSeries(
            timestamps=self.timestamps[start:end],
            open=self.open[start:end],
            high=self.high[start:end],
            low=self.low[start:end],
            close=self.close[start:end],
            volume=self.volume[start:end],
        )

    def __len__(self) -> int:
        return int(self.close.shape[0])


def _detect_delimiter(path: Path) -> str:
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:2048]
    if "\t" in sample.splitlines()[0]:
        return "\t"
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return str(dialect.delimiter)
    except csv.Error:
        return ","


def load_mt5_csv(path: Path) -> OHLCVSeries:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    sep = _detect_delimiter(path)
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    df.columns = [str(c).strip().strip("<>").lower() for c in df.columns]

    if "date" in df.columns and "time" in df.columns:
        ts = pd.to_datetime(
            df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip(),
            errors="raise",
        )
    elif "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="raise")
    elif "datetime" in df.columns:
        ts = pd.to_datetime(df["datetime"], errors="raise")
    elif "date" in df.columns:
        ts = pd.to_datetime(df["date"], errors="raise")
    else:
        raise ValueError(f"No timestamp/date columns found in {list(df.columns)}")

    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise ValueError(f"Missing required OHLC column '{col}'")

    vol_col = next(
        (c for c in ("tickvol", "tick_volume", "vol", "volume") if c in df.columns), None
    )
    df = df.assign(_ts=ts).sort_values("_ts").drop_duplicates(subset=["_ts"]).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError(f"Insufficient bars ({len(df)}) in {path}")

    vol_arr = (
        df[vol_col].to_numpy(dtype=np.float64)
        if vol_col is not None
        else np.zeros(len(df), dtype=np.float64)
    )

    return OHLCVSeries(
        timestamps=df["_ts"].to_numpy(dtype="datetime64[m]"),
        open=df["open"].to_numpy(dtype=np.float64),
        high=df["high"].to_numpy(dtype=np.float64),
        low=df["low"].to_numpy(dtype=np.float64),
        close=df["close"].to_numpy(dtype=np.float64),
        volume=vol_arr,
    )
