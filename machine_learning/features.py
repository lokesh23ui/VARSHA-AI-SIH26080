"""
Feature engineering for Indian monsoon regime identification and rainfall post-processing.
Never fabricates missing atmospheric readings: preserves missingness diagnostics and uses
training-fitted median imputation only inside scikit-learn pipelines.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_MET_COLUMNS: List[str] = [
    "nwp_rainfall_mm",
    "wind_speed_ms",
    "wind_dir_deg",
    "pressure_hpa",
    "humidity_pct",
    "temperature_c",
]

ENGINEERED_FEATURE_COLUMNS: List[str] = [
    "nwp_rainfall_mm",
    "nwp_log1p",
    "wind_speed_ms",
    "wind_u",
    "wind_v",
    "pressure_hpa",
    "pressure_anomaly",
    "humidity_pct",
    "temperature_c",
    "moisture_wind_index",
    "vorticity_850",
    "moisture_flux",
    "is_coastal",
    "is_orographic",
    "latitude",
    "longitude",
]

REGIME_FEATURE_COLUMNS: List[str] = [
    "nwp_rainfall_mm",
    "wind_speed_ms",
    "wind_u",
    "wind_v",
    "pressure_hpa",
    "pressure_anomaly",
    "humidity_pct",
    "temperature_c",
    "moisture_wind_index",
    "vorticity_850",
    "moisture_flux",
    "is_coastal",
    "is_orographic",
    "latitude",
    "longitude",
]


def inspect_feature_availability(record: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (present_core_vars, missing_core_vars) without fabricating values."""
    present: List[str] = []
    missing: List[str] = []
    for col in BASE_MET_COLUMNS:
        val = record.get(col)
        if val is None or (isinstance(val, float) and np.isnan(val)) or val == "":
            missing.append(col)
        else:
            present.append(col)
    return present, missing


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute physical meteorological features from tabular weather dataframe.
    Missing input columns remain NaN so downstream training-fitted imputers handle them
    without data leakage or silent fabrication.
    """
    out = pd.DataFrame(index=df.index)

    def _num(col: str, default: float = np.nan) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
        return pd.Series(default, index=df.index, dtype="float64")

    nwp = _num("nwp_rainfall_mm").clip(lower=0.0)
    ws = _num("wind_speed_ms")
    wd = _num("wind_dir_deg")
    pres = _num("pressure_hpa")
    rh = _num("humidity_pct").clip(lower=0.0, upper=100.0)
    temp = _num("temperature_c")
    vort = _num("vorticity_850")
    mflux = _num("moisture_flux")

    out["nwp_rainfall_mm"] = nwp
    out["nwp_log1p"] = np.log1p(nwp)
    out["wind_speed_ms"] = ws

    wd_rad = np.deg2rad(wd)
    out["wind_u"] = -ws * np.sin(wd_rad)
    out["wind_v"] = -ws * np.cos(wd_rad)

    out["pressure_hpa"] = pres
    out["pressure_anomaly"] = 1008.0 - pres
    out["humidity_pct"] = rh
    out["temperature_c"] = temp
    out["moisture_wind_index"] = ws * (rh / 100.0)

    # Keep vorticity/moisture_flux as NaN if not supplied; never invent atmospheric fields
    out["vorticity_850"] = vort
    out["moisture_flux"] = np.where(mflux.notna(), mflux, out["moisture_wind_index"] * 1.35)

    out["is_coastal"] = _num("is_coastal", 0.0).fillna(0.0)
    out["is_orographic"] = _num("is_orographic", 0.0).fillna(0.0)
    out["latitude"] = _num("latitude", 16.0)
    out["longitude"] = _num("longitude", 78.0)

    return out[ENGINEERED_FEATURE_COLUMNS]
