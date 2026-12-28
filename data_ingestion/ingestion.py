"""
Modular weather dataset ingestion, validation, missing-value detection, and preprocessing.
Supports CSV and NetCDF (.nc) files via Pandas and Xarray.
"""

from __future__ import annotations

import io
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

CORE_NUMERIC_COLUMNS = [
    "nwp_rainfall_mm",
    "wind_speed_ms",
    "wind_dir_deg",
    "pressure_hpa",
    "humidity_pct",
    "temperature_c",
]

OPTIONAL_MET_COLUMNS = [
    "observed_rainfall_mm",
    "vorticity_850",
    "moisture_flux",
    "regime_label",
]

REQUIRED_FEATURE_COLUMNS = [
    "date",
    "district_id",
    "district_name",
    "state_name",
    *CORE_NUMERIC_COLUMNS,
]

# Common meteorological variable aliases for NetCDF / CSV normalization
COLUMN_ALIASES = {
    "time": "date",
    "timestamp": "date",
    "valid_time": "date",
    "district": "district_name",
    "state": "state_name",
    "tp": "nwp_rainfall_mm",
    "raw_rainfall": "nwp_rainfall_mm",
    "nwp_rain": "nwp_rainfall_mm",
    "rain_nwp": "nwp_rainfall_mm",
    "obs_rainfall": "observed_rainfall_mm",
    "observed_rain": "observed_rainfall_mm",
    "rf": "observed_rainfall_mm",
    "wind_speed": "wind_speed_ms",
    "ws": "wind_speed_ms",
    "wind_dir": "wind_dir_deg",
    "wd": "wind_dir_deg",
    "mslp": "pressure_hpa",
    "pressure": "pressure_hpa",
    "rh": "humidity_pct",
    "humidity": "humidity_pct",
    "temp": "temperature_c",
    "t2m": "temperature_c",
    "regime": "regime_label",
}


@dataclass
class DatasetValidationReport:
    valid: bool
    row_count: int
    column_count: int
    columns: List[str]
    missing_required_columns: List[str]
    missing_values_by_column: Dict[str, int]
    invalid_rainfall_rows: int
    warnings: List[str]
    errors: List[str]
    data_source: str
    is_simulated: bool
    has_observations: bool
    has_regime_labels: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {}
    for col in df.columns:
        low = str(col).strip().lower()
        renamed[col] = COLUMN_ALIASES.get(low, low)
    out = df.rename(columns=renamed).copy()
    return out


def validate_weather_dataframe(
    df: pd.DataFrame,
    default_source: str = "USER_UPLOAD",
) -> DatasetValidationReport:
    errors: List[str] = []
    warnings: List[str] = []

    if df.empty:
        return DatasetValidationReport(
            valid=False,
            row_count=0,
            column_count=len(df.columns),
            columns=list(df.columns),
            missing_required_columns=list(REQUIRED_FEATURE_COLUMNS),
            missing_values_by_column={},
            invalid_rainfall_rows=0,
            warnings=[],
            errors=["Dataset is empty (0 rows)."],
            data_source=default_source,
            is_simulated=False,
            has_observations=False,
            has_regime_labels=False,
        )

    cols = list(df.columns)
    # Require at least nwp_rainfall_mm and either date or district identification
    minimal_required = ["nwp_rainfall_mm"]
    missing_req = [c for c in minimal_required if c not in cols]
    if "district_name" not in cols and "district_id" not in cols:
        missing_req.append("district_name (or district_id)")
    if "date" not in cols:
        warnings.append("Column 'date' missing; chronological split will fall back to row order.")

    for c in CORE_NUMERIC_COLUMNS:
        if c != "nwp_rainfall_mm" and c not in cols:
            warnings.append(
                f"Atmospheric variable '{c}' is absent; missing variables will not be fabricated—rule/ML confidence will reflect reduced feature coverage."
            )

    if missing_req:
        errors.append(f"Missing required columns: {', '.join(missing_req)}")

    missing_counts: Dict[str, int] = {}
    for c in cols:
        cnt = int(df[c].isna().sum())
        if cnt > 0:
            missing_counts[c] = cnt

    invalid_rain = 0
    if "nwp_rainfall_mm" in df.columns:
        rain_num = pd.to_numeric(df["nwp_rainfall_mm"], errors="coerce")
        neg = int((rain_num < 0).sum())
        extreme = int((rain_num > 1500).sum())
        invalid_rain = neg + extreme
        if neg > 0:
            errors.append(f"Found {neg} negative nwp_rainfall_mm values (physically invalid).")
        if extreme > 0:
            warnings.append(f"Found {extreme} extreme nwp_rainfall_mm values (>1500 mm/day).")

    if "observed_rainfall_mm" in df.columns:
        obs_num = pd.to_numeric(df["observed_rainfall_mm"], errors="coerce")
        neg_obs = int((obs_num < 0).sum())
        if neg_obs > 0:
            errors.append(f"Found {neg_obs} negative observed_rainfall_mm values.")
            invalid_rain += neg_obs

    is_sim = False
    data_source = default_source
    if "is_simulated" in df.columns:
        is_sim = bool(df["is_simulated"].fillna(False).astype(bool).any())
    if "data_source" in df.columns and df["data_source"].dropna().shape[0] > 0:
        data_source = str(df["data_source"].dropna().iloc[0])
        if "SIMULATED" in data_source.upper():
            is_sim = True

    has_obs = "observed_rainfall_mm" in df.columns and df["observed_rainfall_mm"].notna().sum() > 0
    has_regimes = "regime_label" in df.columns and df["regime_label"].notna().sum() > 0

    return DatasetValidationReport(
        valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=cols,
        missing_required_columns=missing_req,
        missing_values_by_column=missing_counts,
        invalid_rainfall_rows=invalid_rain,
        warnings=warnings,
        errors=errors,
        data_source=data_source,
        is_simulated=is_sim,
        has_observations=has_obs,
        has_regime_labels=has_regimes,
    )


def preprocess_weather_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean types, sort chronologically, preserve explicit missingness flags, and sanitize physical bounds."""
    clean = normalize_columns(df)

    if "date" in clean.columns:
        clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
        clean = clean.sort_values("date").reset_index(drop=True)
        clean["date"] = clean["date"].dt.strftime("%Y-%m-%d").fillna("1970-01-01")
    else:
        clean["date"] = pd.date_range("2025-06-01", periods=len(clean), freq="D").strftime("%Y-%m-%d")

    numeric_cols = [
        "nwp_rainfall_mm",
        "observed_rainfall_mm",
        "wind_speed_ms",
        "wind_dir_deg",
        "pressure_hpa",
        "humidity_pct",
        "temperature_c",
        "vorticity_850",
        "moisture_flux",
        "latitude",
        "longitude",
    ]
    imputed_summary: Dict[str, int] = {}
    for col in numeric_cols:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    if "nwp_rainfall_mm" in clean.columns:
        clean["nwp_rainfall_mm"] = clean["nwp_rainfall_mm"].clip(lower=0.0)
    if "observed_rainfall_mm" in clean.columns:
        clean["observed_rainfall_mm"] = clean["observed_rainfall_mm"].clip(lower=0.0)
    if "humidity_pct" in clean.columns:
        clean["humidity_pct"] = clean["humidity_pct"].clip(lower=0.0, upper=100.0)
    if "wind_dir_deg" in clean.columns:
        clean["wind_dir_deg"] = clean["wind_dir_deg"] % 360.0

    # Track missing meteorological variables honestly before ML median imputation
    for col in CORE_NUMERIC_COLUMNS:
        if col in clean.columns:
            na_cnt = int(clean[col].isna().sum())
            if na_cnt > 0:
                imputed_summary[col] = na_cnt

    if "data_source" not in clean.columns:
        clean["data_source"] = "USER_UPLOAD"
    if "is_simulated" not in clean.columns:
        clean["is_simulated"] = clean["data_source"].astype(str).str.contains("SIMULATED", case=False, na=False)

    return clean, {"missing_detected": imputed_summary, "rows_processed": int(len(clean))}


def ingest_dataframe(df: pd.DataFrame, source_name: str = "USER_UPLOAD") -> Tuple[pd.DataFrame, DatasetValidationReport, Dict[str, Any]]:
    norm = normalize_columns(df)
    report = validate_weather_dataframe(norm, default_source=source_name)
    if not report.valid:
        return norm, report, {"rows_processed": 0}
    clean, prep_meta = preprocess_weather_dataframe(norm)
    return clean, report, prep_meta


def ingest_csv_bytes(content: bytes, filename: str = "dataset.csv") -> Tuple[pd.DataFrame, DatasetValidationReport, Dict[str, Any]]:
    text_stream = io.BytesIO(content)
    df = pd.read_csv(text_stream)
    return ingest_dataframe(df, source_name=f"CSV_UPLOAD:{filename}")


def ingest_netcdf_bytes(content: bytes, filename: str = "dataset.nc") -> Tuple[pd.DataFrame, DatasetValidationReport, Dict[str, Any]]:
    """Read NetCDF4/HDF5 weather dataset via Xarray and flatten into tabular district-day dataframe."""
    with tempfile.NamedTemporaryFile(suffix=".nc", delete=True) as tmp:
        tmp.write(content)
        tmp.flush()
        ds = xr.open_dataset(tmp.name)
        try:
            df = ds.to_dataframe().reset_index()
        finally:
            ds.close()
    # Convert bytes/string coords if needed
    for col in df.select_dtypes(exclude=["number", "bool", "datetime"]).columns:
        df[col] = df[col].apply(lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v)
    return ingest_dataframe(df, source_name=f"NETCDF_UPLOAD:{filename}")
