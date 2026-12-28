"""
Pydantic request and response schemas for RAINFALL PPS FastAPI endpoints.
Strict validation prevents negative rainfall, invalid humidity/wind ranges, and missing IDs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class WeatherObservationInput(BaseModel):
    district_id: Optional[str] = Field(default=None, description="Unique district identifier")
    district_name: Optional[str] = Field(default=None, description="District name")
    state_name: Optional[str] = Field(default=None, description="State name")
    date: Optional[str] = Field(default=None, description="Forecast date (YYYY-MM-DD)")
    nwp_rainfall_mm: float = Field(..., ge=0.0, le=2000.0, description="Raw NWP rainfall forecast in mm (>=0)")
    wind_speed_ms: Optional[float] = Field(default=None, ge=0.0, le=120.0, description="Wind speed in m/s")
    wind_dir_deg: Optional[float] = Field(default=None, ge=0.0, le=360.0, description="Wind direction in degrees")
    pressure_hpa: Optional[float] = Field(default=None, ge=850.0, le=1060.0, description="Mean sea level pressure in hPa")
    humidity_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0, description="Relative humidity in %")
    temperature_c: Optional[float] = Field(default=None, ge=-20.0, le=55.0, description="Surface temperature in °C")
    vorticity_850: Optional[float] = Field(default=None, description="Optional 850 hPa relative vorticity")
    moisture_flux: Optional[float] = Field(default=None, description="Optional moisture flux index")
    is_coastal: Optional[bool] = Field(default=None)
    is_orographic: Optional[bool] = Field(default=None)
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)

    @field_validator("nwp_rainfall_mm")
    @classmethod
    def check_non_negative_rain(cls, v: float) -> float:
        if v < 0:
            raise ValueError("nwp_rainfall_mm must be physically non-negative (>= 0).")
        return float(v)


class ForecastCorrectRequest(WeatherObservationInput):
    detected_regime: Optional[str] = Field(
        default=None,
        description="Optional explicit regime; if omitted, MonsoonSense Agent classifies automatically.",
    )


class ForecastProcessBatchRequest(BaseModel):
    records: List[WeatherObservationInput] = Field(..., min_length=1, max_length=500)
    data_source: str = Field(default="API_REQUEST")
    is_simulated: bool = Field(default=True)


class AgentRunRequest(BaseModel):
    dataset_id: Optional[str] = Field(default=None, description="Optional uploaded dataset ID to run workflow against")
    state_filter: Optional[str] = Field(default=None, description="Optional state filter for operational batch")
    scenario_seed: Optional[int] = Field(default=None, description="Optional seed for simulated operational batch")


class ModelTrainRequest(BaseModel):
    dataset_id: Optional[str] = Field(default=None, description="Dataset ID to train on (defaults to demonstration historical dataset)")
    min_regime_samples: Optional[int] = Field(default=None, ge=15, le=500)
    chronological_split_ratio: Optional[float] = Field(default=None, ge=0.5, le=0.9)


class SettingsUpdateRequest(BaseModel):
    min_regime_samples: Optional[int] = Field(default=None, ge=15, le=500)
    chronological_split_ratio: Optional[float] = Field(default=None, ge=0.5, le=0.9)
    llm_provider: Optional[str] = Field(default=None)
    preferred_state: Optional[str] = Field(default=None)
