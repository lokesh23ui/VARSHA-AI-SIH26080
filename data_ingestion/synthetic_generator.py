"""
Simulated Demonstration Weather Dataset Generator.

IMPORTANT SCIENTIFIC DISCLOSURE:
Every record produced by this module is synthetic and explicitly marked
`data_source = "SIMULATED_DEMONSTRATION"` and `is_simulated = True`.
It is NEVER represented as historical IMD observations or live NWP forecasts.
It exists solely to provide physically coherent multi-regime variation for
demonstrating and benchmarking regime-aware post-processing (SIH26080).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from geographical_data.district_catalog import DistrictInfo, get_district_catalog

REGIMES = [
    "Active Monsoon",
    "Break Monsoon",
    "Monsoon Low / Depression",
    "Orographic Rainfall",
    "Coastal Rainfall",
    "Western Disturbance",
    "Uncertain / Mixed Regime",
]

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def _simulate_regime_sample(
    rng: np.random.Generator,
    district: DistrictInfo,
    regime: str,
    date_str: str,
) -> Dict[str, object]:
    """Simulate physically plausible atmospheric variables, raw NWP, and observed rainfall for a regime."""
    if regime == "Active Monsoon":
        wind_speed = float(np.clip(rng.normal(15.5, 3.0), 8.0, 24.0))
        wind_dir = float(rng.normal(248.0, 18.0) % 360.0)
        pressure = float(np.clip(rng.normal(1004.5, 2.2), 998.0, 1011.0))
        humidity = float(np.clip(rng.normal(86.0, 5.0), 72.0, 98.0))
        temp = float(np.clip(rng.normal(27.0, 1.8), 22.0, 32.0))
        vorticity = float(rng.normal(1.8, 0.7))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.45)
        nwp_rain = float(np.clip(rng.gamma(shape=2.6, scale=14.5), 4.0, 145.0))
        # Active monsoon: NWP underestimates vigorous convective rainfall when moisture flux is high
        true_bias_factor = 1.24 + 0.012 * max(0.0, humidity - 80.0) + 0.015 * max(0.0, wind_speed - 12.0)
        observed = max(0.0, nwp_rain * true_bias_factor + rng.normal(4.0, 7.5))

    elif regime == "Break Monsoon":
        wind_speed = float(np.clip(rng.normal(5.5, 2.0), 1.5, 11.0))
        wind_dir = float(rng.normal(95.0, 35.0) % 360.0)
        pressure = float(np.clip(rng.normal(1010.2, 1.8), 1006.0, 1016.0))
        humidity = float(np.clip(rng.normal(63.0, 7.0), 42.0, 78.0))
        temp = float(np.clip(rng.normal(32.5, 2.1), 27.0, 38.5))
        vorticity = float(rng.normal(-0.9, 0.6))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 0.75)
        # Break monsoon: NWP produces systematic wet-drizzle overprediction
        nwp_rain = float(np.clip(rng.gamma(shape=1.5, scale=11.0), 0.5, 68.0))
        true_bias_factor = 0.42 - 0.008 * max(0.0, 70.0 - humidity)
        observed = max(0.0, nwp_rain * max(0.15, true_bias_factor) + rng.normal(-2.5, 3.8))

    elif regime == "Monsoon Low / Depression":
        wind_speed = float(np.clip(rng.normal(20.5, 3.8), 12.0, 32.0))
        wind_dir = float(rng.normal(135.0, 45.0) % 360.0)
        pressure = float(np.clip(rng.normal(996.2, 2.6), 988.0, 1002.0))
        humidity = float(np.clip(rng.normal(92.0, 3.5), 82.0, 99.5))
        temp = float(np.clip(rng.normal(26.2, 1.4), 22.0, 30.0))
        vorticity = float(rng.normal(4.6, 1.1))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.95)
        nwp_rain = float(np.clip(rng.gamma(shape=3.4, scale=26.0), 22.0, 220.0))
        # Depression: coarse NWP smooths intense rain core, especially as pressure drops below 1000 hPa
        pressure_anom = max(0.0, 1002.0 - pressure)
        true_bias_factor = 1.32 + 0.045 * pressure_anom + 0.03 * max(0.0, vorticity - 3.0)
        observed = max(0.0, nwp_rain * true_bias_factor + rng.normal(12.0, 15.0))

    elif regime == "Orographic Rainfall":
        wind_speed = float(np.clip(rng.normal(16.8, 3.2), 9.0, 26.0))
        wind_dir = float(rng.normal(258.0, 14.0) % 360.0)
        pressure = float(np.clip(rng.normal(1006.0, 2.0), 1000.0, 1011.0))
        humidity = float(np.clip(rng.normal(90.0, 4.2), 78.0, 99.0))
        temp = float(np.clip(rng.normal(23.8, 1.9), 18.0, 28.0))
        vorticity = float(rng.normal(1.1, 0.7))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.7)
        nwp_rain = float(np.clip(rng.gamma(shape=2.9, scale=21.0), 10.0, 185.0))
        # Orographic uplift under-resolved by coarse NWP grid
        true_bias_factor = 1.45 + 0.022 * max(0.0, wind_speed - 10.0)
        observed = max(0.0, nwp_rain * true_bias_factor + rng.normal(9.0, 11.0))

    elif regime == "Coastal Rainfall":
        wind_speed = float(np.clip(rng.normal(11.8, 2.8), 5.0, 20.0))
        wind_dir = float(rng.normal(175.0, 35.0) % 360.0)
        pressure = float(np.clip(rng.normal(1005.2, 2.1), 1000.0, 1010.5))
        humidity = float(np.clip(rng.normal(84.5, 5.0), 70.0, 96.0))
        temp = float(np.clip(rng.normal(28.4, 1.7), 24.0, 33.0))
        vorticity = float(rng.normal(1.4, 0.8))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.35)
        nwp_rain = float(np.clip(rng.gamma(shape=2.2, scale=15.0), 2.0, 140.0))
        # Coastal convergence: moderate non-linear humidity bias
        true_bias_factor = 1.12 + 0.015 * max(0.0, humidity - 82.0) - 0.01 * max(0.0, temp - 29.0)
        observed = max(0.0, nwp_rain * true_bias_factor + rng.normal(2.5, 8.0))

    elif regime == "Western Disturbance":
        wind_speed = float(np.clip(rng.normal(13.0, 3.0), 6.0, 22.0))
        wind_dir = float(rng.normal(295.0, 22.0) % 360.0)
        pressure = float(np.clip(rng.normal(1011.5, 2.8), 1005.0, 1018.0))
        humidity = float(np.clip(rng.normal(71.0, 7.5), 52.0, 88.0))
        temp = float(np.clip(rng.normal(19.2, 2.6), 12.0, 25.0))
        vorticity = float(rng.normal(2.1, 0.9))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.05)
        nwp_rain = float(np.clip(rng.gamma(shape=1.8, scale=11.0), 1.0, 85.0))
        true_bias_factor = 0.86 + 0.012 * max(0.0, humidity - 70.0)
        observed = max(0.0, nwp_rain * true_bias_factor + rng.normal(1.0, 5.5))

    else:  # Uncertain / Mixed Regime (sparse sample count intentionally triggers documented fallback)
        wind_speed = float(np.clip(rng.normal(9.5, 3.5), 3.0, 18.0))
        wind_dir = float(rng.uniform(0.0, 360.0))
        pressure = float(np.clip(rng.normal(1007.5, 2.5), 1001.0, 1014.0))
        humidity = float(np.clip(rng.normal(76.0, 8.0), 55.0, 92.0))
        temp = float(np.clip(rng.normal(28.0, 2.8), 21.0, 34.0))
        vorticity = float(rng.normal(0.5, 1.2))
        moisture_flux = float(wind_speed * (humidity / 100.0) * 1.1)
        nwp_rain = float(np.clip(rng.gamma(shape=1.9, scale=13.0), 1.0, 95.0))
        observed = max(0.0, nwp_rain * rng.uniform(0.75, 1.25) + rng.normal(0.0, 7.0))

    return {
        "date": date_str,
        "district_id": district.district_id,
        "district_name": district.district_name,
        "state_name": district.state_name,
        "latitude": district.latitude,
        "longitude": district.longitude,
        "is_coastal": int(district.is_coastal),
        "is_orographic": int(district.is_orographic),
        "nwp_rainfall_mm": round(nwp_rain, 2),
        "observed_rainfall_mm": round(observed, 2),
        "wind_speed_ms": round(wind_speed, 2),
        "wind_dir_deg": round(wind_dir, 1),
        "pressure_hpa": round(pressure, 2),
        "humidity_pct": round(humidity, 1),
        "temperature_c": round(temp, 2),
        "vorticity_850": round(vorticity, 3),
        "moisture_flux": round(moisture_flux, 3),
        "regime_label": regime,
        "data_source": "SIMULATED_DEMONSTRATION",
        "is_simulated": True,
    }


def generate_demonstration_dataset(
    n_samples: int = 2800,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a chronologically ordered multi-regime historical training/verification dataset.
    Intentionally keeps 'Uncertain / Mixed Regime' below MIN_REGIME_SAMPLES (45) to verify
    the documented fallback mechanism in RainCorrect Agent.
    """
    rng = np.random.default_rng(seed)
    catalog = get_district_catalog()
    districts = catalog.list_districts(priority_only=True)

    coastal_dists = [d for d in districts if d.is_coastal] or districts
    orographic_dists = [d for d in districts if d.is_orographic] or districts
    interior_dists = [d for d in districts if not d.is_coastal and not d.is_orographic] or districts

    # Regime distribution across 2800 samples (Uncertain kept at ~26 < 45)
    regime_counts = {
        "Active Monsoon": int(n_samples * 0.25),
        "Break Monsoon": int(n_samples * 0.22),
        "Monsoon Low / Depression": int(n_samples * 0.16),
        "Orographic Rainfall": int(n_samples * 0.16),
        "Coastal Rainfall": int(n_samples * 0.15),
        "Western Disturbance": int(n_samples * 0.05),
        "Uncertain / Mixed Regime": max(18, n_samples - (
            int(n_samples * 0.25) + int(n_samples * 0.22) + int(n_samples * 0.16)
            + int(n_samples * 0.16) + int(n_samples * 0.15) + int(n_samples * 0.05)
        )),
    }

    start_date = datetime(2024, 6, 1)
    # Assign synoptic dates chronologically across two monsoon seasons (2024 & 2025)
    total = sum(regime_counts.values())
    rows: List[Dict[str, object]] = []

    regime_pool: List[str] = []
    for reg, cnt in regime_counts.items():
        regime_pool.extend([reg] * cnt)
    rng.shuffle(regime_pool)

    for idx, regime in enumerate(regime_pool):
        # Chronological day progression over 360 days across 2024-06 to 2025-09
        day_offset = int((idx / max(1, total)) * 450)
        date_str = (start_date + timedelta(days=day_offset)).strftime("%Y-%m-%d")

        if regime == "Orographic Rainfall":
            dist = orographic_dists[int(rng.integers(0, len(orographic_dists)))]
        elif regime == "Coastal Rainfall":
            dist = coastal_dists[int(rng.integers(0, len(coastal_dists)))]
        elif regime in ("Break Monsoon", "Western Disturbance"):
            dist = interior_dists[int(rng.integers(0, len(interior_dists)))]
        else:
            dist = districts[int(rng.integers(0, len(districts)))]

        rows.append(_simulate_regime_sample(rng, dist, regime, date_str))

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df


def generate_operational_forecast_batch(
    date_str: Optional[str] = None,
    seed: int = 2026,
) -> pd.DataFrame:
    """
    Generate a spatially coherent simulated operational NWP forecast batch
    across all 257 prioritized districts for dashboard analysis and agent execution.
    Explicitly marked SIMULATED_DEMONSTRATION.
    """
    rng = np.random.default_rng(seed)
    catalog = get_district_catalog()
    districts = catalog.list_districts(priority_only=True)
    target_date = date_str or datetime.utcnow().strftime("%Y-%m-%d")

    rows: List[Dict[str, object]] = []
    for dist in districts:
        # Spatially coherent synoptic scenario across prioritized Indian states
        if dist.state_name == "Odisha" or (dist.state_name == "Andhra Pradesh" and dist.is_coastal) or (dist.state_name == "West Bengal" and dist.is_coastal):
            regime = "Monsoon Low / Depression" if rng.random() < 0.65 else "Coastal Rainfall"
        elif dist.is_orographic and dist.state_name in ("Kerala", "Karnataka", "Maharashtra", "Tamil Nadu"):
            regime = "Orographic Rainfall"
        elif dist.state_name in ("Kerala", "Assam") or (dist.state_name == "Maharashtra" and dist.is_coastal):
            regime = "Active Monsoon" if rng.random() < 0.72 else "Orographic Rainfall"
        elif dist.is_coastal:
            regime = "Coastal Rainfall" if rng.random() < 0.7 else "Active Monsoon"
        elif dist.state_name == "Tamil Nadu" and not dist.is_orographic:
            regime = "Break Monsoon" if rng.random() < 0.65 else "Coastal Rainfall"
        elif dist.state_name == "Telangana":
            regime = "Active Monsoon" if rng.random() < 0.6 else "Break Monsoon"
        else:
            regime = "Active Monsoon" if rng.random() < 0.55 else "Break Monsoon"

        sample = _simulate_regime_sample(rng, dist, regime, target_date)
        # Operational forecast batch does not yet have future observations in live inference
        sample["forecast_batch_type"] = "SIMULATED_OPERATIONAL_NWP"
        rows.append(sample)

    return pd.DataFrame(rows)


def save_demonstration_datasets(output_dir: Path = DATASETS_DIR) -> Tuple[Path, Path, Path]:
    """Persist CSV and NetCDF demonstration datasets into datasets/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hist_df = generate_demonstration_dataset()
    hist_csv = output_dir / "simulated_monsoon_historical.csv"
    hist_df.to_csv(hist_csv, index=False)

    # Also export NetCDF (.nc) demonstration file to prove Xarray/NetCDF4 ingestion
    nc_path = output_dir / "simulated_monsoon_sample.nc"
    sample_df = hist_df.head(400).copy()
    ds = xr.Dataset.from_dataframe(sample_df.set_index(pd.Index(range(len(sample_df)), name="record_id")))
    ds.attrs["title"] = "RAINFALL PPS Simulated Monsoon Demonstration Dataset"
    ds.attrs["data_source"] = "SIMULATED_DEMONSTRATION"
    ds.attrs["disclaimer"] = "Synthetic data for SIH26080 testing; NOT official IMD observations."
    ds.to_netcdf(nc_path)

    op_df = generate_operational_forecast_batch()
    op_csv = output_dir / "simulated_operational_nwp_batch.csv"
    op_df.to_csv(op_csv, index=False)

    return hist_csv, nc_path, op_csv
