"""
Comprehensive test suite for RAINFALL PPS (VARSHA AI — SIH26080).
Verifies ML correctness, physical constraints, missing-value honesty,
NetCDF/CSV ingestion, multi-agent orchestration, and all FastAPI REST endpoints.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from data_ingestion.ingestion import ingest_csv_bytes, ingest_netcdf_bytes
from geographical_data import PRIORITY_STATES, get_district_catalog
from machine_learning.pipeline import get_training_pipeline


def test_geographical_catalog_authentic_districts():
    catalog = get_district_catalog()
    states = catalog.list_states(priority_only=True)
    assert states == PRIORITY_STATES
    districts = catalog.list_districts(priority_only=True)
    assert len(districts) >= 240
    for d in districts[:10]:
        assert 6.0 <= d.latitude <= 37.0
        assert 68.0 <= d.longitude <= 98.0
    geo = catalog.get_geojson(state="Kerala")
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) >= 14


def test_csv_and_netcdf_ingestion_and_validation():
    # Reject empty CSV
    _, rep_empty, _ = ingest_csv_bytes(b"date,district_name,nwp_rainfall_mm\n", "empty.csv")
    assert rep_empty.valid is False

    # Reject negative rainfall
    bad_csv = b"date,district_name,nwp_rainfall_mm\n2025-07-01,Chennai,-12.5\n"
    _, rep_neg, _ = ingest_csv_bytes(bad_csv, "bad.csv")
    assert rep_neg.valid is False
    assert rep_neg.invalid_rainfall_rows >= 1

    # Valid NetCDF demonstration dataset
    nc_path = Path(__file__).resolve().parent.parent / "datasets" / "simulated_monsoon_sample.nc"
    assert nc_path.exists()
    df_nc, rep_nc, _ = ingest_netcdf_bytes(nc_path.read_bytes(), "simulated_monsoon_sample.nc")
    assert rep_nc.valid is True
    assert rep_nc.is_simulated is True
    assert len(df_nc) == 400


def test_ml_constraints_fallback_and_monotonicity():
    pipe = get_training_pipeline()

    # Missing meteorological variables must trigger rule fallback & report missing vars honestly
    partial = pipe.regime_classifier.predict_one({
        "nwp_rainfall_mm": 45.0,
        "district_name": "Chennai",
        "state_name": "Tamil Nadu",
    })
    assert len(partial.missing_variables) >= 4
    assert "fallback" in partial.classification_source.lower()

    # Insufficient regime sample count must trigger documented fallback
    corr_unc = pipe.correction_engine.predict_one(
        {
            "nwp_rainfall_mm": 30.0,
            "wind_speed_ms": 10.0,
            "wind_dir_deg": 210.0,
            "pressure_hpa": 1007.0,
            "humidity_pct": 78.0,
            "temperature_c": 28.0,
        },
        detected_regime="Uncertain / Mixed Regime",
    )
    assert corr_unc.used_fallback is True
    assert corr_unc.corrected_rainfall_mm >= 0.0

    # Zero / near-zero raw NWP must never go negative
    corr_zero = pipe.correction_engine.predict_one(
        {
            "nwp_rainfall_mm": 0.0,
            "wind_speed_ms": 4.0,
            "wind_dir_deg": 90.0,
            "pressure_hpa": 1012.0,
            "humidity_pct": 55.0,
            "temperature_c": 34.0,
        },
        detected_regime="Break Monsoon",
    )
    assert corr_zero.corrected_rainfall_mm >= 0.0
    assert corr_zero.percentage_correction_pct is None

    # Probability bounds [0, 100] and strict monotonicity P(>64.5) >= P(>115.5) >= P(>204.4)
    sample_df = pd.DataFrame([
        {
            "nwp_rainfall_mm": r,
            "wind_speed_ms": 18.0,
            "wind_dir_deg": 250.0,
            "pressure_hpa": 997.0,
            "humidity_pct": 91.0,
            "temperature_c": 26.0,
            "is_coastal": 1,
            "is_orographic": 0,
            "latitude": 19.8,
            "longitude": 85.8,
        }
        for r in [5.0, 45.0, 95.0, 160.0, 240.0]
    ])
    probs = pipe.probabilistic_engine.predict_batch(
        sample_df,
        sample_df["nwp_rainfall_mm"].values,
        ["Monsoon Low / Depression"] * 5,
    )
    for p in probs:
        assert 0.0 <= p.prob_extremely_heavy_gt_204_4_pct <= p.prob_very_heavy_gt_115_5_pct <= p.prob_heavy_gt_64_5_pct <= 100.0


def test_all_fastapi_endpoints():
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200

        ov = client.get("/api/dashboard/overview")
        assert ov.status_code == 200
        assert ov.json()["monitored_districts"] >= 240

        reg = client.get("/api/weather/regimes")
        assert reg.status_code == 200
        assert len(reg.json()["regimes"]) == 7

        cls_res = client.post("/api/weather/classify", json={
            "district_name": "Wayanad",
            "state_name": "Kerala",
            "nwp_rainfall_mm": 82.0,
            "wind_speed_ms": 17.5,
            "wind_dir_deg": 258.0,
            "pressure_hpa": 1005.0,
            "humidity_pct": 92.0,
            "temperature_c": 23.5,
        })
        assert cls_res.status_code == 200
        assert "detected_regime" in cls_res.json()

        # Negative rainfall validation must return 422
        bad_cls = client.post("/api/weather/classify", json={"nwp_rainfall_mm": -5.0})
        assert bad_cls.status_code == 422

        corr_res = client.post("/api/forecast/correct", json={
            "district_name": "Puri",
            "state_name": "Odisha",
            "nwp_rainfall_mm": 110.0,
            "wind_speed_ms": 22.0,
            "wind_dir_deg": 135.0,
            "pressure_hpa": 995.0,
            "humidity_pct": 94.0,
            "temperature_c": 26.0,
        })
        assert corr_res.status_code == 200
        assert corr_res.json()["correction"]["corrected_rainfall_mm"] >= 0.0

        prob_res = client.post("/api/forecast/probability", json={
            "district_name": "Puri",
            "state_name": "Odisha",
            "nwp_rainfall_mm": 110.0,
            "wind_speed_ms": 22.0,
            "wind_dir_deg": 135.0,
            "pressure_hpa": 995.0,
            "humidity_pct": 94.0,
            "temperature_c": 26.0,
        })
        assert prob_res.status_code == 200
        p = prob_res.json()["probability"]
        assert p["prob_heavy_gt_64_5_pct"] >= p["prob_very_heavy_gt_115_5_pct"] >= p["prob_extremely_heavy_gt_204_4_pct"]

        proc_res = client.post("/api/forecast/process", json={
            "records": [
                {
                    "district_name": "Chennai",
                    "state_name": "Tamil Nadu",
                    "nwp_rainfall_mm": 42.0,
                    "wind_speed_ms": 12.0,
                    "wind_dir_deg": 165.0,
                    "pressure_hpa": 1005.0,
                    "humidity_pct": 85.0,
                    "temperature_c": 28.5,
                }
            ]
        })
        assert proc_res.status_code == 200
        assert len(proc_res.json()["agents"]) == 6

        dists = client.get("/api/districts?state=Tamil%20Nadu")
        assert dists.status_code == 200
        first_id = dists.json()["districts"][0]["district_id"]

        dfc = client.get(f"/api/districts/{first_id}/forecast")
        assert dfc.status_code == 200

        assert client.get("/api/agents/status").status_code == 200
        assert client.get("/api/agents/logs").status_code == 200

        run_res = client.post("/api/agents/run", json={"state_filter": "Kerala"})
        assert run_res.status_code == 200

        # Restore full 248-district batch after state-filtered run
        assert client.post("/api/agents/run", json={}).status_code == 200

        assert client.get("/api/datasets").status_code == 200
        assert client.get("/api/models").status_code == 200

        ver = client.get("/api/verification/report")
        assert ver.status_code == 200
        assert ver.json()["verification_report"]["sample_size"] == 700

        dl = client.get("/api/verification/report/download?format=csv")
        assert dl.status_code == 200

        # Upload CSV test
        csv_bytes = (
            b"date,district_name,state_name,nwp_rainfall_mm,wind_speed_ms,wind_dir_deg,pressure_hpa,humidity_pct,temperature_c\n"
            b"2025-07-15,Chennai,Tamil Nadu,54.2,13.1,160,1004.8,86,28.1\n"
        )
        up = client.post("/api/datasets/upload", files={"file": ("test_upload.csv", csv_bytes, "text/csv")})
        assert up.status_code == 200
        assert up.json()["uploaded"] is True

        assert client.get("/api/settings").status_code == 200
