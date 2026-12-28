"""
RAINFALL PPS — FastAPI Backend Application.
Agentic Regime-Aware Rainfall Forecast Intelligence (SIH26080).
"""

from __future__ import annotations

import io
import json
import os
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agents.orchestrator import get_orchestrator
from data_ingestion.adapters import get_data_source_status
from data_ingestion.ingestion import ingest_csv_bytes, ingest_netcdf_bytes
from data_ingestion.synthetic_generator import (
    DATASETS_DIR,
    generate_operational_forecast_batch,
    save_demonstration_datasets,
)
from database.db import get_db_repository
from geographical_data import PRIORITY_STATES, get_district_catalog
from machine_learning.pipeline import get_training_pipeline
from machine_learning.regime_classifier import WEATHER_REGIMES

from .schemas import (
    AgentRunRequest,
    ForecastCorrectRequest,
    ForecastProcessBatchRequest,
    ModelTrainRequest,
    SettingsUpdateRequest,
    WeatherObservationInput,
)

UPLOAD_DIR = Path("/tmp/rainfall_pps_uploads") if os.getenv("K_SERVICE") else (DATASETS_DIR / "uploads")
FRONTEND_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def _enrich_record_with_catalog(rec: Dict[str, Any]) -> Dict[str, Any]:
    catalog = get_district_catalog()
    d = None
    if rec.get("district_id"):
        d = catalog.get_district(str(rec["district_id"]))
    if d is None and rec.get("district_name"):
        d = catalog.find_by_name(str(rec["district_name"]), rec.get("state_name"))

    out = dict(rec)
    if d is not None:
        out["district_id"] = d.district_id
        out["district_name"] = d.district_name
        out["state_name"] = d.state_name
        if out.get("latitude") is None:
            out["latitude"] = d.latitude
        if out.get("longitude") is None:
            out["longitude"] = d.longitude
        if out.get("is_coastal") is None:
            out["is_coastal"] = int(d.is_coastal)
        if out.get("is_orographic") is None:
            out["is_orographic"] = int(d.is_orographic)
    else:
        out["district_id"] = out.get("district_id") or "custom_location"
        out["district_name"] = out.get("district_name") or "Custom Station"
        out["state_name"] = out.get("state_name") or "India"
        out["is_coastal"] = int(bool(out.get("is_coastal", False)))
        out["is_orographic"] = int(bool(out.get("is_orographic", False)))

    if not out.get("date"):
        out["date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return out


def _register_builtin_datasets() -> None:
    db = get_db_repository()
    existing = {d["id"] for d in db.list_datasets()}
    hist_csv = DATASETS_DIR / "simulated_monsoon_historical.csv"
    nc_file = DATASETS_DIR / "simulated_monsoon_sample.nc"
    op_csv = DATASETS_DIR / "simulated_operational_nwp_batch.csv"

    if not (hist_csv.exists() and nc_file.exists() and op_csv.exists()):
        save_demonstration_datasets()

    if "builtin_simulated_historical" not in existing and hist_csv.exists():
        df_h = pd.read_csv(hist_csv)
        db.register_dataset(
            dataset_id="builtin_simulated_historical",
            name="simulated_monsoon_historical.csv",
            file_path=str(hist_csv),
            file_format="CSV",
            row_count=len(df_h),
            data_source="SIMULATED_DEMONSTRATION",
            is_simulated=True,
            has_observations=True,
            validation_report={
                "valid": True,
                "row_count": len(df_h),
                "columns": list(df_h.columns),
                "warnings": ["Synthetic demonstration dataset explicitly marked SIMULATED."],
                "errors": [],
            },
        )
    if "builtin_simulated_netcdf" not in existing and nc_file.exists():
        db.register_dataset(
            dataset_id="builtin_simulated_netcdf",
            name="simulated_monsoon_sample.nc",
            file_path=str(nc_file),
            file_format="NetCDF",
            row_count=400,
            data_source="SIMULATED_DEMONSTRATION",
            is_simulated=True,
            has_observations=True,
            validation_report={
                "valid": True,
                "row_count": 400,
                "columns": [],
                "warnings": ["Synthetic NetCDF demonstration sample explicitly marked SIMULATED."],
                "errors": [],
            },
        )
    if "builtin_simulated_operational" not in existing and op_csv.exists():
        df_o = pd.read_csv(op_csv)
        db.register_dataset(
            dataset_id="builtin_simulated_operational",
            name="simulated_operational_nwp_batch.csv",
            file_path=str(op_csv),
            file_format="CSV",
            row_count=len(df_o),
            data_source="SIMULATED_DEMONSTRATION",
            is_simulated=True,
            has_observations=True,
            validation_report={
                "valid": True,
                "row_count": len(df_o),
                "columns": list(df_o.columns),
                "warnings": ["Simulated operational NWP batch across 248 priority districts."],
                "errors": [],
            },
        )


_INIT_LOCK = None


def _ensure_initialized_sync() -> None:
    import threading
    global _INIT_LOCK
    if _INIT_LOCK is None:
        _INIT_LOCK = threading.Lock()
    with _INIT_LOCK:
        _register_builtin_datasets()
        get_training_pipeline()
        get_orchestrator()


@asynccontextmanager
async def lifespan(_: FastAPI):
    import threading
    if os.getenv("K_SERVICE"):
        threading.Thread(target=_ensure_initialized_sync, daemon=True).start()
    else:
        _ensure_initialized_sync()
    yield


app = FastAPI(
    title="RAINFALL PPS — VARSHA AI API",
    description=(
        "Agentic Regime-Aware Rainfall Forecast Intelligence (SIH26080 | Ministry of Earth Sciences). "
        "Provides weather regime identification, adaptive regime-specific bias correction, "
        "quantile probabilistic exceedance risk, paired verification, and multi-agent orchestration."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    db = get_db_repository()
    latest = db.get_latest_run()
    return {
        "status": "ok",
        "service": "RAINFALL PPS (VARSHA AI)",
        "problem_statement": "SIH26080",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models_ready": pipeline.regime_classifier.is_trained and pipeline.correction_engine.is_trained,
        "latest_run_id": latest["run_id"] if latest else None,
        "llm_mode": "configured" if db.get_settings().get("llm_enabled") else "deterministic_no_key_mode",
    }


@app.get("/api/dashboard/overview")
def dashboard_overview(state: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    db = get_db_repository()
    orchestrator = get_orchestrator()
    latest = db.get_latest_run() or orchestrator.ensure_initial_run()
    forecasts = db.get_latest_forecasts(state=state)
    pipeline = get_training_pipeline()

    if not forecasts:
        return {
            "monitored_districts": 0,
            "dominant_regime": "Uncertain / Mixed Regime",
            "avg_raw_rainfall_mm": 0.0,
            "avg_corrected_rainfall_mm": 0.0,
            "high_risk_districts": 0,
            "avg_heavy_rain_prob_pct": 0.0,
            "regime_distribution": [],
            "top_risk_districts": [],
            "state_comparison": [],
            "agent_status": latest.get("summary", {}).get("agents", []),
            "recent_logs": db.get_recent_logs(12),
            "data_source": "SIMULATED_DEMONSTRATION",
            "is_simulated": True,
            "latest_run_id": latest.get("run_id"),
            "last_updated": latest.get("completed_at"),
        }

    reg_counts = Counter(f["detected_regime"] for f in forecasts)
    dominant_regime = reg_counts.most_common(1)[0][0]
    avg_raw = sum(f["raw_nwp_rainfall_mm"] for f in forecasts) / len(forecasts)
    avg_corr = sum(f["corrected_rainfall_mm"] for f in forecasts) / len(forecasts)
    high_risk = [f for f in forecasts if f["requires_attention"]]
    avg_p64 = sum(f["prob_heavy_gt_64_5_pct"] for f in forecasts) / len(forecasts)

    by_state: Dict[str, List[Dict[str, Any]]] = {}
    for f in forecasts:
        by_state.setdefault(f["state_name"], []).append(f)

    state_comparison = []
    for st_name, items in sorted(by_state.items()):
        state_comparison.append({
            "state": st_name,
            "districts": len(items),
            "avg_raw_mm": round(sum(i["raw_nwp_rainfall_mm"] for i in items) / len(items), 2),
            "avg_corrected_mm": round(sum(i["corrected_rainfall_mm"] for i in items) / len(items), 2),
            "high_risk_count": sum(1 for i in items if i["requires_attention"]),
        })

    regime_dist = [
        {"regime": reg, "count": cnt, "share_pct": round(cnt * 100.0 / len(forecasts), 1)}
        for reg, cnt in reg_counts.most_common()
    ]

    return {
        "monitored_districts": len(forecasts),
        "priority_states": PRIORITY_STATES,
        "dominant_regime": dominant_regime,
        "avg_raw_rainfall_mm": round(avg_raw, 2),
        "avg_corrected_rainfall_mm": round(avg_corr, 2),
        "high_risk_districts": len(high_risk),
        "avg_heavy_rain_prob_pct": round(avg_p64, 1),
        "regime_distribution": regime_dist,
        "top_risk_districts": forecasts[:12],
        "state_comparison": state_comparison,
        "agent_status": latest.get("summary", {}).get("agents", []),
        "recent_logs": db.get_recent_logs(12),
        "data_source": forecasts[0].get("data_source", "SIMULATED_DEMONSTRATION"),
        "is_simulated": forecasts[0].get("is_simulated", True),
        "latest_run_id": latest.get("run_id"),
        "last_updated": latest.get("completed_at"),
        "verification_headline": (pipeline.last_verification_report or {}).get("summary", {}),
    }


@app.get("/api/weather/regimes")
def get_weather_regimes() -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    db = get_db_repository()
    forecasts = db.get_latest_forecasts()
    reg_counts = Counter(f["detected_regime"] for f in forecasts)

    regime_profiles = []
    for reg in WEATHER_REGIMES:
        items = [f for f in forecasts if f["detected_regime"] == reg]
        corr_meta = pipeline.registry_info.get("correction_engine", {}).get("regimes", {}).get(reg, {})
        regime_profiles.append({
            "regime": reg,
            "current_district_count": reg_counts.get(reg, 0),
            "avg_raw_mm": round(sum(i["raw_nwp_rainfall_mm"] for i in items) / len(items), 2) if items else 0.0,
            "avg_corrected_mm": round(sum(i["corrected_rainfall_mm"] for i in items) / len(items), 2) if items else 0.0,
            "avg_confidence_pct": round(sum(i["regime_confidence_pct"] for i in items) / len(items), 1) if items else 0.0,
            "training_samples": corr_meta.get("sample_count", 0),
            "sufficient_data": corr_meta.get("sufficient_data", False),
            "correction_model": corr_meta.get("model_name", "GlobalGradientBoostingFallback"),
            "uses_fallback": corr_meta.get("used_fallback", True),
            "reason": corr_meta.get("reason", "Routed to fallback until sufficient labeled observations exist."),
        })

    return {
        "regimes": regime_profiles,
        "classifier_metrics": pipeline.registry_info.get("regime_classifier", {}),
        "data_source": pipeline.registry_info.get("data_source", "SIMULATED_DEMONSTRATION"),
        "is_simulated": pipeline.registry_info.get("is_simulated", True),
    }


@app.post("/api/weather/classify")
def classify_weather_regime(payload: WeatherObservationInput) -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    rec = _enrich_record_with_catalog(payload.model_dump())
    pred = pipeline.regime_classifier.predict_one(rec)
    return {
        "district_id": rec["district_id"],
        "district_name": rec["district_name"],
        "state_name": rec["state_name"],
        **pred.to_dict(),
    }


@app.post("/api/forecast/correct")
def correct_single_forecast(payload: ForecastCorrectRequest) -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    rec = _enrich_record_with_catalog(payload.model_dump())
    if payload.detected_regime:
        regime = payload.detected_regime
        regime_info = {
            "detected_regime": regime,
            "confidence_pct": 100.0,
            "classification_source": "user_specified",
            "missing_variables": [],
        }
    else:
        rpred = pipeline.regime_classifier.predict_one(rec)
        regime = rpred.detected_regime
        regime_info = rpred.to_dict()

    corr = pipeline.correction_engine.predict_one(rec, regime)
    return {
        "district_id": rec["district_id"],
        "district_name": rec["district_name"],
        "state_name": rec["state_name"],
        "regime_classification": regime_info,
        "correction": corr.to_dict(),
    }


@app.post("/api/forecast/probability")
def calculate_forecast_probability(payload: ForecastCorrectRequest) -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    rec = _enrich_record_with_catalog(payload.model_dump())
    regime = payload.detected_regime or pipeline.regime_classifier.predict_one(rec).detected_regime
    corr = pipeline.correction_engine.predict_one(rec, regime)
    df_one = pd.DataFrame([rec])
    prob = pipeline.probabilistic_engine.predict_batch(
        df_one,
        np.array([corr.corrected_rainfall_mm]),
        [regime],
    )[0]
    return {
        "district_id": rec["district_id"],
        "district_name": rec["district_name"],
        "state_name": rec["state_name"],
        "detected_regime": regime,
        "corrected_rainfall_mm": corr.corrected_rainfall_mm,
        "probability": prob.to_dict(),
        "calibration": pipeline.probabilistic_engine.calibration_metrics,
    }


@app.post("/api/forecast/process")
def process_forecast_batch(payload: ForecastProcessBatchRequest) -> Dict[str, Any]:
    orchestrator = get_orchestrator()
    enriched = [_enrich_record_with_catalog(r.model_dump()) for r in payload.records]
    df = pd.DataFrame(enriched)
    df["data_source"] = payload.data_source
    df["is_simulated"] = payload.is_simulated
    return orchestrator.run_workflow(
        df=df,
        trigger_source="api_forecast_process",
        data_source=payload.data_source,
        is_simulated=payload.is_simulated,
    )


@app.get("/api/districts")
def list_districts(
    state: Optional[str] = Query(default=None),
    priority_only: bool = Query(default=True),
) -> Dict[str, Any]:
    catalog = get_district_catalog()
    db = get_db_repository()
    latest_forecasts = {f["district_id"]: f for f in db.get_latest_forecasts(state=state)}

    items = []
    for d in catalog.list_districts(state=state, priority_only=priority_only):
        fc = latest_forecasts.get(d.district_id)
        entry = d.to_dict()
        if fc:
            entry["latest_forecast"] = fc
        items.append(entry)

    return {
        "count": len(items),
        "states": catalog.list_states(priority_only=priority_only),
        "districts": items,
    }


@app.get("/api/districts/{district_id}/forecast")
def get_district_forecast(district_id: str) -> Dict[str, Any]:
    catalog = get_district_catalog()
    dist = catalog.get_district(district_id)
    if not dist:
        raise HTTPException(status_code=404, detail=f"District '{district_id}' not found in geographical catalog.")

    db = get_db_repository()
    fc = db.get_district_latest_forecast(district_id)
    if not fc:
        # Run live single-district inference using simulated operational input if not in latest batch
        orchestrator = get_orchestrator()
        orchestrator.ensure_initial_run()
        fc = db.get_district_latest_forecast(district_id)

    if not fc:
        raise HTTPException(status_code=404, detail=f"No forecast available for district '{district_id}'.")

    return {
        "district": dist.to_dict(),
        "forecast": fc,
    }


@app.get("/api/geographical/geojson")
def get_india_geojson(
    state: Optional[str] = Query(default=None),
    priority_only: bool = Query(default=True),
) -> Dict[str, Any]:
    catalog = get_district_catalog()
    return catalog.get_geojson(state=state, priority_only=priority_only)


@app.get("/api/agents/status")
def get_agents_status() -> Dict[str, Any]:
    db = get_db_repository()
    orchestrator = get_orchestrator()
    latest = db.get_latest_run() or orchestrator.ensure_initial_run()
    return {
        "run_id": latest["run_id"],
        "workflow_status": latest["status"],
        "started_at": latest["started_at"],
        "completed_at": latest["completed_at"],
        "duration_ms": latest["duration_ms"],
        "dominant_regime": latest["dominant_regime"],
        "district_count": latest["district_count"],
        "agents": latest.get("summary", {}).get("agents", []),
        "agent_messages": latest.get("summary", {}).get("agent_messages", []),
    }


@app.get("/api/agents/logs")
def get_agent_logs(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    db = get_db_repository()
    return {"logs": db.get_recent_logs(limit=limit)}


@app.post("/api/agents/run")
def trigger_agent_workflow(payload: AgentRunRequest = AgentRunRequest()) -> Dict[str, Any]:
    orchestrator = get_orchestrator()
    db = get_db_repository()

    if payload.dataset_id:
        ds_meta = db.get_dataset(payload.dataset_id)
        if not ds_meta:
            raise HTTPException(status_code=404, detail=f"Dataset '{payload.dataset_id}' not found.")
        fpath = Path(ds_meta["file_path"])
        if not fpath.exists():
            raise HTTPException(status_code=404, detail="Dataset file missing on disk.")
        if ds_meta["file_format"].lower() == "netcdf":
            with fpath.open("rb") as f:
                df, val, _ = ingest_netcdf_bytes(f.read(), filename=fpath.name)
        else:
            df = pd.read_csv(fpath)
        data_source = ds_meta["data_source"]
        is_simulated = ds_meta["is_simulated"]
        trigger = f"dataset:{ds_meta['name']}"
    else:
        seed = payload.scenario_seed if payload.scenario_seed is not None else int(datetime.now().timestamp()) % 10000
        df = generate_operational_forecast_batch(seed=seed)
        if payload.state_filter and payload.state_filter.lower() != "all":
            df = df[df["state_name"].str.lower() == payload.state_filter.strip().lower()].reset_index(drop=True)
            if df.empty:
                raise HTTPException(status_code=400, detail=f"No districts matched state filter '{payload.state_filter}'.")
        data_source = "SIMULATED_DEMONSTRATION"
        is_simulated = True
        trigger = "manual_operational_analysis"

    return orchestrator.run_workflow(
        df=df,
        trigger_source=trigger,
        data_source=data_source,
        is_simulated=is_simulated,
    )


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")
    ext = Path(file.filename).suffix.lower()
    if ext not in (".csv", ".nc"):
        raise HTTPException(status_code=400, detail="Only .csv and .nc (NetCDF) datasets are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if ext == ".csv":
            df, report, prep_meta = ingest_csv_bytes(content, filename=file.filename)
            fmt = "CSV"
        else:
            df, report, prep_meta = ingest_netcdf_bytes(content, filename=file.filename)
            fmt = "NetCDF"
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse {ext} file: {exc}") from exc

    if not report.valid:
        return JSONResponse(
            status_code=422,
            content={
                "uploaded": False,
                "message": "Dataset validation failed.",
                "validation": report.to_dict(),
            },
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    saved_path = UPLOAD_DIR / f"{dataset_id}_{Path(file.filename).name}"
    saved_path.write_bytes(content)

    db = get_db_repository()
    db.register_dataset(
        dataset_id=dataset_id,
        name=file.filename,
        file_path=str(saved_path),
        file_format=fmt,
        row_count=report.row_count,
        data_source=report.data_source,
        is_simulated=report.is_simulated,
        has_observations=report.has_observations,
        validation_report=report.to_dict(),
    )

    return {
        "uploaded": True,
        "dataset_id": dataset_id,
        "name": file.filename,
        "format": fmt,
        "validation": report.to_dict(),
        "preprocessing": prep_meta,
    }


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    db = get_db_repository()
    return {
        "datasets": db.list_datasets(),
        "adapters": get_data_source_status(),
    }


@app.get("/api/data-sources")
def data_sources() -> Dict[str, Any]:
    return {"sources": get_data_source_status()}


@app.post("/api/models/train")
def train_models(payload: ModelTrainRequest = ModelTrainRequest()) -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    db = get_db_repository()

    if payload.min_regime_samples is not None:
        pipeline.min_regime_samples = payload.min_regime_samples
        pipeline.correction_engine.min_regime_samples = payload.min_regime_samples
    if payload.chronological_split_ratio is not None:
        pipeline.split_ratio = payload.chronological_split_ratio

    dataset_name = "simulated_monsoon_historical.csv"
    data_source = "SIMULATED_DEMONSTRATION"
    is_simulated = True

    if payload.dataset_id:
        ds_meta = db.get_dataset(payload.dataset_id)
        if not ds_meta:
            raise HTTPException(status_code=404, detail=f"Dataset '{payload.dataset_id}' not found.")
        fpath = Path(ds_meta["file_path"])
        if ds_meta["file_format"].lower() == "netcdf":
            df, val, _ = ingest_netcdf_bytes(fpath.read_bytes(), filename=fpath.name)
            if not val.valid:
                raise HTTPException(status_code=422, detail="; ".join(val.errors))
        else:
            df = pd.read_csv(fpath)
        dataset_name = ds_meta["name"]
        data_source = ds_meta["data_source"]
        is_simulated = ds_meta["is_simulated"]
    else:
        hist_csv = DATASETS_DIR / "simulated_monsoon_historical.csv"
        df = pd.read_csv(hist_csv)

    try:
        result = pipeline.train_and_evaluate(
            df=df,
            dataset_name=dataset_name,
            data_source=data_source,
            is_simulated=is_simulated,
            save_artifacts=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "trained",
        **result,
    }


@app.get("/api/models")
def get_models_metadata() -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    return {
        "registry": pipeline.registry_info,
        "probabilistic_calibration": pipeline.probabilistic_engine.calibration_metrics,
    }


@app.get("/api/verification/report")
def get_verification_report() -> Dict[str, Any]:
    pipeline = get_training_pipeline()
    if not pipeline.last_verification_report:
        raise HTTPException(status_code=404, detail="No verification report generated yet.")
    return {
        "verification_report": pipeline.last_verification_report,
        "probabilistic_calibration": pipeline.probabilistic_engine.calibration_metrics,
    }


@app.get("/api/verification/report/download")
def download_verification_report(format: str = Query(default="json")) -> StreamingResponse:
    pipeline = get_training_pipeline()
    rep = pipeline.last_verification_report
    if not rep:
        raise HTTPException(status_code=404, detail="No verification report available.")

    if format.lower() == "csv":
        rows = []
        for model_name, metrics in rep.get("continuous_metrics", {}).items():
            rows.append({"section": "continuous", "model": model_name, **metrics})
        csv_text = pd.DataFrame(rows).to_csv(index=False)
        return StreamingResponse(
            io.StringIO(csv_text),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=varsha_verification_report.csv"},
        )

    payload = json.dumps(
        {
            "verification_report": rep,
            "probabilistic_calibration": pipeline.probabilistic_engine.calibration_metrics,
        },
        indent=2,
    )
    return StreamingResponse(
        io.StringIO(payload),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=varsha_verification_report.json"},
    )


@app.get("/api/settings")
def get_system_settings() -> Dict[str, Any]:
    db = get_db_repository()
    return {"settings": db.get_settings(), "data_sources": get_data_source_status()}


@app.put("/api/settings")
def update_system_settings(payload: SettingsUpdateRequest) -> Dict[str, Any]:
    db = get_db_repository()
    pipeline = get_training_pipeline()
    updates = {k: v for k, v in payload.model_dump().items() if v is not None}
    if "min_regime_samples" in updates:
        pipeline.min_regime_samples = updates["min_regime_samples"]
        pipeline.correction_engine.min_regime_samples = updates["min_regime_samples"]
    if "chronological_split_ratio" in updates:
        pipeline.split_ratio = updates["chronological_split_ratio"]
    settings = db.update_settings(updates)
    return {"settings": settings}


if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path in ("docs", "redoc", "openapi.json"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST_DIR / "index.html"))

