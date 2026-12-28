"""
MASTER AGENT: VarshaOrchestrator.

Coordinates input validation and sequential execution of all 5 specialized agents:
1. MonsoonSense Agent
2. RainCorrect Agent
3. RainRisk Agent
4. VerifyAI Agent
5. DistrictGuard Agent

Maintains shared WorkflowState, captures execution logs/timings/errors,
and persists all outputs to SQLite via DatabaseRepository.
"""

from __future__ import annotations

import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from data_ingestion.ingestion import preprocess_weather_dataframe, validate_weather_dataframe
from data_ingestion.synthetic_generator import DATASETS_DIR, generate_operational_forecast_batch
from database.db import DatabaseRepository, get_db_repository
from machine_learning.pipeline import TrainingPipeline, get_training_pipeline

from .base import AgentExecutionRecord, WorkflowState
from .district_guard import DistrictGuardAgent
from .monsoon_sense import MonsoonSenseAgent
from .rain_correct import RainCorrectAgent
from .rain_risk import RainRiskAgent
from .verify_ai import VerifyAIAgent


class VarshaOrchestrator:
    """Master orchestrator managing multi-agent state, execution logs, and DB persistence."""

    name = "Varsha Orchestrator"
    role = "Master Multi-Agent Coordinator"
    responsibility = (
        "Validates forecast batches, coordinates MonsoonSense, RainCorrect, RainRisk, "
        "VerifyAI, and DistrictGuard via shared WorkflowState, and publishes verified outputs."
    )

    def __init__(
        self,
        pipeline: Optional[TrainingPipeline] = None,
        db: Optional[DatabaseRepository] = None,
    ) -> None:
        self.pipeline = pipeline or get_training_pipeline()
        self.db = db or get_db_repository()

        self.monsoon_sense = MonsoonSenseAgent(self.pipeline)
        self.rain_correct = RainCorrectAgent(self.pipeline)
        self.rain_risk = RainRiskAgent(self.pipeline)
        self.verify_ai = VerifyAIAgent(self.pipeline)
        self.district_guard = DistrictGuardAgent()

    def run_workflow(
        self,
        df: pd.DataFrame,
        trigger_source: str = "manual_api",
        data_source: str = "SIMULATED_DEMONSTRATION",
        is_simulated: bool = True,
    ) -> Dict[str, Any]:
        run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        started_at = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        # Step 1-2: Validate & preprocess input
        val_report = validate_weather_dataframe(df, default_source=data_source)
        if not val_report.valid:
            raise ValueError(f"Forecast batch failed validation: {'; '.join(val_report.errors)}")

        clean_df, prep_meta = preprocess_weather_dataframe(df)

        state = WorkflowState(
            run_id=run_id,
            trigger_source=trigger_source,
            started_at=started_at,
            input_df=clean_df,
            data_source=val_report.data_source or data_source,
            is_simulated=val_report.is_simulated or is_simulated,
            validation_passed=True,
            validation_notes=val_report.warnings,
        )

        # Step 3-7: Run all 5 agents sequentially with shared WorkflowState
        r1 = self.monsoon_sense.run(state)
        if r1.status == "failed":
            raise RuntimeError(f"Workflow aborted at MonsoonSense: {r1.error_message}")

        r2 = self.rain_correct.run(state)
        if r2.status == "failed":
            raise RuntimeError(f"Workflow aborted at RainCorrect: {r2.error_message}")

        r3 = self.rain_risk.run(state)
        if r3.status == "failed":
            raise RuntimeError(f"Workflow aborted at RainRisk: {r3.error_message}")

        r4 = self.verify_ai.run(state)
        r5 = self.district_guard.run(state)

        completed_at = datetime.now(timezone.utc).isoformat()
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        reg_counts = Counter(x["detected_regime"] for x in state.district_intelligence)
        dominant_regime = reg_counts.most_common(1)[0][0] if reg_counts else "Uncertain / Mixed Regime"
        high_risk_count = sum(1 for x in state.district_intelligence if x["requires_attention"])

        # Add Master Orchestrator record
        orch_rec = AgentExecutionRecord(
            agent_name=self.name,
            role=self.role,
            responsibility=self.responsibility,
            status="completed" if not state.errors else "completed_with_warnings",
            last_execution=completed_at,
            duration_ms=total_ms,
            retries=sum(r.retries for r in state.agent_records),
            input_summary=f"Trigger: {trigger_source} | {len(clean_df)} records | {prep_meta['rows_processed']} preprocessed",
            output_summary=(
                f"Published {len(state.district_intelligence)} district forecasts | Dominant: {dominant_regime} | "
                f"High-risk attention: {high_risk_count}"
            ),
            error_message="; ".join(state.errors) if state.errors else None,
        )
        all_records = [orch_rec, *state.agent_records]

        summary = {
            "run_id": run_id,
            "trigger_source": trigger_source,
            "data_source": state.data_source,
            "is_simulated": state.is_simulated,
            "district_count": len(state.district_intelligence),
            "dominant_regime": dominant_regime,
            "regime_distribution": dict(reg_counts),
            "high_risk_count": high_risk_count,
            "validation_warnings": val_report.warnings,
            "agent_messages": state.messages,
        }

        log_dicts = [
            {
                "agent_name": rec.agent_name,
                "status": rec.status,
                "started_at": state.started_at,
                "completed_at": rec.last_execution or completed_at,
                "duration_ms": rec.duration_ms,
                "retries": rec.retries,
                "input_summary": rec.input_summary,
                "output_summary": rec.output_summary,
                "error_message": rec.error_message,
                "role": rec.role,
                "responsibility": rec.responsibility,
            }
            for rec in all_records
        ]

        # Store full summary including agent statuses inside summary_json
        summary["agents"] = log_dicts

        self.db.save_agent_run(
            run_id=run_id,
            trigger_source=trigger_source,
            status=orch_rec.status,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=total_ms,
            district_count=len(state.district_intelligence),
            dominant_regime=dominant_regime,
            summary=summary,
            agent_logs=log_dicts,
            district_forecasts=state.district_intelligence,
        )

        return {
            "run_id": run_id,
            "status": orch_rec.status,
            "duration_ms": total_ms,
            "summary": summary,
            "agents": log_dicts,
            "forecasts": state.district_intelligence,
            "verification_report": state.verification_report,
        }

    def ensure_initial_run(self) -> Dict[str, Any]:
        latest = self.db.get_latest_run()
        if latest and self.db.get_latest_forecasts():
            return latest
        op_csv = DATASETS_DIR / "simulated_operational_nwp_batch.csv"
        if op_csv.exists():
            df = pd.read_csv(op_csv)
        else:
            df = generate_operational_forecast_batch()
        return self.run_workflow(
            df=df,
            trigger_source="operational_forecast_batch",
            data_source="SIMULATED_DEMONSTRATION",
            is_simulated=True,
        )


import threading

_ORCHESTRATOR_SINGLETON: Optional[VarshaOrchestrator] = None
_ORCHESTRATOR_LOCK = threading.Lock()


def get_orchestrator() -> VarshaOrchestrator:
    global _ORCHESTRATOR_SINGLETON
    if _ORCHESTRATOR_SINGLETON is None:
        with _ORCHESTRATOR_LOCK:
            if _ORCHESTRATOR_SINGLETON is None:
                inst = VarshaOrchestrator()
                inst.ensure_initial_run()
                _ORCHESTRATOR_SINGLETON = inst
    return _ORCHESTRATOR_SINGLETON
