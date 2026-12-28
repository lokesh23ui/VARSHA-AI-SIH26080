"""
Shared Multi-Agent Workflow State and Base Agent Abstraction.
Provides structured agent communication, execution tracking, error handling,
and automatic retry logic for recoverable errors.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

logger = logging.getLogger("rainfall_pps.agents")


@dataclass
class AgentExecutionRecord:
    agent_name: str
    role: str
    responsibility: str
    status: str  # idle | running | completed | skipped | failed
    last_execution: Optional[str]
    duration_ms: float
    retries: int
    input_summary: str
    output_summary: str
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WorkflowState:
    """Shared mutable workflow state passed through VarshaOrchestrator and all 5 agents."""

    run_id: str
    trigger_source: str
    started_at: str
    input_df: pd.DataFrame
    data_source: str
    is_simulated: bool

    # Validation & agent outputs
    validation_passed: bool = False
    validation_notes: List[str] = field(default_factory=list)
    regime_predictions: List[Dict[str, Any]] = field(default_factory=list)
    correction_results: List[Dict[str, Any]] = field(default_factory=list)
    probability_results: List[Dict[str, Any]] = field(default_factory=list)
    verification_report: Optional[Dict[str, Any]] = None
    district_intelligence: List[Dict[str, Any]] = field(default_factory=list)

    # Telemetry
    agent_records: List[AgentExecutionRecord] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def post_message(self, sender: str, recipient: str, topic: str, payload: Dict[str, Any]) -> None:
        self.messages.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sender": sender,
            "recipient": recipient,
            "topic": topic,
            "payload": payload,
        })


class RecoverableAgentError(RuntimeError):
    """Raised when an agent encounters a transient/recoverable issue."""


class BaseAgent:
    """Base class for all specialized agents in RAINFALL PPS."""

    name: str = "BaseAgent"
    role: str = "Agent"
    responsibility: str = ""

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries

    def execute_with_tracking(
        self,
        state: WorkflowState,
        fn: Callable[[WorkflowState], Dict[str, Any]],
        input_summary: str,
    ) -> AgentExecutionRecord:
        started_iso = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()
        retries = 0
        last_err: Optional[str] = None

        while retries <= self.max_retries:
            try:
                result_meta = fn(state)
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                status = result_meta.get("status", "completed")
                output_summary = result_meta.get("output_summary", "Execution completed.")
                rec = AgentExecutionRecord(
                    agent_name=self.name,
                    role=self.role,
                    responsibility=self.responsibility,
                    status=status,
                    last_execution=datetime.now(timezone.utc).isoformat(),
                    duration_ms=duration_ms,
                    retries=retries,
                    input_summary=input_summary,
                    output_summary=output_summary,
                    error_message=None,
                )
                state.agent_records.append(rec)
                return rec
            except RecoverableAgentError as exc:
                retries += 1
                last_err = str(exc)
                logger.warning("%s recoverable failure (attempt %d): %s", self.name, retries, exc)
                if retries > self.max_retries:
                    break
            except Exception as exc:
                last_err = str(exc)
                logger.exception("%s failed: %s", self.name, exc)
                break

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state.errors.append(f"{self.name}: {last_err}")
        rec = AgentExecutionRecord(
            agent_name=self.name,
            role=self.role,
            responsibility=self.responsibility,
            status="failed",
            last_execution=started_iso,
            duration_ms=duration_ms,
            retries=retries,
            input_summary=input_summary,
            output_summary="Failed during execution.",
            error_message=last_err,
        )
        state.agent_records.append(rec)
        return rec
