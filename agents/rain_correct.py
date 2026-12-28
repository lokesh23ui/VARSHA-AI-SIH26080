"""
AGENT 2: RainCorrect Agent — Adaptive Rainfall Correction Agent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

from machine_learning.pipeline import TrainingPipeline

from .base import BaseAgent, WorkflowState


class RainCorrectAgent(BaseAgent):
    name = "RainCorrect Agent"
    role = "Adaptive Rainfall Correction Agent"
    responsibility = (
        "Selects regime-specific bias correction models (or documented fallback when "
        "sample count is insufficient), compares 5 strategies, and ensures >= 0 mm outputs."
    )

    def __init__(self, pipeline: TrainingPipeline) -> None:
        super().__init__(max_retries=2)
        self.pipeline = pipeline

    def run(self, state: WorkflowState) -> Any:
        regimes = [r["detected_regime"] for r in state.regime_predictions]
        input_summary = f"{len(state.input_df)} raw NWP forecasts + MonsoonSense regimes"

        def _work(st: WorkflowState) -> Dict[str, Any]:
            results = self.pipeline.correction_engine.predict_batch(st.input_df, regimes)
            st.correction_results = [r.to_dict() for r in results]

            avg_raw = sum(r.original_nwp_rainfall_mm for r in results) / max(1, len(results))
            avg_corr = sum(r.corrected_rainfall_mm for r in results) / max(1, len(results))
            fallback_cnt = sum(1 for r in results if r.used_fallback)
            model_counts = Counter(r.model_selected for r in results)

            st.post_message(
                sender=self.name,
                recipient="RainRisk Agent",
                topic="adaptive_correction_complete",
                payload={
                    "mean_raw_nwp_mm": round(avg_raw, 2),
                    "mean_corrected_mm": round(avg_corr, 2),
                    "fallback_invocations": fallback_cnt,
                    "models_used": dict(model_counts),
                },
            )
            return {
                "status": "completed",
                "output_summary": (
                    f"Mean Raw: {avg_raw:.1f} mm -> Corrected: {avg_corr:.1f} mm | "
                    f"Active models: {len(model_counts)} | Fallback used: {fallback_cnt} rows"
                ),
            }

        return self.execute_with_tracking(state, _work, input_summary)
