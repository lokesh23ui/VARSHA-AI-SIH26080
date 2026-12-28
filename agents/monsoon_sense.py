"""
AGENT 1: MonsoonSense Agent — Weather Regime Identification Agent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

from machine_learning.pipeline import TrainingPipeline

from .base import BaseAgent, WorkflowState


class MonsoonSenseAgent(BaseAgent):
    name = "MonsoonSense Agent"
    role = "Weather Regime Identification Agent"
    responsibility = (
        "Analyzes NWP rainfall, wind speed/direction, pressure, humidity, temperature, "
        "and circulation features to classify Indian weather regimes with confidence scores."
    )

    def __init__(self, pipeline: TrainingPipeline) -> None:
        super().__init__(max_retries=2)
        self.pipeline = pipeline

    def run(self, state: WorkflowState) -> Any:
        n_rows = len(state.input_df)
        input_summary = f"{n_rows} district forecast records ({state.data_source})"

        def _work(st: WorkflowState) -> Dict[str, Any]:
            preds = self.pipeline.regime_classifier.predict_batch(st.input_df)
            st.regime_predictions = [p.to_dict() for p in preds]

            counts = Counter(p.detected_regime for p in preds)
            dominant = counts.most_common(1)[0][0] if counts else "Uncertain / Mixed Regime"
            avg_conf = sum(p.confidence_pct for p in preds) / max(1, len(preds))
            uncertain_cnt = sum(1 for p in preds if p.is_uncertain)
            missing_var_rows = sum(1 for p in preds if p.missing_variables)

            st.post_message(
                sender=self.name,
                recipient="RainCorrect Agent",
                topic="regime_classification_complete",
                payload={
                    "dominant_regime": dominant,
                    "regime_distribution": dict(counts),
                    "mean_confidence_pct": round(avg_conf, 1),
                    "uncertain_count": uncertain_cnt,
                },
            )
            return {
                "status": "completed",
                "output_summary": (
                    f"Dominant: {dominant} | Mean confidence: {avg_conf:.1f}% | "
                    f"Uncertain: {uncertain_cnt}/{len(preds)} | Partial-var rows: {missing_var_rows}"
                ),
            }

        return self.execute_with_tracking(state, _work, input_summary)
