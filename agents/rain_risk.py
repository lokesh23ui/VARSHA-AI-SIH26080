"""
AGENT 3: RainRisk Agent — Probabilistic Rainfall & Exceedance Risk Agent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

import numpy as np

from machine_learning.pipeline import TrainingPipeline

from .base import BaseAgent, WorkflowState


class RainRiskAgent(BaseAgent):
    name = "RainRisk Agent"
    role = "Probabilistic Rainfall Agent"
    responsibility = (
        "Computes monotonic IMD threshold exceedance probabilities (>64.5, >115.5, >204.4 mm) "
        "using calibrated quantile regression and classifies district-level risk."
    )

    def __init__(self, pipeline: TrainingPipeline) -> None:
        super().__init__(max_retries=2)
        self.pipeline = pipeline

    def run(self, state: WorkflowState) -> Any:
        corrected = np.array([c["corrected_rainfall_mm"] for c in state.correction_results], dtype=float)
        regimes = [r["detected_regime"] for r in state.regime_predictions]
        input_summary = f"{len(corrected)} corrected rainfall forecasts across {len(set(regimes))} regimes"

        def _work(st: WorkflowState) -> Dict[str, Any]:
            probs = self.pipeline.probabilistic_engine.predict_batch(st.input_df, corrected, regimes)
            st.probability_results = [p.to_dict() for p in probs]

            risk_counts = Counter(p.risk_category for p in probs)
            high_risk_cnt = sum(
                1 for p in probs if p.prob_heavy_gt_64_5_pct >= 40.0 or p.prob_very_heavy_gt_115_5_pct >= 25.0
            )
            mean_p64 = sum(p.prob_heavy_gt_64_5_pct for p in probs) / max(1, len(probs))

            st.post_message(
                sender=self.name,
                recipient="DistrictGuard Agent",
                topic="probabilistic_risk_complete",
                payload={
                    "high_risk_districts": high_risk_cnt,
                    "mean_heavy_prob_pct": round(mean_p64, 1),
                    "risk_breakdown": dict(risk_counts),
                },
            )
            return {
                "status": "completed",
                "output_summary": (
                    f"Mean P(>64.5mm): {mean_p64:.1f}% | Elevated/High/Severe districts: {high_risk_cnt}"
                ),
            }

        return self.execute_with_tracking(state, _work, input_summary)
