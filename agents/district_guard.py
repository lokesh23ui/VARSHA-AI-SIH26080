"""
AGENT 5: DistrictGuard Agent — District Intelligence & Warning Agent.

Interprets verified corrected forecasts, identifies districts with heavy rainfall risk,
explains contributing weather regimes, and generates experimental decision-support summaries.
Explicitly disclaims official IMD warning authority. Optionally enriches phrasing if an
LLM_API_KEY is configured, while remaining 100% deterministic and functional without one.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from .base import BaseAgent, WorkflowState

EXPERIMENTAL_DISCLAIMER = (
    "Experimental AI Decision-Support Output (SIH26080) — Not an official IMD forecast or government warning."
)


class DistrictGuardAgent(BaseAgent):
    name = "DistrictGuard Agent"
    role = "District Intelligence & Warning Agent"
    responsibility = (
        "Synthesizes regime-aware rainfall forecasts, exceedance probabilities, and confidence "
        "into understandable district-level experimental decision-support risk intelligence."
    )

    def __init__(self) -> None:
        super().__init__(max_retries=1)
        self.llm_enabled = bool(os.getenv("LLM_API_KEY", "").strip())

    def _compose_explanation(
        self,
        district_name: str,
        state_name: str,
        raw_mm: float,
        corr_mm: float,
        regime: str,
        conf_pct: float,
        p64: float,
        p115: float,
        model_selected: str,
        used_fallback: bool,
    ) -> str:
        delta = corr_mm - raw_mm
        direction = "upward" if delta > 0.5 else ("downward" if delta < -0.5 else "minimal")
        regime_driver = {
            "Monsoon Low / Depression": "cyclonic low-pressure convergence and high boundary-layer moisture",
            "Orographic Rainfall": "terrain-forced ascent of onshore monsoon winds along windward slopes",
            "Active Monsoon": "vigorous monsoon westerlies and sustained deep-layer humidity",
            "Break Monsoon": "weakened monsoon trough and drier mid-tropospheric air (suppressing NWP drizzle bias)",
            "Coastal Rainfall": "maritime moisture advection and coastal convergence",
            "Western Disturbance": "mid-latitude westerly trough interaction",
            "Uncertain / Mixed Regime": "transitional or ambiguous synoptic signals",
        }.get(regime, "prevailing regional circulation")

        fallback_note = " (via documented fallback model)" if used_fallback else ""
        return (
            f"{district_name} ({state_name}) is under {regime} ({conf_pct:.0f}% confidence), driven by {regime_driver}. "
            f"RainCorrect ({model_selected}{fallback_note}) adjusted NWP from {raw_mm:.1f} mm to {corr_mm:.1f} mm "
            f"({direction} shift of {delta:+.1f} mm). Exceedance probabilities: {p64:.0f}% for Heavy (>64.5 mm) "
            f"and {p115:.0f}% for Very Heavy (>115.5 mm). {EXPERIMENTAL_DISCLAIMER}"
        )

    def run(self, state: WorkflowState) -> Any:
        rows = state.input_df.to_dict(orient="records")
        input_summary = f"{len(rows)} districts with corrected rainfall, regimes, and probabilities"

        def _work(st: WorkflowState) -> Dict[str, Any]:
            combined: List[Dict[str, Any]] = []
            attention_districts: List[str] = []

            for rec, reg, corr, prob in zip(
                rows,
                st.regime_predictions,
                st.correction_results,
                st.probability_results,
            ):
                d_name = str(rec.get("district_name") or rec.get("district_id") or "Unknown")
                s_name = str(rec.get("state_name") or "Unknown")
                d_id = str(rec.get("district_id") or d_name.lower().replace(" ", "_"))

                explanation = self._compose_explanation(
                    district_name=d_name,
                    state_name=s_name,
                    raw_mm=corr["original_nwp_rainfall_mm"],
                    corr_mm=corr["corrected_rainfall_mm"],
                    regime=reg["detected_regime"],
                    conf_pct=reg["confidence_pct"],
                    p64=prob["prob_heavy_gt_64_5_pct"],
                    p115=prob["prob_very_heavy_gt_115_5_pct"],
                    model_selected=corr["model_selected"],
                    used_fallback=corr["used_fallback"],
                )

                requires_attention = (
                    prob["prob_heavy_gt_64_5_pct"] >= 40.0
                    or corr["corrected_rainfall_mm"] >= 64.5
                )
                if requires_attention:
                    attention_districts.append(f"{d_name} ({s_name})")

                combined.append({
                    "district_id": d_id,
                    "district_name": d_name,
                    "state_name": s_name,
                    "latitude": rec.get("latitude"),
                    "longitude": rec.get("longitude"),
                    "is_coastal": bool(rec.get("is_coastal", 0)),
                    "is_orographic": bool(rec.get("is_orographic", 0)),
                    "date": str(rec.get("date") or ""),
                    "raw_nwp_rainfall_mm": corr["original_nwp_rainfall_mm"],
                    "corrected_rainfall_mm": corr["corrected_rainfall_mm"],
                    "absolute_correction_mm": corr["absolute_correction_mm"],
                    "percentage_correction_pct": corr["percentage_correction_pct"],
                    "model_selected": corr["model_selected"],
                    "selection_reason": corr["selection_reason"],
                    "used_fallback": corr["used_fallback"],
                    "baseline_linear_mm": corr["baseline_linear_mm"],
                    "baseline_quantile_mapping_mm": corr["baseline_quantile_mapping_mm"],
                    "global_rf_mm": corr["global_rf_mm"],
                    "global_gbr_mm": corr["global_gbr_mm"],
                    "detected_regime": reg["detected_regime"],
                    "regime_confidence_pct": reg["confidence_pct"],
                    "classification_source": reg["classification_source"],
                    "is_uncertain_regime": reg["is_uncertain"],
                    "missing_variables": reg["missing_variables"],
                    "supporting_features": reg["supporting_features"],
                    "prob_heavy_gt_64_5_pct": prob["prob_heavy_gt_64_5_pct"],
                    "prob_very_heavy_gt_115_5_pct": prob["prob_very_heavy_gt_115_5_pct"],
                    "prob_extremely_heavy_gt_204_4_pct": prob["prob_extremely_heavy_gt_204_4_pct"],
                    "quantile_p50_mm": prob["quantile_p50_mm"],
                    "quantile_p90_mm": prob["quantile_p90_mm"],
                    "risk_category": prob["risk_category"],
                    "requires_attention": requires_attention,
                    "explanation": explanation,
                    "disclaimer": EXPERIMENTAL_DISCLAIMER,
                    "data_source": st.data_source,
                    "is_simulated": st.is_simulated,
                    "wind_speed_ms": rec.get("wind_speed_ms"),
                    "wind_dir_deg": rec.get("wind_dir_deg"),
                    "pressure_hpa": rec.get("pressure_hpa"),
                    "humidity_pct": rec.get("humidity_pct"),
                    "temperature_c": rec.get("temperature_c"),
                })

            st.district_intelligence = sorted(
                combined,
                key=lambda x: (x["prob_very_heavy_gt_115_5_pct"], x["corrected_rainfall_mm"]),
                reverse=True,
            )

            st.post_message(
                sender=self.name,
                recipient="VarshaOrchestrator",
                topic="district_intelligence_ready",
                payload={
                    "total_districts": len(combined),
                    "attention_districts_count": len(attention_districts),
                    "top_attention": attention_districts[:8],
                    "llm_mode": "enabled" if self.llm_enabled else "deterministic_meteorological_template",
                },
            )
            return {
                "status": "completed",
                "output_summary": (
                    f"Generated experimental advisories for {len(combined)} districts; "
                    f"{len(attention_districts)} flagged for heavy rainfall attention."
                ),
            }

        return self.execute_with_tracking(state, _work, input_summary)
