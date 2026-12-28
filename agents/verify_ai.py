"""
AGENT 4: VerifyAI Agent — Forecast Verification Agent.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from machine_learning.pipeline import TrainingPipeline

from .base import BaseAgent, WorkflowState


class VerifyAIAgent(BaseAgent):
    name = "VerifyAI Agent"
    role = "Forecast Verification Agent"
    responsibility = (
        "Evaluates Raw NWP vs Traditional Bias Correction vs VARSHA Regime-Aware AI "
        "on paired observations using MAE, RMSE, MBE, POD, FAR, and CSI without data leakage."
    )

    def __init__(self, pipeline: TrainingPipeline) -> None:
        super().__init__(max_retries=1)
        self.pipeline = pipeline

    def run(self, state: WorkflowState) -> Any:
        has_obs = (
            "observed_rainfall_mm" in state.input_df.columns
            and state.input_df["observed_rainfall_mm"].notna().sum() >= 10
            and state.trigger_source != "operational_forecast_batch"
        )
        input_summary = (
            f"{int(state.input_df['observed_rainfall_mm'].notna().sum())} paired observations in batch"
            if has_obs
            else "Live/forecast batch without future observations; referencing held-out chronological verification"
        )

        def _work(st: WorkflowState) -> Dict[str, Any]:
            if has_obs:
                valid_mask = st.input_df["observed_rainfall_mm"].notna().values
                eval_df = st.input_df.iloc[valid_mask].copy()
                raw_arr = np.array([c["original_nwp_rainfall_mm"] for c, m in zip(st.correction_results, valid_mask) if m])
                lin_arr = np.array([c["baseline_linear_mm"] for c, m in zip(st.correction_results, valid_mask) if m])
                qm_arr = np.array([c["baseline_quantile_mapping_mm"] for c, m in zip(st.correction_results, valid_mask) if m])
                rf_arr = np.array([c["global_rf_mm"] for c, m in zip(st.correction_results, valid_mask) if m])
                ai_arr = np.array([c["corrected_rainfall_mm"] for c, m in zip(st.correction_results, valid_mask) if m])
                regs = [r["detected_regime"] for r, m in zip(st.regime_predictions, valid_mask) if m]

                report = self.pipeline.verifier.evaluate(
                    test_df=eval_df,
                    raw_nwp=raw_arr,
                    traditional_linear=lin_arr,
                    quantile_mapping=qm_arr,
                    global_rf=rf_arr,
                    regime_aware_ai=ai_arr,
                    regimes=regs,
                    train_size=self.pipeline.registry_info.get("train_rows", 0),
                    train_date_range="Training split",
                    data_source=st.data_source,
                    is_simulated=st.is_simulated,
                )
                st.verification_report = report
            else:
                # Use the strictly held-out chronological verification report from trained pipeline
                st.verification_report = self.pipeline.last_verification_report

            rep = st.verification_report or {}
            cm = rep.get("continuous_metrics", {})
            ai_mae = cm.get("varsha_regime_aware_ai", {}).get("mae")
            raw_mae = cm.get("raw_nwp", {}).get("mae")
            n_samp = rep.get("sample_size", 0)

            st.post_message(
                sender=self.name,
                recipient="DistrictGuard Agent",
                topic="verification_summary",
                payload={
                    "sample_size": n_samp,
                    "raw_nwp_mae": raw_mae,
                    "varsha_ai_mae": ai_mae,
                    "used_batch_observations": has_obs,
                },
            )
            status = "completed" if has_obs else "completed"
            return {
                "status": status,
                "output_summary": (
                    f"Verified on n={n_samp} held-out paired records: Raw MAE={raw_mae} mm vs VARSHA AI MAE={ai_mae} mm"
                    if ai_mae is not None
                    else "Verification report attached from held-out chronological test split."
                ),
            }

        return self.execute_with_tracking(state, _work, input_summary)
