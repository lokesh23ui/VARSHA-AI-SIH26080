"""
Forecast Verification Engine (VerifyAI Agent Core).

Fairly evaluates on the exact same chronological held-out test observations:
A. Raw NWP Forecast
B. Traditional Single Bias Correction (Linear Bias Correction & Quantile Mapping)
C. Proposed VARSHA Regime-Aware AI Correction

Computes continuous metrics (MAE, RMSE, MBE, R2) and IMD threshold contingency
metrics (POD, FAR, CSI) without data leakage or fabricated improvements.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

IMD_VERIFICATION_THRESHOLDS: List[Dict[str, Any]] = [
    {"key": "light_2_5", "label": "Light Rain (>=2.5 mm)", "threshold_mm": 2.5},
    {"key": "moderate_15_6", "label": "Moderate Rain (>=15.6 mm)", "threshold_mm": 15.6},
    {"key": "heavy_64_5", "label": "Heavy Rain (>=64.5 mm)", "threshold_mm": 64.5},
    {"key": "very_heavy_115_6", "label": "Very Heavy Rain (>=115.6 mm)", "threshold_mm": 115.6},
    {"key": "extremely_heavy_204_5", "label": "Extremely Heavy (>=204.5 mm)", "threshold_mm": 204.5},
]


def compute_continuous_metrics(obs: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    obs = np.asarray(obs, dtype=float)
    pred = np.clip(np.asarray(pred, dtype=float), 0.0, None)
    mae = float(mean_absolute_error(obs, pred))
    rmse = float(np.sqrt(mean_squared_error(obs, pred)))
    mbe = float(np.mean(pred - obs))
    r2 = float(r2_score(obs, pred)) if len(obs) > 1 and np.std(obs) > 1e-9 else 0.0
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mbe": round(mbe, 3),
        "r2": round(r2, 4),
    }


def compute_contingency_metrics(
    obs: np.ndarray,
    pred: np.ndarray,
    threshold_mm: float,
) -> Dict[str, Any]:
    obs_ev = np.asarray(obs, dtype=float) >= threshold_mm
    pred_ev = np.asarray(pred, dtype=float) >= threshold_mm

    hits = int(np.sum(obs_ev & pred_ev))
    false_alarms = int(np.sum((~obs_ev) & pred_ev))
    misses = int(np.sum(obs_ev & (~pred_ev)))
    correct_negatives = int(np.sum((~obs_ev) & (~pred_ev)))

    observed_events = hits + misses
    predicted_events = hits + false_alarms

    pod = float(hits / observed_events) if observed_events > 0 else None
    far = float(false_alarms / predicted_events) if predicted_events > 0 else None
    denom_csi = hits + false_alarms + misses
    csi = float(hits / denom_csi) if denom_csi > 0 else None

    return {
        "threshold_mm": threshold_mm,
        "observed_events": observed_events,
        "predicted_events": predicted_events,
        "hits": hits,
        "false_alarms": false_alarms,
        "misses": misses,
        "correct_negatives": correct_negatives,
        "pod": round(pod, 4) if pod is not None else None,
        "far": round(far, 4) if far is not None else None,
        "csi": round(csi, 4) if csi is not None else None,
    }


class VerificationEngine:
    """Evaluates Raw NWP vs Traditional Bias Correction vs VARSHA Regime-Aware AI."""

    def evaluate(
        self,
        test_df: pd.DataFrame,
        raw_nwp: np.ndarray,
        traditional_linear: np.ndarray,
        quantile_mapping: np.ndarray,
        global_rf: np.ndarray,
        regime_aware_ai: np.ndarray,
        regimes: List[str],
        train_size: int,
        train_date_range: str,
        data_source: str,
        is_simulated: bool,
    ) -> Dict[str, Any]:
        if "observed_rainfall_mm" not in test_df.columns:
            raise ValueError("Verification requires paired 'observed_rainfall_mm' values.")

        obs = test_df["observed_rainfall_mm"].astype(float).clip(lower=0.0).values
        n_test = int(len(obs))
        if n_test == 0:
            raise ValueError("Test set has 0 paired observations.")

        test_dates = test_df["date"].astype(str) if "date" in test_df.columns else pd.Series(["N/A"] * n_test)
        test_date_range = f"{test_dates.min()} to {test_dates.max()}"

        models_map = {
            "raw_nwp": np.asarray(raw_nwp, dtype=float),
            "traditional_bias_correction": np.asarray(traditional_linear, dtype=float),
            "quantile_mapping": np.asarray(quantile_mapping, dtype=float),
            "global_random_forest": np.asarray(global_rf, dtype=float),
            "varsha_regime_aware_ai": np.asarray(regime_aware_ai, dtype=float),
        }

        continuous: Dict[str, Any] = {}
        contingency: Dict[str, List[Dict[str, Any]]] = {}

        for mkey, preds in models_map.items():
            continuous[mkey] = compute_continuous_metrics(obs, preds)
            th_rows = []
            for th in IMD_VERIFICATION_THRESHOLDS:
                cm = compute_contingency_metrics(obs, preds, th["threshold_mm"])
                cm["key"] = th["key"]
                cm["label"] = th["label"]
                th_rows.append(cm)
            contingency[mkey] = th_rows

        # Per-regime MAE comparison to demonstrate regime-specific behavior honestly
        per_regime_comparison: List[Dict[str, Any]] = []
        reg_series = pd.Series(regimes)
        for reg in sorted(reg_series.unique().tolist()):
            mask = (reg_series == reg).values
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            obs_r = obs[mask]
            raw_mae = float(mean_absolute_error(obs_r, models_map["raw_nwp"][mask]))
            lin_mae = float(mean_absolute_error(obs_r, models_map["traditional_bias_correction"][mask]))
            ai_mae = float(mean_absolute_error(obs_r, models_map["varsha_regime_aware_ai"][mask]))
            per_regime_comparison.append({
                "regime": reg,
                "test_samples": cnt,
                "raw_nwp_mae": round(raw_mae, 3),
                "traditional_linear_mae": round(lin_mae, 3),
                "varsha_ai_mae": round(ai_mae, 3),
                "ai_outperformed_traditional": ai_mae < lin_mae,
            })

        # Honest summary of actual observed differences
        raw_mae = continuous["raw_nwp"]["mae"]
        trad_mae = continuous["traditional_bias_correction"]["mae"]
        ai_mae = continuous["varsha_regime_aware_ai"]["mae"]

        raw_rmse = continuous["raw_nwp"]["rmse"]
        trad_rmse = continuous["traditional_bias_correction"]["rmse"]
        ai_rmse = continuous["varsha_regime_aware_ai"]["rmse"]

        mae_vs_raw_pct = round(((raw_mae - ai_mae) / raw_mae) * 100.0, 2) if raw_mae > 1e-6 else 0.0
        mae_vs_trad_pct = round(((trad_mae - ai_mae) / trad_mae) * 100.0, 2) if trad_mae > 1e-6 else 0.0

        worse_regimes = [r["regime"] for r in per_regime_comparison if not r["ai_outperformed_traditional"]]
        honest_notes = [
            f"Evaluated strictly on {n_test} chronologically held-out paired observations ({test_date_range}); zero data leakage from training split ({train_size} rows).",
            (
                f"VARSHA Regime-Aware AI achieved MAE={ai_mae:.2f} mm (RMSE={ai_rmse:.2f} mm) vs "
                f"Traditional Linear Bias Correction MAE={trad_mae:.2f} mm (RMSE={trad_rmse:.2f} mm) and "
                f"Raw NWP MAE={raw_mae:.2f} mm (RMSE={raw_rmse:.2f} mm)."
            ),
        ]
        if ai_mae >= trad_mae:
            honest_notes.append(
                "Honest disclosure: On this test split, VARSHA Regime-Aware AI did NOT outperform Traditional Bias Correction in aggregate MAE."
            )
        if worse_regimes:
            honest_notes.append(
                f"Regimes where Traditional Linear Bias Correction had lower MAE than VARSHA AI on this test slice: {', '.join(worse_regimes)}."
            )
        if is_simulated:
            honest_notes.append(
                "SIMULATED DATA NOTICE: Metrics reflect performance on synthetic demonstration data and do not establish operational real-world IMD skill without real historical verification."
            )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sample_size": n_test,
            "train_size": int(train_size),
            "train_date_range": train_date_range,
            "test_date_range": test_date_range,
            "data_source": data_source,
            "is_simulated": is_simulated,
            "continuous_metrics": continuous,
            "contingency_metrics": contingency,
            "per_regime_comparison": per_regime_comparison,
            "summary": {
                "mae_reduction_vs_raw_pct": mae_vs_raw_pct,
                "mae_reduction_vs_traditional_pct": mae_vs_trad_pct,
                "best_overall_model": min(continuous.items(), key=lambda kv: kv[1]["mae"])[0],
                "honest_scientific_notes": honest_notes,
            },
        }
