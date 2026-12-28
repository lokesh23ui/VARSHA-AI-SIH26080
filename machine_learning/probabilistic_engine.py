"""
Probabilistic Rainfall & Exceedance Risk Engine (RainRisk Agent Core).

Uses Quantile Regression (GradientBoostingRegressor with loss='quantile') across multiple
conditional quantiles to estimate exceedance probabilities for IMD rainfall thresholds:
- Heavy Rainfall: > 64.5 mm
- Very Heavy Rainfall: > 115.5 mm
- Extremely Heavy Rainfall: > 204.4 mm

Guarantees:
1. Probabilities bounded in [0.0, 100.0]%.
2. Strict threshold monotonicity: P(>64.5) >= P(>115.5) >= P(>204.4).
3. Quantitative calibration reporting via Brier Score & Reliability curve on held-out test set.
4. Honest disclosure when extreme-event training samples are sparse.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

from .features import ENGINEERED_FEATURE_COLUMNS, engineer_features

IMD_THRESHOLDS = {
    "heavy": 64.5,
    "very_heavy": 115.5,
    "extremely_heavy": 204.4,
}

QUANTILE_LEVELS = [0.10, 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 0.98]


@dataclass
class ProbabilityResult:
    prob_heavy_gt_64_5_pct: float
    prob_very_heavy_gt_115_5_pct: float
    prob_extremely_heavy_gt_204_4_pct: float
    quantile_p50_mm: float
    quantile_p90_mm: float
    risk_category: str
    calibration_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ProbabilisticRainEngine:
    """Quantile regression probabilistic rainfall engine with IMD calibration verification."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.quantile_models: Dict[float, Pipeline] = {}
        self.is_trained: bool = False
        self.calibration_metrics: Dict[str, Any] = {}
        self.extreme_event_counts: Dict[str, int] = {}

    def _augment_features(
        self,
        df: pd.DataFrame,
        corrected_mm: np.ndarray,
        regimes: List[str],
    ) -> pd.DataFrame:
        feats = engineer_features(df)[ENGINEERED_FEATURE_COLUMNS].copy()
        feats["corrected_rainfall_mm"] = np.clip(corrected_mm, 0.0, None)
        feats["is_depression_regime"] = [1.0 if r == "Monsoon Low / Depression" else 0.0 for r in regimes]
        feats["is_orographic_regime"] = [1.0 if r == "Orographic Rainfall" else 0.0 for r in regimes]
        feats["is_break_regime"] = [1.0 if r == "Break Monsoon" else 0.0 for r in regimes]
        return feats

    def fit(
        self,
        train_df: pd.DataFrame,
        train_corrected_mm: np.ndarray,
        train_regimes: List[str],
        test_df: Optional[pd.DataFrame] = None,
        test_corrected_mm: Optional[np.ndarray] = None,
        test_regimes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        X_train = self._augment_features(train_df, train_corrected_mm, train_regimes)
        y_train = train_df["observed_rainfall_mm"].astype(float).clip(lower=0.0).values

        self.extreme_event_counts = {
            "gt_64_5_mm": int((y_train > IMD_THRESHOLDS["heavy"]).sum()),
            "gt_115_5_mm": int((y_train > IMD_THRESHOLDS["very_heavy"]).sum()),
            "gt_204_4_mm": int((y_train > IMD_THRESHOLDS["extremely_heavy"]).sum()),
        }

        self.quantile_models = {}
        for q in QUANTILE_LEVELS:
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("qreg", GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q,
                    n_estimators=140,
                    max_depth=3,
                    learning_rate=0.06,
                    random_state=self.random_state,
                )),
            ])
            pipe.fit(X_train, y_train)
            self.quantile_models[q] = pipe

        self.is_trained = True

        # Evaluate calibration on held-out test set if provided
        if test_df is not None and test_corrected_mm is not None and test_regimes is not None and len(test_df) > 10:
            probs = self.predict_batch(test_df, test_corrected_mm, test_regimes)
            y_test = test_df["observed_rainfall_mm"].astype(float).clip(lower=0.0).values

            p64 = np.array([p.prob_heavy_gt_64_5_pct / 100.0 for p in probs])
            p115 = np.array([p.prob_very_heavy_gt_115_5_pct / 100.0 for p in probs])
            p204 = np.array([p.prob_extremely_heavy_gt_204_4_pct / 100.0 for p in probs])

            y64 = (y_test > IMD_THRESHOLDS["heavy"]).astype(int)
            y115 = (y_test > IMD_THRESHOLDS["very_heavy"]).astype(int)
            y204 = (y_test > IMD_THRESHOLDS["extremely_heavy"]).astype(int)

            # Reliability curve for Heavy (>64.5 mm) in 5 bins
            bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
            reliability = []
            for lo, hi in bins:
                mask = (p64 >= lo) & (p64 < hi)
                if mask.sum() > 0:
                    reliability.append({
                        "bin": f"{int(lo*100)}-{int(min(1.0, hi)*100)}%",
                        "count": int(mask.sum()),
                        "mean_predicted_prob": round(float(p64[mask].mean() * 100.0), 1),
                        "observed_frequency": round(float(y64[mask].mean() * 100.0), 1),
                    })

            self.calibration_metrics = {
                "test_samples": int(len(y_test)),
                "brier_score_heavy_64_5": round(float(brier_score_loss(y64, p64)), 4),
                "brier_score_very_heavy_115_5": round(float(brier_score_loss(y115, p115)), 4),
                "brier_score_extremely_heavy_204_4": round(float(brier_score_loss(y204, p204)), 4),
                "train_event_counts": self.extreme_event_counts,
                "test_event_counts": {
                    "gt_64_5_mm": int(y64.sum()),
                    "gt_115_5_mm": int(y115.sum()),
                    "gt_204_4_mm": int(y204.sum()),
                },
                "reliability_heavy_64_5": reliability,
                "insufficient_extreme_disclosure": (
                    f"Only {self.extreme_event_counts['gt_204_4_mm']} training observations exceeded 204.4 mm; "
                    "extreme tail probabilities carry elevated epistemic uncertainty."
                    if self.extreme_event_counts["gt_204_4_mm"] < 30
                    else "Sufficient multi-threshold observations across IMD categories in training split."
                ),
            }
        return self.calibration_metrics

    def _exceedance_from_quantiles(self, q_vals: np.ndarray, threshold: float) -> float:
        """Compute P(X > threshold) from monotonically sorted quantile curve."""
        # Prepend 0 at p=0 and upper tail extrapolation at p=0.999
        qs = np.array([0.0, *QUANTILE_LEVELS, 0.999], dtype=float)
        tail_upper = max(q_vals[-1] * 1.25, q_vals[-1] + 25.0)
        vals = np.array([0.0, *q_vals, tail_upper], dtype=float)
        # Ensure strict monotonic non-decreasing values (no quantile crossing)
        vals = np.maximum.accumulate(np.clip(vals, 0.0, None))

        if threshold <= vals[0]:
            cdf = 0.0
        elif threshold >= vals[-1]:
            cdf = 0.999
        else:
            cdf = float(np.interp(threshold, vals, qs))
        prob = (1.0 - cdf) * 100.0
        return round(float(np.clip(prob, 0.0, 100.0)), 1)

    def _classify_risk(self, corrected_mm: float, p64: float, p115: float, p204: float) -> str:
        if p204 >= 25.0 or corrected_mm >= 204.5:
            return "Severe Risk (Extremely Heavy Potential)"
        if p115 >= 35.0 or corrected_mm >= 115.6:
            return "High Risk (Very Heavy Potential)"
        if p64 >= 40.0 or corrected_mm >= 64.5:
            return "Elevated Risk (Heavy Rainfall Watch)"
        if corrected_mm >= 15.6 or p64 >= 15.0:
            return "Moderate Rain Watch"
        return "Low Risk"

    def predict_batch(
        self,
        df: pd.DataFrame,
        corrected_mm: np.ndarray,
        regimes: List[str],
    ) -> List[ProbabilityResult]:
        if not self.is_trained or not self.quantile_models:
            # Transparent heuristic uncertainty when untrained
            results: List[ProbabilityResult] = []
            for cm in corrected_mm:
                c = max(0.0, float(cm))
                p64 = round(float(np.clip(100.0 / (1.0 + np.exp(-(c - 64.5) / 14.0)), 0.0, 100.0)), 1)
                p115 = round(float(np.clip(100.0 / (1.0 + np.exp(-(c - 115.5) / 18.0)), 0.0, p64)), 1)
                p204 = round(float(np.clip(100.0 / (1.0 + np.exp(-(c - 204.4) / 22.0)), 0.0, p115)), 1)
                results.append(ProbabilityResult(
                    prob_heavy_gt_64_5_pct=p64,
                    prob_very_heavy_gt_115_5_pct=p115,
                    prob_extremely_heavy_gt_204_4_pct=p204,
                    quantile_p50_mm=round(c, 2),
                    quantile_p90_mm=round(c * 1.35 + 8.0, 2),
                    risk_category=self._classify_risk(c, p64, p115, p204),
                    calibration_note="Fallback parametric probability (quantile models not yet trained).",
                ))
            return results

        X = self._augment_features(df, corrected_mm, regimes)
        q_matrix = np.column_stack([
            np.clip(self.quantile_models[q].predict(X), 0.0, None)
            for q in QUANTILE_LEVELS
        ])
        # Sort across quantiles to eliminate quantile crossing
        q_matrix = np.sort(q_matrix, axis=1)

        note = self.calibration_metrics.get(
            "insufficient_extreme_disclosure",
            "Quantile regression ensemble trained on paired meteorological features.",
        )

        results = []
        for idx, q_row in enumerate(q_matrix):
            p64 = self._exceedance_from_quantiles(q_row, IMD_THRESHOLDS["heavy"])
            p115 = min(p64, self._exceedance_from_quantiles(q_row, IMD_THRESHOLDS["very_heavy"]))
            p204 = min(p115, self._exceedance_from_quantiles(q_row, IMD_THRESHOLDS["extremely_heavy"]))

            c_val = float(corrected_mm[idx])
            p50 = round(float(q_row[QUANTILE_LEVELS.index(0.50)]), 2)
            p90 = round(float(q_row[QUANTILE_LEVELS.index(0.90)]), 2)
            results.append(ProbabilityResult(
                prob_heavy_gt_64_5_pct=p64,
                prob_very_heavy_gt_115_5_pct=p115,
                prob_extremely_heavy_gt_204_4_pct=p204,
                quantile_p50_mm=p50,
                quantile_p90_mm=p90,
                risk_category=self._classify_risk(c_val, p64, p115, p204),
                calibration_note=note,
            ))
        return results
