"""
Adaptive Regime-Aware Rainfall Correction Engine (RainCorrect Agent Core).

Implements and compares:
1. Linear Bias Correction (Global baseline)
2. Quantile Mapping (Global empirical CDF transfer)
3. Random Forest Regression (Global ML)
4. Gradient Boosting Regression (Global ML)
5. Regime-Specific Correction Models (Trained separately per regime when n >= min_samples;
   explicitly routes under-sampled regimes to a documented fallback model)

All rainfall predictions are strictly enforced >= 0.0 mm.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from .features import ENGINEERED_FEATURE_COLUMNS, engineer_features


@dataclass
class CorrectionResult:
    original_nwp_rainfall_mm: float
    corrected_rainfall_mm: float
    absolute_correction_mm: float
    percentage_correction_pct: Optional[float]
    model_selected: str
    selection_reason: str
    used_fallback: bool
    regime_used: str
    baseline_linear_mm: float
    baseline_quantile_mapping_mm: float
    global_rf_mm: float
    global_gbr_mm: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EmpiricalQuantileMapper:
    """Empirical Quantile Mapping transfer function from NWP rainfall to observed rainfall."""

    def __init__(self, n_quantiles: int = 101) -> None:
        self.n_quantiles = n_quantiles
        self.x_q: Optional[np.ndarray] = None
        self.y_q: Optional[np.ndarray] = None

    def fit(self, nwp: np.ndarray, obs: np.ndarray) -> "EmpiricalQuantileMapper":
        probs = np.linspace(0.0, 1.0, self.n_quantiles)
        self.x_q = np.quantile(nwp, probs)
        self.y_q = np.quantile(obs, probs)
        return self

    def predict(self, nwp: np.ndarray) -> np.ndarray:
        if self.x_q is None or self.y_q is None:
            return np.clip(nwp, 0.0, None)
        # Ensure strictly non-decreasing x_q for interpolation; linear extrapolation at high tail
        mapped = np.interp(nwp, self.x_q, self.y_q)
        max_x = self.x_q[-1]
        if max_x > 0:
            ratio = self.y_q[-1] / max_x
            tail_mask = nwp > max_x
            mapped = np.where(tail_mask, self.y_q[-1] + (nwp - max_x) * min(2.0, max(0.3, ratio)), mapped)
        return np.clip(mapped, 0.0, None)


class LinearBiasCorrector:
    """Traditional single linear bias correction: OLS + additive/multiplicative safeguard."""

    def __init__(self) -> None:
        self.reg = LinearRegression()
        self.bias_ratio: float = 1.0

    def fit(self, nwp: np.ndarray, obs: np.ndarray) -> "LinearBiasCorrector":
        self.reg.fit(nwp.reshape(-1, 1), obs)
        mean_nwp = float(np.mean(nwp))
        mean_obs = float(np.mean(obs))
        self.bias_ratio = mean_obs / mean_nwp if mean_nwp > 1e-6 else 1.0
        return self

    def predict(self, nwp: np.ndarray) -> np.ndarray:
        preds = self.reg.predict(nwp.reshape(-1, 1))
        return np.clip(preds, 0.0, None)


class AdaptiveCorrectionEngine:
    """Trains global baselines + regime-specific models with documented insufficient-sample fallback."""

    def __init__(self, min_regime_samples: int = 45, random_state: int = 42) -> None:
        self.min_regime_samples = min_regime_samples
        self.random_state = random_state

        self.linear_corrector = LinearBiasCorrector()
        self.quantile_mapper = EmpiricalQuantileMapper()
        self.global_rf: Optional[Pipeline] = None
        self.global_gbr: Optional[Pipeline] = None

        self.regime_models: Dict[str, Pipeline] = {}
        self.regime_metadata: Dict[str, Dict[str, Any]] = {}
        self.is_trained: bool = False
        self.training_summary: Dict[str, Any] = {}

    def _build_rf_pipeline(self, n_estimators: int = 160) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=12,
                min_samples_leaf=3,
                random_state=self.random_state,
                n_jobs=1,
            )),
        ])

    def _build_gbr_pipeline(self, n_estimators: int = 180) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", GradientBoostingRegressor(
                n_estimators=n_estimators,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                random_state=self.random_state,
            )),
        ])

    def _build_xgb_pipeline(self, n_estimators: int = 180) -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("reg", XGBRegressor(
                n_estimators=n_estimators,
                max_depth=4,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                n_jobs=1,
            )),
        ])

    def fit(self, train_df: pd.DataFrame) -> Dict[str, Any]:
        valid = train_df[
            train_df["nwp_rainfall_mm"].notna() & train_df["observed_rainfall_mm"].notna()
        ].copy()
        if len(valid) < 40:
            raise ValueError("Need at least 40 paired NWP-observed rows to train correction engine.")

        X_train = engineer_features(valid)[ENGINEERED_FEATURE_COLUMNS]
        nwp_train = valid["nwp_rainfall_mm"].astype(float).clip(lower=0.0).values
        obs_train = valid["observed_rainfall_mm"].astype(float).clip(lower=0.0).values

        # 1. Traditional baselines
        self.linear_corrector.fit(nwp_train, obs_train)
        self.quantile_mapper.fit(nwp_train, obs_train)

        # 2. Global ML models
        self.global_rf = self._build_rf_pipeline(n_estimators=160)
        self.global_rf.fit(X_train, obs_train)

        self.global_gbr = self._build_gbr_pipeline(n_estimators=180)
        self.global_gbr.fit(X_train, obs_train)

        # 3. Regime-specific models (with strict sample sufficiency check)
        self.regime_models = {}
        self.regime_metadata = {}

        if "regime_label" in valid.columns:
            regimes = sorted(valid["regime_label"].dropna().astype(str).unique().tolist())
            for regime in regimes:
                sub = valid[valid["regime_label"].astype(str) == regime]
                n_sub = int(len(sub))
                if n_sub < self.min_regime_samples or regime == "Uncertain / Mixed Regime":
                    reason = (
                        f"Insufficient training observations ({n_sub} < {self.min_regime_samples} minimum threshold); "
                        "using documented Global GradientBoostingRegressor fallback."
                        if n_sub < self.min_regime_samples
                        else "Mixed/uncertain synoptic regime routed to documented Global GradientBoostingRegressor fallback."
                    )
                    self.regime_metadata[regime] = {
                        "regime": regime,
                        "sample_count": n_sub,
                        "sufficient_data": False,
                        "model_name": "GlobalGradientBoostingFallback",
                        "used_fallback": True,
                        "reason": reason,
                    }
                    continue

                # Chronological internal split (80/20 within training data only) to pick best regime architecture
                split_idx = max(20, int(n_sub * 0.8))
                X_sub = engineer_features(sub)[ENGINEERED_FEATURE_COLUMNS]
                y_sub = sub["observed_rainfall_mm"].astype(float).clip(lower=0.0).values

                candidates = {
                    f"RegimeGBR ({regime})": self._build_gbr_pipeline(n_estimators=150),
                    f"RegimeXGB ({regime})": self._build_xgb_pipeline(n_estimators=150),
                    f"RegimeRF ({regime})": self._build_rf_pipeline(n_estimators=140),
                }

                best_name = ""
                best_mae = float("inf")
                if split_idx < n_sub - 5:
                    X_tr_i, X_val_i = X_sub.iloc[:split_idx], X_sub.iloc[split_idx:]
                    y_tr_i, y_val_i = y_sub[:split_idx], y_sub[split_idx:]
                    for cname, cpipe in candidates.items():
                        cpipe.fit(X_tr_i, y_tr_i)
                        val_pred = np.clip(cpipe.predict(X_val_i), 0.0, None)
                        mae = float(mean_absolute_error(y_val_i, val_pred))
                        if mae < best_mae:
                            best_mae = mae
                            best_name = cname
                else:
                    best_name = f"RegimeGBR ({regime})"

                # Refit winning architecture on full regime training subset
                final_pipe = candidates[best_name]
                final_pipe.fit(X_sub, y_sub)
                self.regime_models[regime] = final_pipe
                self.regime_metadata[regime] = {
                    "regime": regime,
                    "sample_count": n_sub,
                    "sufficient_data": True,
                    "model_name": best_name,
                    "used_fallback": False,
                    "internal_val_mae": round(best_mae, 3) if best_mae < float("inf") else None,
                    "reason": f"Selected {best_name} via training-only chronological validation ({n_sub} observations).",
                }

        self.is_trained = True
        self.training_summary = {
            "total_train_pairs": int(len(valid)),
            "min_regime_samples_threshold": self.min_regime_samples,
            "linear_bias_ratio": round(self.linear_corrector.bias_ratio, 4),
            "regimes": self.regime_metadata,
        }
        return self.training_summary

    def predict_one(self, record: Dict[str, Any], detected_regime: str) -> CorrectionResult:
        raw_nwp = max(0.0, float(record.get("nwp_rainfall_mm") or 0.0))
        nwp_arr = np.array([raw_nwp], dtype=float)

        lin_mm = float(self.linear_corrector.predict(nwp_arr)[0]) if self.is_trained else raw_nwp
        qm_mm = float(self.quantile_mapper.predict(nwp_arr)[0]) if self.is_trained else raw_nwp

        df_one = pd.DataFrame([record])
        X_one = engineer_features(df_one)[ENGINEERED_FEATURE_COLUMNS]

        rf_mm = float(np.clip(self.global_rf.predict(X_one)[0], 0.0, None)) if self.global_rf is not None else lin_mm
        gbr_mm = float(np.clip(self.global_gbr.predict(X_one)[0], 0.0, None)) if self.global_gbr is not None else lin_mm

        if detected_regime in self.regime_models:
            reg_pipe = self.regime_models[detected_regime]
            corrected = float(np.clip(reg_pipe.predict(X_one)[0], 0.0, None))
            meta = self.regime_metadata[detected_regime]
            model_selected = meta["model_name"]
            reason = meta["reason"]
            used_fallback = False
        else:
            corrected = gbr_mm
            meta = self.regime_metadata.get(detected_regime)
            if meta:
                model_selected = meta["model_name"]
                reason = meta["reason"]
            else:
                model_selected = "GlobalGradientBoostingFallback"
                reason = f"No specialized model for '{detected_regime}'; routed to documented Global GradientBoostingRegressor fallback."
            used_fallback = True

        corrected = round(max(0.0, corrected), 2)
        abs_corr = round(corrected - raw_nwp, 2)
        pct_corr = round(((corrected - raw_nwp) / raw_nwp) * 100.0, 1) if raw_nwp >= 0.5 else None

        return CorrectionResult(
            original_nwp_rainfall_mm=round(raw_nwp, 2),
            corrected_rainfall_mm=corrected,
            absolute_correction_mm=abs_corr,
            percentage_correction_pct=pct_corr,
            model_selected=model_selected,
            selection_reason=reason,
            used_fallback=used_fallback,
            regime_used=detected_regime,
            baseline_linear_mm=round(lin_mm, 2),
            baseline_quantile_mapping_mm=round(qm_mm, 2),
            global_rf_mm=round(rf_mm, 2),
            global_gbr_mm=round(gbr_mm, 2),
        )

    def predict_batch(self, df: pd.DataFrame, regimes: List[str]) -> List[CorrectionResult]:
        if df.empty:
            return []
        raw_arr = pd.to_numeric(df["nwp_rainfall_mm"], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)
        lin_arr = self.linear_corrector.predict(raw_arr) if self.is_trained else raw_arr
        qm_arr = self.quantile_mapper.predict(raw_arr) if self.is_trained else raw_arr

        X_all = engineer_features(df)[ENGINEERED_FEATURE_COLUMNS]
        rf_arr = np.clip(self.global_rf.predict(X_all), 0.0, None) if self.global_rf is not None else lin_arr
        gbr_arr = np.clip(self.global_gbr.predict(X_all), 0.0, None) if self.global_gbr is not None else lin_arr

        corr_arr = gbr_arr.copy()
        reg_series = pd.Series(regimes)
        for reg, reg_pipe in self.regime_models.items():
            mask = (reg_series == reg).values
            if mask.any():
                corr_arr[mask] = np.clip(reg_pipe.predict(X_all.iloc[mask]), 0.0, None)

        results: List[CorrectionResult] = []
        for idx, reg in enumerate(regimes):
            raw_nwp = float(raw_arr[idx])
            if reg in self.regime_models:
                meta = self.regime_metadata[reg]
                model_selected = meta["model_name"]
                reason = meta["reason"]
                used_fallback = False
            else:
                meta = self.regime_metadata.get(reg)
                if meta:
                    model_selected = meta["model_name"]
                    reason = meta["reason"]
                else:
                    model_selected = "GlobalGradientBoostingFallback"
                    reason = f"No specialized model for '{reg}'; routed to documented Global GradientBoostingRegressor fallback."
                used_fallback = True

            corrected = round(max(0.0, float(corr_arr[idx])), 2)
            abs_corr = round(corrected - raw_nwp, 2)
            pct_corr = round(((corrected - raw_nwp) / raw_nwp) * 100.0, 1) if raw_nwp >= 0.5 else None

            results.append(CorrectionResult(
                original_nwp_rainfall_mm=round(raw_nwp, 2),
                corrected_rainfall_mm=corrected,
                absolute_correction_mm=abs_corr,
                percentage_correction_pct=pct_corr,
                model_selected=model_selected,
                selection_reason=reason,
                used_fallback=used_fallback,
                regime_used=reg,
                baseline_linear_mm=round(float(lin_arr[idx]), 2),
                baseline_quantile_mapping_mm=round(float(qm_arr[idx]), 2),
                global_rf_mm=round(float(rf_arr[idx]), 2),
                global_gbr_mm=round(float(gbr_arr[idx]), 2),
            ))
        return results
