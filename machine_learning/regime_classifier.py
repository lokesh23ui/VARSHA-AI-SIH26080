"""
Weather Regime Identification ML Classifier (MonsoonSense Agent Core).

Trains Random Forest and XGBoost classifiers on labeled chronological training splits,
evaluates on held-out test observations, supports uncertainty classification, and
provides a transparent rule-based fallback when core variables are missing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from .features import REGIME_FEATURE_COLUMNS, engineer_features, inspect_feature_availability

WEATHER_REGIMES: List[str] = [
    "Active Monsoon",
    "Break Monsoon",
    "Monsoon Low / Depression",
    "Orographic Rainfall",
    "Coastal Rainfall",
    "Western Disturbance",
    "Uncertain / Mixed Regime",
]


@dataclass
class RegimePrediction:
    detected_regime: str
    confidence_pct: float
    supporting_features: Dict[str, Any]
    missing_variables: List[str]
    classification_source: str
    is_uncertain: bool
    class_probabilities: Dict[str, float]
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RegimeClassifierModel:
    """Multi-model Weather Regime Classifier (Random Forest + XGBoost + Rule Fallback)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.rf_pipeline: Optional[Pipeline] = None
        self.xgb_pipeline: Optional[Pipeline] = None
        self.selected_model_name: str = "untrained"
        self.is_trained: bool = False
        self.is_simulated_training: bool = True
        self.metrics: Dict[str, Any] = {}
        self.training_samples: int = 0
        self.test_samples: int = 0

    def fit(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
        is_simulated_data: bool = True,
    ) -> Dict[str, Any]:
        labeled_train = train_df[train_df["regime_label"].notna()].copy()
        if len(labeled_train) < 30:
            raise ValueError("Insufficient labeled rows (<30) to train weather regime classifier.")

        X_train = engineer_features(labeled_train)[REGIME_FEATURE_COLUMNS]
        y_train_raw = labeled_train["regime_label"].astype(str).values
        y_train = self.label_encoder.fit_transform(y_train_raw)

        self.rf_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=180,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=1,
            )),
        ])
        self.rf_pipeline.fit(X_train, y_train)

        self.xgb_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=180,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss",
                random_state=self.random_state,
                n_jobs=1,
            )),
        ])
        self.xgb_pipeline.fit(X_train, y_train)

        self.training_samples = int(len(labeled_train))
        self.is_trained = True
        self.is_simulated_training = is_simulated_data

        eval_df = test_df[test_df["regime_label"].notna()].copy() if test_df is not None and "regime_label" in test_df.columns else labeled_train
        X_eval = engineer_features(eval_df)[REGIME_FEATURE_COLUMNS]
        y_eval_raw = eval_df["regime_label"].astype(str).values

        # Filter to known classes in label_encoder
        known_mask = np.isin(y_eval_raw, self.label_encoder.classes_)
        X_eval = X_eval.iloc[known_mask]
        y_eval = self.label_encoder.transform(y_eval_raw[known_mask])
        self.test_samples = int(len(y_eval))

        rf_pred = self.rf_pipeline.predict(X_eval)
        xgb_pred = self.xgb_pipeline.predict(X_eval)

        rf_acc = float(accuracy_score(y_eval, rf_pred))
        rf_f1 = float(f1_score(y_eval, rf_pred, average="macro", zero_division=0))
        xgb_acc = float(accuracy_score(y_eval, xgb_pred))
        xgb_f1 = float(f1_score(y_eval, xgb_pred, average="macro", zero_division=0))

        if xgb_f1 >= rf_f1:
            self.selected_model_name = "XGBoostClassifier"
            best_f1, best_acc = xgb_f1, xgb_acc
        else:
            self.selected_model_name = "RandomForestClassifier"
            best_f1, best_acc = rf_f1, rf_acc

        self.metrics = {
            "selected_model": self.selected_model_name,
            "random_forest": {"accuracy": round(rf_acc, 4), "macro_f1": round(rf_f1, 4)},
            "xgboost": {"accuracy": round(xgb_acc, 4), "macro_f1": round(xgb_f1, 4)},
            "best_accuracy": round(best_acc, 4),
            "best_macro_f1": round(best_f1, 4),
            "train_samples": self.training_samples,
            "test_samples": self.test_samples,
            "classes": list(self.label_encoder.classes_),
            "is_simulated_training": is_simulated_data,
        }
        return self.metrics

    def _rule_based_fallback(
        self,
        record: Dict[str, Any],
        present_vars: List[str],
        missing_vars: List[str],
    ) -> RegimePrediction:
        """Transparent meteorological heuristic fallback when trained model is unavailable or key vars are missing."""
        now_iso = datetime.now(timezone.utc).isoformat()
        nwp = record.get("nwp_rainfall_mm")
        ws = record.get("wind_speed_ms")
        pres = record.get("pressure_hpa")
        rh = record.get("humidity_pct")
        temp = record.get("temperature_c")
        is_coastal = bool(record.get("is_coastal", 0))
        is_orographic = bool(record.get("is_orographic", 0))

        if len(missing_vars) >= 3:
            return RegimePrediction(
                detected_regime="Uncertain / Mixed Regime",
                confidence_pct=35.0,
                supporting_features={k: record.get(k) for k in present_vars},
                missing_variables=missing_vars,
                classification_source="rule_based_fallback (insufficient atmospheric inputs)",
                is_uncertain=True,
                class_probabilities={"Uncertain / Mixed Regime": 1.0},
                timestamp=now_iso,
            )

        regime = "Uncertain / Mixed Regime"
        conf = 58.0
        if pres is not None and float(pres) <= 1000.5 and (ws is None or float(ws) >= 13.0):
            regime = "Monsoon Low / Depression"
            conf = 74.0
        elif temp is not None and float(temp) <= 21.5 and (pres is None or float(pres) >= 1007.0):
            regime = "Western Disturbance"
            conf = 68.0
        elif is_orographic and (ws is not None and float(ws) >= 10.0) and (rh is None or float(rh) >= 78.0):
            regime = "Orographic Rainfall"
            conf = 71.0
        elif (rh is not None and float(rh) < 70.0) and (ws is not None and float(ws) < 9.0):
            regime = "Break Monsoon"
            conf = 72.0
        elif is_coastal and (rh is None or float(rh) >= 75.0):
            regime = "Coastal Rainfall"
            conf = 66.0
        elif (rh is not None and float(rh) >= 78.0) and (ws is not None and float(ws) >= 11.0):
            regime = "Active Monsoon"
            conf = 70.0

        return RegimePrediction(
            detected_regime=regime,
            confidence_pct=round(conf, 1),
            supporting_features={k: record.get(k) for k in present_vars},
            missing_variables=missing_vars,
            classification_source="rule_based_fallback",
            is_uncertain=(regime == "Uncertain / Mixed Regime"),
            class_probabilities={regime: round(conf / 100.0, 3)},
            timestamp=now_iso,
        )

    def predict_one(self, record: Dict[str, Any]) -> RegimePrediction:
        now_iso = datetime.now(timezone.utc).isoformat()
        present_vars, missing_vars = inspect_feature_availability(record)

        # Do not force high-confidence ML inference when >=3 core meteorological variables are missing
        if not self.is_trained or len(missing_vars) >= 3:
            return self._rule_based_fallback(record, present_vars, missing_vars)

        df_one = pd.DataFrame([record])
        X_one = engineer_features(df_one)[REGIME_FEATURE_COLUMNS]
        pipe = self.xgb_pipeline if self.selected_model_name == "XGBoostClassifier" else self.rf_pipeline
        if pipe is None:
            return self._rule_based_fallback(record, present_vars, missing_vars)

        probs = pipe.predict_proba(X_one)[0]
        classes = list(self.label_encoder.classes_)
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        sorted_idx = np.argsort(probs)[::-1]
        top_idx = int(sorted_idx[0])
        second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top_idx

        top_prob = float(probs[top_idx])
        margin = top_prob - float(probs[second_idx]) if len(sorted_idx) > 1 else top_prob

        # Penalize confidence proportionally if 1-2 atmospheric variables were missing
        coverage_penalty = 1.0 - (0.08 * len(missing_vars))
        adjusted_conf = max(25.0, min(99.5, top_prob * 100.0 * coverage_penalty))

        # Uncertainty threshold check
        is_uncertain = top_prob < 0.42 or margin < 0.08 or classes[top_idx] == "Uncertain / Mixed Regime"
        detected = "Uncertain / Mixed Regime" if is_uncertain else classes[top_idx]

        source_prefix = (
            f"trained_ml_model ({self.selected_model_name} | demonstration_dataset)"
            if self.is_simulated_training
            else f"trained_ml_model ({self.selected_model_name})"
        )

        supporting = {
            k: record.get(k)
            for k in ["nwp_rainfall_mm", "wind_speed_ms", "wind_dir_deg", "pressure_hpa", "humidity_pct", "temperature_c", "is_coastal", "is_orographic"]
            if record.get(k) is not None
        }

        return RegimePrediction(
            detected_regime=detected,
            confidence_pct=round(adjusted_conf, 1),
            supporting_features=supporting,
            missing_variables=missing_vars,
            classification_source=source_prefix,
            is_uncertain=is_uncertain,
            class_probabilities=prob_map,
            timestamp=now_iso,
        )

    def predict_batch(self, df: pd.DataFrame) -> List[RegimePrediction]:
        if df.empty:
            return []
        now_iso = datetime.now(timezone.utc).isoformat()
        records = df.to_dict(orient="records")
        if not self.is_trained:
            return [self.predict_one(rec) for rec in records]

        pipe = self.xgb_pipeline if self.selected_model_name == "XGBoostClassifier" else self.rf_pipeline
        if pipe is None:
            return [self.predict_one(rec) for rec in records]

        X_all = engineer_features(df)[REGIME_FEATURE_COLUMNS]
        probs_all = pipe.predict_proba(X_all)
        classes = list(self.label_encoder.classes_)
        source_prefix = (
            f"trained_ml_model ({self.selected_model_name} | demonstration_dataset)"
            if self.is_simulated_training
            else f"trained_ml_model ({self.selected_model_name})"
        )

        results: List[RegimePrediction] = []
        for idx, rec in enumerate(records):
            present_vars, missing_vars = inspect_feature_availability(rec)
            if len(missing_vars) >= 3:
                results.append(self._rule_based_fallback(rec, present_vars, missing_vars))
                continue

            probs = probs_all[idx]
            prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
            sorted_idx = np.argsort(probs)[::-1]
            top_idx = int(sorted_idx[0])
            second_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top_idx
            top_prob = float(probs[top_idx])
            margin = top_prob - float(probs[second_idx]) if len(sorted_idx) > 1 else top_prob

            coverage_penalty = 1.0 - (0.08 * len(missing_vars))
            adjusted_conf = max(25.0, min(99.5, top_prob * 100.0 * coverage_penalty))
            is_uncertain = top_prob < 0.42 or margin < 0.08 or classes[top_idx] == "Uncertain / Mixed Regime"
            detected = "Uncertain / Mixed Regime" if is_uncertain else classes[top_idx]

            supporting = {
                k: rec.get(k)
                for k in ["nwp_rainfall_mm", "wind_speed_ms", "wind_dir_deg", "pressure_hpa", "humidity_pct", "temperature_c", "is_coastal", "is_orographic"]
                if rec.get(k) is not None
            }
            results.append(RegimePrediction(
                detected_regime=detected,
                confidence_pct=round(adjusted_conf, 1),
                supporting_features=supporting,
                missing_variables=missing_vars,
                classification_source=source_prefix,
                is_uncertain=is_uncertain,
                class_probabilities=prob_map,
                timestamp=now_iso,
            ))
        return results
