"""
End-to-End ML Training, Persistence, and Inference Pipeline.
Manages chronological train/test splits, model serialization via Joblib,
regime-specific model inspection, and dataset retraining.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from data_ingestion.synthetic_generator import DATASETS_DIR, save_demonstration_datasets
from verification.verifier import VerificationEngine

from .correction_engine import AdaptiveCorrectionEngine
from .probabilistic_engine import ProbabilisticRainEngine
from .regime_classifier import RegimeClassifierModel

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BUNDLE_PATH = MODELS_DIR / "varsha_ml_bundle.joblib"
METADATA_PATH = MODELS_DIR / "model_registry.json"


class TrainingPipeline:
    """Coordinates regime classification, adaptive correction, quantile probabilities, and verification."""

    def __init__(
        self,
        min_regime_samples: int = int(os.getenv("MIN_REGIME_SAMPLES", "45")),
        split_ratio: float = float(os.getenv("CHRONOLOGICAL_SPLIT_RATIO", "0.75")),
        random_state: int = int(os.getenv("RANDOM_SEED", "42")),
    ) -> None:
        self.min_regime_samples = min_regime_samples
        self.split_ratio = split_ratio
        self.random_state = random_state

        self.regime_classifier = RegimeClassifierModel(random_state=random_state)
        self.correction_engine = AdaptiveCorrectionEngine(
            min_regime_samples=min_regime_samples,
            random_state=random_state,
        )
        self.probabilistic_engine = ProbabilisticRainEngine(random_state=random_state)
        self.verifier = VerificationEngine()

        self.last_verification_report: Optional[Dict[str, Any]] = None
        self.registry_info: Dict[str, Any] = {}

    def train_and_evaluate(
        self,
        df: pd.DataFrame,
        dataset_name: str = "simulated_monsoon_historical.csv",
        data_source: str = "SIMULATED_DEMONSTRATION",
        is_simulated: bool = True,
        save_artifacts: bool = True,
    ) -> Dict[str, Any]:
        if df.empty or len(df) < 60:
            raise ValueError("Dataset must contain at least 60 rows for chronological train/test evaluation.")
        if "observed_rainfall_mm" not in df.columns or df["observed_rainfall_mm"].notna().sum() < 50:
            raise ValueError("Dataset must contain paired 'observed_rainfall_mm' values (>=50 non-null rows).")

        work = df[df["nwp_rainfall_mm"].notna() & df["observed_rainfall_mm"].notna()].copy()
        if "date" in work.columns:
            work["_dt"] = pd.to_datetime(work["date"], errors="coerce")
            work = work.sort_values("_dt").drop(columns=["_dt"]).reset_index(drop=True)

        split_idx = int(len(work) * self.split_ratio)
        split_idx = max(40, min(len(work) - 15, split_idx))

        train_df = work.iloc[:split_idx].copy()
        test_df = work.iloc[split_idx:].copy()

        train_dates = train_df["date"].astype(str) if "date" in train_df.columns else pd.Series(["N/A"])
        train_date_range = f"{train_dates.min()} to {train_dates.max()}"

        # 1. Train Regime Classifier if regime labels exist
        if "regime_label" in train_df.columns and train_df["regime_label"].notna().sum() >= 30:
            clf_metrics = self.regime_classifier.fit(train_df, test_df, is_simulated_data=is_simulated)
            train_regimes = train_df["regime_label"].fillna("Uncertain / Mixed Regime").astype(str).tolist()
            # On test set, predict regimes dynamically using MonsoonSense (no label leakage!)
            test_regime_preds = self.regime_classifier.predict_batch(test_df)
            test_regimes = [r.detected_regime for r in test_regime_preds]
        else:
            # Rule-based regime assignment on training if unlabeled dataset was uploaded
            train_preds = [self.regime_classifier.predict_one(rec) for rec in train_df.to_dict(orient="records")]
            train_regimes = [r.detected_regime for r in train_preds]
            train_df["regime_label"] = train_regimes
            test_preds = [self.regime_classifier.predict_one(rec) for rec in test_df.to_dict(orient="records")]
            test_regimes = [r.detected_regime for r in test_preds]
            clf_metrics = {
                "selected_model": "rule_based_fallback (no regime_label column)",
                "train_samples": len(train_df),
                "test_samples": len(test_df),
                "is_simulated_training": is_simulated,
            }

        # 2. Train Adaptive Correction Engine strictly on train_df
        corr_summary = self.correction_engine.fit(train_df)

        # Generate in-sample train & out-of-sample test corrections
        train_corr_res = self.correction_engine.predict_batch(train_df, train_regimes)
        train_corr_mm = np.array([c.corrected_rainfall_mm for c in train_corr_res], dtype=float)

        test_corr_res = self.correction_engine.predict_batch(test_df, test_regimes)
        test_raw_mm = np.array([c.original_nwp_rainfall_mm for c in test_corr_res], dtype=float)
        test_lin_mm = np.array([c.baseline_linear_mm for c in test_corr_res], dtype=float)
        test_qm_mm = np.array([c.baseline_quantile_mapping_mm for c in test_corr_res], dtype=float)
        test_rf_mm = np.array([c.global_rf_mm for c in test_corr_res], dtype=float)
        test_ai_mm = np.array([c.corrected_rainfall_mm for c in test_corr_res], dtype=float)

        # 3. Train Probabilistic Quantile Engine and evaluate calibration on held-out test_df
        prob_cal = self.probabilistic_engine.fit(
            train_df=train_df,
            train_corrected_mm=train_corr_mm,
            train_regimes=train_regimes,
            test_df=test_df,
            test_corrected_mm=test_ai_mm,
            test_regimes=test_regimes,
        )

        # 4. Run Scientific Verification on held-out test_df
        verif_report = self.verifier.evaluate(
            test_df=test_df,
            raw_nwp=test_raw_mm,
            traditional_linear=test_lin_mm,
            quantile_mapping=test_qm_mm,
            global_rf=test_rf_mm,
            regime_aware_ai=test_ai_mm,
            regimes=test_regimes,
            train_size=len(train_df),
            train_date_range=train_date_range,
            data_source=data_source,
            is_simulated=is_simulated,
        )
        self.last_verification_report = verif_report

        trained_at = datetime.now(timezone.utc).isoformat()
        self.registry_info = {
            "trained_at": trained_at,
            "dataset_name": dataset_name,
            "data_source": data_source,
            "is_simulated": is_simulated,
            "chronological_split_ratio": self.split_ratio,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "regime_classifier": clf_metrics,
            "correction_engine": corr_summary,
            "probabilistic_calibration": prob_cal,
            "verification_summary": verif_report["summary"],
        }

        if save_artifacts:
            self.save()

        return {
            "registry": self.registry_info,
            "verification_report": verif_report,
        }

    def save(self) -> None:
        target_dir = MODELS_DIR
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            test_write = target_dir / ".write_test"
            test_write.write_text("ok", encoding="utf-8")
            test_write.unlink(missing_ok=True)
        except OSError:
            target_dir = Path("/tmp/varsha_models")
            target_dir.mkdir(parents=True, exist_ok=True)

        bundle = {
            "regime_classifier": self.regime_classifier,
            "correction_engine": self.correction_engine,
            "probabilistic_engine": self.probabilistic_engine,
            "last_verification_report": self.last_verification_report,
            "registry_info": self.registry_info,
        }
        joblib.dump(bundle, target_dir / "varsha_ml_bundle.joblib")
        with (target_dir / "model_registry.json").open("w", encoding="utf-8") as f:
            json.dump(self.registry_info, f, indent=2)

    def load_or_initialize(self) -> None:
        tmp_bundle = Path("/tmp/varsha_models/varsha_ml_bundle.joblib")
        for candidate in (tmp_bundle, BUNDLE_PATH):
            if candidate.exists():
                try:
                    bundle = joblib.load(candidate)
                    self.regime_classifier = bundle["regime_classifier"]
                    self.correction_engine = bundle["correction_engine"]
                    self.probabilistic_engine = bundle["probabilistic_engine"]
                    self.last_verification_report = bundle.get("last_verification_report")
                    self.registry_info = bundle.get("registry_info", {})
                    return
                except Exception:
                    pass

        hist_csv = DATASETS_DIR / "simulated_monsoon_historical.csv"
        if not hist_csv.exists():
            hist_csv, _, _ = save_demonstration_datasets()
        df = pd.read_csv(hist_csv)
        self.train_and_evaluate(
            df=df,
            dataset_name=hist_csv.name,
            data_source="SIMULATED_DEMONSTRATION",
            is_simulated=True,
            save_artifacts=True,
        )


import threading

_PIPELINE_SINGLETON: Optional[TrainingPipeline] = None
_PIPELINE_LOCK = threading.Lock()


def get_training_pipeline() -> TrainingPipeline:
    global _PIPELINE_SINGLETON
    if _PIPELINE_SINGLETON is None:
        with _PIPELINE_LOCK:
            if _PIPELINE_SINGLETON is None:
                inst = TrainingPipeline()
                inst.load_or_initialize()
                _PIPELINE_SINGLETON = inst
    return _PIPELINE_SINGLETON
