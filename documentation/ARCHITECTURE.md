# RAINFALL PPS (VARSHA AI) — Technical Architecture & Scientific Methodology

**Problem Statement:** SIH26080 — Ministry of Earth Sciences (Smart Automation)  
**Title:** Regime-Aware AI Post-Processing of Monsoon Rainfall Forecasts

---

## 1. Scientific Rationale: Why Regime-Aware Correction Beats Universal Bias Correction

Numerical Weather Prediction (NWP) models exhibit **state-dependent systematic errors** across Indian monsoon synoptic regimes:

- **Break Monsoon:** Coarse NWP models often produce wet-drizzle overprediction (+40% to +70% positive bias). A universal multiplicative bias corrector calibrated on monsoon-season means amplifies Break Monsoon errors.
- **Monsoon Low / Depression & Orographic Rainfall:** Parameterized convection and smoothed topography cause systematic underestimation of extreme rainfall cores along the Western Ghats, Northeast hills, and Bay of Bengal depression tracks.
- **Coastal Rainfall & Western Disturbances:** Driven by distinct land–sea thermal gradients and mid-latitude troughs.

**VARSHA AI** first identifies the prevailing synoptic weather regime using **MonsoonSense**, then routes each forecast to a regime-specialized regression model (**RainCorrect**) — or to a documented global fallback when historical samples are insufficient (`n < MIN_REGIME_SAMPLES`).

---

## 2. Multi-Agent Architecture

| Agent | Responsibility | Core Technology |
| :--- | :--- | :--- |
| **Varsha Orchestrator** | Validates input batches, manages shared `WorkflowState`, tracks retries/timings, persists runs to SQLite | Python async/sync coordinator + `DatabaseRepository` |
| **MonsoonSense Agent** | Classifies 7 regimes with confidence scores & missing-variable diagnostics | Random Forest & XGBoost + rule fallback |
| **RainCorrect Agent** | Compares Linear Bias, Quantile Mapping, Global RF, Global GBR, and Regime-Specific models | Scikit-learn + XGBoost + empirical QM |
| **RainRisk Agent** | Produces monotonic exceedance probabilities for IMD thresholds (`>64.5`, `>115.5`, `>204.4 mm`) | Quantile Regression (`loss='quantile'`) |
| **VerifyAI Agent** | Evaluates Raw NWP vs Traditional Bias vs VARSHA AI on chronological held-out test splits | MAE, RMSE, MBE, POD, FAR, CSI |
| **DistrictGuard Agent** | Synthesizes experimental district-level risk explanations with clear non-IMD disclaimers | Deterministic meteorological templates (optional LLM enrichment) |

---

## 3. Data Integrity & Verification Safeguards

1. **Zero Data Leakage:** Training and verification strictly use chronological splits (`75%` earliest dates for training; `25%` latest held-out dates for verification). Imputers and scalers are fitted inside scikit-learn `Pipeline` objects on training rows only.
2. **Physical Constraints:** All rainfall predictions are clipped `>= 0.0 mm`. Exceedance probabilities remain within `0–100%` and satisfy `P(>64.5) >= P(>115.5) >= P(>204.4)`.
3. **Missing-Variable Honesty:** Atmospheric inputs are never fabricated; when `>= 3` core variables are missing, MonsoonSense falls back transparently and flags reduced coverage.
4. **Authentic Geography:** District polygons and centroids are extracted directly from `geographical_data/india_districts.geojson` (248 districts across 9 prioritized states).
5. **Simulated Data Disclosure:** Demonstration datasets are explicitly labeled `SIMULATED_DEMONSTRATION` (`is_simulated=True`) and never presented as official IMD historical observations.
