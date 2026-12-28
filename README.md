# RAINFALL PPS — VARSHA AI

**Agentic Regime-Aware Rainfall Forecast Intelligence**  
*SIH26080 | Ministry of Earth Sciences | Smart Automation*

RAINFALL PPS is an end-to-end multi-agent meteorological post-processing platform that classifies prevailing Indian monsoon weather regimes, applies regime-specific AI bias correction, computes calibrated IMD exceedance probabilities, verifies skill chronologically against traditional baselines, and visualizes district-level risk on an interactive OpenStreetMap choropleth.

> **Scientific & Experimental Notice:** Built-in demonstration datasets are explicitly tagged `SIMULATED_DEMONSTRATION`. All advisories are experimental decision-support outputs and are **not** official IMD forecasts or government warnings.

---

## Key Capabilities

- **5 Specialized Agents + Varsha Orchestrator:** `MonsoonSense`, `RainCorrect`, `RainRisk`, `VerifyAI`, and `DistrictGuard` sharing a structured `WorkflowState` with SQLite execution logs, retry handling, and live telemetry.
- **ML Pipeline:**
  - Regime identification using **Random Forest** & **XGBoost** across 7 regimes (`Active Monsoon`, `Break Monsoon`, `Monsoon Low / Depression`, `Orographic Rainfall`, `Coastal Rainfall`, `Western Disturbance`, `Uncertain / Mixed Regime`).
  - Adaptive rainfall correction comparing **Linear Bias Correction**, **Quantile Mapping**, **Random Forest Regression**, **Gradient Boosting Regression**, and **Regime-Specific Models** (with automatic documented fallback when sample size `< 45`).
  - **Quantile Regression** probabilistic forecasts for IMD thresholds (`>64.5 mm`, `>115.5 mm`, `>204.4 mm`) with guaranteed monotonicity and Brier score calibration.
- **Data Ingestion:** Upload `.csv` or `.nc` (NetCDF via Xarray) files with schema validation, missing-value detection, and configurable IMD/ERA5 adapters.
- **Interactive India Map:** Real district polygon boundaries across 248 districts in 9 prioritized states (`Tamil Nadu`, `Kerala`, `Karnataka`, `Andhra Pradesh`, `Telangana`, `Maharashtra`, `Odisha`, `West Bengal`, `Assam`).

---

## Project Structure

```
rainfall-pps/
├── agents/               # BaseAgent, 5 specialized agents, VarshaOrchestrator
├── backend/              # FastAPI REST API + Pydantic schemas
├── data_ingestion/       # CSV/NetCDF ingestion, IMD/ERA5 adapters, synthetic generator
├── database/             # SQLite repository (PostgreSQL-ready abstraction)
├── datasets/             # Simulated CSV & NetCDF demo datasets + uploads
├── documentation/        # Technical architecture & methodology docs
├── frontend/             # React 18+ TypeScript, Vite, Tailwind CSS, Recharts, Leaflet
├── geographical_data/    # Authentic India district GeoJSON + catalog
├── machine_learning/     # Feature engineering, regime classifier, correction & quantile engines
├── models/               # Serialized Joblib ML bundle & model registry JSON
├── tests/                # Pytest end-to-end verification suite
└── verification/         # Chronological held-out evaluation (MAE, RMSE, MBE, POD, FAR, CSI)
```

---

## Setup & Startup Instructions

### 1. Backend Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Swagger API docs are served at `http://localhost:8000/docs`.

### 2. Frontend Setup
```bash
npm --prefix frontend install
npm --prefix frontend run dev -- --host 0.0.0.0 --port 5173
```
Open `http://localhost:5173` (Vite automatically proxies `/api/*` to FastAPI on port `8000`).

### 3. Run Automated Tests
```bash
.venv/bin/pytest tests -v
```
