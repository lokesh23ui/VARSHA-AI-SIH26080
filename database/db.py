"""
Database persistence layer for RAINFALL PPS.

Supports:
1. Google Cloud Firestore Enterprise (used automatically in production / when
   firebase-applet-config.json or FIRESTORE_DATABASE_ID is configured and ADC is active).
2. SQLite (local fallback & offline unit-test repository, with clean repository interface
   ready for PostgreSQL via DATABASE_URL).
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional

if TYPE_CHECKING:
    import sqlite3

logger = logging.getLogger("rainfall_pps.database")

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "rainfall_pps.db"
FIREBASE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "firebase-applet-config.json"


class DatabaseRepository:
    """SQLite repository isolating SQL operations for local dev & unit testing."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")
        if self.database_url.startswith("sqlite:///"):
            raw_path = self.database_url.replace("sqlite:///", "", 1)
            self.db_path = Path(raw_path)
        elif self.database_url.startswith("postgresql"):
            raise NotImplementedError(
                "PostgreSQL backend interface is prepared via DATABASE_URL; "
                "install psycopg/sqlalchemy adapter to switch from SQLite."
            )
        else:
            self.db_path = DEFAULT_DB_PATH

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _conn(self) -> Generator["sqlite3.Connection", None, None]:
        import sqlite3

        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_format TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    data_source TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL,
                    has_observations INTEGER NOT NULL,
                    validation_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    trigger_source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    duration_ms REAL,
                    district_count INTEGER NOT NULL,
                    dominant_regime TEXT,
                    summary_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    completed_at TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    retries INTEGER NOT NULL DEFAULT 0,
                    input_summary TEXT NOT NULL,
                    output_summary TEXT NOT NULL,
                    error_message TEXT,
                    FOREIGN KEY (run_id) REFERENCES agent_runs(run_id)
                );

                CREATE TABLE IF NOT EXISTS district_forecasts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    district_id TEXT NOT NULL,
                    district_name TEXT NOT NULL,
                    state_name TEXT NOT NULL,
                    forecast_date TEXT NOT NULL,
                    raw_nwp_mm REAL NOT NULL,
                    corrected_mm REAL NOT NULL,
                    detected_regime TEXT NOT NULL,
                    regime_confidence REAL NOT NULL,
                    prob_heavy_64_5 REAL NOT NULL,
                    prob_very_heavy_115_5 REAL NOT NULL,
                    prob_extreme_204_4 REAL NOT NULL,
                    risk_category TEXT NOT NULL,
                    model_selected TEXT NOT NULL,
                    is_simulated INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_forecasts_run_district
                ON district_forecasts(run_id, district_id);
                """
            )

    def register_dataset(
        self,
        dataset_id: str,
        name: str,
        file_path: str,
        file_format: str,
        row_count: int,
        data_source: str,
        is_simulated: bool,
        has_observations: bool,
        validation_report: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO datasets
                (id, name, file_path, file_format, row_count, data_source, is_simulated, has_observations, validation_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    name,
                    file_path,
                    file_format,
                    row_count,
                    data_source,
                    int(is_simulated),
                    int(has_observations),
                    json.dumps(validation_report),
                    now,
                ),
            )

    def list_datasets(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["is_simulated"] = bool(d["is_simulated"])
            d["has_observations"] = bool(d["has_observations"])
            d["validation"] = json.loads(d.pop("validation_json"))
            out.append(d)
        return out

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["is_simulated"] = bool(d["is_simulated"])
        d["has_observations"] = bool(d["has_observations"])
        d["validation"] = json.loads(d.pop("validation_json"))
        return d

    def save_agent_run(
        self,
        run_id: str,
        trigger_source: str,
        status: str,
        started_at: str,
        completed_at: str,
        duration_ms: float,
        district_count: int,
        dominant_regime: str,
        summary: Dict[str, Any],
        agent_logs: List[Dict[str, Any]],
        district_forecasts: List[Dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_runs
                (run_id, trigger_source, status, started_at, completed_at, duration_ms, district_count, dominant_regime, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    trigger_source,
                    status,
                    started_at,
                    completed_at,
                    duration_ms,
                    district_count,
                    dominant_regime,
                    json.dumps(summary),
                ),
            )
            for log in agent_logs:
                conn.execute(
                    """
                    INSERT INTO agent_logs
                    (run_id, agent_name, status, started_at, completed_at, duration_ms, retries, input_summary, output_summary, error_message)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        log["agent_name"],
                        log["status"],
                        log["started_at"],
                        log["completed_at"],
                        log["duration_ms"],
                        log.get("retries", 0),
                        log["input_summary"],
                        log["output_summary"],
                        log.get("error_message"),
                    ),
                )
            for fc in district_forecasts:
                conn.execute(
                    """
                    INSERT INTO district_forecasts
                    (run_id, district_id, district_name, state_name, forecast_date, raw_nwp_mm, corrected_mm,
                     detected_regime, regime_confidence, prob_heavy_64_5, prob_very_heavy_115_5, prob_extreme_204_4,
                     risk_category, model_selected, is_simulated, payload_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        fc["district_id"],
                        fc["district_name"],
                        fc["state_name"],
                        fc.get("date", now[:10]),
                        fc["raw_nwp_rainfall_mm"],
                        fc["corrected_rainfall_mm"],
                        fc["detected_regime"],
                        fc["regime_confidence_pct"],
                        fc["prob_heavy_gt_64_5_pct"],
                        fc["prob_very_heavy_gt_115_5_pct"],
                        fc["prob_extremely_heavy_gt_204_4_pct"],
                        fc["risk_category"],
                        fc["model_selected"],
                        int(fc.get("is_simulated", True)),
                        json.dumps(fc),
                        now,
                    ),
                )

    def get_latest_run(self) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM agent_runs ORDER BY started_at DESC LIMIT 1").fetchone()
        if not r:
            return None
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json"))
        return d

    def get_latest_forecasts(self, state: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if state and state.lower() != "all":
                rows = conn.execute(
                    """
                    SELECT payload_json FROM district_forecasts
                    WHERE id IN (
                        SELECT MAX(id) FROM district_forecasts
                        WHERE LOWER(state_name) = LOWER(?)
                        GROUP BY district_id
                    )
                    ORDER BY corrected_mm DESC
                    """,
                    (state,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT payload_json FROM district_forecasts
                    WHERE id IN (
                        SELECT MAX(id) FROM district_forecasts
                        GROUP BY district_id
                    )
                    ORDER BY corrected_mm DESC
                    """
                ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def get_district_latest_forecast(self, district_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute(
                "SELECT payload_json FROM district_forecasts WHERE district_id = ? ORDER BY id DESC LIMIT 1",
                (district_id,),
            ).fetchone()
        return json.loads(r["payload_json"]) if r else None

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_settings(self) -> Dict[str, Any]:
        defaults = {
            "min_regime_samples": int(os.getenv("MIN_REGIME_SAMPLES", "45")),
            "chronological_split_ratio": float(os.getenv("CHRONOLOGICAL_SPLIT_RATIO", "0.75")),
            "llm_provider": os.getenv("LLM_PROVIDER", "none"),
            "llm_enabled": bool(os.getenv("LLM_API_KEY", "").strip()),
            "imd_adapter_configured": bool(os.getenv("IMD_API_ENDPOINT", "").strip() and os.getenv("IMD_API_KEY", "").strip()),
            "era5_adapter_configured": bool(os.getenv("CDS_API_KEY", "").strip()),
            "database_engine": "SQLite (Local) / Firestore-Ready",
        }
        with self._conn() as conn:
            rows = conn.execute("SELECT key, value_json FROM system_settings").fetchall()
        for r in rows:
            defaults[r["key"]] = json.loads(r["value_json"])
        return defaults

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            for k, v in updates.items():
                if "key" in k.lower() or "secret" in k.lower() or "token" in k.lower():
                    continue
                conn.execute(
                    "INSERT OR REPLACE INTO system_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                    (k, json.dumps(v), now),
                )
        return self.get_settings()


class FirestoreRepository:
    """
    Production persistent database repository backed by Google Cloud Firestore Enterprise.
    Uses collections: datasets, agent_runs, agent_logs, latest_forecasts, system_settings.
    """

    def __init__(self, project_id: str, database_id: str) -> None:
        from google.cloud import firestore

        self.project_id = project_id
        self.database_id = database_id
        self.client = firestore.Client(project=project_id, database=database_id)
        # Verify connectivity immediately
        list(self.client.collection("system_settings").limit(1).stream())

    def register_dataset(
        self,
        dataset_id: str,
        name: str,
        file_path: str,
        file_format: str,
        row_count: int,
        data_source: str,
        is_simulated: bool,
        has_observations: bool,
        validation_report: Dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.client.collection("datasets").document(dataset_id).set({
            "id": dataset_id,
            "name": name,
            "file_path": file_path,
            "file_format": file_format,
            "row_count": int(row_count),
            "data_source": data_source,
            "is_simulated": bool(is_simulated),
            "has_observations": bool(has_observations),
            "validation": validation_report,
            "created_at": now,
        })

    def list_datasets(self) -> List[Dict[str, Any]]:
        from google.cloud import firestore

        docs = (
            self.client.collection("datasets")
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .stream()
        )
        return [d.to_dict() for d in docs]

    def get_dataset(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        snap = self.client.collection("datasets").document(dataset_id).get()
        return snap.to_dict() if snap.exists else None

    def save_agent_run(
        self,
        run_id: str,
        trigger_source: str,
        status: str,
        started_at: str,
        completed_at: str,
        duration_ms: float,
        district_count: int,
        dominant_regime: str,
        summary: Dict[str, Any],
        agent_logs: List[Dict[str, Any]],
        district_forecasts: List[Dict[str, Any]],
    ) -> None:
        self.client.collection("agent_runs").document(run_id).set({
            "run_id": run_id,
            "trigger_source": trigger_source,
            "status": status,
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_ms": float(duration_ms),
            "district_count": int(district_count),
            "dominant_regime": dominant_regime,
            "summary": summary,
        })

        # Write agent_logs in batch
        batch = self.client.batch()
        for idx, log in enumerate(agent_logs):
            doc_id = f"{run_id}_{idx:02d}"
            ref = self.client.collection("agent_logs").document(doc_id)
            batch.set(ref, {
                "run_id": run_id,
                "agent_name": log["agent_name"],
                "status": log["status"],
                "started_at": log["started_at"],
                "completed_at": log["completed_at"],
                "duration_ms": float(log["duration_ms"]),
                "retries": int(log.get("retries", 0)),
                "input_summary": log["input_summary"],
                "output_summary": log["output_summary"],
                "error_message": log.get("error_message"),
            })
        batch.commit()

        # Write latest_forecasts in chunks of 200 (below Firestore 500-op batch cap)
        now = datetime.now(timezone.utc).isoformat()
        for start in range(0, len(district_forecasts), 200):
            chunk = district_forecasts[start : start + 200]
            f_batch = self.client.batch()
            for fc in chunk:
                ref = self.client.collection("latest_forecasts").document(fc["district_id"])
                payload = dict(fc)
                payload["run_id"] = run_id
                payload["updated_at"] = now
                f_batch.set(ref, payload)
            f_batch.commit()

    def get_latest_run(self) -> Optional[Dict[str, Any]]:
        from google.cloud import firestore

        docs = list(
            self.client.collection("agent_runs")
            .order_by("started_at", direction=firestore.Query.DESCENDING)
            .limit(1)
            .stream()
        )
        return docs[0].to_dict() if docs else None

    def get_latest_forecasts(self, state: Optional[str] = None) -> List[Dict[str, Any]]:
        col = self.client.collection("latest_forecasts")
        if state and state.lower() != "all":
            # Filter locally after small collection stream to avoid case-sensitivity index gaps
            all_docs = [d.to_dict() for d in col.stream()]
            filtered = [d for d in all_docs if str(d.get("state_name", "")).lower() == state.strip().lower()]
        else:
            filtered = [d.to_dict() for d in col.stream()]
        return sorted(filtered, key=lambda x: float(x.get("corrected_rainfall_mm", 0.0)), reverse=True)

    def get_district_latest_forecast(self, district_id: str) -> Optional[Dict[str, Any]]:
        snap = self.client.collection("latest_forecasts").document(district_id).get()
        return snap.to_dict() if snap.exists else None

    def get_recent_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        from google.cloud import firestore

        docs = (
            self.client.collection("agent_logs")
            .order_by("completed_at", direction=firestore.Query.DESCENDING)
            .limit(limit)
            .stream()
        )
        return [d.to_dict() for d in docs]

    def get_settings(self) -> Dict[str, Any]:
        defaults = {
            "min_regime_samples": int(os.getenv("MIN_REGIME_SAMPLES", "45")),
            "chronological_split_ratio": float(os.getenv("CHRONOLOGICAL_SPLIT_RATIO", "0.75")),
            "llm_provider": os.getenv("LLM_PROVIDER", "none"),
            "llm_enabled": bool(os.getenv("LLM_API_KEY", "").strip()),
            "imd_adapter_configured": bool(os.getenv("IMD_API_ENDPOINT", "").strip() and os.getenv("IMD_API_KEY", "").strip()),
            "era5_adapter_configured": bool(os.getenv("CDS_API_KEY", "").strip()),
            "database_engine": f"Google Cloud Firestore Enterprise ({self.database_id})",
        }
        snap = self.client.collection("system_settings").document("config").get()
        if snap.exists:
            data = snap.to_dict() or {}
            defaults.update({k: v for k, v in data.items() if k != "updated_at"})
        defaults["database_engine"] = f"Google Cloud Firestore Enterprise ({self.database_id})"
        return defaults

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        clean = {
            k: v
            for k, v in updates.items()
            if "key" not in k.lower() and "secret" not in k.lower() and "token" not in k.lower()
        }
        clean["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.client.collection("system_settings").document("config").set(clean, merge=True)
        return self.get_settings()


_DB_SINGLETON: Optional[Any] = None


def _resolve_firestore_config() -> Optional[tuple[str, str]]:
    if os.getenv("USE_SQLITE_ONLY", "").lower() in ("1", "true", "yes"):
        return None
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    database_id = os.getenv("FIRESTORE_DATABASE_ID", "").strip()
    if FIREBASE_CONFIG_PATH.exists():
        try:
            cfg = json.loads(FIREBASE_CONFIG_PATH.read_text(encoding="utf-8"))
            project_id = project_id or str(cfg.get("projectId", "")).strip()
            database_id = database_id or str(cfg.get("firestoreDatabaseId", "")).strip()
        except Exception:
            pass
    if project_id and database_id:
        return project_id, database_id
    return None


def get_db_repository() -> Any:
    global _DB_SINGLETON
    if _DB_SINGLETON is None:
        fs_cfg = _resolve_firestore_config()
        # Use Firestore in Cloud Run (K_SERVICE) or when explicitly enabled via USE_FIRESTORE=true
        use_fs = bool(fs_cfg) and (
            bool(os.getenv("K_SERVICE"))
            or os.getenv("USE_FIRESTORE", "").lower() in ("1", "true", "yes")
        )
        if use_fs and fs_cfg is not None:
            try:
                _DB_SINGLETON = FirestoreRepository(project_id=fs_cfg[0], database_id=fs_cfg[1])
                logger.info("Connected to Google Cloud Firestore database '%s' in project '%s'.", fs_cfg[1], fs_cfg[0])
                return _DB_SINGLETON
            except Exception as exc:
                logger.warning("Firestore initialization unavailable (%s); falling back to SQLite.", exc)
        _DB_SINGLETON = DatabaseRepository()
    return _DB_SINGLETON
