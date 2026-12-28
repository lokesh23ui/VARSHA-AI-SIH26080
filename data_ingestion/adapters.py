"""
Configurable external meteorological data source adapters (IMD & ERA5).

Strictly honors access controls: never assumes public availability without checking
configured credentials/endpoints, and reports exact availability status.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass
class AdapterStatus:
    name: str
    provider: str
    configured: bool
    accessible: bool
    requires_auth: bool
    endpoint: str
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class IMDAdapter:
    """Adapter interface for India Meteorological Department (IMD) gridded/district feeds."""

    def __init__(self) -> None:
        self.endpoint = os.getenv("IMD_API_ENDPOINT", "").strip()
        self.api_key = os.getenv("IMD_API_KEY", "").strip()

    def status(self) -> AdapterStatus:
        configured = bool(self.endpoint and self.api_key)
        return AdapterStatus(
            name="IMD Gridded / District Forecast Adapter",
            provider="India Meteorological Department (IMD)",
            configured=configured,
            accessible=False,  # Verified live only when authorized credentials exist
            requires_auth=True,
            endpoint=self.endpoint or "Not configured (set IMD_API_ENDPOINT & IMD_API_KEY)",
            notes=(
                "Official IMD APIs and real-time NWP operational feeds require authorized agency credentials "
                "or institutional access (e.g., IMD Mausam / IMDLIB archival NetCDF)."
            ),
        )

    def fetch_observations(self) -> Dict[str, Any]:
        if not (self.endpoint and self.api_key):
            raise RuntimeError(
                "IMD adapter is not configured with authorized credentials (IMD_API_ENDPOINT / IMD_API_KEY). "
                "Upload IMD NetCDF/CSV archives via Dataset Management or use the clearly marked SIMULATED dataset."
            )
        raise RuntimeError(
            "Live IMD API transport requires institutional whitelisting; please ingest local IMD NetCDF/CSV files."
        )


class ERA5Adapter:
    """Adapter interface for Copernicus Climate Data Store (CDS) ERA5 reanalysis."""

    def __init__(self) -> None:
        self.url = os.getenv("CDS_ERA5_URL", "https://cds.climate.copernicus.eu/api").strip()
        self.api_key = os.getenv("CDS_API_KEY", "").strip()

    def status(self) -> AdapterStatus:
        configured = bool(self.url and self.api_key)
        return AdapterStatus(
            name="Copernicus CDS ERA5 Reanalysis Adapter",
            provider="ECMWF / Copernicus Climate Data Store",
            configured=configured,
            accessible=False,
            requires_auth=True,
            endpoint=self.url,
            notes=(
                "ERA5 atmospheric variables (u850, v850, mslp, q850, tp) require a personal CDS API token "
                "(CDS_API_KEY) and accepted Copernicus dataset terms, or local NetCDF upload."
            ),
        )

    def fetch_reanalysis(self) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(
                "ERA5 CDS_API_KEY is not configured. Upload downloaded ERA5 NetCDF (.nc) files via Dataset Management."
            )
        raise RuntimeError(
            "Remote CDS queue retrieval should be staged as NetCDF (.nc) and ingested via /api/datasets/upload."
        )


def get_data_source_status() -> List[Dict[str, Any]]:
    return [
        IMDAdapter().status().to_dict(),
        ERA5Adapter().status().to_dict(),
        {
            "name": "Local CSV / NetCDF Ingestion Engine",
            "provider": "RAINFALL PPS Modular Ingestion",
            "configured": True,
            "accessible": True,
            "requires_auth": False,
            "endpoint": "/api/datasets/upload",
            "notes": "Supports .csv and .nc (CF-compliant Xarray/NetCDF4) weather datasets with schema validation.",
        },
        {
            "name": "Simulated Demonstration Weather Generator",
            "provider": "RAINFALL PPS Synthetic Lab",
            "configured": True,
            "accessible": True,
            "requires_auth": False,
            "endpoint": "internal://synthetic_generator",
            "notes": "All generated records are explicitly tagged SIMULATED and never represented as historical IMD observations.",
        },
    ]
