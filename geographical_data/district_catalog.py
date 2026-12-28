"""
Authentic India District Geographical Catalog.

Reads official district polygon geometries from geographical_data/india_districts.geojson
without inventing coordinates or boundaries. Computes true polygon centroids via the
shoelace formula and provides fast district/state metadata + GeoJSON filtering.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GEOJSON_PATH = Path(__file__).resolve().parent / "india_districts.geojson"

PRIORITY_STATES: List[str] = [
    "Tamil Nadu",
    "Kerala",
    "Karnataka",
    "Andhra Pradesh",
    "Telangana",
    "Maharashtra",
    "Odisha",
    "West Bengal",
    "Assam",
]

STATE_ABBR: Dict[str, str] = {
    "Tamil Nadu": "TN",
    "Kerala": "KL",
    "Karnataka": "KA",
    "Andhra Pradesh": "AP",
    "Telangana": "TG",
    "Maharashtra": "MH",
    "Odisha": "OD",
    "West Bengal": "WB",
    "Assam": "AS",
}

# Authentic meteorological/topographic zone hints for known coastal & Western Ghats belts
COASTAL_DISTRICTS = {
    "Chennai", "Tiruvallur", "Chengalpattu", "Kanchipuram", "Viluppuram", "Cuddalore",
    "Mayiladuthurai", "Nagapattinam", "Thiruvarur", "Thanjavur", "Pudukkottai",
    "Ramanathapuram", "Thoothukudi", "Tirunelveli", "Kanniyakumari",
    "Thiruvananthapuram", "Kollam", "Alappuzha", "Ernakulam", "Thrissur",
    "Malappuram", "Kozhikode", "Kannur", "Kasaragod",
    "Dakshina Kannada", "Udupi", "Uttara Kannada",
    "Mumbai", "Mumbai Suburban", "Thane", "Palghar", "Raigad", "Ratnagiri", "Sindhudurg",
    "Srikakulam", "Vizianagaram", "Visakhapatnam", "Anakapalli", "Kakinada",
    "Konaseema", "East Godavari", "West Godavari", "Krishna", "Bapatla", "Prakasam",
    "Sri Potti Sriramulu Nellore", "Tirupati", "Nellore",
    "Ganjam", "Puri", "Khordha", "Jagatsinghapur", "Kendrapara", "Bhadrak", "Baleshwar",
    "South 24 Parganas", "North 24 Parganas", "Purba Medinipur", "Kolkata", "Haora",
}

OROGRAPHIC_DISTRICTS = {
    "Idukki", "Wayanad", "Pathanamthitta", "Kottayam", "Palakkad",
    "Nilgiris", "Coimbatore", "Theni", "Dindigul", "Tiruppur",
    "Kodagu", "Chikkamagaluru", "Shivamogga", "Hassan", "Belagavi",
    "Satara", "Pune", "Kolhapur", "Nashik", "Raigad", "Ratnagiri", "Sindhudurg",
    "Dima Hasao", "Karbi Anglong", "West Karbi Anglong", "Kokrajhar", "Baksa",
    "Darjeeling", "Kalimpong", "Jalpaiguri", "Alipurduar",
    "Koraput", "Kandhamal", "Rayagada", "Malkangiri",
}


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _ring_area_and_centroid(ring: List[List[float]]) -> Tuple[float, float, float]:
    """Compute signed area and centroid (lon, lat) of a closed linear ring using shoelace formula."""
    if len(ring) < 3:
        if not ring:
            return 0.0, 0.0, 0.0
        avg_x = sum(p[0] for p in ring) / len(ring)
        avg_y = sum(p[1] for p in ring) / len(ring)
        return 1e-6, avg_x, avg_y

    area2 = 0.0
    cx = 0.0
    cy = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross

    if abs(area2) < 1e-12:
        avg_x = sum(p[0] for p in ring) / len(ring)
        avg_y = sum(p[1] for p in ring) / len(ring)
        return 1e-6, avg_x, avg_y

    area = area2 * 0.5
    return abs(area), cx / (3.0 * area2), cy / (3.0 * area2)


def _geometry_centroid(geometry: Dict[str, Any]) -> Tuple[float, float]:
    """Compute true area-weighted centroid (lat, lon) from GeoJSON Polygon or MultiPolygon."""
    gtype = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if gtype == "Polygon" and coords:
        _, cx, cy = _ring_area_and_centroid(coords[0])
        return round(cy, 5), round(cx, 5)
    if gtype == "MultiPolygon" and coords:
        total_area = 0.0
        weighted_x = 0.0
        weighted_y = 0.0
        for poly in coords:
            if poly and poly[0]:
                area, cx, cy = _ring_area_and_centroid(poly[0])
                total_area += area
                weighted_x += area * cx
                weighted_y += area * cy
        if total_area > 0:
            return round(weighted_y / total_area, 5), round(weighted_x / total_area, 5)
    return 20.5937, 78.9629


@dataclass(frozen=True)
class DistrictInfo:
    district_id: str
    district_name: str
    state_name: str
    state_abbr: str
    dt_code: str
    st_code: str
    latitude: float
    longitude: float
    is_priority: bool
    is_coastal: bool
    is_orographic: bool
    climate_zone: str
    geometry_source: str = "india_districts.geojson (authentic boundary polygons)"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DistrictCatalog:
    """In-memory catalog of Indian districts backed by real GeoJSON boundaries."""

    def __init__(self, geojson_path: Path = GEOJSON_PATH) -> None:
        if not geojson_path.exists():
            raise FileNotFoundError(f"District GeoJSON not found at {geojson_path}")
        with geojson_path.open("r", encoding="utf-8") as f:
            raw_geojson = json.load(f)

        self._features: List[Dict[str, Any]] = []
        self._districts: Dict[str, DistrictInfo] = {}
        self._feature_by_id: Dict[str, Dict[str, Any]] = {}
        self._by_name_state: Dict[Tuple[str, str], str] = {}

        seen_ids: Dict[str, int] = {}
        for feat in raw_geojson.get("features", []):
            props = feat.get("properties", {})
            state_name = str(props.get("st_nm") or "").strip()
            district_name = str(props.get("district") or "").strip()
            if not state_name or not district_name:
                continue

            abbr = STATE_ABBR.get(state_name, _slugify(state_name)[:3].upper())
            base_id = f"{abbr.lower()}_{_slugify(district_name)}"
            if base_id in seen_ids:
                seen_ids[base_id] += 1
                district_id = f"{base_id}_{seen_ids[base_id]}"
            else:
                seen_ids[base_id] = 1
                district_id = base_id

            lat, lon = _geometry_centroid(feat.get("geometry", {}))
            is_priority = state_name in PRIORITY_STATES
            is_coastal = district_name in COASTAL_DISTRICTS
            is_orographic = district_name in OROGRAPHIC_DISTRICTS

            if is_orographic and is_coastal:
                climate_zone = "Coastal-Orographic Windward"
            elif is_orographic:
                climate_zone = "Orographic / Highland"
            elif is_coastal:
                climate_zone = "Coastal Plains"
            elif state_name == "Assam":
                climate_zone = "Brahmaputra-Barak Valley"
            else:
                climate_zone = "Peninsular / Interior Plains"

            info = DistrictInfo(
                district_id=district_id,
                district_name=district_name,
                state_name=state_name,
                state_abbr=abbr,
                dt_code=str(props.get("dt_code") or ""),
                st_code=str(props.get("st_code") or ""),
                latitude=lat,
                longitude=lon,
                is_priority=is_priority,
                is_coastal=is_coastal,
                is_orographic=is_orographic,
                climate_zone=climate_zone,
            )

            enriched_props = dict(props)
            enriched_props["district_id"] = district_id
            enriched_props["state_name"] = state_name
            enriched_props["district_name"] = district_name
            enriched_props["latitude"] = lat
            enriched_props["longitude"] = lon
            enriched_props["is_priority"] = is_priority
            enriched_props["climate_zone"] = climate_zone

            enriched_feat = {
                "type": "Feature",
                "properties": enriched_props,
                "geometry": feat["geometry"],
            }
            self._features.append(enriched_feat)
            self._districts[district_id] = info
            self._feature_by_id[district_id] = enriched_feat
            self._by_name_state[(state_name.lower(), district_name.lower())] = district_id

    def list_districts(
        self,
        state: Optional[str] = None,
        priority_only: bool = True,
    ) -> List[DistrictInfo]:
        items = list(self._districts.values())
        if priority_only:
            items = [d for d in items if d.is_priority]
        if state and state.lower() != "all":
            items = [d for d in items if d.state_name.lower() == state.strip().lower()]
        return sorted(items, key=lambda d: (d.state_name, d.district_name))

    def list_states(self, priority_only: bool = True) -> List[str]:
        if priority_only:
            return list(PRIORITY_STATES)
        return sorted({d.state_name for d in self._districts.values()})

    def get_district(self, district_id: str) -> Optional[DistrictInfo]:
        return self._districts.get(district_id)

    def find_by_name(self, district_name: str, state_name: Optional[str] = None) -> Optional[DistrictInfo]:
        dn = district_name.strip().lower()
        if state_name:
            did = self._by_name_state.get((state_name.strip().lower(), dn))
            if did:
                return self._districts.get(did)
        for d in self._districts.values():
            if d.district_name.lower() == dn:
                return d
        return None

    def get_geojson(
        self,
        state: Optional[str] = None,
        priority_only: bool = True,
    ) -> Dict[str, Any]:
        selected: List[Dict[str, Any]] = []
        for feat in self._features:
            props = feat["properties"]
            if priority_only and not props.get("is_priority"):
                continue
            if state and state.lower() != "all":
                if props.get("state_name", "").lower() != state.strip().lower():
                    continue
            selected.append(feat)
        return {
            "type": "FeatureCollection",
            "features": selected,
            "metadata": {
                "count": len(selected),
                "source": "india_districts.geojson",
                "priority_only": priority_only,
                "state_filter": state or "All",
            },
        }


@lru_cache(maxsize=1)
def get_district_catalog() -> DistrictCatalog:
    return DistrictCatalog()
