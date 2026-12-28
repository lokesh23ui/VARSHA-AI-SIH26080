import React, { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import { api } from '../api/client';
import type { DistrictForecast } from '../types/rainfall';

interface IndiaRainfallMapProps {
  forecasts: DistrictForecast[];
  selectedState: string;
  selectedDistrictId?: string;
  onSelectDistrict?: (district: DistrictForecast) => void;
  heightClass?: string;
}

export function getRainfallColor(mm: number): string {
  if (mm >= 204.5) return '#7e22ce'; // Extremely Heavy (>204.4 mm)
  if (mm >= 115.6) return '#b91c1c'; // Very Heavy (115.6-204.4 mm)
  if (mm >= 64.5) return '#ea580c'; // Heavy (64.5-115.5 mm)
  if (mm >= 15.6) return '#0891b2'; // Moderate (15.6-64.4 mm)
  if (mm >= 2.5) return '#0d9488'; // Light (2.5-15.5 mm)
  return '#cbd5e1'; // Trace / No significant rain
}

export const IndiaRainfallMap: React.FC<IndiaRainfallMapProps> = ({
  forecasts,
  selectedState,
  selectedDistrictId,
  onSelectDistrict,
  heightClass = 'h-[430px]',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.GeoJSON | null>(null);

  const [geojson, setGeojson] = useState<GeoJSON.FeatureCollection | null>(null);
  const [layerMode, setLayerMode] = useState<'corrected' | 'raw'>('corrected');
  const [loadingGeo, setLoadingGeo] = useState<boolean>(true);

  const forecastById = useMemo(() => {
    const map = new Map<string, DistrictForecast>();
    for (const f of forecasts) {
      map.set(f.district_id, f);
    }
    return map;
  }, [forecasts]);

  useEffect(() => {
    let cancelled = false;
    setLoadingGeo(true);
    api
      .getGeoJson(selectedState)
      .then((data) => {
        if (!cancelled) {
          setGeojson(data);
          setLoadingGeo(false);
        }
      })
      .catch(() => {
        if (!cancelled) setLoadingGeo(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedState]);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [17.8, 79.5],
      zoom: 5,
      minZoom: 4,
      maxZoom: 11,
    });
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
    }).addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !geojson) return;

    if (layerRef.current) {
      map.removeLayer(layerRef.current);
      layerRef.current = null;
    }

    const layer = L.geoJSON(geojson, {
      style: (feature) => {
        const did = String(feature?.properties?.district_id || '');
        const fc = forecastById.get(did);
        const val = fc
          ? layerMode === 'corrected'
            ? fc.corrected_rainfall_mm
            : fc.raw_nwp_rainfall_mm
          : 0;
        const isSelected = Boolean(selectedDistrictId && did === selectedDistrictId);
        return {
          fillColor: fc ? getRainfallColor(val) : '#e2e8f0',
          weight: isSelected ? 2.6 : 0.9,
          opacity: 1,
          color: isSelected ? '#0f172a' : '#475569',
          fillOpacity: fc ? 0.72 : 0.25,
        };
      },
      onEachFeature: (feature, leafletLayer) => {
        const props = feature.properties || {};
        const did = String(props.district_id || '');
        const dname = String(props.district_name || 'Unknown');
        const sname = String(props.state_name || '');
        const fc = forecastById.get(did);

        const tooltipHtml = fc
          ? `<div style="font-size:12px;line-height:1.4">
               <strong>${dname}</strong> (${sname})<br/>
               Regime: <b>${fc.detected_regime}</b> (${fc.regime_confidence_pct}%)<br/>
               Raw NWP: ${fc.raw_nwp_rainfall_mm} mm &rarr; Corrected: <b>${fc.corrected_rainfall_mm} mm</b><br/>
               P(&gt;64.5mm): ${fc.prob_heavy_gt_64_5_pct}% | ${fc.risk_category}
             </div>`
          : `<div style="font-size:12px"><strong>${dname}</strong> (${sname})<br/>No forecast in active filter</div>`;

        leafletLayer.bindTooltip(tooltipHtml, { sticky: true });
        leafletLayer.on('click', () => {
          if (fc && onSelectDistrict) {
            onSelectDistrict(fc);
          }
        });
      },
    }).addTo(map);

    layerRef.current = layer;
    const bounds = layer.getBounds();
    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [18, 18], maxZoom: selectedState !== 'All' ? 8 : 6 });
    }
  }, [geojson, forecastById, layerMode, selectedDistrictId, selectedState, onSelectDistrict]);

  return (
    <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-200 bg-slate-50/60">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            India District-Level Rainfall Intelligence Map
          </h3>
          <p className="text-xs text-slate-500">
            Authentic district polygon boundaries (OpenStreetMap + GeoJSON) • Click any district to inspect
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 text-xs font-medium">
          <button
            onClick={() => setLayerMode('corrected')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              layerMode === 'corrected' ? 'bg-[#0F3D73] text-white' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            VARSHA Corrected
          </button>
          <button
            onClick={() => setLayerMode('raw')}
            className={`px-2.5 py-1 rounded-md transition-colors ${
              layerMode === 'raw' ? 'bg-[#0F3D73] text-white' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Raw NWP
          </button>
        </div>
      </div>

      <div className={`relative w-full ${heightClass}`}>
        <div ref={containerRef} className="h-full w-full" />
        {loadingGeo && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-white/70 text-xs font-medium text-slate-600">
            Loading authentic district polygons...
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 px-4 py-2.5 border-t border-slate-200 bg-slate-50 text-[11px] text-slate-700">
        <span className="font-semibold text-slate-800">IMD Intensity Legend (mm/day):</span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#cbd5e1] border border-slate-400" /> 0–2.4 (Trace)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#0d9488]" /> 2.5–15.5 (Light)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#0891b2]" /> 15.6–64.4 (Moderate)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#ea580c]" /> 64.5–115.5 (Heavy)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#b91c1c]" /> 115.6–204.4 (Very Heavy)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-xs bg-[#7e22ce]" /> ≥204.5 (Extremely Heavy)
        </span>
      </div>
    </div>
  );
};
