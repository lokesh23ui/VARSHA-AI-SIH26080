import React, { useEffect, useState } from 'react';
import { DistrictDetailCard } from '../components/DistrictDetailCard';
import { IndiaRainfallMap } from '../components/IndiaRainfallMap';
import type { DistrictForecast } from '../types/rainfall';

interface DistrictMapViewProps {
  forecasts: DistrictForecast[];
  states: string[];
  selectedState: string;
  onChangeState: (state: string) => void;
}

export const DistrictMapView: React.FC<DistrictMapViewProps> = ({
  forecasts,
  states,
  selectedState,
  onChangeState,
}) => {
  const [selectedDistrict, setSelectedDistrict] = useState<DistrictForecast | null>(
    forecasts[0] || null
  );

  useEffect(() => {
    if (forecasts.length > 0 && (!selectedDistrict || !forecasts.some((f) => f.district_id === selectedDistrict.district_id))) {
      setSelectedDistrict(forecasts[0]);
    }
  }, [forecasts, selectedDistrict]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-white p-4">
        <div className="text-xs font-semibold text-slate-700">Geographical Filters:</div>
        <select
          value={selectedState}
          onChange={(e) => onChangeState(e.target.value)}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-800"
        >
          <option value="All">All 9 Prioritized States</option>
          {states.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        <select
          value={selectedDistrict?.district_id || ''}
          onChange={(e) => {
            const found = forecasts.find((f) => f.district_id === e.target.value);
            if (found) setSelectedDistrict(found);
          }}
          className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-800 min-w-[220px]"
        >
          {forecasts.map((f) => (
            <option key={f.district_id} value={f.district_id}>
              {f.district_name} ({f.state_name}) — {f.corrected_rainfall_mm.toFixed(1)} mm
            </option>
          ))}
        </select>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7">
          <IndiaRainfallMap
            forecasts={forecasts}
            selectedState={selectedState}
            selectedDistrictId={selectedDistrict?.district_id}
            onSelectDistrict={setSelectedDistrict}
            heightClass="h-[540px]"
          />
        </div>
        <div className="xl:col-span-5 space-y-4">
          <DistrictDetailCard district={selectedDistrict} />
        </div>
      </div>
    </div>
  );
};
