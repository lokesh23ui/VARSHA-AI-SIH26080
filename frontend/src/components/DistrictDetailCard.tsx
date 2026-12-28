import React from 'react';
import { AlertTriangle, CheckCircle2, Info, MapPin } from 'lucide-react';
import type { DistrictForecast } from '../types/rainfall';

interface DistrictDetailCardProps {
  district: DistrictForecast | null;
}

export const DistrictDetailCard: React.FC<DistrictDetailCardProps> = ({ district }) => {
  if (!district) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-5 text-sm text-slate-500">
        Select any district on the map or table to inspect regime classification, adaptive correction,
        and exceedance probability intelligence.
      </div>
    );
  }

  const delta = district.corrected_rainfall_mm - district.raw_nwp_rainfall_mm;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <div className="flex items-center gap-2">
            <MapPin className="h-4 w-4 text-[#0F3D73]" />
            <h4 className="text-base font-bold text-slate-900">
              {district.district_name}, {district.state_name}
            </h4>
          </div>
          <p className="text-xs text-slate-500 mt-0.5 font-mono">
            {district.latitude.toFixed(3)}°N, {district.longitude.toFixed(3)}°E • {district.date} •{' '}
            {district.is_simulated ? 'SIMULATED' : district.data_source}
          </p>
        </div>
        <span
          className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold ${
            district.requires_attention
              ? 'bg-orange-50 text-orange-800 border border-orange-200'
              : 'bg-emerald-50 text-emerald-800 border border-emerald-200'
          }`}
        >
          {district.requires_attention ? (
            <AlertTriangle className="h-3.5 w-3.5" />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5" />
          )}
          {district.risk_category}
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-lg bg-slate-50 p-3 border border-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Raw NWP</div>
          <div className="text-lg font-bold font-mono text-slate-800 mt-0.5">
            {district.raw_nwp_rainfall_mm.toFixed(1)} mm
          </div>
        </div>
        <div className="rounded-lg bg-blue-50/70 p-3 border border-blue-200/80">
          <div className="text-[11px] font-medium text-blue-900">VARSHA Corrected</div>
          <div className="text-lg font-bold font-mono text-[#0F3D73] mt-0.5">
            {district.corrected_rainfall_mm.toFixed(1)} mm
          </div>
          <div className="text-[11px] font-mono text-cyan-800">
            {delta >= 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)} mm
            {district.percentage_correction_pct !== null ? ` (${district.percentage_correction_pct > 0 ? '+' : ''}${district.percentage_correction_pct}%)` : ''}
          </div>
        </div>
        <div className="rounded-lg bg-slate-50 p-3 border border-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Detected Regime</div>
          <div className="text-xs font-bold text-slate-900 mt-1">{district.detected_regime}</div>
          <div className="text-[11px] text-cyan-700 font-mono mt-0.5">
            Conf: {district.regime_confidence_pct.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-lg bg-slate-50 p-3 border border-slate-200/70">
          <div className="text-[11px] font-medium text-slate-500">Heavy (&gt;64.5 mm)</div>
          <div className="text-lg font-bold font-mono text-orange-700 mt-0.5">
            {district.prob_heavy_gt_64_5_pct.toFixed(1)}%
          </div>
          <div className="text-[11px] font-mono text-slate-600">
            &gt;115.5: {district.prob_very_heavy_gt_115_5_pct.toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
        <div className="rounded-lg border border-slate-200 p-3">
          <div className="font-semibold text-slate-800 mb-1">Model & Baseline Comparison</div>
          <div className="space-y-1 text-slate-600 font-mono">
            <div className="flex justify-between">
              <span>Selected Model:</span>
              <span className="font-semibold text-slate-900">{district.model_selected}</span>
            </div>
            <div className="flex justify-between">
              <span>Linear Bias Baseline:</span>
              <span>{district.baseline_linear_mm.toFixed(1)} mm</span>
            </div>
            <div className="flex justify-between">
              <span>Quantile Mapping:</span>
              <span>{district.baseline_quantile_mapping_mm.toFixed(1)} mm</span>
            </div>
            <div className="flex justify-between">
              <span>Global RF / GBR:</span>
              <span>
                {district.global_rf_mm.toFixed(1)} / {district.global_gbr_mm.toFixed(1)} mm
              </span>
            </div>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 p-3">
          <div className="font-semibold text-slate-800 mb-1">Meteorological Inputs</div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-slate-600 font-mono">
            <div>Wind: {district.wind_speed_ms ?? 'N/A'} m/s</div>
            <div>Dir: {district.wind_dir_deg ?? 'N/A'}°</div>
            <div>MSLP: {district.pressure_hpa ?? 'N/A'} hPa</div>
            <div>RH: {district.humidity_pct ?? 'N/A'}%</div>
            <div>Temp: {district.temperature_c ?? 'N/A'} °C</div>
            <div>Fallback: {district.used_fallback ? 'Yes' : 'No'}</div>
          </div>
        </div>
      </div>

      <div className="rounded-lg border border-blue-100 bg-blue-50/50 p-3 text-xs text-slate-700 leading-relaxed">
        <div className="flex items-center gap-1.5 font-semibold text-[#0F3D73] mb-1">
          <Info className="h-3.5 w-3.5" /> DistrictGuard Experimental Decision-Support Summary
        </div>
        {district.explanation}
      </div>
    </div>
  );
};
