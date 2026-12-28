import React, { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import type { DistrictForecast } from '../types/rainfall';

interface ProbabilityForecastsViewProps {
  forecasts: DistrictForecast[];
}

export const ProbabilityForecastsView: React.FC<ProbabilityForecastsViewProps> = ({ forecasts }) => {
  const [calibration, setCalibration] = useState<Record<string, unknown>>({});

  useEffect(() => {
    api
      .getModels()
      .then((res) => setCalibration(res.probabilistic_calibration))
      .catch(() => {});
  }, []);

  const reliability = (calibration.reliability_heavy_64_5 as Array<{
    bin: string;
    count: number;
    mean_predicted_prob: number;
    observed_frequency: number;
  }>) || [];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Brier Score — Heavy (&gt;64.5 mm)</div>
          <div className="mt-1 text-2xl font-bold font-mono text-[#0F3D73]">
            {String(calibration.brier_score_heavy_64_5 ?? '—')}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Lower is better (0.0 = perfect calibration)</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Brier Score — Very Heavy (&gt;115.5 mm)</div>
          <div className="mt-1 text-2xl font-bold font-mono text-cyan-700">
            {String(calibration.brier_score_very_heavy_115_5 ?? '—')}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Held-out test split calibration</div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Brier Score — Extreme (&gt;204.4 mm)</div>
          <div className="mt-1 text-2xl font-bold font-mono text-slate-900">
            {String(calibration.brier_score_extremely_heavy_204_4 ?? '—')}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {String(calibration.insufficient_extreme_disclosure || 'Quantile regression exceedance model')}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            Reliability Diagram — Heavy Rainfall (&gt;64.5 mm)
          </h3>
          <p className="text-xs text-slate-500 mb-3">
            Predicted exceedance probability (%) vs observed event frequency (%) on held-out test observations.
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={reliability}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="bin" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="mean_predicted_prob"
                  name="Predicted Prob (%)"
                  stroke="#0891B2"
                  strokeWidth={2}
                />
                <Line
                  type="monotone"
                  dataKey="observed_frequency"
                  name="Observed Freq (%)"
                  stroke="#0F3D73"
                  strokeWidth={2.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200">
            <h3 className="text-sm font-semibold text-slate-900">
              IMD Exceedance Probabilities by District (Monotonicity Enforced)
            </h3>
            <p className="text-xs text-slate-500">
              Strictly guarantees P(&gt;64.5 mm) ≥ P(&gt;115.5 mm) ≥ P(&gt;204.4 mm) within 0–100%.
            </p>
          </div>
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 sticky top-0 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">District</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Corrected</th>
                  <th className="px-4 py-2.5 font-semibold text-right">P(&gt;64.5)</th>
                  <th className="px-4 py-2.5 font-semibold text-right">P(&gt;115.5)</th>
                  <th className="px-4 py-2.5 font-semibold text-right">P(&gt;204.4)</th>
                  <th className="px-4 py-2.5 font-semibold">Risk Category</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {forecasts.slice(0, 40).map((f) => (
                  <tr key={f.district_id} className="hover:bg-slate-50">
                    <td className="px-4 py-2 font-medium text-slate-900">
                      {f.district_name} <span className="text-slate-400">({f.state_name})</span>
                    </td>
                    <td className="px-4 py-2 text-right font-mono font-semibold text-[#0F3D73]">
                      {f.corrected_rainfall_mm.toFixed(1)} mm
                    </td>
                    <td className="px-4 py-2 text-right font-mono text-orange-700 font-semibold">
                      {f.prob_heavy_gt_64_5_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-2 text-right font-mono text-red-700">
                      {f.prob_very_heavy_gt_115_5_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-2 text-right font-mono text-purple-800">
                      {f.prob_extremely_heavy_gt_204_4_pct.toFixed(1)}%
                    </td>
                    <td className="px-4 py-2 text-[11px] font-medium text-slate-700">{f.risk_category}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
