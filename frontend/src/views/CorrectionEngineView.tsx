import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';

const REGIMES = [
  'Auto-Detect (MonsoonSense)',
  'Active Monsoon',
  'Break Monsoon',
  'Monsoon Low / Depression',
  'Orographic Rainfall',
  'Coastal Rainfall',
  'Western Disturbance',
  'Uncertain / Mixed Regime',
];

export const CorrectionEngineView: React.FC = () => {
  const [form, setForm] = useState({
    district_name: 'Puri',
    state_name: 'Odisha',
    nwp_rainfall_mm: '95',
    wind_speed_ms: '21.5',
    wind_dir_deg: '130',
    pressure_hpa: '995.5',
    humidity_pct: '93',
    temperature_c: '26.2',
    detected_regime: 'Auto-Detect (MonsoonSense)',
  });
  const [output, setOutput] = useState<{
    regime_classification: Record<string, unknown>;
    correction: Record<string, unknown>;
  } | null>(null);
  const [loading, setLoading] = useState(false);

  const runCorrection = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const payload: Record<string, unknown> = {
        district_name: form.district_name,
        state_name: form.state_name,
        nwp_rainfall_mm: Number(form.nwp_rainfall_mm),
        wind_speed_ms: Number(form.wind_speed_ms),
        wind_dir_deg: Number(form.wind_dir_deg),
        pressure_hpa: Number(form.pressure_hpa),
        humidity_pct: Number(form.humidity_pct),
        temperature_c: Number(form.temperature_c),
      };
      if (form.detected_regime !== 'Auto-Detect (MonsoonSense)') {
        payload.detected_regime = form.detected_regime;
      }
      const res = await api.correctForecast(payload);
      setOutput(res);
    } finally {
      setLoading(false);
    }
  };

  const chartData = output
    ? [
        { model: 'Raw NWP', mm: Number(output.correction.original_nwp_rainfall_mm) },
        { model: 'Linear Bias', mm: Number(output.correction.baseline_linear_mm) },
        { model: 'Quantile Map', mm: Number(output.correction.baseline_quantile_mapping_mm) },
        { model: 'Global RF', mm: Number(output.correction.global_rf_mm) },
        { model: 'Global GBR', mm: Number(output.correction.global_gbr_mm) },
        { model: 'VARSHA Regime', mm: Number(output.correction.corrected_rainfall_mm) },
      ]
    : [];

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <h3 className="text-sm font-semibold text-slate-900">
          RainCorrect Agent — Adaptive Multi-Strategy Correction Workbench
        </h3>
        <p className="text-xs text-slate-500 mt-1">
          Compares Linear Bias Correction, Quantile Mapping, Global Random Forest, Global Gradient Boosting,
          and Regime-Specific Models. Try switching between Depression (995 hPa), Break Monsoon (60% RH, 1011 hPa),
          or Uncertain / Mixed Regime (triggers documented fallback).
        </p>

        <form onSubmit={runCorrection} className="mt-4 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-5 gap-3 text-xs">
          <label className="space-y-1">
            <span className="font-medium text-slate-700">District</span>
            <input
              value={form.district_name}
              onChange={(e) => setForm({ ...form, district_name: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">State</span>
            <input
              value={form.state_name}
              onChange={(e) => setForm({ ...form, state_name: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">Raw NWP (mm)</span>
            <input
              type="number"
              min="0"
              step="0.1"
              value={form.nwp_rainfall_mm}
              onChange={(e) => setForm({ ...form, nwp_rainfall_mm: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">Wind (m/s)</span>
            <input
              type="number"
              min="0"
              step="0.1"
              value={form.wind_speed_ms}
              onChange={(e) => setForm({ ...form, wind_speed_ms: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">Pressure (hPa)</span>
            <input
              type="number"
              step="0.1"
              value={form.pressure_hpa}
              onChange={(e) => setForm({ ...form, pressure_hpa: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">Humidity (%)</span>
            <input
              type="number"
              min="0"
              max="100"
              step="0.5"
              value={form.humidity_pct}
              onChange={(e) => setForm({ ...form, humidity_pct: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="font-medium text-slate-700">Temp (°C)</span>
            <input
              type="number"
              step="0.1"
              value={form.temperature_c}
              onChange={(e) => setForm({ ...form, temperature_c: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
          </label>
          <label className="space-y-1 col-span-2">
            <span className="font-medium text-slate-700">Regime Mode</span>
            <select
              value={form.detected_regime}
              onChange={(e) => setForm({ ...form, detected_regime: e.target.value })}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 bg-white"
            >
              {REGIMES.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </label>
          <div className="flex items-end">
            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900"
            >
              {loading ? 'Correcting...' : 'Apply RainCorrect'}
            </button>
          </div>
        </form>
      </div>

      {output && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5 space-y-3 text-xs">
            <h4 className="text-sm font-semibold text-slate-900">Selected Correction Trace</h4>
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-lg bg-slate-50 p-3 border border-slate-200">
                <div className="text-slate-500">Original NWP</div>
                <div className="text-xl font-bold font-mono text-slate-800">
                  {String(output.correction.original_nwp_rainfall_mm)} mm
                </div>
              </div>
              <div className="rounded-lg bg-blue-50/70 p-3 border border-blue-200">
                <div className="text-blue-900">VARSHA Corrected</div>
                <div className="text-xl font-bold font-mono text-[#0F3D73]">
                  {String(output.correction.corrected_rainfall_mm)} mm
                </div>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 p-3 space-y-1.5">
              <div>
                <span className="font-semibold text-slate-800">Regime Used:</span>{' '}
                <span>{String(output.correction.regime_used)}</span>
              </div>
              <div>
                <span className="font-semibold text-slate-800">Model Selected:</span>{' '}
                <span className="font-mono text-[#0F3D73] font-semibold">
                  {String(output.correction.model_selected)}
                </span>
              </div>
              <div>
                <span className="font-semibold text-slate-800">Fallback Triggered:</span>{' '}
                <span className="font-mono">{output.correction.used_fallback ? 'YES (Documented Fallback)' : 'NO'}</span>
              </div>
              <div>
                <span className="font-semibold text-slate-800">Selection Rationale:</span>{' '}
                <span className="text-slate-600">{String(output.correction.selection_reason)}</span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5">
            <h4 className="text-sm font-semibold text-slate-900 mb-3">
              5-Strategy Rainfall Correction Comparison (mm)
            </h4>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="model" interval={0} tick={{ fontSize: 10, fill: '#475569' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit=" mm" />
                  <Tooltip />
                  <Bar dataKey="mm" name="Predicted Rainfall (mm)" fill="#0891B2" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
