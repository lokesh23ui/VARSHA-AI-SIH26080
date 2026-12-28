import React, { useEffect, useState } from 'react';
import { api } from '../api/client';
import type { RegimeProfile } from '../types/rainfall';

export const RegimeAnalysisView: React.FC = () => {
  const [profiles, setProfiles] = useState<RegimeProfile[]>([]);
  const [metrics, setMetrics] = useState<Record<string, unknown>>({});
  const [loading, setLoading] = useState(true);

  // Interactive MonsoonSense tester
  const [form, setForm] = useState({
    district_name: 'Wayanad',
    state_name: 'Kerala',
    nwp_rainfall_mm: '78',
    wind_speed_ms: '17.5',
    wind_dir_deg: '256',
    pressure_hpa: '1005.2',
    humidity_pct: '91',
    temperature_c: '23.8',
    omit_pressure: false,
    omit_humidity: false,
    omit_wind: false,
  });
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [classifying, setClassifying] = useState(false);

  useEffect(() => {
    api
      .getWeatherRegimes()
      .then((res) => {
        setProfiles(res.regimes);
        setMetrics(res.classifier_metrics);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  const handleClassify = async (e: React.FormEvent) => {
    e.preventDefault();
    setClassifying(true);
    try {
      const payload: Record<string, unknown> = {
        district_name: form.district_name,
        state_name: form.state_name,
        nwp_rainfall_mm: Number(form.nwp_rainfall_mm),
      };
      if (!form.omit_wind) {
        payload.wind_speed_ms = Number(form.wind_speed_ms);
        payload.wind_dir_deg = Number(form.wind_dir_deg);
      }
      if (!form.omit_pressure) payload.pressure_hpa = Number(form.pressure_hpa);
      if (!form.omit_humidity) payload.humidity_pct = Number(form.humidity_pct);
      payload.temperature_c = Number(form.temperature_c);

      const res = await api.classifyWeather(payload);
      setResult(res);
    } finally {
      setClassifying(false);
    }
  };

  if (loading) {
    return <div className="p-8 text-sm text-slate-500">Loading weather regime analytics...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Active Classifier Model</div>
          <div className="mt-1 text-lg font-bold text-[#0F3D73]">
            {String(metrics.selected_model || 'RandomForest / XGBoost')}
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Train: {String(metrics.train_samples || 0)} | Test: {String(metrics.test_samples || 0)} rows
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Held-Out Classification Accuracy</div>
          <div className="mt-1 text-2xl font-bold font-mono text-emerald-700">
            {((Number(metrics.best_accuracy || 0)) * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500">
            Macro-F1: {Number(metrics.best_macro_f1 || 0).toFixed(3)} (Simulated demo split)
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="text-xs font-medium text-slate-500">Supported Weather Regimes</div>
          <div className="mt-1 text-2xl font-bold font-mono text-slate-900">7 Regimes</div>
          <div className="mt-1 text-xs text-slate-500">Includes Uncertain / Mixed fallback handling</div>
        </div>
      </div>

      {/* Regime Matrix */}
      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h3 className="text-sm font-semibold text-slate-900">
            Indian Monsoon Regime Inventory &amp; Specialized Model Readiness
          </h3>
          <p className="text-xs text-slate-500">
            Regimes with insufficient training observations explicitly route to a documented fallback model.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Regime</th>
                <th className="px-4 py-2.5 font-semibold text-right">Current Districts</th>
                <th className="px-4 py-2.5 font-semibold text-right">Train Obs</th>
                <th className="px-4 py-2.5 font-semibold text-right">Avg Raw</th>
                <th className="px-4 py-2.5 font-semibold text-right">Avg Corrected</th>
                <th className="px-4 py-2.5 font-semibold">Correction Strategy</th>
                <th className="px-4 py-2.5 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {profiles.map((p) => (
                <tr key={p.regime} className="hover:bg-slate-50">
                  <td className="px-4 py-3 font-semibold text-slate-900">{p.regime}</td>
                  <td className="px-4 py-3 text-right font-mono">{p.current_district_count}</td>
                  <td className="px-4 py-3 text-right font-mono">{p.training_samples}</td>
                  <td className="px-4 py-3 text-right font-mono">{p.avg_raw_mm.toFixed(1)} mm</td>
                  <td className="px-4 py-3 text-right font-mono font-semibold text-[#0F3D73]">
                    {p.avg_corrected_mm.toFixed(1)} mm
                  </td>
                  <td className="px-4 py-3 font-mono text-[11px] text-slate-700">{p.correction_model}</td>
                  <td className="px-4 py-3">
                    {p.uses_fallback ? (
                      <span className="inline-block rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                        Documented Fallback
                      </span>
                    ) : (
                      <span className="inline-block rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                        Regime-Specialized
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Interactive MonsoonSense Classifier Lab */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form onSubmit={handleClassify} className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              MonsoonSense Live Regime Classification Lab
            </h3>
            <p className="text-xs text-slate-500">
              Test ML classification and verify missing-variable honesty (never fabricates omitted inputs).
            </p>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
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
              <span className="font-medium text-slate-700">Raw NWP Rain (mm)</span>
              <input
                type="number"
                step="0.1"
                min="0"
                value={form.nwp_rainfall_mm}
                onChange={(e) => setForm({ ...form, nwp_rainfall_mm: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-slate-700">Temperature (°C)</span>
              <input
                type="number"
                step="0.1"
                value={form.temperature_c}
                onChange={(e) => setForm({ ...form, temperature_c: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-slate-700">Wind Speed (m/s)</span>
              <input
                type="number"
                step="0.1"
                disabled={form.omit_wind}
                value={form.wind_speed_ms}
                onChange={(e) => setForm({ ...form, wind_speed_ms: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono disabled:bg-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-slate-700">Wind Direction (°)</span>
              <input
                type="number"
                step="1"
                disabled={form.omit_wind}
                value={form.wind_dir_deg}
                onChange={(e) => setForm({ ...form, wind_dir_deg: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono disabled:bg-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-slate-700">MSLP Pressure (hPa)</span>
              <input
                type="number"
                step="0.1"
                disabled={form.omit_pressure}
                value={form.pressure_hpa}
                onChange={(e) => setForm({ ...form, pressure_hpa: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono disabled:bg-slate-100"
              />
            </label>
            <label className="space-y-1">
              <span className="font-medium text-slate-700">Humidity (%)</span>
              <input
                type="number"
                step="1"
                disabled={form.omit_humidity}
                value={form.humidity_pct}
                onChange={(e) => setForm({ ...form, humidity_pct: e.target.value })}
                className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono disabled:bg-slate-100"
              />
            </label>
          </div>

          <div className="flex flex-wrap gap-4 text-xs text-slate-700 pt-1">
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={form.omit_wind}
                onChange={(e) => setForm({ ...form, omit_wind: e.target.checked })}
              />
              Simulate Missing Wind
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={form.omit_pressure}
                onChange={(e) => setForm({ ...form, omit_pressure: e.target.checked })}
              />
              Simulate Missing Pressure
            </label>
            <label className="inline-flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={form.omit_humidity}
                onChange={(e) => setForm({ ...form, omit_humidity: e.target.checked })}
              />
              Simulate Missing Humidity
            </label>
          </div>

          <button
            type="submit"
            disabled={classifying}
            className="rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900"
          >
            {classifying ? 'Classifying...' : 'Classify Weather Regime'}
          </button>
        </form>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900 mb-3">MonsoonSense Agent Output</h3>
          {!result ? (
            <p className="text-xs text-slate-500">
              Submit atmospheric parameters to inspect real-time regime classification, confidence score,
              source disclosure, and missing-variable diagnostics.
            </p>
          ) : (
            <div className="space-y-3 text-xs">
              <div className="flex items-center justify-between rounded-lg bg-blue-50/70 border border-blue-200 p-3">
                <div>
                  <div className="text-slate-600">Detected Regime</div>
                  <div className="text-lg font-bold text-[#0F3D73]">{String(result.detected_regime)}</div>
                </div>
                <div className="text-right">
                  <div className="text-slate-600">Confidence</div>
                  <div className="text-lg font-bold font-mono text-cyan-800">
                    {String(result.confidence_pct)}%
                  </div>
                </div>
              </div>

              <div className="rounded-lg border border-slate-200 p-3 space-y-1">
                <div>
                  <span className="font-semibold text-slate-800">Classification Source:</span>{' '}
                  <span className="font-mono text-slate-700">{String(result.classification_source)}</span>
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Missing Variables:</span>{' '}
                  <span className="font-mono text-amber-800">
                    {(result.missing_variables as string[])?.length
                      ? (result.missing_variables as string[]).join(', ')
                      : 'None (100% core feature coverage)'}
                  </span>
                </div>
                <div>
                  <span className="font-semibold text-slate-800">Timestamp:</span>{' '}
                  <span className="font-mono text-slate-600">{String(result.timestamp)}</span>
                </div>
              </div>

              {Boolean(result.class_probabilities) && (
                <div>
                  <div className="font-semibold text-slate-800 mb-1.5">Class Probabilities</div>
                  <div className="space-y-1">
                    {Object.entries(result.class_probabilities as Record<string, number>)
                      .sort((a, b) => b[1] - a[1])
                      .map(([cls, p]) => (
                        <div key={cls} className="flex items-center gap-2">
                          <span className="w-44 truncate text-slate-700">{cls}</span>
                          <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-[#0F3D73]"
                              style={{ width: `${Math.round(p * 100)}%` }}
                            />
                          </div>
                          <span className="w-12 text-right font-mono">{(p * 100).toFixed(1)}%</span>
                        </div>
                      ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
