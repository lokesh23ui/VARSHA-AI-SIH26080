import React, { useEffect, useState } from 'react';
import { Save } from 'lucide-react';
import { api } from '../api/client';

export const SystemSettingsView: React.FC = () => {
  const [settings, setSettings] = useState<Record<string, unknown>>({});
  const [minSamples, setMinSamples] = useState('45');
  const [splitRatio, setSplitRatio] = useState('0.75');
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    api.getSettings().then((res) => {
      setSettings(res.settings);
      setMinSamples(String(res.settings.min_regime_samples ?? 45));
      setSplitRatio(String(res.settings.chronological_split_ratio ?? 0.75));
    });
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await api.updateSettings({
      min_regime_samples: Number(minSamples),
      chronological_split_ratio: Number(splitRatio),
    });
    setSettings(res.settings);
    setSavedMsg('Configuration updated. Retrain models on Dataset Management to apply new split/threshold.');
  };

  return (
    <div className="space-y-6 max-w-4xl">
      <form onSubmit={handleSave} className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
        <h3 className="text-base font-bold text-slate-900">ML &amp; Orchestration Parameters</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <label className="space-y-1">
            <span className="font-semibold text-slate-700">
              Minimum Observations for Specialized Regime Model
            </span>
            <input
              type="number"
              min="15"
              max="500"
              value={minSamples}
              onChange={(e) => setMinSamples(e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
            <p className="text-[11px] text-slate-500">
              Regimes below this threshold automatically route to the documented Global GBR fallback.
            </p>
          </label>
          <label className="space-y-1">
            <span className="font-semibold text-slate-700">Chronological Train/Test Split Ratio</span>
            <input
              type="number"
              min="0.5"
              max="0.9"
              step="0.05"
              value={splitRatio}
              onChange={(e) => setSplitRatio(e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-3 py-2 font-mono"
            />
            <p className="text-[11px] text-slate-500">
              Earliest dates train; latest held-out dates verify without temporal data leakage.
            </p>
          </label>
        </div>

        {savedMsg && (
          <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
            {savedMsg}
          </div>
        )}

        <button
          type="submit"
          className="inline-flex items-center gap-2 rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900"
        >
          <Save className="h-3.5 w-3.5" /> Save Settings
        </button>
      </form>

      <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-3 text-xs">
        <h3 className="text-sm font-bold text-slate-900">Runtime Environment &amp; Architecture Status</h3>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 font-mono">
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-slate-500">Database Engine</div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {String(settings.database_engine || 'SQLite (PostgreSQL-ready)')}
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-slate-500">Optional LLM Reasoning Mode</div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {settings.llm_enabled ? `Enabled (${String(settings.llm_provider)})` : 'Deterministic Offline Mode (No API Key Needed)'}
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-slate-500">IMD API Adapter</div>
            <div className="font-semibold text-slate-900 mt-0.5">
              {settings.imd_adapter_configured ? 'Configured' : 'Not Configured (Upload CSV/NetCDF)'}
            </div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-slate-500">FastAPI Swagger Docs</div>
            <a href="/docs" target="_blank" rel="noreferrer" className="font-semibold text-[#0F3D73] hover:underline mt-0.5 inline-block">
              Open /docs OpenAPI UI &rarr;
            </a>
          </div>
        </div>
      </div>
    </div>
  );
};
