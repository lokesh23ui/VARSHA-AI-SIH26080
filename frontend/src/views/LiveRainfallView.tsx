import React, { useMemo, useState } from 'react';
import { Play, Search } from 'lucide-react';
import { DistrictDetailCard } from '../components/DistrictDetailCard';
import type { DistrictForecast } from '../types/rainfall';

interface LiveRainfallViewProps {
  forecasts: DistrictForecast[];
  onRefreshWorkflow: () => Promise<void>;
  runningWorkflow: boolean;
}

export const LiveRainfallView: React.FC<LiveRainfallViewProps> = ({
  forecasts,
  onRefreshWorkflow,
  runningWorkflow,
}) => {
  const [search, setSearch] = useState('');
  const [regimeFilter, setRegimeFilter] = useState('All');
  const [selected, setSelected] = useState<DistrictForecast | null>(forecasts[0] || null);

  const regimes = useMemo(
    () => ['All', ...Array.from(new Set(forecasts.map((f) => f.detected_regime))).sort()],
    [forecasts]
  );

  const filtered = useMemo(() => {
    return forecasts.filter((f) => {
      const matchSearch =
        !search.trim() ||
        f.district_name.toLowerCase().includes(search.toLowerCase()) ||
        f.state_name.toLowerCase().includes(search.toLowerCase());
      const matchReg = regimeFilter === 'All' || f.detected_regime === regimeFilter;
      return matchSearch && matchReg;
    });
  }, [forecasts, search, regimeFilter]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center gap-3 flex-1">
          <div className="relative flex-1 min-w-[220px] max-w-sm">
            <Search className="h-4 w-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search district or state..."
              className="w-full rounded-lg border border-slate-200 pl-9 pr-3 py-2 text-xs focus:border-[#0F3D73] focus:outline-none"
            />
          </div>
          <select
            value={regimeFilter}
            onChange={(e) => setRegimeFilter(e.target.value)}
            className="rounded-lg border border-slate-200 px-3 py-2 text-xs bg-white text-slate-800"
          >
            {regimes.map((r) => (
              <option key={r} value={r}>
                Regime: {r}
              </option>
            ))}
          </select>
        </div>

        <button
          onClick={onRefreshWorkflow}
          disabled={runningWorkflow}
          className="inline-flex items-center gap-2 rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          {runningWorkflow ? 'Running VARSHA Pipeline...' : 'Run New Forecast Batch'}
        </button>
      </div>

      <DistrictDetailCard district={selected} />

      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-200 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-slate-900">
            District-Level Corrected Forecasts ({filtered.length} districts)
          </h3>
          <span className="text-[11px] font-mono text-slate-500">Click row for full meteorological details</span>
        </div>
        <div className="overflow-x-auto max-h-[480px]">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 sticky top-0 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-semibold">District</th>
                <th className="px-4 py-2.5 font-semibold">State</th>
                <th className="px-4 py-2.5 font-semibold">Regime</th>
                <th className="px-4 py-2.5 font-semibold text-right">Conf</th>
                <th className="px-4 py-2.5 font-semibold text-right">Raw NWP</th>
                <th className="px-4 py-2.5 font-semibold text-right">Corrected</th>
                <th className="px-4 py-2.5 font-semibold text-right">Shift</th>
                <th className="px-4 py-2.5 font-semibold text-right">P(&gt;64.5)</th>
                <th className="px-4 py-2.5 font-semibold">Model Selected</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filtered.map((f) => {
                const isSel = selected?.district_id === f.district_id;
                return (
                  <tr
                    key={f.district_id}
                    onClick={() => setSelected(f)}
                    className={`cursor-pointer hover:bg-blue-50/40 ${isSel ? 'bg-blue-50/70' : ''}`}
                  >
                    <td className="px-4 py-2.5 font-medium text-slate-900">{f.district_name}</td>
                    <td className="px-4 py-2.5 text-slate-600">{f.state_name}</td>
                    <td className="px-4 py-2.5 text-slate-800">{f.detected_regime}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-cyan-800">
                      {f.regime_confidence_pct.toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                      {f.raw_nwp_rainfall_mm.toFixed(1)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-bold text-[#0F3D73]">
                      {f.corrected_rainfall_mm.toFixed(1)} mm
                    </td>
                    <td
                      className={`px-4 py-2.5 text-right font-mono ${
                        f.absolute_correction_mm >= 0 ? 'text-emerald-700' : 'text-amber-700'
                      }`}
                    >
                      {f.absolute_correction_mm >= 0 ? `+${f.absolute_correction_mm.toFixed(1)}` : f.absolute_correction_mm.toFixed(1)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-orange-700">
                      {f.prob_heavy_gt_64_5_pct.toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 text-[11px] font-mono text-slate-600">{f.model_selected}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
