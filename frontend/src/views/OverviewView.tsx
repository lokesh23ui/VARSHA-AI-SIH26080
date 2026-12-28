import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, Bot, CheckCircle2, CloudRain, Compass, Droplets, MapPin } from 'lucide-react';
import { DistrictDetailCard } from '../components/DistrictDetailCard';
import { IndiaRainfallMap } from '../components/IndiaRainfallMap';
import type { DistrictForecast, NavPage, OverviewResponse } from '../types/rainfall';

interface OverviewViewProps {
  overview: OverviewResponse;
  forecasts: DistrictForecast[];
  selectedState: string;
  onNavigate: (page: NavPage) => void;
}

const REGIME_COLORS = ['#0F3D73', '#0891B2', '#0D9488', '#D97706', '#DC2626', '#6366F1', '#64748B'];

export const OverviewView: React.FC<OverviewViewProps> = ({
  overview,
  forecasts,
  selectedState,
  onNavigate,
}) => {
  const [selectedDistrict, setSelectedDistrict] = useState<DistrictForecast | null>(
    overview.top_risk_districts[0] || null
  );

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6 gap-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Monitored Districts</span>
            <MapPin className="h-4 w-4 text-[#0F3D73]" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
            {overview.monitored_districts}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {selectedState === 'All' ? 'Across 9 priority states' : `Filtered: ${selectedState}`}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Dominant Regime</span>
            <Compass className="h-4 w-4 text-cyan-700" />
          </div>
          <div className="mt-2 text-base font-bold text-[#0F3D73] leading-snug">
            {overview.dominant_regime}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">MonsoonSense ML Classification</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Avg Raw NWP Rain</span>
            <CloudRain className="h-4 w-4 text-slate-500" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-slate-800">
            {overview.avg_raw_rainfall_mm.toFixed(1)} <span className="text-sm font-normal">mm</span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Uncorrected grid forecast</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Avg VARSHA Corrected</span>
            <Droplets className="h-4 w-4 text-cyan-700" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-[#0F3D73]">
            {overview.avg_corrected_rainfall_mm.toFixed(1)} <span className="text-sm font-normal">mm</span>
          </div>
          <div className="mt-1 text-[11px] text-emerald-700 font-medium">
            Regime-specific post-processing
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>High-Risk Districts</span>
            <AlertTriangle className="h-4 w-4 text-orange-600" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-orange-700">
            {overview.high_risk_districts}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Heavy rain watch / alert</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Mean P(&gt;64.5 mm)</span>
            <Bot className="h-4 w-4 text-emerald-700" />
          </div>
          <div className="mt-2 text-2xl font-bold font-mono text-slate-900">
            {overview.avg_heavy_rain_prob_pct.toFixed(1)}%
          </div>
          <div className="mt-1 text-[11px] text-slate-500">Calibrated quantile ensemble</div>
        </div>
      </div>

      {/* Agent Workflow Status Strip */}
      <div className="rounded-xl border border-slate-200 bg-white p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Multi-Agent Workflow Status (Run: <span className="font-mono text-xs">{overview.latest_run_id}</span>)
            </h3>
            <p className="text-xs text-slate-500">
              Real execution status from Varsha Orchestrator &amp; 5 specialized agents
            </p>
          </div>
          <button
            onClick={() => onNavigate('agents')}
            className="text-xs font-semibold text-[#0F3D73] hover:underline"
          >
            Open Agent Command Centre &rarr;
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2.5">
          {overview.agent_status.map((ag) => (
            <div
              key={ag.agent_name}
              className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5"
            >
              <div className="flex items-center justify-between gap-1">
                <span className="text-xs font-semibold text-slate-900 truncate">{ag.agent_name}</span>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700">
                  <CheckCircle2 className="h-2.5 w-2.5" />
                  {ag.status}
                </span>
              </div>
              <div className="mt-1 text-[11px] text-slate-500 font-mono">{ag.duration_ms.toFixed(1)} ms</div>
            </div>
          ))}
        </div>
      </div>

      {/* Map + Selected District / Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7">
          <IndiaRainfallMap
            forecasts={forecasts}
            selectedState={selectedState}
            selectedDistrictId={selectedDistrict?.district_id}
            onSelectDistrict={setSelectedDistrict}
            heightClass="h-[420px]"
          />
        </div>
        <div className="xl:col-span-5 space-y-4">
          <DistrictDetailCard district={selectedDistrict} />
        </div>
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">
            State-Wise Raw NWP vs VARSHA Regime-Aware Corrected Rainfall (mm)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            Demonstrates directional regime adjustment across the 9 prioritized monsoon states
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.state_comparison} margin={{ top: 5, right: 16, left: 0, bottom: 32 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="state"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  angle={-22}
                  textAnchor="end"
                  interval={0}
                />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit=" mm" />
                <Tooltip />
                <Bar dataKey="avg_raw_mm" name="Raw NWP (mm)" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="avg_corrected_mm" name="VARSHA Corrected (mm)" fill="#0F3D73" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Weather Regime Distribution</h3>
          <p className="text-xs text-slate-500 mb-2">
            Active district classification by MonsoonSense Agent
          </p>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={overview.regime_distribution}
                  dataKey="count"
                  nameKey="regime"
                  cx="50%"
                  cy="50%"
                  innerRadius={45}
                  outerRadius={78}
                  paddingAngle={2}
                >
                  {overview.regime_distribution.map((_, idx) => (
                    <Cell key={idx} fill={REGIME_COLORS[idx % REGIME_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-xs">
            {overview.regime_distribution.map((item, idx) => (
              <div key={item.regime} className="flex items-center justify-between rounded bg-slate-50 px-2 py-1">
                <span className="flex items-center gap-1.5 truncate text-slate-700">
                  <span
                    className="h-2.5 w-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: REGIME_COLORS[idx % REGIME_COLORS.length] }}
                  />
                  <span className="truncate">{item.regime}</span>
                </span>
                <span className="font-mono font-semibold text-slate-900 ml-2">{item.count}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Top Risk Districts & Recent Activity */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Priority District Risk Summary</h3>
              <p className="text-xs text-slate-500">Top districts ordered by Very Heavy exceedance probability</p>
            </div>
            <button
              onClick={() => onNavigate('live')}
              className="text-xs font-semibold text-[#0F3D73] hover:underline"
            >
              View All Districts &rarr;
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">District</th>
                  <th className="px-4 py-2.5 font-semibold">Regime</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Raw</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Corrected</th>
                  <th className="px-4 py-2.5 font-semibold text-right">P(&gt;64.5)</th>
                  <th className="px-4 py-2.5 font-semibold">Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {overview.top_risk_districts.slice(0, 8).map((d) => (
                  <tr
                    key={d.district_id}
                    onClick={() => setSelectedDistrict(d)}
                    className="hover:bg-blue-50/40 cursor-pointer"
                  >
                    <td className="px-4 py-2.5 font-medium text-slate-900">
                      {d.district_name} <span className="text-slate-400">({d.state_name})</span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-700">{d.detected_regime}</td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                      {d.raw_nwp_rainfall_mm.toFixed(1)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-[#0F3D73]">
                      {d.corrected_rainfall_mm.toFixed(1)} mm
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-orange-700">
                      {d.prob_heavy_gt_64_5_pct.toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5">
                      <span className="inline-block rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-800">
                        {d.risk_category.split(' (')[0]}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5">
          <h3 className="text-sm font-semibold text-slate-900">Recent Agent Activity</h3>
          <p className="text-xs text-slate-500 mb-3">Persisted execution telemetry from SQLite log store</p>
          <div className="space-y-2.5 max-h-80 overflow-y-auto pr-1">
            {overview.recent_logs.slice(0, 7).map((log, i) => (
              <div key={i} className="rounded-lg border border-slate-200 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-900">{log.agent_name}</span>
                  <span className="font-mono text-[11px] text-cyan-800">{log.duration_ms.toFixed(1)} ms</span>
                </div>
                <p className="mt-1 text-slate-600">{log.output_summary}</p>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
