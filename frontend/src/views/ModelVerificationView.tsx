import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, ShieldCheck } from 'lucide-react';
import { API_BASE, api } from '../api/client';
import type { VerificationReport } from '../types/rainfall';

export const ModelVerificationView: React.FC = () => {
  const [report, setReport] = useState<VerificationReport | null>(null);
  const [selectedThreshold, setSelectedThreshold] = useState('heavy_64_5');

  useEffect(() => {
    api
      .getVerificationReport()
      .then((res) => setReport(res.verification_report))
      .catch(() => {});
  }, []);

  if (!report) {
    return <div className="p-8 text-sm text-slate-500">Loading verification metrics...</div>;
  }

  const continuousChart = [
    {
      model: 'Raw NWP',
      MAE: report.continuous_metrics.raw_nwp?.mae ?? 0,
      RMSE: report.continuous_metrics.raw_nwp?.rmse ?? 0,
    },
    {
      model: 'Traditional Bias',
      MAE: report.continuous_metrics.traditional_bias_correction?.mae ?? 0,
      RMSE: report.continuous_metrics.traditional_bias_correction?.rmse ?? 0,
    },
    {
      model: 'Quantile Mapping',
      MAE: report.continuous_metrics.quantile_mapping?.mae ?? 0,
      RMSE: report.continuous_metrics.quantile_mapping?.rmse ?? 0,
    },
    {
      model: 'Global RF',
      MAE: report.continuous_metrics.global_random_forest?.mae ?? 0,
      RMSE: report.continuous_metrics.global_random_forest?.rmse ?? 0,
    },
    {
      model: 'VARSHA AI',
      MAE: report.continuous_metrics.varsha_regime_aware_ai?.mae ?? 0,
      RMSE: report.continuous_metrics.varsha_regime_aware_ai?.rmse ?? 0,
    },
  ];

  const getContFor = (modelKey: string) => {
    const rows = report.contingency_metrics[modelKey] || [];
    return rows.find((r) => r.key === selectedThreshold);
  };

  const contingencyChart = [
    { key: 'raw_nwp', label: 'Raw NWP' },
    { key: 'traditional_bias_correction', label: 'Traditional Bias' },
    { key: 'varsha_regime_aware_ai', label: 'VARSHA AI' },
  ].map((item) => {
    const m = getContFor(item.key);
    return {
      model: item.label,
      POD: m?.pod ?? 0,
      FAR: m?.far ?? 0,
      CSI: m?.csi ?? 0,
    };
  });

  return (
    <div className="space-y-6">
      {/* Header & Download */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5">
        <div>
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-[#0F3D73]" />
            <h3 className="text-base font-bold text-slate-900">
              Chronological Held-Out Model Verification (VerifyAI Agent)
            </h3>
          </div>
          <p className="text-xs text-slate-500 mt-1 font-mono">
            Test Sample Size: n={report.sample_size} ({report.test_date_range}) | Train Split: n={report.train_size} (
            {report.train_date_range}) | Source: {report.data_source}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <a
            href={`${API_BASE}/api/verification/report/download?format=json`}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Download className="h-3.5 w-3.5" /> JSON Report
          </a>
          <a
            href={`${API_BASE}/api/verification/report/download?format=csv`}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0F3D73] px-3 py-2 text-xs font-semibold text-white hover:bg-blue-900"
          >
            <Download className="h-3.5 w-3.5" /> CSV Metrics
          </a>
        </div>
      </div>

      {/* Honest Scientific Notes */}
      <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-4 text-xs text-slate-800 space-y-1.5">
        <div className="font-semibold text-[#0F3D73]">Scientific Verification Summary</div>
        {report.summary.honest_scientific_notes.map((note, idx) => (
          <div key={idx} className="leading-relaxed">
            • {note}
          </div>
        ))}
      </div>

      {/* Continuous & Categorical Comparison Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-5">
          <h4 className="text-sm font-semibold text-slate-900">
            MAE &amp; RMSE Comparison (Lower is Better)
          </h4>
          <p className="text-xs text-slate-500 mb-3">
            Raw NWP vs Traditional Bias Correction vs VARSHA Regime-Aware AI
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={continuousChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis tick={{ fontSize: 11, fill: '#475569' }} unit=" mm" />
                <Tooltip />
                <Legend />
                <Bar dataKey="MAE" fill="#0F3D73" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RMSE" fill="#0891B2" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h4 className="text-sm font-semibold text-slate-900">
                IMD Event Detection Skill (POD / FAR / CSI)
              </h4>
              <p className="text-xs text-slate-500">Higher POD &amp; CSI better; lower FAR better</p>
            </div>
            <select
              value={selectedThreshold}
              onChange={(e) => setSelectedThreshold(e.target.value)}
              className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs bg-white"
            >
              <option value="light_2_5">Light (≥2.5 mm)</option>
              <option value="moderate_15_6">Moderate (≥15.6 mm)</option>
              <option value="heavy_64_5">Heavy (≥64.5 mm)</option>
              <option value="very_heavy_115_6">Very Heavy (≥115.6 mm)</option>
              <option value="extremely_heavy_204_5">Extreme (≥204.5 mm)</option>
            </select>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={contingencyChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: '#475569' }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="POD" name="POD (Hit Rate)" fill="#059669" radius={[4, 4, 0, 0]} />
                <Bar dataKey="FAR" name="FAR (False Alarm)" fill="#EA580C" radius={[4, 4, 0, 0]} />
                <Bar dataKey="CSI" name="CSI (Threat Score)" fill="#0F3D73" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Per-regime MAE Breakdown Table */}
      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h4 className="text-sm font-semibold text-slate-900">
            Why Regime-Aware Correction Beats Single Universal Bias Correction (Per-Regime Test MAE)
          </h4>
          <p className="text-xs text-slate-500">
            Notice how universal linear bias correction degrades Break Monsoon forecasts, whereas VARSHA adapts per regime.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Weather Regime</th>
                <th className="px-4 py-2.5 font-semibold text-right">Test Samples</th>
                <th className="px-4 py-2.5 font-semibold text-right">Raw NWP MAE</th>
                <th className="px-4 py-2.5 font-semibold text-right">Traditional Bias MAE</th>
                <th className="px-4 py-2.5 font-semibold text-right">VARSHA AI MAE</th>
                <th className="px-4 py-2.5 font-semibold">Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {report.per_regime_comparison.map((row) => (
                <tr key={row.regime} className="hover:bg-slate-50">
                  <td className="px-4 py-2.5 font-semibold text-slate-900">{row.regime}</td>
                  <td className="px-4 py-2.5 text-right font-mono">{row.test_samples}</td>
                  <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                    {row.raw_nwp_mae.toFixed(2)} mm
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono text-amber-800">
                    {row.traditional_linear_mae.toFixed(2)} mm
                  </td>
                  <td className="px-4 py-2.5 text-right font-mono font-bold text-[#0F3D73]">
                    {row.varsha_ai_mae.toFixed(2)} mm
                  </td>
                  <td className="px-4 py-2.5">
                    {row.ai_outperformed_traditional ? (
                      <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                        VARSHA Lower Error
                      </span>
                    ) : (
                      <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                        Traditional Competitive
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
