import React, { useEffect, useState } from 'react';
import { Cpu, Database, Play, Upload } from 'lucide-react';
import { api } from '../api/client';
import type { DataSourceAdapter, DatasetEntry } from '../types/rainfall';

interface DatasetManagementViewProps {
  onDataChanged: () => Promise<void>;
}

export const DatasetManagementView: React.FC<DatasetManagementViewProps> = ({ onDataChanged }) => {
  const [datasets, setDatasets] = useState<DatasetEntry[]>([]);
  const [adapters, setAdapters] = useState<DataSourceAdapter[]>([]);
  const [uploading, setUploading] = useState(false);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const load = async () => {
    const res = await api.getDatasets();
    setDatasets(res.datasets);
    setAdapters(res.adapters);
  };

  useEffect(() => {
    load().catch(() => {});
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      const res = await api.uploadDataset(file);
      setStatusMsg(`Uploaded & validated '${String(res.name)}' (${String(res.format)}).`);
      await load();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  const handleTrain = async (datasetId: string) => {
    setBusyId(datasetId);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      await api.trainModels({ dataset_id: datasetId });
      setStatusMsg(`Retrained ML regime classifier, correction models, and quantile engine on dataset ${datasetId}.`);
      await onDataChanged();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setBusyId(null);
    }
  };

  const handleRunOnDataset = async (datasetId: string) => {
    setBusyId(datasetId);
    setStatusMsg(null);
    setErrorMsg(null);
    try {
      await api.runAgentsWorkflow({ dataset_id: datasetId });
      setStatusMsg(`Executed full 5-agent VARSHA workflow on dataset ${datasetId}.`);
      await onDataChanged();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Workflow run failed');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-base font-bold text-slate-900">
              Weather Dataset Ingestion (CSV &amp; NetCDF)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Validates physical rainfall bounds (&ge;0 mm), detects missing meteorological variables, and preserves SIMULATED vs User Upload provenance.
            </p>
          </div>
          <label className="inline-flex items-center gap-2 rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900 cursor-pointer">
            <Upload className="h-3.5 w-3.5" />
            {uploading ? 'Validating & Uploading...' : 'Upload .CSV or .NC File'}
            <input type="file" accept=".csv,.nc" onChange={handleUpload} className="hidden" />
          </label>
        </div>

        {statusMsg && (
          <div className="mt-3 rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-800">
            {statusMsg}
          </div>
        )}
        {errorMsg && (
          <div className="mt-3 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Registered Datasets */}
      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center gap-2">
          <Database className="h-4 w-4 text-[#0F3D73]" />
          <h4 className="text-sm font-semibold text-slate-900">Registered Datasets ({datasets.length})</h4>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
              <tr>
                <th className="px-4 py-2.5 font-semibold">Dataset Name</th>
                <th className="px-4 py-2.5 font-semibold">Format</th>
                <th className="px-4 py-2.5 font-semibold text-right">Rows</th>
                <th className="px-4 py-2.5 font-semibold">Source Provenance</th>
                <th className="px-4 py-2.5 font-semibold">Paired Obs</th>
                <th className="px-4 py-2.5 font-semibold text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {datasets.map((ds) => (
                <tr key={ds.id} className="hover:bg-slate-50">
                  <td className="px-4 py-3 font-medium text-slate-900">{ds.name}</td>
                  <td className="px-4 py-3 font-mono">{ds.file_format}</td>
                  <td className="px-4 py-3 text-right font-mono">{ds.row_count}</td>
                  <td className="px-4 py-3">
                    {ds.is_simulated ? (
                      <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                        SIMULATED
                      </span>
                    ) : (
                      <span className="rounded-full bg-blue-50 border border-blue-200 px-2 py-0.5 text-[11px] font-semibold text-blue-800">
                        {ds.data_source}
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3">{ds.has_observations ? 'Yes' : 'Forecast-only'}</td>
                  <td className="px-4 py-3 text-right space-x-2">
                    <button
                      onClick={() => handleRunOnDataset(ds.id)}
                      disabled={busyId === ds.id}
                      className="inline-flex items-center gap-1 rounded border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                    >
                      <Play className="h-3 w-3" /> Run Agents
                    </button>
                    {ds.has_observations && ds.row_count >= 60 && (
                      <button
                        onClick={() => handleTrain(ds.id)}
                        disabled={busyId === ds.id}
                        className="inline-flex items-center gap-1 rounded bg-[#0F3D73] px-2.5 py-1 text-[11px] font-medium text-white hover:bg-blue-900"
                      >
                        <Cpu className="h-3 w-3" /> Train Models
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* External Data Adapters */}
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <h4 className="text-sm font-semibold text-slate-900 mb-3">
          Meteorological Data Source Adapters (Access-Checked)
        </h4>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {adapters.map((ad) => (
            <div key={ad.name} className="rounded-lg border border-slate-200 p-4 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-bold text-slate-900">{ad.name}</span>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    ad.accessible
                      ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                      : 'bg-slate-100 text-slate-700 border border-slate-200'
                  }`}
                >
                  {ad.accessible ? 'Ready' : ad.requires_auth ? 'Auth Required' : 'Unavailable'}
                </span>
              </div>
              <div className="text-slate-500 font-mono text-[11px]">{ad.endpoint}</div>
              <p className="text-slate-600 leading-relaxed">{ad.notes}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
