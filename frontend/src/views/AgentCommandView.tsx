import React, { useEffect, useState } from 'react';
import { Bot, CheckCircle2, Play, RefreshCw, AlertCircle } from 'lucide-react';
import { api } from '../api/client';
import type { AgentStatusEntry } from '../types/rainfall';

interface AgentCommandViewProps {
  onWorkflowCompleted: () => Promise<void>;
}

export const AgentCommandView: React.FC<AgentCommandViewProps> = ({ onWorkflowCompleted }) => {
  const [statusData, setStatusData] = useState<{
    run_id: string;
    workflow_status: string;
    started_at: string;
    completed_at: string;
    duration_ms: number;
    dominant_regime: string;
    district_count: number;
    agents: AgentStatusEntry[];
    agent_messages: Array<{
      timestamp: string;
      sender: string;
      recipient: string;
      topic: string;
      payload: Record<string, unknown>;
    }>;
  } | null>(null);
  const [logs, setLogs] = useState<AgentStatusEntry[]>([]);
  const [running, setRunning] = useState(false);

  const loadData = async () => {
    const [st, lg] = await Promise.all([api.getAgentsStatus(), api.getAgentLogs(30)]);
    setStatusData(st);
    setLogs(lg.logs);
  };

  useEffect(() => {
    loadData().catch(() => {});
  }, []);

  const handleRunWorkflow = async () => {
    setRunning(true);
    try {
      await api.runAgentsWorkflow({});
      await loadData();
      await onWorkflowCompleted();
    } finally {
      setRunning(false);
    }
  };

  if (!statusData) {
    return <div className="p-8 text-sm text-slate-500">Loading Agent Command Centre...</div>;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5">
        <div>
          <h3 className="text-base font-bold text-slate-900">
            VARSHA Multi-Agent Command Centre
          </h3>
          <p className="text-xs text-slate-500 mt-0.5 font-mono">
            Latest Run: {statusData.run_id} • Duration: {statusData.duration_ms.toFixed(1)} ms •
            Districts: {statusData.district_count} • Dominant: {statusData.dominant_regime}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => loadData()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh Telemetry
          </button>
          <button
            onClick={handleRunWorkflow}
            disabled={running}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0F3D73] px-4 py-2 text-xs font-semibold text-white hover:bg-blue-900 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? 'Executing Orchestrator...' : 'Trigger Full Forecast Analysis'}
          </button>
        </div>
      </div>

      {/* 6 Agent Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {statusData.agents.map((ag) => (
          <div key={ag.agent_name} className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-50 text-[#0F3D73]">
                  <Bot className="h-4 w-4" />
                </div>
                <div>
                  <div className="text-sm font-bold text-slate-900">{ag.agent_name}</div>
                  <div className="text-[11px] font-medium text-cyan-800">{ag.role}</div>
                </div>
              </div>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                  ag.status === 'failed'
                    ? 'bg-red-50 text-red-700 border border-red-200'
                    : 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                }`}
              >
                {ag.status === 'failed' ? (
                  <AlertCircle className="h-3 w-3" />
                ) : (
                  <CheckCircle2 className="h-3 w-3" />
                )}
                {ag.status}
              </span>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">{ag.responsibility}</p>

            <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-2.5 text-[11px] space-y-1">
              <div>
                <span className="font-semibold text-slate-800">Input:</span>{' '}
                <span className="text-slate-600">{ag.input_summary}</span>
              </div>
              <div>
                <span className="font-semibold text-slate-800">Output:</span>{' '}
                <span className="text-slate-700">{ag.output_summary}</span>
              </div>
              <div className="flex items-center justify-between pt-1 text-slate-500 font-mono">
                <span>Duration: {ag.duration_ms.toFixed(1)} ms</span>
                <span>Retries: {ag.retries}</span>
              </div>
              {ag.error_message && (
                <div className="text-red-700 font-mono">Error: {ag.error_message}</div>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Inter-agent message bus + Persisted SQLite Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-5">
          <h4 className="text-sm font-semibold text-slate-900 mb-3">
            Structured Inter-Agent Message Bus
          </h4>
          <div className="space-y-2.5 max-h-80 overflow-y-auto">
            {statusData.agent_messages.map((msg, i) => (
              <div key={i} className="rounded-lg border border-slate-200 p-3 text-xs">
                <div className="flex items-center justify-between font-semibold text-[#0F3D73]">
                  <span>
                    {msg.sender} &rarr; {msg.recipient}
                  </span>
                  <span className="font-mono text-[10px] text-slate-400">{msg.topic}</span>
                </div>
                <pre className="mt-1.5 rounded bg-slate-50 p-2 text-[11px] font-mono text-slate-700 overflow-x-auto">
                  {JSON.stringify(msg.payload, null, 2)}
                </pre>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-200">
            <h4 className="text-sm font-semibold text-slate-900">Execution Log History (SQLite)</h4>
          </div>
          <div className="overflow-x-auto max-h-80">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2 font-semibold">Agent</th>
                  <th className="px-4 py-2 font-semibold">Status</th>
                  <th className="px-4 py-2 font-semibold text-right">Duration</th>
                  <th className="px-4 py-2 font-semibold">Output Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {logs.map((l, i) => (
                  <tr key={i} className="hover:bg-slate-50">
                    <td className="px-4 py-2 font-medium text-slate-900">{l.agent_name}</td>
                    <td className="px-4 py-2 font-mono text-emerald-700">{l.status}</td>
                    <td className="px-4 py-2 text-right font-mono">{l.duration_ms.toFixed(1)} ms</td>
                    <td className="px-4 py-2 text-slate-600">{l.output_summary}</td>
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
