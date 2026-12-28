import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, Menu, RefreshCw } from 'lucide-react';
import { api } from './api/client';
import { Sidebar } from './components/Sidebar';
import type { DistrictForecast, NavPage, OverviewResponse } from './types/rainfall';
import { AgentCommandView } from './views/AgentCommandView';
import { CorrectionEngineView } from './views/CorrectionEngineView';
import { DatasetManagementView } from './views/DatasetManagementView';
import { DistrictMapView } from './views/DistrictMapView';
import { LiveRainfallView } from './views/LiveRainfallView';
import { ModelVerificationView } from './views/ModelVerificationView';
import { OverviewView } from './views/OverviewView';
import { ProbabilityForecastsView } from './views/ProbabilityForecastsView';
import { RegimeAnalysisView } from './views/RegimeAnalysisView';
import { SystemSettingsView } from './views/SystemSettingsView';

const PAGE_TITLES: Record<NavPage, { title: string; subtitle: string }> = {
  overview: {
    title: 'Meteorological Intelligence Overview',
    subtitle: 'Regime-aware monsoon forecast post-processing across prioritized Indian states',
  },
  live: {
    title: 'Live Rainfall Intelligence',
    subtitle: 'District-level raw NWP vs VARSHA AI corrected rainfall and uncertainty telemetry',
  },
  regimes: {
    title: 'Weather Regime Analysis',
    subtitle: 'MonsoonSense ML classification across 7 Indian synoptic rainfall regimes',
  },
  correction: {
    title: 'AI Correction Engine',
    subtitle: 'Adaptive multi-model bias correction with documented insufficient-sample fallback',
  },
  probability: {
    title: 'Probability Forecasts & IMD Thresholds',
    subtitle: 'Calibrated quantile exceedance probabilities (>64.5, >115.5, >204.4 mm)',
  },
  map: {
    title: 'District Risk Map',
    subtitle: 'Interactive OpenStreetMap choropleth built from authentic district boundary polygons',
  },
  agents: {
    title: 'Agent Command Centre',
    subtitle: 'Varsha Orchestrator & 5 specialized agents with real execution state and logs',
  },
  verification: {
    title: 'Model Verification & Skill Evaluation',
    subtitle: 'Chronological held-out comparison: Raw NWP vs Traditional Bias vs VARSHA AI',
  },
  datasets: {
    title: 'Dataset Management & Ingestion',
    subtitle: 'CSV & NetCDF upload, validation, missing-value checks, and IMD/ERA5 adapter status',
  },
  settings: {
    title: 'System Settings',
    subtitle: 'Pipeline hyperparameters, database repository, and offline deterministic controls',
  },
};

export function App() {
  const [activePage, setActivePage] = useState<NavPage>('overview');
  const [mobileOpen, setMobileOpen] = useState(false);
  const [selectedState, setSelectedState] = useState<string>('All');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [forecasts, setForecasts] = useState<DistrictForecast[]>([]);
  const [loading, setLoading] = useState(true);
  const [runningWorkflow, setRunningWorkflow] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDashboardData = useCallback(async (stateFilter: string) => {
    setError(null);
    try {
      const [ov, distRes] = await Promise.all([
        api.getOverview(stateFilter),
        api.getDistricts(stateFilter),
      ]);
      setOverview(ov);
      const fcList = distRes.districts
        .map((d) => d.latest_forecast)
        .filter((f): f is DistrictForecast => Boolean(f))
        .sort((a, b) => b.prob_very_heavy_gt_115_5_pct - a.prob_very_heavy_gt_115_5_pct || b.corrected_rainfall_mm - a.corrected_rainfall_mm);
      setForecasts(fcList);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load backend API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboardData(selectedState);
  }, [selectedState, loadDashboardData]);

  const handleRunWorkflow = async () => {
    setRunningWorkflow(true);
    try {
      await api.runAgentsWorkflow(
        selectedState !== 'All' ? { state_filter: selectedState } : {}
      );
      await loadDashboardData(selectedState);
    } finally {
      setRunningWorkflow(false);
    }
  };

  const pageMeta = PAGE_TITLES[activePage];
  const isSimulated = overview?.is_simulated ?? true;
  const states = overview?.priority_states || [
    'Tamil Nadu',
    'Kerala',
    'Karnataka',
    'Andhra Pradesh',
    'Telangana',
    'Maharashtra',
    'Odisha',
    'West Bengal',
    'Assam',
  ];

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        isSimulated={isSimulated}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 sm:px-6 py-3.5">
            <div className="flex items-center gap-3 min-w-0">
              <button
                onClick={() => setMobileOpen(true)}
                className="lg:hidden rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-100"
                aria-label="Open navigation"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="min-w-0">
                <h1 className="text-base sm:text-lg font-bold text-slate-900 truncate">
                  {pageMeta.title}
                </h1>
                <p className="text-xs text-slate-500 truncate">{pageMeta.subtitle}</p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <select
                aria-label="Filter by state"
                value={selectedState}
                onChange={(e) => setSelectedState(e.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
              >
                <option value="All">All 9 Priority States</option>
                {states.map((st) => (
                  <option key={st} value={st}>
                    {st}
                  </option>
                ))}
              </select>

              <button
                onClick={() => loadDashboardData(selectedState)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <RefreshCw className="h-3.5 w-3.5" /> Refresh
              </button>
            </div>
          </div>

          {/* Provenance & Experimental Notice Banner */}
          <div className="border-t border-slate-100 bg-slate-50 px-4 sm:px-6 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
            <div className="flex items-center gap-2">
              <AlertTriangle className="h-3.5 w-3.5 text-amber-600 shrink-0" />
              <span>
                <strong>{isSimulated ? 'SIMULATED DEMONSTRATION DATA' : overview?.data_source}:</strong>{' '}
                Experimental AI decision-support prototype (SIH26080) — NOT official IMD observations or government warnings.
              </span>
            </div>
            {overview?.last_updated && (
              <span className="font-mono text-slate-500">
                Updated: {new Date(overview.last_updated).toLocaleString()}
              </span>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6">
          {error && (
            <div className="mb-4 rounded-xl border border-red-200 bg-red-50 p-4 text-xs text-red-800">
              Backend connection error: {error}
            </div>
          )}

          {loading || !overview ? (
            <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
              Initializing VARSHA AI multi-agent hydrological dashboard...
            </div>
          ) : (
            <>
              {activePage === 'overview' && (
                <OverviewView
                  overview={overview}
                  forecasts={forecasts}
                  selectedState={selectedState}
                  onNavigate={setActivePage}
                />
              )}
              {activePage === 'live' && (
                <LiveRainfallView
                  forecasts={forecasts}
                  onRefreshWorkflow={handleRunWorkflow}
                  runningWorkflow={runningWorkflow}
                />
              )}
              {activePage === 'regimes' && <RegimeAnalysisView />}
              {activePage === 'correction' && <CorrectionEngineView />}
              {activePage === 'probability' && <ProbabilityForecastsView forecasts={forecasts} />}
              {activePage === 'map' && (
                <DistrictMapView
                  forecasts={forecasts}
                  states={states}
                  selectedState={selectedState}
                  onChangeState={setSelectedState}
                />
              )}
              {activePage === 'agents' && (
                <AgentCommandView onWorkflowCompleted={() => loadDashboardData(selectedState)} />
              )}
              {activePage === 'verification' && <ModelVerificationView />}
              {activePage === 'datasets' && (
                <DatasetManagementView onDataChanged={() => loadDashboardData(selectedState)} />
              )}
              {activePage === 'settings' && <SystemSettingsView />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
