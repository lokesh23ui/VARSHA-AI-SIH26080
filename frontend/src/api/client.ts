import type {
  DataSourceAdapter,
  DatasetEntry,
  DistrictForecast,
  OverviewResponse,
  RegimeProfile,
  VerificationReport,
} from '../types/rainfall';

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function apiJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => apiJson<{ status: string; models_ready: boolean; llm_mode: string; latest_run_id: string }>('/api/health'),

  getOverview: (state?: string) => {
    const qs = state && state !== 'All' ? `?state=${encodeURIComponent(state)}` : '';
    return apiJson<OverviewResponse>(`/api/dashboard/overview${qs}`);
  },

  getDistricts: (state?: string) => {
    const qs = state && state !== 'All' ? `?state=${encodeURIComponent(state)}` : '';
    return apiJson<{
      count: number;
      states: string[];
      districts: Array<{
        district_id: string;
        district_name: string;
        state_name: string;
        latitude: number;
        longitude: number;
        is_coastal: boolean;
        is_orographic: boolean;
        climate_zone: string;
        latest_forecast?: DistrictForecast;
      }>;
    }>(`/api/districts${qs}`);
  },

  getGeoJson: (state?: string) => {
    const qs = state && state !== 'All' ? `?state=${encodeURIComponent(state)}` : '';
    return apiJson<GeoJSON.FeatureCollection>(`/api/geographical/geojson${qs}`);
  },

  getWeatherRegimes: () =>
    apiJson<{
      regimes: RegimeProfile[];
      classifier_metrics: Record<string, unknown>;
      data_source: string;
      is_simulated: boolean;
    }>('/api/weather/regimes'),

  classifyWeather: (payload: Record<string, unknown>) =>
    apiJson<Record<string, unknown>>('/api/weather/classify', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  correctForecast: (payload: Record<string, unknown>) =>
    apiJson<{
      district_name: string;
      state_name: string;
      regime_classification: Record<string, unknown>;
      correction: Record<string, unknown>;
    }>('/api/forecast/correct', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  calculateProbability: (payload: Record<string, unknown>) =>
    apiJson<{
      detected_regime: string;
      corrected_rainfall_mm: number;
      probability: Record<string, unknown>;
      calibration: Record<string, unknown>;
    }>('/api/forecast/probability', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getAgentsStatus: () =>
    apiJson<{
      run_id: string;
      workflow_status: string;
      started_at: string;
      completed_at: string;
      duration_ms: number;
      dominant_regime: string;
      district_count: number;
      agents: OverviewResponse['agent_status'];
      agent_messages: Array<{
        timestamp: string;
        sender: string;
        recipient: string;
        topic: string;
        payload: Record<string, unknown>;
      }>;
    }>('/api/agents/status'),

  getAgentLogs: (limit = 40) =>
    apiJson<{ logs: OverviewResponse['recent_logs'] }>(`/api/agents/logs?limit=${limit}`),

  runAgentsWorkflow: (payload: { dataset_id?: string; state_filter?: string; scenario_seed?: number } = {}) =>
    apiJson<Record<string, unknown>>('/api/agents/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getVerificationReport: () =>
    apiJson<{
      verification_report: VerificationReport;
      probabilistic_calibration: Record<string, unknown>;
    }>('/api/verification/report'),

  getModels: () =>
    apiJson<{
      registry: Record<string, unknown>;
      probabilistic_calibration: Record<string, unknown>;
    }>('/api/models'),

  trainModels: (payload: { dataset_id?: string; min_regime_samples?: number; chronological_split_ratio?: number } = {}) =>
    apiJson<Record<string, unknown>>('/api/models/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getDatasets: () =>
    apiJson<{ datasets: DatasetEntry[]; adapters: DataSourceAdapter[] }>('/api/datasets'),

  uploadDataset: async (file: File) => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`${API_BASE}/api/datasets/upload`, {
      method: 'POST',
      body: form,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || data.message || 'Upload failed');
    }
    return data as Record<string, unknown>;
  },

  getSettings: () =>
    apiJson<{ settings: Record<string, unknown>; data_sources: DataSourceAdapter[] }>('/api/settings'),

  updateSettings: (payload: Record<string, unknown>) =>
    apiJson<{ settings: Record<string, unknown> }>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
};
