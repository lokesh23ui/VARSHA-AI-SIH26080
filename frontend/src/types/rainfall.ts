export type NavPage =
  | 'overview'
  | 'live'
  | 'regimes'
  | 'correction'
  | 'probability'
  | 'map'
  | 'agents'
  | 'verification'
  | 'datasets'
  | 'settings';

export interface DistrictForecast {
  district_id: string;
  district_name: string;
  state_name: string;
  latitude: number;
  longitude: number;
  is_coastal: boolean;
  is_orographic: boolean;
  date: string;
  raw_nwp_rainfall_mm: number;
  corrected_rainfall_mm: number;
  absolute_correction_mm: number;
  percentage_correction_pct: number | null;
  model_selected: string;
  selection_reason: string;
  used_fallback: boolean;
  baseline_linear_mm: number;
  baseline_quantile_mapping_mm: number;
  global_rf_mm: number;
  global_gbr_mm: number;
  detected_regime: string;
  regime_confidence_pct: number;
  classification_source: string;
  is_uncertain_regime: boolean;
  missing_variables: string[];
  supporting_features: Record<string, unknown>;
  prob_heavy_gt_64_5_pct: number;
  prob_very_heavy_gt_115_5_pct: number;
  prob_extremely_heavy_gt_204_4_pct: number;
  quantile_p50_mm: number;
  quantile_p90_mm: number;
  risk_category: string;
  requires_attention: boolean;
  explanation: string;
  disclaimer: string;
  data_source: string;
  is_simulated: boolean;
  wind_speed_ms?: number;
  wind_dir_deg?: number;
  pressure_hpa?: number;
  humidity_pct?: number;
  temperature_c?: number;
}

export interface AgentStatusEntry {
  agent_name: string;
  role: string;
  responsibility: string;
  status: string;
  started_at?: string;
  completed_at?: string;
  last_execution?: string;
  duration_ms: number;
  retries: number;
  input_summary: string;
  output_summary: string;
  error_message?: string | null;
}

export interface OverviewResponse {
  monitored_districts: number;
  priority_states: string[];
  dominant_regime: string;
  avg_raw_rainfall_mm: number;
  avg_corrected_rainfall_mm: number;
  high_risk_districts: number;
  avg_heavy_rain_prob_pct: number;
  regime_distribution: { regime: string; count: number; share_pct: number }[];
  top_risk_districts: DistrictForecast[];
  state_comparison: {
    state: string;
    districts: number;
    avg_raw_mm: number;
    avg_corrected_mm: number;
    high_risk_count: number;
  }[];
  agent_status: AgentStatusEntry[];
  recent_logs: AgentStatusEntry[];
  data_source: string;
  is_simulated: boolean;
  latest_run_id: string;
  last_updated: string;
  verification_headline?: {
    mae_reduction_vs_raw_pct?: number;
    mae_reduction_vs_traditional_pct?: number;
    best_overall_model?: string;
    honest_scientific_notes?: string[];
  };
}

export interface RegimeProfile {
  regime: string;
  current_district_count: number;
  avg_raw_mm: number;
  avg_corrected_mm: number;
  avg_confidence_pct: number;
  training_samples: number;
  sufficient_data: boolean;
  correction_model: string;
  uses_fallback: boolean;
  reason: string;
}

export interface VerificationReport {
  generated_at: string;
  sample_size: number;
  train_size: number;
  train_date_range: string;
  test_date_range: string;
  data_source: string;
  is_simulated: boolean;
  continuous_metrics: Record<
    string,
    { mae: number; rmse: number; mbe: number; r2: number }
  >;
  contingency_metrics: Record<
    string,
    {
      key: string;
      label: string;
      threshold_mm: number;
      observed_events: number;
      predicted_events: number;
      hits: number;
      false_alarms: number;
      misses: number;
      correct_negatives: number;
      pod: number | null;
      far: number | null;
      csi: number | null;
    }[]
  >;
  per_regime_comparison: {
    regime: string;
    test_samples: number;
    raw_nwp_mae: number;
    traditional_linear_mae: number;
    varsha_ai_mae: number;
    ai_outperformed_traditional: boolean;
  }[];
  summary: {
    mae_reduction_vs_raw_pct: number;
    mae_reduction_vs_traditional_pct: number;
    best_overall_model: string;
    honest_scientific_notes: string[];
  };
}

export interface DatasetEntry {
  id: string;
  name: string;
  file_path: string;
  file_format: string;
  row_count: number;
  data_source: string;
  is_simulated: boolean;
  has_observations: boolean;
  created_at: string;
  validation: {
    valid: boolean;
    row_count: number;
    columns: string[];
    missing_values_by_column?: Record<string, number>;
    warnings: string[];
    errors: string[];
  };
}

export interface DataSourceAdapter {
  name: string;
  provider: string;
  configured: boolean;
  accessible: boolean;
  requires_auth: boolean;
  endpoint: string;
  notes: string;
}
