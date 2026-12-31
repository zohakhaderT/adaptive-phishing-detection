// Contract between UI and the FastAPI backend (backend/schemas.py). Keep both in sync.
export type DriftState = "STABLE" | "WARNING" | "DRIFT DETECTED";
export type Risk = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type DataSource = "none" | "sample" | "pipeline_logs";

export interface SystemStatus {
  modelStatus: "ACTIVE" | "UNAVAILABLE";
  modelLoaded: boolean;
  driftStatus: DriftState;
  accuracy: number;
  phishingRecall: number;
  macroF1: number;
  urlsAnalyzed: number;
  lastAdaptation: string;
  modelVersion: string;
  servedVersion: string;
  lastPipelineVersion: string | null;
  versionMismatch: boolean;
  backendConnected: boolean;
  dataSource: DataSource;
}

export interface FeatureIndicator {
  name: string;
  value: string;
  level: "safe" | "warning" | "high";
  importance: number | null;
}

export interface URLScanResult {
  id: string;
  url: string;
  prediction: "PHISHING" | "LEGITIMATE";
  confidence: number;
  phishingProbability: number;
  risk: Risk;
  modelVersion: string;
  modelLoaded: boolean;
  timestamp: string;
  features: FeatureIndicator[];
  explanationSource: "global_feature_importance" | "none";
  formatWarning: boolean;
}

export interface DriftEvent {
  period: string;
  kind: "Stable" | "Warning" | "Drift Detected" | "Adaptation";
  f1: number;
  note: string;
}

export interface DriftStatus {
  state: DriftState;
  score: number;
  method: string;
  detectedAt: string;
  affectedFeatures: string[];
  currentWindow: string;
  referenceWindow: string;
  dataSource: DataSource;
}

export interface DistributionPoint {
  bin: string;
  reference: number;
  current: number;
}

export interface FeatureDistribution {
  feature: string;
  points: DistributionPoint[];
}

export interface HealthStatus {
  status: "ok";
  modelLoaded: boolean;
}

export interface ModelInfo {
  loaded: boolean;
  version: string | null;
  format: string | null;
  source: "base" | "active.json" | null;
  loadedAt: string | null;
  featureCount: number;
  error: string | null;
}

// Declared now, used by pages still to be built:
export interface ModelVersion { version: string; trainedAt: string; f1: number; }
export interface AdaptationEvent { id: string; date: string; trigger: string; detector: string; samples: number; replay: number; from: string; to: string; f1Before: number; f1After: number; status: "Successful" | "Failed" | "Rolled back"; }
export interface PerformanceMetric { strategy: string; accuracy: number; precision: number; recall: number; f1: number; phishingRecall: number; delayDays: number; retrains: number; costMin: number; }
export interface ReplaySample { id: string; pattern: string; type: "Recent" | "Adversarial"; label: "phishing" | "legitimate"; source: string; addedAt: string; usedInAdaptation: string | null; }
