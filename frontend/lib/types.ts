// Contract between UI and the future FastAPI backend. Keep in sync with Pydantic models.
export type DriftState = "STABLE" | "WARNING" | "DRIFT DETECTED";
export type Risk = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export interface SystemStatus { modelStatus: "ACTIVE" | "ADAPTING" | "OFFLINE"; driftStatus: DriftState;
  accuracy: number; phishingRecall: number; macroF1: number; urlsAnalyzed: number;
  lastAdaptation: string; modelVersion: string; backendConnected: boolean; }
export interface FeatureIndicator { name: string; value: string; level: "safe" | "warning" | "high"; importance: number; }
export interface URLScanResult { id: string; url: string; prediction: "PHISHING" | "LEGITIMATE"; confidence: number;
  risk: Risk; modelVersion: string; timestamp: string; features: FeatureIndicator[];
  explanationSource: "mock" | "shap" | "feature_importance"; }
export interface DriftEvent { period: string; kind: "Stable" | "Warning" | "Drift Detected" | "Adaptation"; f1: number; note: string; }
export interface DriftStatus { state: DriftState; score: number; method: string; detectedAt: string;
  affectedFeatures: string[]; currentWindow: string; referenceWindow: string; }
export interface DistributionPoint { bin: string; reference: number; current: number; }
export interface FeatureDistribution { feature: string; points: DistributionPoint[]; }
// Declared now, used by pages still to be built:
export interface ModelVersion { version: string; trainedAt: string; f1: number; }
export interface AdaptationEvent { id: string; date: string; trigger: string; detector: string; samples: number; replay: number; from: string; to: string; f1Before: number; f1After: number; status: "Successful" | "Failed" | "Rolled back"; }
export interface PerformanceMetric { strategy: string; accuracy: number; precision: number; recall: number; f1: number; phishingRecall: number; delayDays: number; retrains: number; costMin: number; }
export interface ReplaySample { id: string; pattern: string; type: "Recent" | "Adversarial"; label: "phishing" | "legitimate"; source: string; addedAt: string; usedInAdaptation: string | null; }
