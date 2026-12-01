export type PredictionStatus = "good" | "bad" | "uncertain";

export interface HealthResponse {
  status: "ok" | "degraded";
  model_loaded: boolean;
  labels_count: number;
}

export interface FruitItem {
  id: string;
  name: string;
  icon: string;
  enabled: boolean;
}

export interface FruitsResponse {
  fruits: FruitItem[];
}

export interface ScoreItem {
  label: string;
  probability: number;
}

export interface PredictionResponse {
  fruit: string;
  label: string;
  status: PredictionStatus;
  confidence: number;
  is_confident: boolean;
  scores: ScoreItem[];
}

export interface ResetResponse {
  status: "reset";
}

export type CameraState = "requesting" | "active" | "denied" | "unavailable";

export type MeterState =
  | { kind: "idle" }
  | { kind: "analyzing"; fruitName: string }
  | { kind: "uncertain"; fruitId: string; fruitName: string }
  | { kind: "good"; confidence: number }
  | { kind: "bad"; confidence: number }
  | { kind: "error"; message: string };
