// Exact TypeScript contract derived from model_service/app.py and model_service/store.py.

export interface HealthResponse {
  status: string;
  model_version: string;
  distance_limit: number;
  number_of_targets: number;
}

export interface EnrolResponse {
  id: number;
  name: string;
  count: number;
}

export interface MatchItem {
  id: number;
  name: string;
  distance: number;
  image_url: string;
}

export interface IdentifyResponse {
  decision: "known" | "new";
  match: MatchItem | null;
  distance: number | null;
  threshold: number;
  top_matches: MatchItem[];
}

export interface ApiErrorBody {
  error: string;
}
