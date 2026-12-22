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

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function parseJsonSafe<T>(res: Response): Promise<T | ApiErrorBody> {
  try {
    return (await res.json()) as T;
  } catch {
    return { error: `Unexpected server response (HTTP ${res.status}).` };
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/health");
  const data = await parseJsonSafe<HealthResponse>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Health check failed (${res.status})`, res.status);
  }
  return data as HealthResponse;
}

export async function enrolTarget(name: string, files: File[]): Promise<EnrolResponse> {
  const fd = new FormData();
  fd.append("name", name);
  for (const file of files) fd.append("images", file);
  const res = await fetch("/targets", { method: "POST", body: fd });
  const data = await parseJsonSafe<EnrolResponse>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Enrolment failed (${res.status})`, res.status);
  }
  return data as EnrolResponse;
}

export async function identifyImage(
  file: File,
): Promise<{ data: IdentifyResponse; latencyMs: number }> {
  const fd = new FormData();
  fd.append("image", file);
  const t0 = performance.now();
  const res = await fetch("/identify", { method: "POST", body: fd });
  const latencyMs = performance.now() - t0;
  const data = await parseJsonSafe<IdentifyResponse>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Identify failed (${res.status})`, res.status);
  }
  return { data: data as IdentifyResponse, latencyMs };
}
