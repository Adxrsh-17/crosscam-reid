export interface HealthResponse {
  status: string;
  model_version: string;
  distance_limit: number;
  number_of_targets: number;
}

export interface TargetImageRecord {
  id: number;
  filename: string;
  image_url: string;
  sha256: string;
  model_version: string;
}

export interface AuditEvent {
  action: string;
  detail: string;
  created_at: string;
}

export interface TargetRecord {
  id: number;
  name: string;
  count: number;
  created_at: string;
  updated_at: string;
  images: TargetImageRecord[];
  history: AuditEvent[];
}

export interface ImageUploadStatus {
  filename: string;
  status: "registered" | "duplicate" | "rejected";
  warning: string | null;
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
  existing_targets?: TargetRecord[];
}

export class ApiError extends Error {
  status: number;
  existingTargets?: TargetRecord[];
  constructor(message: string, status: number, existingTargets?: TargetRecord[]) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.existingTargets = existingTargets;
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

export async function listTargets(): Promise<{ targets: TargetRecord[]; count: number }> {
  const res = await fetch("/targets");
  const data = await parseJsonSafe<{ targets: TargetRecord[]; count: number }>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Failed to load targets (${res.status})`, res.status);
  }
  return data as { targets: TargetRecord[]; count: number };
}

export async function checkTargetName(name: string): Promise<{ exists: boolean; matches: TargetRecord[] }> {
  const fd = new FormData();
  fd.append("name", name);
  const res = await fetch("/targets/check", { method: "POST", body: fd });
  const data = await parseJsonSafe<{ exists: boolean; matches: TargetRecord[] }>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Check failed (${res.status})`, res.status);
  }
  return data as { exists: boolean; matches: TargetRecord[] };
}

export async function enrolTarget(name: string, files: File[]): Promise<EnrolResponse> {
  const fd = new FormData();
  fd.append("name", name);
  for (const file of files) fd.append("images", file);
  const res = await fetch("/targets", { method: "POST", body: fd });
  const data = await parseJsonSafe<EnrolResponse>(res);
  if (!res.ok) {
    const errBody = data as ApiErrorBody;
    throw new ApiError(
      errBody.error || `Enrolment failed (${res.status})`,
      res.status,
      errBody.existing_targets,
    );
  }
  return data as EnrolResponse;
}

export async function addTargetImages(
  targetId: number,
  files: File[],
): Promise<{ target: TargetRecord; added: number; statuses: ImageUploadStatus[] }> {
  const fd = new FormData();
  for (const file of files) fd.append("images", file);
  const res = await fetch(`/targets/${targetId}/images`, { method: "POST", body: fd });
  const data = await parseJsonSafe<{ target: TargetRecord; added: number; statuses: ImageUploadStatus[] }>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Add images failed (${res.status})`, res.status);
  }
  return data as { target: TargetRecord; added: number; statuses: ImageUploadStatus[] };
}

export async function replaceTargetImages(
  targetId: number,
  files: File[],
): Promise<{ target: TargetRecord; replaced_with: number; removed_old: number; statuses: ImageUploadStatus[] }> {
  const fd = new FormData();
  for (const file of files) fd.append("images", file);
  const res = await fetch(`/targets/${targetId}/images`, { method: "PUT", body: fd });
  const data = await parseJsonSafe<{ target: TargetRecord; replaced_with: number; removed_old: number; statuses: ImageUploadStatus[] }>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Replace images failed (${res.status})`, res.status);
  }
  return data as { target: TargetRecord; replaced_with: number; removed_old: number; statuses: ImageUploadStatus[] };
}

export async function renameTarget(targetId: number, name: string): Promise<TargetRecord> {
  const res = await fetch(`/targets/${targetId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  const data = await parseJsonSafe<TargetRecord>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Rename failed (${res.status})`, res.status);
  }
  return data as TargetRecord;
}

export async function deleteTargetImage(targetId: number, imageId: number): Promise<TargetRecord> {
  const res = await fetch(`/targets/${targetId}/images/${imageId}`, { method: "DELETE" });
  const data = await parseJsonSafe<TargetRecord>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Delete image failed (${res.status})`, res.status);
  }
  return data as TargetRecord;
}

export async function deleteTarget(targetId: number): Promise<{ deleted: boolean; id: number }> {
  const res = await fetch(`/targets/${targetId}`, { method: "DELETE" });
  const data = await parseJsonSafe<{ deleted: boolean; id: number }>(res);
  if (!res.ok) {
    throw new ApiError("error" in data ? data.error : `Delete target failed (${res.status})`, res.status);
  }
  return data as { deleted: boolean; id: number };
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
