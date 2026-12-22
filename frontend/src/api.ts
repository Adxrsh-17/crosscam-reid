import type {
  ApiErrorBody,
  EnrolResponse,
  HealthResponse,
  IdentifyResponse,
} from "./types";

async function parseJsonSafe<T>(res: Response): Promise<T | ApiErrorBody> {
  try {
    return (await res.json()) as T;
  } catch {
    return { error: `Unexpected server response (HTTP ${res.status}).` };
  }
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/health");
  const data = await parseJsonSafe<HealthResponse>(res);
  if (!res.ok) {
    const msg = "error" in data ? data.error : `Health check failed (HTTP ${res.status}).`;
    throw new ApiError(msg, res.status);
  }
  return data as HealthResponse;
}

export async function enrolTarget(
  name: string,
  files: File[],
): Promise<EnrolResponse> {
  const fd = new FormData();
  fd.append("name", name);
  for (const file of files) {
    fd.append("images", file);
  }

  const res = await fetch("/targets", { method: "POST", body: fd });
  const data = await parseJsonSafe<EnrolResponse>(res);
  if (!res.ok) {
    const msg = "error" in data ? data.error : `Enrolment failed (HTTP ${res.status}).`;
    throw new ApiError(msg, res.status);
  }
  return data as EnrolResponse;
}

export async function identifyImage(file: File): Promise<IdentifyResponse> {
  const fd = new FormData();
  fd.append("image", file);

  const res = await fetch("/identify", { method: "POST", body: fd });
  const data = await parseJsonSafe<IdentifyResponse>(res);
  if (!res.ok) {
    const msg = "error" in data ? data.error : `Identify failed (HTTP ${res.status}).`;
    throw new ApiError(msg, res.status);
  }
  return data as IdentifyResponse;
}
