import type { BagState, GridMetadata, JobEvent, PoseSeries, ReferenceSeries, Settings, TopicInfo } from "./types";

declare global {
  interface Window {
    __ROS_TOOLS_RUNTIME__?: { baseUrl: string; token: string };
  }
}

function runtime() {
  return window.__ROS_TOOLS_RUNTIME__ ?? {
    baseUrl: import.meta.env.VITE_API_URL ?? "http://127.0.0.1:43821",
    token: import.meta.env.VITE_API_TOKEN ?? "dev-token",
  };
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const value = runtime();
  const headers = new Headers(init.headers);
  headers.set("X-Sidecar-Token", value.token);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  const response = await fetch(`${value.baseUrl}${path}`, { ...init, headers });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<{ ok: boolean; version: string }>("/api/v1/health"),
  settings: () => request<Settings>("/api/v1/settings"),
  updateSettings: (values: Partial<Settings>) => request<Settings>("/api/v1/settings", {
    method: "PUT", body: JSON.stringify(values),
  }),
  currentBag: () => request<BagState>("/api/v1/bags/current"),
  clearCache: () => request<{ cleared: boolean }>("/api/v1/cache/clear", { method: "POST" }),
  topics: (query = "") => request<{ items: TopicInfo[]; total: number }>(`/api/v1/topics?query=${encodeURIComponent(query)}`),
  openBag: (path: string, force_rebuild = false, cache_dir?: string) => request<{ job_id: string }>("/api/v1/bags/open", {
    method: "POST", body: JSON.stringify({ path, force_rebuild, cache_dir }),
  }),
  job: (id: string) => request<JobEvent>(`/api/v1/jobs/${encodeURIComponent(id)}`),
  cancelJob: (id: string) => request<{ cancelled: boolean }>(`/api/v1/jobs/${encodeURIComponent(id)}`, { method: "DELETE" }),
  pose: (topic: string, maximum = 5000) => request<PoseSeries>(`/api/v1/pose/${encodeURIComponent(topic)}/series?maximum=${maximum}`),
  tfGraph: () => request<{ frames: string[]; relationships: Array<Record<string, unknown>> }>("/api/v1/tf/graph"),
  validateTransform: (payload: unknown) => request<Record<string, unknown>>("/api/v1/transforms/validate", { method: "POST", body: JSON.stringify(payload) }),
  runTransform: (payload: unknown) => request<{ job_id: string }>("/api/v1/transforms/run", { method: "POST", body: JSON.stringify(payload) }),
  loadReference: (payload: unknown) => request<ReferenceSeries>("/api/v1/reference/load", { method: "POST", body: JSON.stringify(payload) }),
  updateReference: (offsets: number[]) => request<ReferenceSeries>("/api/v1/reference/config", { method: "PUT", body: JSON.stringify({ offsets }) }),
  buildGlobal: (payload: unknown) => request<{ job_id: string }>("/api/v1/maps/global", { method: "POST", body: JSON.stringify(payload) }),
  buildLocal: (payload: unknown) => request<{ job_id: string }>("/api/v1/maps/local", { method: "POST", body: JSON.stringify(payload) }),
  mapMetadata: (id: string) => request<GridMetadata>(`/api/v1/maps/${encodeURIComponent(id)}/metadata`),
  mapGrid: async (id: string) => {
    const value = runtime();
    const response = await fetch(`${value.baseUrl}/api/v1/maps/${encodeURIComponent(id)}/grid`, { headers: { "X-Sidecar-Token": value.token } });
    if (!response.ok) throw new Error(await response.text());
    return response.arrayBuffer();
  },
  logs: () => request<{ items: Array<{ level: string; message: string }>; total: number }>("/api/v1/logs"),
};

export function subscribeEvents(onEvent: (event: JobEvent) => void): () => void {
  const value = runtime();
  const socket = new WebSocket(`${value.baseUrl.replace(/^http/, "ws")}/ws/events?token=${encodeURIComponent(value.token)}`);
  socket.onmessage = (message) => onEvent(JSON.parse(message.data) as JobEvent);
  return () => socket.close();
}
