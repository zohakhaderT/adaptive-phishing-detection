// Real API calls to the FastAPI backend (backend/app.py).
// Set NEXT_PUBLIC_API_URL in .env.local (default http://localhost:8000).
import type { SystemStatus, URLScanResult, DriftStatus, DriftEvent, FeatureDistribution } from "../types";

export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API}${path}`, { ...init, cache: "no-store" });
  } catch {
    throw new Error(`Cannot reach the backend at ${API}. Is it running?`);
  }
  if (!res.ok) {
    let msg = `Backend error (${res.status})`;
    try {
      const body = await res.json();
      // FastAPI validation errors: {detail: [{msg: "Value error, ..."}]}
      if (Array.isArray(body?.detail) && body.detail[0]?.msg) msg = String(body.detail[0].msg).replace(/^Value error, /, "");
      else if (typeof body?.detail === "string") msg = body.detail;
    } catch { /* keep default message */ }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const getSystemStatus = () => request<SystemStatus>("/status");                 // GET /status
export const getDriftStatus = () => request<DriftStatus>("/drift/status");             // GET /drift/status

// GET /drift/history. A window can have both a drift event and an adaptation event;
// make the labels unique so the chart and list treat them as separate points.
export async function getDriftHistory(): Promise<DriftEvent[]> {
  const events = await request<DriftEvent[]>("/drift/history");
  const seen = new Map<string, number>();
  return events.map((e) => {
    const n = (seen.get(e.period) ?? 0) + 1;
    seen.set(e.period, n);
    return n === 1 ? e : { ...e, period: `${e.period} (update)` };
  });
}

// GET /drift/distributions. The chart shows percentages; accept fractions (0-1) too.
export async function getDistributions(): Promise<FeatureDistribution[]> {
  const data = await request<FeatureDistribution[]>("/drift/distributions");
  const max = Math.max(0, ...data.flatMap((f) => f.points.flatMap((p) => [p.reference, p.current])));
  if (max > 0 && max <= 1) {
    return data.map((f) => ({ ...f, points: f.points.map((p) => ({ ...p, reference: +(p.reference * 100).toFixed(1), current: +(p.current * 100).toFixed(1) })) }));
  }
  return data;
}

// POST /predict
export const analyzeUrl = (url: string) =>
  request<URLScanResult>("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
