import { ReactNode } from "react";
import { AlertTriangle } from "lucide-react";
import type { DataSource } from "@/lib/types";

export const Card = ({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) => (
  <section className={`rounded-md border border-line bg-panel p-4 ${className}`}>
    {title && <h2 className="mb-3 text-sm font-medium text-muted">{title}</h2>}{children}</section>);
const tones: Record<string, string> = { good: "text-stable border-stable/40", warn: "text-drift border-drift/40", bad: "text-threat border-threat/40", neutral: "text-muted border-line" };
export const Badge = ({ tone = "neutral", children }: { tone?: keyof typeof tones; children: ReactNode }) => (
  <span className={`inline-block rounded border px-2 py-0.5 text-xs font-semibold ${tones[tone]}`}>{children}</span>);
export const RiskBadge = ({ risk }: { risk: string }) => <Badge tone={risk === "LOW" ? "good" : risk === "MEDIUM" ? "warn" : "bad"}>{risk}</Badge>;
export const StatusCard = ({ label, value, tone = "neutral", hint }: { label: string; value: string; tone?: keyof typeof tones; hint?: string }) => (
  <Card><p className="text-xs text-muted" title={hint}>{label}</p><p className={`mt-1 text-2xl font-semibold ${tone === "neutral" ? "" : tones[tone].split(" ")[0]}`}>{value}</p></Card>);

export const DataSourceBanner = ({ dataSource }: { dataSource: DataSource }) => {
  if (dataSource === "sample") {
    return (
      <div className="mb-4 flex flex-wrap items-center gap-2 rounded border border-drift/40 bg-panel px-3 py-2 text-xs text-drift">
        <Badge tone="warn">SAMPLE DATA</Badge>
        <span className="flex items-center gap-1.5">
          <AlertTriangle size={14} aria-hidden />
          Dev flag BACKEND_ALLOW_SAMPLE_DATA=1 is active. Figures are sample fixtures, not live pipeline logs.
        </span>
      </div>
    );
  }
  if (dataSource === "none") {
    return (
      <div className="mb-4 flex flex-wrap items-center gap-2 rounded border border-line bg-panel px-3 py-2 text-xs text-muted">
        <Badge tone="neutral">NO PIPELINE DATA</Badge>
        <span>No pipeline logs found in evaluation/results/. Run the M5 pipeline to populate drift and metric history.</span>
      </div>
    );
  }
  return (
    <div className="mb-4 flex flex-wrap items-center gap-2 rounded border border-stable/30 bg-panel px-3 py-2 text-xs text-stable">
      <Badge tone="good">PIPELINE LOGS</Badge>
      <span>Showing real metrics and drift logs from evaluation/results/.</span>
    </div>
  );
};

export const ModelUnavailableBanner = () => (
  <div role="alert" className="mb-4 flex items-center gap-2 rounded border border-threat/40 bg-panel px-3 py-2 text-xs text-threat">
    <AlertTriangle size={14} aria-hidden />
    <span><strong>Model unavailable:</strong> No validated model is currently loaded on the backend. Predictions will return HTTP 503 until a model is available.</span>
  </div>
);

export const VersionMismatchBanner = ({ servedVersion, lastPipelineVersion }: { servedVersion: string; lastPipelineVersion: string | null }) => (
  <div role="alert" className="mb-4 flex items-center gap-2 rounded border border-drift/40 bg-panel px-3 py-2 text-xs text-drift">
    <AlertTriangle size={14} aria-hidden />
    <span>
      <strong>Version mismatch:</strong> Pipeline logs record adapted model <code>{lastPipelineVersion ?? "?"}</code>, while the API is currently serving <code>{servedVersion}</code>. Adapted models are experimental and are published only when the pipeline is run with <code>--models-dir</code>.
    </span>
  </div>
);

export const Loading = ({ label = "Loading…" }: { label?: string }) => <div role="status" className="h-24 animate-pulse rounded-md border border-line bg-panel p-4 text-sm text-muted">{label}</div>;
export const ErrorState = ({ message }: { message: string }) => <div role="alert" className="rounded-md border border-threat/40 p-4 text-sm text-threat">{message}</div>;
export const EmptyState = ({ title, body }: { title: string; body: string }) => (
  <div className="rounded-md border border-dashed border-line p-10 text-center"><p className="font-medium">{title}</p><p className="mt-1 text-sm text-muted">{body}</p></div>);
export const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
export const defang = (u: string) => u.replace(/^http/i, "hxxp").replace(/\./g, "[.]");

export const fmtDate = (v: string) => { const d = new Date(v); return Number.isNaN(d.getTime()) ? v : d.toLocaleDateString(); };
