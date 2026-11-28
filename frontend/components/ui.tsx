import { ReactNode } from "react";
import { AlertTriangle } from "lucide-react";
export const Card = ({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) => (
  <section className={`rounded-md border border-line bg-panel p-4 ${className}`}>
    {title && <h2 className="mb-3 text-sm font-medium text-muted">{title}</h2>}{children}</section>);
const tones: Record<string, string> = { good: "text-stable border-stable/40", warn: "text-drift border-drift/40", bad: "text-threat border-threat/40", neutral: "text-muted border-line" };
export const Badge = ({ tone = "neutral", children }: { tone?: keyof typeof tones; children: ReactNode }) => (
  <span className={`inline-block rounded border px-2 py-0.5 text-xs font-semibold ${tones[tone]}`}>{children}</span>);
export const RiskBadge = ({ risk }: { risk: string }) => <Badge tone={risk === "LOW" ? "good" : risk === "MEDIUM" ? "warn" : "bad"}>{risk}</Badge>;
export const StatusCard = ({ label, value, tone = "neutral", hint }: { label: string; value: string; tone?: keyof typeof tones; hint?: string }) => (
  <Card><p className="text-xs text-muted" title={hint}>{label}</p><p className={`mt-1 text-2xl font-semibold ${tone === "neutral" ? "" : tones[tone].split(" ")[0]}`}>{value}</p></Card>);
// Shown while the backend serves sample data. Set NEXT_PUBLIC_SHOW_SAMPLE_BANNER=false once real logs exist.
export const MockBanner = () => process.env.NEXT_PUBLIC_SHOW_SAMPLE_BANNER === "false" ? null : (
  <p className="mb-4 flex items-center gap-2 rounded border border-drift/30 px-3 py-2 text-xs text-drift">
    <AlertTriangle size={14} aria-hidden /> Connected to the backend API. Drift and status figures are sample data until the pipeline writes real logs. They are not experimental results.</p>);
export const Loading = ({ label = "Loading…" }: { label?: string }) => <div role="status" className="h-24 animate-pulse rounded-md border border-line bg-panel p-4 text-sm text-muted">{label}</div>;
export const ErrorState = ({ message }: { message: string }) => <div role="alert" className="rounded-md border border-threat/40 p-4 text-sm text-threat">{message}</div>;
export const EmptyState = ({ title, body }: { title: string; body: string }) => (
  <div className="rounded-md border border-dashed border-line p-10 text-center"><p className="font-medium">{title}</p><p className="mt-1 text-sm text-muted">{body}</p></div>);
export const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
export const defang = (u: string) => u.replace(/^http/i, "hxxp").replace(/\./g, "[.]");

export const fmtDate = (v: string) => { const d = new Date(v); return Number.isNaN(d.getTime()) ? v : d.toLocaleDateString(); };
