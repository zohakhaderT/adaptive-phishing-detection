"use client";
import { useState } from "react";
import { analyzeUrl } from "@/lib/api";
import type { URLScanResult } from "@/lib/types";
import { Card, Badge, RiskBadge, ErrorState, MockBanner, pct, defang } from "@/components/ui";
const steps = ["Extracting URL features…", "Running classification…", "Checking risk indicators…"];
const lvl = { safe: ["Safe", "good"], warning: ["Warning", "warn"], high: ["High risk", "bad"] } as const;
export default function Scanner() {
  const [url, setUrl] = useState(""); const [busy, setBusy] = useState(false); const [step, setStep] = useState(0);
  const [err, setErr] = useState(""); const [res, setRes] = useState<URLScanResult>();
  async function run(e: React.FormEvent) {
    e.preventDefault(); setErr(""); setRes(undefined);
    try { const u = new URL(url.trim()); if (!/^https?:$/.test(u.protocol)) throw 0; } catch { return setErr("Enter a full URL starting with http:// or https://"); }
    setBusy(true); setStep(0); const t = setInterval(() => setStep((n) => Math.min(n + 1, 2)), 600);
    try { setRes(await analyzeUrl(url.trim())); } catch (e) { setErr(e instanceof Error ? e.message : "Analysis failed. Try again."); } finally { clearInterval(t); setBusy(false); }
  }
  return (<div className="space-y-6"><MockBanner />
    <h1 className="text-2xl font-semibold">URL Scanner</h1>
    <form onSubmit={run} className="flex flex-col gap-2 sm:flex-row" noValidate>
      <label htmlFor="url" className="sr-only">URL to analyze</label>
      <input id="url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://example.com/login" aria-invalid={!!err}
        className="flex-1 rounded border border-line bg-panel px-3 py-3 text-sm" />
      <button disabled={busy || !url} className="rounded bg-bone px-4 py-3 text-sm font-medium text-ink disabled:opacity-40">Analyze URL</button>
      <button type="button" onClick={() => { setUrl(""); setRes(undefined); setErr(""); }} className="rounded border border-line px-4 py-3 text-sm">Clear</button>
      <button type="button" onClick={() => setUrl("http://secure-login.account-verify.example.com/update?id=48213")} className="rounded border border-line px-4 py-3 text-sm text-muted">Use example</button>
    </form>
    {err && <ErrorState message={err} />}
    {busy && <p role="status" className="text-sm text-muted">{steps[step]}</p>}
    {res && <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Prediction"><p className={`text-3xl font-semibold ${res.prediction === "PHISHING" ? "text-threat" : "text-stable"}`}>{res.prediction}</p>
        <dl className="mt-4 grid grid-cols-2 gap-2 text-sm"><dt className="text-muted">Confidence</dt><dd>{pct(res.confidence)}</dd><dt className="text-muted">Risk</dt><dd><RiskBadge risk={res.risk} /></dd>
          <dt className="text-muted">Model</dt><dd>{res.modelVersion}</dd><dt className="text-muted">Time</dt><dd>{new Date(res.timestamp).toLocaleString()}</dd></dl>
        <p className="mt-4 break-all rounded bg-ink p-2 text-xs text-muted">Submitted (defanged, not a link): <code>{defang(res.url)}</code></p></Card>
      <Card title={`Analysis & explanation (${res.explanationSource} data)`}>
        <ul className="space-y-3">{res.features.map((f) => (<li key={f.name} className="text-sm"><div className="flex justify-between gap-2"><span>{f.name}: <span className="text-muted">{f.value}</span></span><Badge tone={lvl[f.level][1]}>{lvl[f.level][0]}</Badge></div>
          <div className="mt-1 h-1.5 rounded bg-line" aria-hidden><div className="h-full rounded bg-drift" style={{ width: `${f.importance * 300}%`, maxWidth: "100%" }} /></div></li>))}</ul>
        <p className="mt-3 text-xs text-muted">{res.explanationSource === "mock" ? "The backend used its rule-based stand-in, not the trained model." : "Simple URL indicators. Bar lengths are fixed heuristic weights, not per-prediction explanations."} Nothing is calculated in the browser.</p></Card></div>}</div>);
}
