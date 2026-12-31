"use client";
import { useEffect, useState } from "react";
import { analyzeUrl, getSystemStatus } from "@/lib/api";
import type { URLScanResult } from "@/lib/types";
import { Card, Badge, RiskBadge, ErrorState, ModelUnavailableBanner, pct, defang } from "@/components/ui";
const steps = ["Extracting URL features…", "Running classification…", "Checking risk indicators…"];
const lvl = { safe: ["Safe", "good"], warning: ["Warning", "warn"], high: ["High risk", "bad"] } as const;
export default function Scanner() {
  const [url, setUrl] = useState(""); const [busy, setBusy] = useState(false); const [step, setStep] = useState(0);
  const [err, setErr] = useState(""); const [res, setRes] = useState<URLScanResult>();
  const [modelLoaded, setModelLoaded] = useState<boolean>(true);
  useEffect(() => { getSystemStatus().then((s) => setModelLoaded(s.modelLoaded)).catch(() => {}); }, []);
  async function run(e: React.FormEvent) {
    e.preventDefault(); setErr(""); setRes(undefined);
    try { const u = new URL(url.trim()); if (!/^https?:$/.test(u.protocol)) throw 0; } catch { return setErr("Enter a full URL starting with http:// or https://"); }
    setBusy(true); setStep(0); const t = setInterval(() => setStep((n) => Math.min(n + 1, 2)), 600);
    try { setRes(await analyzeUrl(url.trim())); } catch (e) { setErr(e instanceof Error ? e.message : "Analysis failed. Try again."); } finally { clearInterval(t); setBusy(false); }
  }
  return (<div className="space-y-6">
    {!modelLoaded && <ModelUnavailableBanner />}
    <h1 className="text-2xl font-semibold">URL Scanner</h1>
    <p className="rounded border border-line bg-panel px-3 py-2 text-xs text-muted">
      <strong>Known limitation:</strong> The base model was trained on the PhiUSIIL dataset, where legitimate URLs are almost exclusively bare <code>https://www.domain</code> homepages without paths, queries, or trailing slashes. As a result, legitimate real-world URLs that contain paths, queries, trailing slashes, HTTP, or are missing <code>www.</code> (for example <code>https://github.com/torvalds/linux</code>) may be scored as <code>PHISHING</code>.
    </p>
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
        {res.formatWarning && <p role="status" className="mt-2 rounded border border-drift/40 bg-ink px-2.5 py-1.5 text-xs text-drift">Format not validated, verify manually</p>}
        <dl className="mt-4 grid grid-cols-2 gap-2 text-sm">
          <dt className="text-muted">Confidence</dt><dd>{pct(res.confidence)}</dd>
          <dt className="text-muted">Phishing probability</dt><dd>{pct(res.phishingProbability)}</dd>
          <dt className="text-muted">Risk</dt><dd><RiskBadge risk={res.risk} /></dd>
          <dt className="text-muted">Model</dt><dd>{res.modelVersion}</dd>
          <dt className="text-muted">Time</dt><dd>{new Date(res.timestamp).toLocaleString()}</dd></dl>
        <p className="mt-4 break-all rounded bg-ink p-2 text-xs text-muted">Submitted (defanged, not a link): <code>{defang(res.url)}</code></p></Card>
      <Card title={`16 URL features (${res.explanationSource})`}>
        <ul className="space-y-3">{res.features.map((f) => (<li key={f.name} className="text-sm"><div className="flex justify-between gap-2"><span>{f.name}: <span className="text-muted">{f.value}</span></span><Badge tone={lvl[f.level][1]}>{lvl[f.level][0]}</Badge></div>
          {f.importance !== null ? (
            <div className="mt-1 h-1.5 rounded bg-line" aria-hidden><div className="h-full rounded bg-drift" style={{ width: `${Math.min(f.importance * 300, 100)}%` }} /></div>
          ) : (
            <p className="mt-0.5 text-[11px] text-muted">Global importance unavailable</p>
          )}</li>))}</ul>
        <p className="mt-3 text-xs text-muted">{res.explanationSource === "global_feature_importance" ? "Bar lengths show the model's global feature_importances_ (shared across all URLs, not per-prediction SHAP values). Risk badges are display-only hints." : "Model global feature importances were not available for this artifact."} Nothing is calculated in the browser.</p></Card></div>}</div>);
}
