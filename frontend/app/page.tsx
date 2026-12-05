"use client";
import { useEffect, useState } from "react";
import { getSystemStatus, getDriftHistory } from "@/lib/api";
import type { SystemStatus, DriftEvent } from "@/lib/types";
import { StatusCard, Card, Loading, ErrorState, EmptyState, DataSourceBanner, ModelUnavailableBanner, VersionMismatchBanner, pct, fmtDate } from "@/components/ui";
import DriftTimeline from "@/components/DriftTimeline";
export default function Dashboard() {
  const [s, setS] = useState<SystemStatus>(); const [h, setH] = useState<DriftEvent[]>(); const [err, setErr] = useState("");
  useEffect(() => { Promise.all([getSystemStatus(), getDriftHistory()]).then(([a, b]) => { setS(a); setH(b); }).catch((e) => setErr(e instanceof Error ? e.message : "Could not reach the backend. Check NEXT_PUBLIC_API_URL.")); }, []);
  if (err) return <ErrorState message={err} />;
  if (!s || !h) return <Loading label="Loading system status…" />;
  const dt = s.driftStatus === "STABLE" ? "good" : s.driftStatus === "WARNING" ? "warn" : "bad";
  const servedTone = !s.modelLoaded ? "bad" : s.versionMismatch ? "warn" : "neutral";
  return (<div className="space-y-6">
    <DataSourceBanner dataSource={s.dataSource} />
    {!s.modelLoaded && <ModelUnavailableBanner />}
    {s.versionMismatch && <VersionMismatchBanner servedVersion={s.servedVersion} lastPipelineVersion={s.lastPipelineVersion} />}
    <header><h1 className="text-2xl font-semibold">Model health over time</h1>
      <p className="mt-1 max-w-prose text-sm text-muted">Phishing URLs change. When they do, accuracy drops until the model is updated. Each marker below is a drift event the system detected or responded to.</p></header>
    <Card title="Macro F1 by window">{h.length ? <DriftTimeline events={h} /> : <EmptyState title="No drift timeline yet" body="Run the pipeline to record window drift and adaptation events." />}</Card>
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      <StatusCard label="Model status" value={s.modelStatus} tone={s.modelLoaded ? "good" : "bad"} />
      <StatusCard label="Drift status" value={s.driftStatus} tone={dt} hint="Whether recent URLs differ from the reference data" />
      <StatusCard label="Accuracy" value={pct(s.accuracy)} />
      <StatusCard label="Phishing recall" value={pct(s.phishingRecall)} hint="Share of phishing URLs correctly flagged" />
      <StatusCard label="Macro F1" value={pct(s.macroF1)} hint="F1 averaged over both classes" />
      <StatusCard label="URLs analyzed" value={s.urlsAnalyzed.toLocaleString()} />
      <StatusCard label="Last pipeline adaptation" value={fmtDate(s.lastAdaptation)} hint={s.lastPipelineVersion ? `Latest logged pipeline version: ${s.lastPipelineVersion}` : "No pipeline adaptation logged yet"} />
      <StatusCard label="Served model version" value={s.servedVersion} tone={servedTone} hint="Version currently loaded by the API ModelRegistry" /></div></div>);
}
