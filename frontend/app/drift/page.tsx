"use client";
import { useEffect, useState } from "react";
import { getDriftStatus, getDriftHistory, getDistributions } from "@/lib/api";
import type { DriftStatus, DriftEvent, FeatureDistribution } from "@/lib/types";
import { Card, Badge, Loading, ErrorState, EmptyState, DataSourceBanner, fmtDate } from "@/components/ui";
import DriftTimeline from "@/components/DriftTimeline"; import DistributionChart from "@/components/DistributionChart";
export default function Drift() {
  const [d, setD] = useState<DriftStatus>(); const [h, setH] = useState<DriftEvent[]>(); const [dist, setDist] = useState<FeatureDistribution[]>(); const [sel, setSel] = useState(0); const [err, setErr] = useState("");
  useEffect(() => { Promise.all([getDriftStatus(), getDriftHistory(), getDistributions()]).then(([a, b, c]) => { setD(a); setH(b); setDist(c); }).catch((e) => setErr(e instanceof Error ? e.message : "Could not reach the backend.")); }, []);
  if (err) return <ErrorState message={err} />;
  if (!d || !h || !dist) return <Loading />;
  return (<div className="space-y-6">
    <DataSourceBanner dataSource={d.dataSource} />
    <h1 className="text-2xl font-semibold">Drift Monitoring</h1>
    <Card title="Current status"><div className="flex flex-wrap items-center gap-3"><Badge tone={d.state === "STABLE" ? "good" : d.state === "WARNING" ? "warn" : "bad"}>{d.state}</Badge>
      <span className="text-sm text-muted">Score {d.score} · {d.method} · {fmtDate(d.detectedAt)}</span></div>
      <p className="mt-3 text-sm">Affected features: {d.affectedFeatures.length ? d.affectedFeatures.join(", ") : "none reported"}</p>
      <p className="mt-1 text-sm text-muted">Comparing {d.currentWindow} against {d.referenceWindow}.</p></Card>
    <Card title="First window vs last drifted window">
      {dist.length ? (<>
        <div className="mb-3 flex flex-wrap gap-2" role="tablist">{dist.map((x, i) => (<button key={x.feature} role="tab" aria-selected={i === sel} onClick={() => setSel(i)}
          className={`rounded border px-3 py-1 text-xs ${i === sel ? "border-drift text-drift" : "border-line text-muted"}`}>{x.feature}</button>))}</div>
        <DistributionChart data={dist[sel]} />
      </>) : <EmptyState title="No distribution data yet" body="Run the pipeline to compute reference vs current feature distributions." />}
    </Card>
    <Card title="Drift timeline">{h.length ? <DriftTimeline events={h} /> : <EmptyState title="No drift events yet" body="Run the pipeline to populate the drift timeline." />}</Card></div>);
}
