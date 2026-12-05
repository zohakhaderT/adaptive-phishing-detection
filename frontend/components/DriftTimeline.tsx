"use client";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, ReferenceDot, CartesianGrid } from "recharts";
import type { DriftEvent } from "@/lib/types";
const color = { Stable: "#3FB6A8", Warning: "#E8A33D", "Drift Detected": "#E5614F", Adaptation: "#6AA9FF" } as const;
export default function DriftTimeline({ events }: { events: DriftEvent[] }) {
  return (<div>
    <div className="h-64" role="img" aria-label="F1 score by window with drift and adaptation events marked">
      <ResponsiveContainer><LineChart data={events}><CartesianGrid stroke="#26313B" /><XAxis dataKey="period" stroke="#8B98A5" /><YAxis domain={[0.6, 1]} stroke="#8B98A5" />
        <Tooltip contentStyle={{ background: "#151C23", border: "1px solid #26313B" }} />
        <Line dataKey="f1" name="Macro F1" stroke="#E6E9EC" strokeWidth={2} dot={false} />
        {events.map((e) => <ReferenceDot key={e.period} x={e.period} y={e.f1} r={6} fill={color[e.kind]} stroke="none" />)}
      </LineChart></ResponsiveContainer></div>
    <ol className="mt-4 grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
      {events.map((e) => (<li key={e.period} className="rounded border border-line p-2 text-xs"><p className="font-semibold" style={{ color: color[e.kind] }}>{e.period}: {e.kind}</p><p className="mt-1 text-muted">{e.note}</p></li>))}</ol></div>);
}
