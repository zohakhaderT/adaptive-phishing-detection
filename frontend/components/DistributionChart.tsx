"use client";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from "recharts";
import type { FeatureDistribution } from "@/lib/types";
export default function DistributionChart({ data }: { data: FeatureDistribution }) {
  return (<div className="h-64" role="img" aria-label={`First window vs last drifted window: ${data.feature}`}>
    <ResponsiveContainer><BarChart data={data.points}><CartesianGrid stroke="#26313B" /><XAxis dataKey="bin" stroke="#8B98A5" /><YAxis stroke="#8B98A5" unit="%" />
      <Tooltip contentStyle={{ background: "#151C23", border: "1px solid #26313B" }} /><Legend />
      <Bar dataKey="reference" name="First window" fill="#5B6B7A" /><Bar dataKey="current" name="Last drifted window" fill="#E8A33D" /></BarChart></ResponsiveContainer></div>);
}
