"use client";
import Link from "next/link"; import { usePathname } from "next/navigation"; import { useEffect, useState } from "react"; import { getSystemStatus } from "@/lib/api";
import { LayoutDashboard, ScanSearch, Activity, RefreshCw, BarChart3, Database, History, Network, Settings, Menu } from "lucide-react";
const nav = [
  ["/", "Dashboard", LayoutDashboard, false],
  ["/scanner", "URL Scanner", ScanSearch, false],
  ["/drift", "Drift Monitoring", Activity, false],
  ["/adaptation", "Model Adaptation", RefreshCw, true],
  ["/performance", "Performance", BarChart3, true],
  ["/replay", "Replay Buffer", Database, true],
  ["/history", "Scan History", History, true],
  ["/architecture", "System Architecture", Network, true],
  ["/settings", "Settings", Settings, true],
] as const;
export default function Sidebar() {
  const path = usePathname(); const [open, setOpen] = useState(false);
  const [ver, setVer] = useState<string | null>(null); const [loaded, setLoaded] = useState<boolean>(true); const [down, setDown] = useState(false);
  useEffect(() => { getSystemStatus().then((s) => { setVer(s.modelVersion); setLoaded(s.modelLoaded); setDown(false); }).catch(() => setDown(true)); }, [path]);
  return (<>
    <button aria-label="Toggle navigation" className="fixed left-3 top-3 z-30 rounded border border-line bg-panel p-2 md:hidden" onClick={() => setOpen(!open)}><Menu size={18} /></button>
    <aside className={`fixed inset-y-0 left-0 z-20 flex w-60 flex-col border-r border-line bg-ink p-4 transition-transform md:translate-x-0 ${open ? "" : "-translate-x-full"}`}>
      <p className="mb-6 mt-10 text-base font-semibold md:mt-0">Adaptive Phishing Detector</p>
      <nav aria-label="Main" className="flex-1 space-y-1">
        {nav.map(([href, label, Icon, soon]) => (<Link key={href} href={href} onClick={() => setOpen(false)} aria-current={path === href ? "page" : undefined}
          className={`flex items-center justify-between gap-2 rounded px-3 py-2 text-sm ${path === href ? "bg-panel text-bone" : "text-muted hover:text-bone"}`}>
          <span className="flex items-center gap-2"><Icon size={16} aria-hidden />{label}</span>
          {soon && <span className="rounded border border-line px-1.5 py-0.5 text-[10px] text-muted">Soon</span>}
        </Link>))}
      </nav>
      <div className="border-t border-line pt-3 text-xs text-muted"><p><span className={down ? "text-threat" : "text-stable"}>●</span> {down ? "Backend not reachable" : "Backend connected"}</p><p className="mt-1">Model: {loaded ? (ver ?? "-") : "unavailable"}</p></div>
    </aside></>);
}
