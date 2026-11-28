import "./globals.css"; import type { Metadata } from "next"; import { IBM_Plex_Sans } from "next/font/google"; import Sidebar from "@/components/Sidebar";
const sans = IBM_Plex_Sans({ subsets: ["latin"], weight: ["400", "500", "600"], variable: "--font-sans" });
export const metadata: Metadata = { title: "Adaptive Phishing URL Detection" };
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en" className={sans.variable}><body className="font-sans"><Sidebar /><main className="min-h-screen p-4 pt-16 md:ml-60 md:p-8">{children}</main></body></html>);
}
