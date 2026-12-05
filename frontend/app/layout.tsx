import "./globals.css";
import type { Metadata } from "next";
import Sidebar from "@/components/Sidebar";

export const metadata: Metadata = { title: "Adaptive Phishing URL Detection" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="font-sans">
        <Sidebar />
        <main className="min-h-screen p-4 pt-16 md:ml-60 md:p-8">{children}</main>
      </body>
    </html>
  );
}
