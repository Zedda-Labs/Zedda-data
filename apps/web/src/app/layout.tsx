import type { Metadata } from "next";
import "./globals.css";
import { Toaster as SonnerToaster } from "sonner";

export const metadata: Metadata = {
  title: "AutoSage Data — Open-Source Data Intelligence & MLOps",
  description:
    "End-to-end open-source Data Intelligence & MLOps workbench: ingest, profile, clean, engineer features, explore, train AutoML models, explain predictions, deploy REST endpoints, and monitor drift.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        className="antialiased bg-white text-stone-900 font-sans"
        suppressHydrationWarning
      >
        {children}
        <SonnerToaster position="top-right" />
      </body>
    </html>
  );
}
