import type { Metadata } from "next";
import localFont from "next/font/local";
import "./globals.css";
import { Toaster as SonnerToaster } from "sonner";

const geistSans = localFont({
  src: [
    { path: "./fonts/geist-latin.woff2", weight: "100 900", style: "normal" },
    { path: "./fonts/geist-latin-ext.woff2", weight: "100 900", style: "normal" },
  ],
  variable: "--font-geist-sans",
  display: "swap",
});

const geistMono = localFont({
  src: [
    { path: "./fonts/geist-mono-latin.woff2", weight: "100 900", style: "normal" },
    { path: "./fonts/geist-mono-latin-ext.woff2", weight: "100 900", style: "normal" },
  ],
  variable: "--font-geist-mono",
  display: "swap",
});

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
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-white text-stone-900 font-sans`}
        suppressHydrationWarning
      >
        {children}
        <SonnerToaster position="top-right" />
      </body>
    </html>
  );
}
