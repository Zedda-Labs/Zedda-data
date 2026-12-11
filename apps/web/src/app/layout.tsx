import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Toaster as SonnerToaster } from "sonner";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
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
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-white text-stone-900`}
        suppressHydrationWarning
      >
        {children}
        <SonnerToaster position="top-right" />
      </body>
    </html>
  );
}
