import fs from "fs";
import path from "path";
import type { NextConfig } from "next";

const isStaticExport = process.env.NEXT_OUTPUT_MODE === "export";
const rootVersionFile = path.resolve(__dirname, "../../VERSION");
const localPackageFile = path.resolve(__dirname, "./package.json");
const appVersion = fs.existsSync(rootVersionFile)
  ? fs.readFileSync(rootVersionFile, "utf8").trim()
  : (JSON.parse(fs.readFileSync(localPackageFile, "utf8")).version as string);

const nextConfig: NextConfig = {
  output: isStaticExport ? "export" : "standalone",
  images: { unoptimized: true },
  reactStrictMode: true,
  env: {
    NEXT_PUBLIC_APP_VERSION: appVersion,
  },
};

export default nextConfig;
