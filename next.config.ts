import type { NextConfig } from "next";

const backendUrl = (process.env.FLASK_API_URL ?? "http://127.0.0.1:5000").replace(
  /\/$/,
  "",
);

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      {
        source: "/api/:path*",
        destination: `${backendUrl}/api/:path*`,
      },
    ];
  },
};

export default nextConfig;
