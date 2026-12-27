import type { NextConfig } from "next";

const development = process.env.NODE_ENV === "development";
const config: NextConfig = {
  trailingSlash: true,
  ...(development
    ? {
        async rewrites() {
          return [
            {
              source: "/api/:path*",
              destination: "http://127.0.0.1:8740/api/:path*",
            },
          ];
        },
      }
    : { output: "export" }),
  poweredByHeader: false,
};
export default config;
