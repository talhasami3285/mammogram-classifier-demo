import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build to dist/, which the FastAPI container serves at "/" (same origin -> no CORS).
// In dev, proxy the API calls to the local backend so dev behaves like production.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "dist" },
  server: {
    proxy: {
      "/predict": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
