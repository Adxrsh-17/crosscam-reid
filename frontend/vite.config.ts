import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      "/targets": "http://127.0.0.1:8080",
      "/identify": "http://127.0.0.1:8080",
      "/health": "http://127.0.0.1:8080",
      "/images": "http://127.0.0.1:8080",
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/test-setup.ts",
    exclude: ["node_modules", "e2e/**"],
  },
});
