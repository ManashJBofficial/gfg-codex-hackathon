import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

const proxy = {
  "/api": {
    target:
      process.env.ASKYOURFOOTAGE_API_URL ??
      process.env.DASHBOARD_BACKEND ??
      "http://127.0.0.1:8000",
  },
};

export default defineConfig({
  plugins: [react(), tailwind()],
  server: {
    host: "127.0.0.1",
    proxy,
    watch: { ignored: ["**/runtime/**", "**/.venv/**"] },
  },
  preview: { host: "127.0.0.1", proxy },
  build: { outDir: "dist", emptyOutDir: true },
});
