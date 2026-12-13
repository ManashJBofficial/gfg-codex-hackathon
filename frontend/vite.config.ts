import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

const backend = new URL(process.env.ASKYOURFOOTAGE_API_URL ??
  process.env.DASHBOARD_BACKEND ?? "http://127.0.0.1:4281");
if (backend.protocol !== "http:" || !["127.0.0.1", "localhost"].includes(backend.hostname) ||
    backend.username || backend.password || backend.pathname !== "/" || backend.search || backend.hash) {
  throw new Error("The AskYourFootage API proxy requires an HTTP loopback origin.");
}

const proxy = {
  "/api": {
    target: backend.origin,
    // Keep Host aligned with Origin for the backend's same-origin checks.
    changeOrigin: false,
  },
};

export default defineConfig({
  plugins: [react(), tailwind()],
  server: {
    host: "127.0.0.1",
    port: 4280,
    strictPort: true,
    proxy,
    watch: { ignored: ["**/runtime/**", "**/.venv/**"] },
  },
  preview: { host: "127.0.0.1", port: 4280, strictPort: true, proxy },
  build: { outDir: "dist", emptyOutDir: true },
});
