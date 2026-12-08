import { defineConfig } from "vite";

export default defineConfig({
  // Development serves local scans. Deployments mount assets separately.
  build: { copyPublicDir: false },
});
