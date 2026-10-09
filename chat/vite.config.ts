import { resolve } from "node:path";
import { defineConfig } from "vite";
// SEA_DEV_API=https://chat.staccpad.fun previews the UI against the live API.
const api = process.env.SEA_DEV_API ?? "http://127.0.0.1:8787";
const target = { target: api, changeOrigin: true };
export default defineConfig({
  build: {
    rollupOptions: { input: { main: resolve(import.meta.dirname, "index.html"), tx: resolve(import.meta.dirname, "tx.html") } },
  },
  server: {
    proxy: {
      "/api": target,
      "/tokenizer": target,
    },
  },
});
