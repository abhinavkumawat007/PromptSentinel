import path from "path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/scan": "http://127.0.0.1:8000",
      "/chat": "http://127.0.0.1:8000",
      "/history": "http://127.0.0.1:8000",
      "/stats": "http://127.0.0.1:8000",
      "/api": "http://127.0.0.1:8000",
    },
  },
});
