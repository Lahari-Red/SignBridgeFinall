import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath, URL } from "node:url";

// The Flask backend serves the production build; during `npm run dev` we proxy
// the API, avatar assets and socket transport through to it.
const BACKEND = process.env.BACKEND_URL ?? "http://127.0.0.1:5001";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
      // The avatar engine + sign definitions live outside frontend/ so they stay
      // reusable when the model or dataset is swapped out.
      "@avatar": fileURLToPath(new URL("../avatar", import.meta.url)),
    },
  },
  server: {
    proxy: {
      "/api": BACKEND,
      "/avatar": BACKEND,
      "/socket.io": { target: BACKEND, ws: true },
    },
  },
  build: { outDir: "dist", emptyOutDir: true },
});
