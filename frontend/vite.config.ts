import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The local API (python -m tiermind.api.server) listens on 8765. In offline replay mode the app reads the
// bundled experiment package from /data (public/data) instead.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { '/api': { target: 'http://127.0.0.1:8765', changeOrigin: true } } },
  preview: { port: 4173 },
  build: { chunkSizeWarningLimit: 1500 },
})
