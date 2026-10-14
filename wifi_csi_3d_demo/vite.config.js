import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({
 plugins: [react()],
 server: {
  proxy: {
   // Only the live stream is forwarded; backend administration stays local.
   '^/ws$': {
    target: 'http://127.0.0.1:8765', ws: true,
    configure(proxy) {
     proxy.on('proxyReqWs', (request) => {
      request.setHeader('Origin', 'http://127.0.0.1:5174');
     });
    },
   },
  },
 },
});
