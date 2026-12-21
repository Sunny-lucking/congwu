import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig(({ mode }) => {
  // 子路径部署：VITE_BASE=/meow/ npm run build
  const env = loadEnv(mode, '.', '')
  return {
    base: env.VITE_BASE || '/',
    plugins: [vue()],
    server: {
      port: 5174,
      host: '127.0.0.1',
    },
  }
})
