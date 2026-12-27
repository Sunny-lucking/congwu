import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig(({ mode }) => {
  // 子路径部署：VITE_BASE=/meow/ npm run build
  const env = loadEnv(mode, '.', '')
  return {
    base: env.VITE_BASE || '/',
    plugins: [vue()],
    resolve: {
      // 共享组件通过 file: 软链引入，强制复用宿主的 vue / pinia 实例
      dedupe: ['vue', 'pinia'],
    },
    server: {
      port: 5174,
      host: '127.0.0.1',
    },
  }
})
