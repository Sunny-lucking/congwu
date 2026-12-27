import { createApp } from 'vue'
import { createPinia } from 'pinia'
import { configureAuthKit } from '@peigexing/auth-kit/vue'
import App from './App.vue'
import './styles.css'
import '@peigexing/auth-kit/vue/style.css'

const app = createApp(App)
app.use(createPinia())
// 共享头部 / 登录弹窗：同源调用 /api/auth/*，登录态由共享 Cookie 维护
configureAuthKit({ baseUrl: '' })
app.mount('#app')
