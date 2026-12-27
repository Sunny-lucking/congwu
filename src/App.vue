<script setup lang="ts">
import { onMounted } from 'vue'
import { AppHeader, LoginSheet, useAuthStore } from '@peigexing/auth-kit/vue'
import { useMeowTranslator } from './composables/useMeowTranslator'

// 公共头部（与记账 App / 小账本同款）：品牌 + 任意门 + 登录头像
const brand = {
  mark: '行',
  name: '培歌行',
  sub: '喵语翻译官 · MEOW INTERPRETER',
  to: '.',
  ariaLabel: '培歌行 · 喵语翻译官',
}

const auth = useAuthStore()
onMounted(() => {
  void auth.refresh()
})

const {
  ui,
  recording,
  statusTitle,
  statusHint,
  recordLabel,
  timer,
  micError,
  resultState,
  errorTitle,
  errorText,
  playback,
  playPercent,
  playTimeLabel,
  flash,
  ringValue,
  matchNum,
  meterAnimated,
  toastText,
  toastVisible,
  uploading,
  uploadError,
  dragOver,
  canvasRef,
  fileInputRef,
  audioRef,
  resultCardRef,
  history,
  result,
  candidates,
  evidence,
  meters,
  canPlay,
  playLabel,
  demoChips,
  timeline,
  modelNote,
  toggleRecord,
  cancelRecord,
  triggerUpload,
  onFileChange,
  onDragOver,
  onDragLeave,
  onDrop,
  runDemo,
  togglePlay,
  onPlaybackEnded,
  onTimeUpdate,
  onLoadedMetadata,
  seekTo,
  clearHistory,
  restoreHistory,
  formatStamp,
} = useMeowTranslator()
</script>

<template>
  <AppHeader :brand="brand" me-to="/me" me-external>
    <template #actions>
      <span class="header-note">
        <span class="dot" aria-hidden="true"></span>
        本地分析 · 录音不上传
      </span>
    </template>
  </AppHeader>

  <main>
    <section class="hero" aria-label="应用介绍">
      <p class="hero__eyebrow">CAT VOCAL ANALYSIS // LOCAL</p>
      <h1 class="hero__title">听听猫咪<br><em>在说什么</em><span>?</span></h1>
      <p class="hero__desc">录下 1–3 秒叫声，从音高、节奏、能量和呼噜振动里，猜猜它此刻的小心思。</p>
    </section>

    <div class="layout">
      <!-- ============ 录音区 ============ -->
      <section class="card recorder-card" aria-label="录制猫叫">
        <div class="status-line">
          <span class="status-title">
            <span class="status-dot" aria-hidden="true"></span>{{ statusTitle }}
          </span>
          <span class="timer">{{ timer }}</span>
        </div>

        <h2 class="recorder-heading">把手机凑近猫咪，点一下开始</h2>
        <p class="recorder-hint">{{ statusHint }}</p>

        <div
          class="stage"
          :class="{ 'is-dragover': dragOver }"
          @dragover="onDragOver"
          @dragleave="onDragLeave"
          @drop="onDrop"
        >
          <canvas ref="canvasRef" class="wave-canvas" aria-label="声音波形"></canvas>
          <div v-if="dragOver" class="drop-hint" aria-hidden="true">
            <svg viewBox="0 0 24 24"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-3" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></svg>
            松开即可解读这段录音
          </div>
          <div v-if="micError" class="mic-error" role="alert">{{ micError }}</div>
          <div v-if="uploadError" class="mic-error" role="alert">{{ uploadError }}</div>
        </div>

        <input
          ref="fileInputRef"
          class="file-input"
          type="file"
          accept="audio/*,.wav,.mp3,.m4a,.aac,.ogg,.opus,.webm,.flac"
          @change="onFileChange"
        />

        <div class="controls">
          <button
            id="recordBtn"
            class="record-btn"
            :class="{ 'is-recording': recording }"
            type="button"
            :aria-label="recording ? '结束录音' : '开始录音'"
            :disabled="ui === 'analyzing' || ui === 'requesting'"
            @click="toggleRecord"
          >
            <span class="ring ring-1" aria-hidden="true"></span>
            <span class="ring ring-2" aria-hidden="true"></span>
            <span class="record-inner">
              <svg class="ico ico-mic" viewBox="0 0 24 24" aria-hidden="true">
                <rect x="9" y="2.8" width="6" height="11" rx="3" fill="currentColor" />
                <path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" />
              </svg>
              <svg class="ico ico-stop" viewBox="0 0 24 24" aria-hidden="true">
                <rect x="7" y="7" width="10" height="10" rx="2.6" fill="currentColor" />
              </svg>
            </span>
          </button>
          <div id="recordLabel" class="record-label">{{ recordLabel }}</div>
          <button v-if="recording" class="ghost-btn" type="button" @click="cancelRecord">取消本次</button>
        </div>

        <button
          class="upload-btn"
          type="button"
          :disabled="ui === 'analyzing' || ui === 'requesting' || uploading"
          @click="triggerUpload"
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a3 3 0 0 0 3 3h10a3 3 0 0 0 3-3v-3" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" />
          </svg>
          <span class="upload-btn__text">
            <strong>{{ uploading ? '正在读取文件…' : '上传录音文件' }}</strong>
            <small>支持 wav / mp3 / m4a，也可把文件拖到上方波形区</small>
          </span>
        </button>

        <div class="demo-row">
          <span class="demo-label">没有猫在场？试试示例声音</span>
          <div class="demo-chips">
            <button
              v-for="chip in demoChips"
              :key="chip.kind"
              type="button"
              class="demo-chip"
              @click="runDemo(chip.kind)"
            >{{ chip.label }}</button>
          </div>
        </div>

        <div class="tips-box">
          <div class="tips-head">
            <svg viewBox="0 0 20 20" aria-hidden="true">
              <path d="M10 1.7 11.7 7l5.3 1.7-5.3 1.7L10 15.7 8.3 10.4 3 8.7 8.3 7z" fill="currentColor" />
              <path d="M16.2 14.6l.6 1.8 1.8.6-1.8.6-.6 1.8-.6-1.8-1.8-.6 1.8-.6z" fill="currentColor" opacity=".55" />
            </svg>
            让解读更准一点
          </div>
          <ol class="tips-list">
            <li><span>01</span>手机离猫咪 20–30 厘米，不用贴着它。</li>
            <li><span>02</span>关掉电视和风扇，安静环境下录 1–3 秒。</li>
            <li><span>03</span>等它把一整声叫完，再点结束。</li>
          </ol>
        </div>

        <p class="privacy">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <rect x="5" y="10.5" width="14" height="10" rx="3" fill="none" stroke="currentColor" stroke-width="1.7" />
            <path d="M8.5 10.5V8a3.5 3.5 0 0 1 7 0v2.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" />
          </svg>
          所有声音只在你当前的浏览器里分析，不会上传到任何服务器。
        </p>
      </section>

      <!-- ============ 结果区 ============ -->
      <section
        ref="resultCardRef"
        class="card result-card"
        :class="{ flash }"
        aria-live="polite"
      >
        <!-- 空状态 -->
        <div v-show="resultState === 'empty'" class="result-empty">
          <svg class="empty-art" viewBox="0 0 260 190" role="img" aria-label="一只好奇的猫">
            <defs>
              <linearGradient id="artBg" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#FDEFD8" />
                <stop offset="1" stop-color="#F6E1C2" />
              </linearGradient>
            </defs>
            <circle cx="118" cy="100" r="78" fill="url(#artBg)" />
            <circle cx="118" cy="100" r="88" fill="none" stroke="#E3CDAC" stroke-width="1.5" stroke-dasharray="2 8" stroke-linecap="round" />
            <path d="M168 156c24 4 38-10 33-30-4-14-20-16-24-4" fill="none" stroke="#E2812C" stroke-width="11" stroke-linecap="round" />
            <path d="M78 170c0-36 18-58 40-58s40 22 40 58Z" fill="#F4D7B2" />
            <ellipse cx="118" cy="160" rx="15" ry="24" fill="#FFF6E8" />
            <ellipse cx="101" cy="166" rx="12" ry="7" fill="#FFF6E8" />
            <ellipse cx="135" cy="166" rx="12" ry="7" fill="#FFF6E8" />
            <path d="M84 86 78 48l28 16zM152 86l6-38-28 16z" fill="#F4D7B2" />
            <path d="M88 76 85 58l14 9zM148 76l3-18-14 9z" fill="#EBB68C" />
            <ellipse cx="118" cy="98" rx="38" ry="33" fill="#F4D7B2" />
            <path d="M118 68v9M108 70l2 8M128 70l-2 8" stroke="#E2B085" stroke-width="3" stroke-linecap="round" fill="none" />
            <circle cx="104" cy="97" r="4" fill="#3B2A1C" />
            <circle cx="132" cy="97" r="4" fill="#3B2A1C" />
            <circle cx="105.4" cy="95.6" r="1.3" fill="#FFF" />
            <circle cx="133.4" cy="95.6" r="1.3" fill="#FFF" />
            <path d="M115 105h6l-3 3.2z" fill="#D9772B" />
            <path d="M118 108.2c0 3.4-3 4.4-5.2 4.2M118 108.2c0 3.4 3 4.4 5.2 4.2" stroke="#3B2A1C" stroke-width="1.8" fill="none" stroke-linecap="round" />
            <path d="M94 104 72 100M94 109l-22 2M142 104l22-4M142 109l22 2" stroke="#C29B72" stroke-width="1.5" stroke-linecap="round" fill="none" />
            <circle cx="180" cy="44" r="23" fill="#FFFDF8" stroke="#E3CDAC" stroke-width="1.5" />
            <circle cx="158" cy="66" r="4.5" fill="#FFFDF8" stroke="#E3CDAC" stroke-width="1.5" />
            <circle cx="149" cy="76" r="2.6" fill="#FFFDF8" stroke="#E3CDAC" stroke-width="1.5" />
            <text x="180" y="53" text-anchor="middle" font-size="27" font-weight="700" fill="#E2812C" font-family="Georgia, 'Times New Roman', serif">?</text>
          </svg>
          <h2 class="result-empty-title">这里在等第一声喵</h2>
          <p class="result-empty-text">录下一段猫叫，它会从音高、节奏、能量和呼噜振动里，猜猜猫咪此刻想对你说什么。</p>
          <ul class="empty-points" aria-label="可以解读的类型">
            <li>打招呼</li><li>撒娇</li><li>提要求</li><li>抱怨</li><li>催促</li><li>很满足</li><li>警告</li>
          </ul>
        </div>

        <!-- 分析中 -->
        <div v-show="resultState === 'loading'" class="result-loading">
          <div class="loading-bars" aria-hidden="true"><span></span><span></span><span></span><span></span><span></span></div>
          <p class="loading-title">正在解读声学特征…</p>
          <p class="loading-sub">音高 · 走向 · 节奏 · 能量 · 频谱 · 呼噜振动</p>
        </div>

        <!-- 分析失败 -->
        <div v-show="resultState === 'error'" class="result-error">
          <svg class="error-art" viewBox="0 0 96 96" aria-hidden="true">
            <circle cx="48" cy="48" r="46" fill="#FAEEE5" />
            <path d="M30 41h9l11-8v30l-11-8h-9z" fill="#DDBEA9" />
            <path d="M58 38c3 4 3 12 0 16" stroke="#DDBEA9" stroke-width="3.5" stroke-linecap="round" fill="none" />
            <path d="M28 68 68 28" stroke="#B6503F" stroke-width="4.5" stroke-linecap="round" />
          </svg>
          <h2 class="result-error-title">{{ errorTitle }}</h2>
          <p class="result-error-text">{{ errorText }}</p>
          <p class="result-error-tip">小贴士：手机离猫咪 20–30 厘米，等它叫完一整声再点结束。</p>
        </div>

        <!-- 结果主体 -->
        <div v-show="resultState === 'body'" class="result-body" :data-intent="result?.intent">
          <div class="result-top">
            <span class="tone-badge">{{ result?.label }}</span>
            <span class="tone-sub">{{ result?.tone }}</span>
            <div class="match-ring" :style="{ '--p': String(ringValue) }" role="img" :aria-label="'匹配度 ' + matchNum + '%'">
              <div class="match-inner">
                <b>{{ matchNum }}</b>
                <small>匹配度</small>
              </div>
            </div>
          </div>

          <blockquote class="phrase">“{{ result?.phrase }}”</blockquote>

          <p v-if="modelNote" class="model-note">{{ modelNote }}</p>

          <div class="block">
            <h4 class="block-title">此刻的情绪倾向</h4>
            <div class="meters">
              <div v-for="m in meters" :key="m.key" class="meter-row">
                <div class="meter-head"><span>{{ m.label }}</span><b>{{ m.value }}%</b></div>
                <div class="meter-track">
                  <i class="meter-fill" :class="m.cls" :style="{ width: meterAnimated ? m.value + '%' : '0%' }"></i>
                </div>
              </div>
            </div>
          </div>

          <div v-if="candidates.length" class="block">
            <h4 class="block-title">也可能是</h4>
            <ul class="candidates">
              <li v-for="c in candidates" :key="c.intent" class="cand-item">
                <div class="cand-head">
                  <span class="cand-label">{{ c.label }} · {{ c.tone }}</span>
                  <span class="cand-prob">{{ c.prob }}%</span>
                </div>
                <div class="cand-bar"><i :style="{ width: c.prob + '%' }"></i></div>
                <p class="cand-phrase">“{{ c.phrase }}”</p>
              </li>
            </ul>
          </div>

          <div class="block">
            <h4 class="block-title">我听到的线索</h4>
            <div class="evidence">
              <span v-for="e in evidence" :key="e.k" class="ev-chip"><em>{{ e.k }}</em>{{ e.v }}</span>
            </div>
          </div>

          <div class="block">
            <h4 class="block-title">声音时间线</h4>
            <div class="timeline">
              <div class="timeline-track">
                <div
                  v-for="s in timeline.items"
                  :key="s.key"
                  class="seg"
                  :class="'seg-' + s.type"
                  :style="{ left: s.left, width: s.width, height: s.height }"
                  :title="s.title"
                >
                  <span v-if="s.label">{{ s.label }}</span>
                </div>
              </div>
              <div class="timeline-axis">
                <span v-for="(t, i) in timeline.axis" :key="i">{{ t }}</span>
              </div>
            </div>
          </div>

          <div class="result-actions">
            <button
              v-show="canPlay"
              type="button"
              class="pill-btn"
              :class="{ 'is-playing': playback === 'playing' }"
              @click="togglePlay"
            >
              <svg class="ico-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.2v13.6L19 12z" fill="currentColor" /></svg>
              <span>{{ playLabel }}</span>
            </button>
            <span class="result-note">基于声学特征的趣味解读，并非严格翻译</span>
          </div>

          <div v-show="canPlay" class="playback-bar">
            <div
              class="playback-track"
              role="slider"
              aria-label="回放进度"
              aria-valuemin="0"
              aria-valuemax="100"
              :aria-valuenow="Math.round(playPercent)"
              tabindex="0"
              @click="seekTo"
            >
              <div class="playback-fill" :style="{ width: playPercent + '%' }"></div>
              <span class="playback-knob" :style="{ left: playPercent + '%' }"></span>
            </div>
            <span class="playback-time">{{ playTimeLabel }}</span>
          </div>
        </div>
      </section>
    </div>
  </main>

  <!-- ============ 历史记录 ============ -->
  <section v-if="history.length" class="history-section" aria-label="最近听过的">
    <div class="section-head">
      <div class="section-head-left">
        <h3>最近听过的</h3>
        <span class="section-sub">只保存在这台设备的浏览器里</span>
      </div>
      <button class="text-btn" type="button" @click="clearHistory">清空记录</button>
    </div>
    <div class="history-list">
      <button
        v-for="entry in history"
        :key="entry.id"
        type="button"
        class="history-card"
        @click="restoreHistory(entry)"
      >
        <div class="hc-top">
          <span class="hc-badge" :class="'hc-' + entry.result.intent">{{ entry.result.label }}</span>
          <span class="hc-time">{{ formatStamp(entry.ts) }}</span>
        </div>
        <div class="hc-phrase">“{{ entry.result.phrase }}”</div>
        <div class="hc-foot">
          <span>{{ (entry.duration || 0).toFixed(1) }}s · {{ (entry.segments || []).length }} 段声音</span>
          <span>匹配度 <b>{{ entry.result.match }}%</b></span>
        </div>
      </button>
    </div>
  </section>

  <!-- ============ 小词典 ============ -->
  <section class="dict-section" aria-label="猫咪声音小词典">
    <div class="section-head">
      <div class="section-head-left">
        <h3>猫咪声音小词典</h3>
        <span class="section-sub">下次听到，心里先有个数</span>
      </div>
    </div>
    <div class="dict-grid">
      <article class="dict-card dict-amber">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">喵</span><h4>短促上扬喵</h4></div>
        <p class="dict-sound">“喵！”</p>
        <p class="dict-meaning">打招呼 · 求关注</p>
        <p class="dict-desc">短、亮、尾音往上挑，常出现在你刚进门或走进房间时。</p>
      </article>
      <article class="dict-card dict-rose">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">喵</span><h4>软糯中音喵</h4></div>
        <p class="dict-sound">“喵呜～”</p>
        <p class="dict-meaning">撒娇 · 想贴贴</p>
        <p class="dict-desc">音高居中、音量轻柔，尾音微微发颤，多半在讨摸摸或讨陪伴。</p>
      </article>
      <article class="dict-card dict-gold">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">喵</span><h4>拉长下坠喵</h4></div>
        <p class="dict-sound">“喵——喵——”</p>
        <p class="dict-meaning">饿了 · 提要求</p>
        <p class="dict-desc">拖得长、尾音往下掉，还爱一声接一声，通常在催饭或催开门。</p>
      </article>
      <article class="dict-card dict-flame">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">喵</span><h4>连珠炮短喵</h4></div>
        <p class="dict-sound">“喵喵喵喵！”</p>
        <p class="dict-meaning">催促 · 着急</p>
        <p class="dict-desc">又短又急、间隔很小，音高偏高，说明它等不及了或有点焦躁。</p>
      </article>
      <article class="dict-card dict-slate">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">呜</span><h4>低沉长喵</h4></div>
        <p class="dict-sound">“呜——”</p>
        <p class="dict-meaning">抱怨 · 不满</p>
        <p class="dict-desc">音高偏低、音色发闷，常伴着不满的小情绪：碗空了、门关了、被忽略了。</p>
      </article>
      <article class="dict-card dict-sage">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">噜</span><h4>咕噜咕噜</h4></div>
        <p class="dict-sound">“呼噜呼噜……”</p>
        <p class="dict-meaning">满足 · 安心</p>
        <p class="dict-desc">低沉持续的规律振动，约每秒 25 次起伏，通常表示放松和信任。</p>
      </article>
      <article class="dict-card dict-rust">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">嗷</span><h4>低吼警告</h4></div>
        <p class="dict-sound">“嗷呜……”</p>
        <p class="dict-meaning">别靠近 · 护食</p>
        <p class="dict-desc">从喉咙深处发出的低音咆哮，别硬抱，先给它一点空间。</p>
      </article>
      <article class="dict-card dict-crimson">
        <div class="dict-head"><span class="dict-mark" aria-hidden="true">哈</span><h4>哈气嘶嘶</h4></div>
        <p class="dict-sound">“哈——嘶——”</p>
        <p class="dict-meaning">害怕 · 防御</p>
        <p class="dict-desc">爆发式的高频气流噪声，是“别再靠近”的最后提醒，请慢慢退开。</p>
      </article>
    </div>
  </section>

  <footer class="site-footer">
    <p><strong>科学提示：</strong>目前并没有可靠的“猫语翻译”科学标准。本应用通过分析音高、时长、音高走向、节奏、能量、频谱质心与周期性调制（呼噜）等声学特征，结合常见的猫行为学经验给出趣味解读，结果仅供娱乐参考，请以猫咪的实际处境和肢体语言为准。如果结果和猫咪平时不太像，多半是录音离得太远或背景太吵——换个安静的环境再听听看。</p>
  </footer>

  <div
    v-show="toastText"
    class="toast"
    :class="{ show: toastVisible }"
    role="status"
    aria-live="polite"
  >{{ toastText }}</div>
  <LoginSheet />
  <audio
    ref="audioRef"
    preload="auto"
    hidden
    @ended="onPlaybackEnded"
    @timeupdate="onTimeUpdate"
    @loadedmetadata="onLoadedMetadata"
  ></audio>
</template>
