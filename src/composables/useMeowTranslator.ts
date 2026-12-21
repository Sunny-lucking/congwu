import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef } from 'vue'
import {
  DEMO_META,
  DEMO_ORDER,
  TARGET_SR,
  analyze,
  downsample,
  synth,
  type AnalysisResult,
  type AnalysisSegment,
  type DemoKind,
  type Interpretation,
} from '../lib/analyzer'
import { encodeWavDataUrl, formatDuration, formatStamp, roundRect } from '../lib/audio'
import {
  MODEL_INFO,
  TRAIN_LABELS,
  addPersonalSample,
  clearPersonal,
  describeProbs,
  fuseInterpretation,
  loadPersonal,
  modelVector,
  type PersonalSample,
} from '../lib/model'

const MAX_REC_SEC = 15
const HISTORY_KEY = 'meow.history.v1'
const HISTORY_LIMIT = 10

type UiMode = 'idle' | 'requesting' | 'recording' | 'analyzing'
type ResultState = 'empty' | 'loading' | 'error' | 'body'
type Playback = 'stopped' | 'paused' | 'playing'

interface Payload {
  result: Interpretation
  segments: AnalysisSegment[]
  duration: number
  audio: string | null
}

interface HistoryEntry extends Payload {
  id: string
  ts: number
}

interface MeterDef {
  key: 'happy' | 'need' | 'urgent' | 'affection'
  label: string
  cls: string
}

const METER_DEFS: MeterDef[] = [
  { key: 'happy', label: '愉悦', cls: 'm-happy' },
  { key: 'need', label: '需求', cls: 'm-need' },
  { key: 'urgent', label: '紧急', cls: 'm-urgent' },
  { key: 'affection', label: '亲近', cls: 'm-affection' },
]

const clamp = (v: number, a: number, b: number): number => Math.max(a, Math.min(b, v))
const delay = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms))

export function useMeowTranslator() {
  /* ---------------------------------------------------------- UI state */

  const ui = ref<UiMode>('idle')
  const recording = ref(false)
  const statusTitle = ref('准备听猫叫')
  const statusHint = ref('安静环境下录 1–3 秒，连续叫几声也没关系。')
  const recordLabel = ref('点击录音')
  const timer = ref('00.0s')
  const micError = ref('')
  const resultState = ref<ResultState>('empty')
  const errorTitle = ref('没听到清晰的猫叫')
  const errorText = ref('可能是离麦克风太远，或环境太吵。靠近一点，再录一次试试。')
  const playback = ref<Playback>('stopped')
  const playCurrent = ref(0)
  const playDuration = ref(0)
  const flash = ref(false)
  const ringValue = ref(0)
  const matchNum = ref(0)
  const meterAnimated = ref(false)
  const toastText = ref('')
  const toastVisible = ref(false)
  const uploading = ref(false)
  const uploadError = ref('')
  const dragOver = ref(false)

  const canvasRef = ref<HTMLCanvasElement | null>(null)
  const fileInputRef = ref<HTMLInputElement | null>(null)
  const audioRef = ref<HTMLAudioElement | null>(null)
  const resultCardRef = ref<HTMLElement | null>(null)

  /* ---------------------------------------------------------- audio data */

  const samples = shallowRef<Float32Array | null>(null)
  const segments = shallowRef<AnalysisSegment[]>([])
  const payload = shallowRef<Payload | null>(null)
  const visSamples = shallowRef<Float32Array | null>(null)
  const visSegments = shallowRef<AnalysisSegment[]>([])
  const history = ref<HistoryEntry[]>([])
  const personalSamples = ref<PersonalSample[]>([])
  const trainingMode = ref(false)
  const trainLabel = ref('brushing')
  const modelNote = ref('')
  const trainLabels = TRAIN_LABELS
  const modelInfo = MODEL_INFO

  let sharedCtx: AudioContext | null = null
  let recStream: MediaStream | null = null
  let recProc: ScriptProcessorNode | null = null
  let recSource: MediaStreamAudioSourceNode | null = null
  let recSink: GainNode | null = null
  let rafId = 0
  let recStart = 0
  let captured = 0
  let srcRate = 48000
  let chunks: Float32Array[] = []
  let roll: number[] = []
  let toastTimer: number | undefined
  let toastHideTimer: number | undefined
  let playerSrc: string | null = null
  let resizeObserver: ResizeObserver | null = null

  /* ---------------------------------------------------------- computed */

  const result = computed(() => payload.value?.result ?? null)
  const candidates = computed(() => payload.value?.result.candidates ?? [])
  const evidence = computed(() => payload.value?.result.evidence ?? [])
  const meters = computed(() => METER_DEFS.map((m) => ({
    ...m,
    value: payload.value?.result.meters[m.key] ?? 0,
  })))
  const canPlay = computed(() => !!payload.value?.audio && resultState.value === 'body')
  const playLabel = computed(() => playback.value === 'playing' ? '暂停回放' : '回放这段声音')
  const playPercent = computed(() => {
    const d = playDuration.value
    return d > 0 ? clamp((playCurrent.value / d) * 100, 0, 100) : 0
  })
  const playTimeLabel = computed(() => `${formatDuration(playCurrent.value)} / ${formatDuration(playDuration.value)}`)
  const demoChips = computed(() => DEMO_ORDER.map((kind) => ({ kind, label: DEMO_META[kind] })))

  const timeline = computed(() => {
    const segs = payload.value?.segments ?? []
    const duration = payload.value?.duration ?? 1
    const total = Math.max(duration || 0.5, 0.5, ...segs.map((s) => s.end))
    return {
      items: segs.map((s) => {
        const left = clamp((s.start / total) * 100, 0, 100)
        const width = clamp(((s.end - s.start) / total) * 100, 1.4, 100 - left)
        let label = ''
        if (s.type === 'purr') label = '呼噜'
        else if (s.type === 'noise') label = '噪声'
        else if (s.f0 > 0) label = Math.round(s.f0) + 'Hz'
        return {
          key: s.start + '-' + s.end,
          type: s.type,
          left: left.toFixed(2) + '%',
          width: width.toFixed(2) + '%',
          height: (20 + Math.round((s.peak || 0) * 36)) + 'px',
          label: width >= 5.2 ? label : '',
          title: label || '叫声',
        }
      }),
      axis: [(0).toFixed(1) + 's', (total / 2).toFixed(1) + 's', total.toFixed(1) + 's'],
    }
  })

  /* ---------------------------------------------------------- helpers */

  function toast(msg: string): void {
    toastText.value = msg
    window.clearTimeout(toastTimer)
    window.clearTimeout(toastHideTimer)
    requestAnimationFrame(() => { toastVisible.value = true })
    toastTimer = window.setTimeout(() => {
      toastVisible.value = false
      toastHideTimer = window.setTimeout(() => { toastText.value = '' }, 280)
    }, 2300)
  }

  function setUI(mode: UiMode): void {
    ui.value = mode
    recording.value = mode === 'recording'
    document.body.classList.toggle('is-recording', mode === 'recording')
  }

  function restoreIdleTexts(): void {
    if (payload.value) {
      statusTitle.value = '又听到什么了？'
      statusHint.value = '再点按钮可以继续录，或试试下面的示例声音。'
      recordLabel.value = '再录一次'
    } else {
      statusTitle.value = '准备听猫叫'
      statusHint.value = '安静环境下录 1–3 秒，连续叫几声也没关系。'
      recordLabel.value = '点击录音'
    }
  }

  function resetRecorderIdle(dropSamples: boolean): void {
    if (dropSamples) {
      samples.value = null
      segments.value = []
      visSamples.value = null
      visSegments.value = []
    }
    setUI('idle')
    timer.value = samples.value ? formatDuration(samples.value.length / TARGET_SR) : '00.0s'
    restoreIdleTexts()
    redrawCanvas()
  }

  function micErrorMessage(err: unknown): string {
    const name = (err as DOMException)?.name || ''
    if (name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError') {
      return '麦克风权限没有打开。请在浏览器地址栏左侧允许“麦克风”，然后再点一次录音按钮。'
    }
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      return '没有找到麦克风设备，请检查电脑或手机的麦克风是否可用。'
    }
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      return '麦克风好像正被其他程序占用，关掉占用它的应用后再试试。'
    }
    return '无法打开麦克风。请确认浏览器已允许麦克风权限，并在 http://localhost 或 HTTPS 环境下访问本页面。'
  }

  /* ---------------------------------------------------------- canvas */

  const cv = { w: 320, h: 150, dpr: 1 }

  function fitCanvas(): void {
    const canvas = canvasRef.value
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    cv.w = Math.max(1, rect.width)
    cv.h = Math.max(1, rect.height)
    cv.dpr = dpr
    canvas.width = Math.round(cv.w * dpr)
    canvas.height = Math.round(cv.h * dpr)
    redrawCanvas()
  }

  function segColor(type: string): string {
    if (type === 'purr') return '22,163,74'
    if (type === 'noise') return '224,31,63'
    return '255,43,78'
  }

  function barColor(type: string): string {
    if (type === 'purr') return 'rgba(22,163,74,0.86)'
    if (type === 'noise') return 'rgba(224,31,63,0.86)'
    return 'rgba(255,43,78,0.82)'
  }

  function withCtx(draw: (ctx: CanvasRenderingContext2D) => void): void {
    const ctx = canvasRef.value?.getContext('2d')
    if (!ctx) return
    ctx.setTransform(cv.dpr, 0, 0, cv.dpr, 0, 0)
    ctx.clearRect(0, 0, cv.w, cv.h)
    draw(ctx)
  }

  function drawIdle(): void {
    withCtx((ctx) => {
      const step = 10, bw = 3
      const count = Math.floor((cv.w - 20) / step)
      const startX = (cv.w - count * step) / 2 + (step - bw) / 2
      const cy = cv.h / 2
      ctx.fillStyle = 'rgba(122, 122, 132, 0.32)'
      for (let i = 0; i < count; i++) {
        const k = Math.sin(i * 0.52) * 0.5 + 0.5
        const hh = 2 + k * 3.6 + ((i * 5) % 3) * 0.8
        roundRect(ctx, startX + i * step, cy - hh, bw, hh * 2, 1.6)
        ctx.fill()
      }
    })
  }

  function drawLive(): void {
    withCtx((ctx) => {
      const step = 9, bw = 4
      const count = Math.max(8, Math.floor((cv.w - 28) / step))
      const startX = (cv.w - count * step) / 2 + (step - bw) / 2
      const cy = cv.h / 2
      for (let i = 0; i < count; i++) {
        const idx = roll.length - (count - i)
        const v = idx >= 0 && idx < roll.length ? roll[idx] : 0
        const boosted = Math.pow(Math.min(1, v * 3.4), 0.72)
        const hh = 2.6 + boosted * (cv.h * 0.35)
        const fresh = Math.pow((i + 1) / count, 1.4)
        ctx.fillStyle = 'rgba(255, 43, 78, ' + (0.24 + 0.72 * fresh).toFixed(3) + ')'
        roundRect(ctx, startX + i * step, cy - hh, bw, hh * 2, 2)
        ctx.fill()
      }
    })
  }

  function drawStaticNow(): void {
    const x = visSamples.value
    if (!x || !x.length) { drawIdle(); return }
    withCtx((ctx) => {
      const w = cv.w, h = cv.h
      const total = x.length / TARGET_SR
      const segs = visSegments.value

      for (const s of segs) {
        const x0 = clamp(s.start / total, 0, 1) * w
        const x1 = clamp(s.end / total, 0, 1) * w
        ctx.fillStyle = 'rgba(' + segColor(s.type) + ', 0.08)'
        roundRect(ctx, x0, 8, Math.max(3, x1 - x0), h - 16, 8)
        ctx.fill()
      }

      const step = 3, bw = 2
      const count = Math.max(10, Math.floor((w - 24) / step))
      const startX = (w - count * step) / 2 + (step - bw) / 2
      const cy = h / 2
      const peaks = new Float32Array(count)
      let maxPeak = 1e-6
      for (let i = 0; i < count; i++) {
        const a = Math.floor((i / count) * x.length)
        const b = Math.max(a + 1, Math.floor(((i + 1) / count) * x.length))
        let mx = 0
        for (let j = a; j < b && j < x.length; j++) mx = Math.max(mx, Math.abs(x[j]))
        peaks[i] = mx
        if (mx > maxPeak) maxPeak = mx
      }
      const maxH = h * 0.35
      for (let i = 0; i < count; i++) {
        const t = ((i + 0.5) / count) * total
        let color = '#c9c9d2'
        for (const s of segs) {
          if (t >= s.start && t <= s.end) { color = barColor(s.type); break }
        }
        const hh = 1.5 + Math.sqrt(peaks[i] / maxPeak) * maxH
        ctx.fillStyle = color
        roundRect(ctx, startX + i * step, cy - hh, bw, hh * 2, 1.2)
        ctx.fill()
      }
    })
  }

  function redrawCanvas(): void {
    if (recording.value) return
    if (visSamples.value && visSamples.value.length) drawStaticNow()
    else drawIdle()
  }

  /* ---------------------------------------------------------- recording */

  async function ensureAudioContext(): Promise<AudioContext> {
    const w = window as typeof window & { webkitAudioContext?: typeof AudioContext }
    const AC = w.AudioContext || w.webkitAudioContext
    if (!AC) throw new Error('AudioContext unsupported')
    const ctx = sharedCtx ?? new AC()
    sharedCtx = ctx
    if (ctx.state === 'suspended') await ctx.resume()
    return ctx
  }

  function teardownCapture(): void {
    recording.value = false
    cancelAnimationFrame(rafId)
    try { if (recProc) { recProc.onaudioprocess = null; recProc.disconnect() } } catch { /* noop */ }
    try { recSource?.disconnect() } catch { /* noop */ }
    try { recSink?.disconnect() } catch { /* noop */ }
    try { recStream?.getTracks().forEach((t) => t.stop()) } catch { /* noop */ }
    recProc = null
    recSource = null
    recSink = null
    recStream = null
    chunks = []
  }

  async function startRecording(): Promise<void> {
    if (ui.value === 'recording' || ui.value === 'requesting' || ui.value === 'analyzing') return
    micError.value = ''

    if (!navigator.mediaDevices?.getUserMedia) {
      micError.value = '当前页面无法使用麦克风。请通过本地服务器（如 http://localhost）或 HTTPS 打开本页面后再试。'
      return
    }

    setUI('requesting')
    statusTitle.value = '正在打开麦克风…'
    statusHint.value = '如果浏览器弹出权限提示，请点“允许”。'
    recordLabel.value = '准备中…'

    let stream: MediaStream
    let ctx: AudioContext
    try {
      ctx = await ensureAudioContext()
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
        })
      } catch (err) {
        const name = (err as DOMException)?.name
        if (name === 'OverconstrainedError' || name === 'TypeError') {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        } else {
          throw err
        }
      }
    } catch (err) {
      micError.value = micErrorMessage(err)
      setUI('idle')
      restoreIdleTexts()
      return
    }

    const source = ctx.createMediaStreamSource(stream)
    const proc = ctx.createScriptProcessor(2048, 1, 1)
    const sink = ctx.createGain()
    sink.gain.value = 0

    chunks = []
    captured = 0
    roll = []
    srcRate = ctx.sampleRate
    recStream = stream
    recProc = proc
    recSource = source
    recSink = sink

    const maxSamples = Math.ceil((MAX_REC_SEC + 0.4) * srcRate)

    proc.onaudioprocess = (ev: AudioProcessingEvent): void => {
      if (!recording.value) return
      const input = ev.inputBuffer.getChannelData(0)
      const remain = maxSamples - captured
      if (remain <= 0) return
      const n = Math.min(input.length, remain)
      const copy = new Float32Array(n)
      copy.set(input.subarray(0, n))
      chunks.push(copy)
      captured += n

      const blocks = 4
      const per = Math.max(1, Math.floor(n / blocks))
      for (let b = 0; b < blocks; b++) {
        const st = b * per
        const en = b === blocks - 1 ? n : st + per
        let mx = 0
        for (let i = st; i < en; i++) mx = Math.max(mx, Math.abs(copy[i]))
        roll.push(mx)
      }
      if (roll.length > 800) roll.splice(0, roll.length - 800)

      if (captured >= maxSamples && recording.value) stopRecording(false)
    }

    source.connect(proc)
    proc.connect(sink)
    sink.connect(ctx.destination)

    setUI('recording')
    recStart = performance.now()
    statusTitle.value = '正在聆听…'
    statusHint.value = '再点一次结束 · 最多录 15 秒，让猫咪自然叫几声就好。'
    recordLabel.value = '点击结束'
    timer.value = '00.0s'
    tick()
  }

  function tick(): void {
    if (!recording.value) return
    const t = (performance.now() - recStart) / 1000
    timer.value = formatDuration(t)
    drawLive()
    rafId = requestAnimationFrame(tick)
  }

  function stopRecording(cancel: boolean): void {
    if (!recording.value) return
    const elapsed = (performance.now() - recStart) / 1000
    const capturedChunks = chunks
    teardownCapture()

    if (cancel) {
      resetRecorderIdle(false)
      return
    }

    let total = 0
    for (const c of capturedChunks) total += c.length
    const raw = new Float32Array(total)
    let off = 0
    for (const c of capturedChunks) { raw.set(c, off); off += c.length }

    const ds = downsample(raw, srcRate)
    const maxLen = Math.floor(MAX_REC_SEC * TARGET_SR)
    const clipped = ds.length > maxLen ? ds.subarray(0, maxLen) : ds

    if (clipped.length / TARGET_SR < 0.25) {
      resetRecorderIdle(false)
      toast('录音太短啦，至少录半秒')
      return
    }
    timer.value = formatDuration(elapsed)
    void processSamples(new Float32Array(clipped), { save: true, demo: false })
  }

  /* ---------------------------------------------------------- processing */

  function setResultState(s: ResultState): void {
    resultState.value = s
  }

  function showResultError(reason: string): void {
    const map: Record<string, [string, string]> = {
      no_sound: ['没听到清晰的猫叫', '可能是离麦克风太远，或环境太吵。靠近一点，再录一次试试。'],
      too_short: ['录音太短了', '至少录半秒，让猫咪把一整声叫完，分析会更准。'],
      error: ['分析出了点小状况', '再试一次通常就好了；如果一直失败，可以刷新页面后重试。'],
    }
    const item = map[reason] || map.error
    errorTitle.value = item[0]
    errorText.value = item[1]
    setResultState('error')
  }

  function animateNumber(target: number, duration: number): void {
    const start = performance.now()
    const step = (now: number): void => {
      const k = clamp((now - start) / duration, 0, 1)
      const eased = 1 - Math.pow(1 - k, 3)
      matchNum.value = Math.round(target * eased)
      if (k < 1) requestAnimationFrame(step)
    }
    requestAnimationFrame(step)
  }

  async function showResult(next: Payload): Promise<void> {
    payload.value = next
    setResultState('body')
    resetPlayer()
    // 数据 URL 的音频元数据要到播放时才加载，先用已知时长预填总时长
    playDuration.value = next.duration || 0
    meterAnimated.value = false
    ringValue.value = 0
    matchNum.value = 0
    await nextTick()
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        ringValue.value = next.result.match
        meterAnimated.value = true
        animateNumber(next.result.match, 850)
      })
    })
  }

  async function processSamples(
    input: Float32Array,
    options: { save: boolean; demo: boolean; source?: 'record' | 'demo' | 'upload' },
  ): Promise<void> {
    setUI('analyzing')
    resetPlayer()
    statusTitle.value = '正在解读声学特征…'
    statusHint.value = '音高、节奏、能量、频谱，还有呼噜的周期性振动。'
    recordLabel.value = '分析中…'
    setResultState('loading')

    await delay(620)

    let analysis: AnalysisResult
    try {
      analysis = analyze(input, TARGET_SR)
    } catch (err) {
      console.error('[喵语翻译官] 分析失败', err)
      analysis = { ok: false, reason: 'error' }
    }

    if (!analysis.ok) {
      samples.value = input
      segments.value = []
      visSamples.value = input
      visSegments.value = []
      setUI('idle')
      timer.value = formatDuration(input.length / TARGET_SR)
      statusTitle.value = '这次没听清'
      statusHint.value = '没捕捉到清晰的叫声，靠近一点或换个安静的位置再试试。'
      recordLabel.value = payload.value ? '再录一次' : '点击录音'
      redrawCanvas()
      showResultError(analysis.reason)
      return
    }

    // 模型推理 + 个性化融合（规则引擎兜底）
    let finalResult = analysis.result
    modelNote.value = ''
    if (trainingMode.value) {
      const vec = modelVector(input, TARGET_SR)
      if (vec) {
        personalSamples.value = addPersonalSample(vec, trainLabel.value)
        const n = personalSamples.value.length
        modelNote.value = `已记住这段声音（${n}/3 条即可生效）`
        toast(n >= 3 ? '学会啦，之后的解读会参考你家的猫' : '已记录，再录几段不同情境会更准')
      }
    } else {
      const vec = modelVector(input, TARGET_SR)
      if (vec) {
        const fused = fuseInterpretation(analysis.result, vec, personalSamples.value)
        finalResult = fused.result
        const parts: string[] = []
        if (fused.personalProbs) parts.push('已按你家猫的习惯校准')
        // 示例为合成音，不代表真实猫，不展示数据集模型的情境倾向
        if (!options.demo) {
          const desc = describeProbs(fused.modelProbs)
          if (desc) parts.push('数据集模型的情境倾向（仅供参考）：' + desc)
        }
        modelNote.value = parts.join(' · ')
      }
    }

    const next: Payload = {
      result: finalResult,
      segments: analysis.segments,
      duration: input.length / TARGET_SR,
      audio: encodeWavDataUrl(input, TARGET_SR),
    }

    samples.value = input
    segments.value = analysis.segments
    visSamples.value = input
    visSegments.value = analysis.segments
    payload.value = next

    setUI('idle')
    timer.value = formatDuration(next.duration)
    statusTitle.value = options.demo
      ? '示例解读完成'
      : options.source === 'upload' ? '上传文件解读完成' : '解读完成'
    statusHint.value = options.source === 'upload'
      ? '也可以继续录音，或再上传一段文件。'
      : '再点按钮可以继续录；也可以试试下面的示例声音。'
    recordLabel.value = '再录一次'
    redrawCanvas()
    await showResult(next)
    if (options.save) saveToHistory(next)
  }

  /* ---------------------------------------------------------- playback */

  function resetPlayer(): void {
    audioRef.value?.pause()
    playback.value = 'stopped'
    playCurrent.value = 0
    playDuration.value = 0
    playerSrc = null
    const audio = audioRef.value
    if (audio) {
      audio.removeAttribute('src')
      audio.load()
    }
  }

  function onTimeUpdate(): void {
    const audio = audioRef.value
    if (!audio) return
    playCurrent.value = audio.currentTime || 0
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      playDuration.value = audio.duration
    }
  }

  function onLoadedMetadata(): void {
    const audio = audioRef.value
    if (!audio) return
    playDuration.value = Number.isFinite(audio.duration) && audio.duration > 0
      ? audio.duration
      : (payload.value?.duration ?? 0)
  }

  function seekTo(ev: MouseEvent): void {
    const audio = audioRef.value
    const el = ev.currentTarget as HTMLElement
    if (!audio || !el) return
    const d = playDuration.value || (Number.isFinite(audio.duration) ? audio.duration : 0)
    if (!d || d <= 0) return
    const rect = el.getBoundingClientRect()
    const ratio = clamp((ev.clientX - rect.left) / rect.width, 0, 1)
    const target = ratio * d
    try { audio.currentTime = target } catch { /* noop */ }
    playCurrent.value = target
  }

  async function togglePlay(): Promise<void> {
    const audioUrl = payload.value?.audio
    const audio = audioRef.value
    if (!audioUrl || !audio) return

    if (playback.value === 'playing') {
      audio.pause()
      playback.value = 'paused'
      return
    }
    if (playerSrc !== audioUrl) {
      audio.src = audioUrl
      playerSrc = audioUrl
    }
    try {
      await audio.play()
      playback.value = 'playing'
    } catch {
      playback.value = 'stopped'
      toast('这段声音暂时无法回放')
    }
  }

  function onPlaybackEnded(): void {
    playback.value = 'stopped'
    if (audioRef.value) audioRef.value.currentTime = 0
    playCurrent.value = 0
  }

  /* ---------------------------------------------------------- history */

  function loadHistory(): void {
    try {
      const raw = localStorage.getItem(HISTORY_KEY)
      const arr: unknown = raw ? JSON.parse(raw) : []
      history.value = Array.isArray(arr)
        ? (arr as HistoryEntry[]).filter((e) => e && e.id && e.result && e.ts)
        : []
    } catch {
      history.value = []
    }
  }

  function persistHistory(): void {
    for (let attempt = 0; attempt < 10; attempt++) {
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(history.value))
        return
      } catch {
        let freed = false
        for (let i = history.value.length - 1; i >= 0; i--) {
          if (history.value[i].audio) {
            history.value[i].audio = null
            freed = true
            break
          }
        }
        if (!freed) {
          history.value.pop()
          if (!history.value.length) return
        }
      }
    }
  }

  function saveToHistory(next: Payload): void {
    const entry: HistoryEntry = {
      id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
      ts: Date.now(),
      result: next.result,
      segments: next.segments,
      duration: next.duration,
      audio: next.duration <= 6.5 ? next.audio : null,
    }
    history.value.unshift(entry)
    if (history.value.length > HISTORY_LIMIT) history.value.length = HISTORY_LIMIT
    persistHistory()
  }

  function clearHistory(): void {
    if (!history.value.length) return
    history.value = []
    try { localStorage.removeItem(HISTORY_KEY) } catch { /* noop */ }
    toast('已清空历史记录')
  }

  async function restoreHistory(entry: HistoryEntry): Promise<void> {
    await showResult({
      result: entry.result,
      segments: entry.segments || [],
      duration: entry.duration || 1,
      audio: entry.audio || null,
    })
    flash.value = false
    void resultCardRef.value?.offsetWidth
    flash.value = true
    window.setTimeout(() => { flash.value = false }, 900)
    if (window.matchMedia('(max-width: 960px)').matches) {
      resultCardRef.value?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  /* ---------------------------------------------------------- personalization */

  function toggleTraining(): void {
    trainingMode.value = !trainingMode.value
    modelNote.value = ''
    toast(trainingMode.value ? '训练模式：录一段，选对应的情境' : '已退出训练模式')
  }

  function resetPersonal(): void {
    clearPersonal()
    personalSamples.value = []
    modelNote.value = ''
    toast('已清除这笔猫的学习记录')
  }

  /* ---------------------------------------------------------- demos */

  async function runDemo(kind: DemoKind): Promise<void> {
    if (ui.value === 'analyzing' || ui.value === 'requesting') return
    if (recording.value) {
      toast('正在录音，先点结束再试示例')
      return
    }
    let demo: Float32Array
    try {
      demo = synth(kind)
    } catch (err) {
      console.error(err)
      return
    }
    samples.value = demo
    segments.value = []
    visSamples.value = demo
    visSegments.value = []
    timer.value = formatDuration(demo.length / TARGET_SR)
    redrawCanvas()
    await processSamples(demo, { save: false, demo: true })
  }

  /* ---------------------------------------------------------- upload */

  const MAX_UPLOAD_BYTES = 25 * 1024 * 1024
  const AUDIO_EXT = /\.(wav|mp3|m4a|aac|ogg|oga|opus|webm|flac|mp4|3gp)$/i

  function triggerUpload(): void {
    if (ui.value === 'analyzing' || ui.value === 'requesting' || uploading.value) return
    fileInputRef.value?.click()
  }

  function onFileChange(ev: Event): void {
    const input = ev.target as HTMLInputElement
    const file = input.files?.[0]
    // 清空以便同一个文件可以再次选择
    input.value = ''
    if (file) void handleUploadFile(file)
  }

  function onDragOver(ev: DragEvent): void {
    if (ui.value === 'analyzing' || ui.value === 'requesting' || uploading.value) return
    ev.preventDefault()
    dragOver.value = true
  }

  function onDragLeave(ev: DragEvent): void {
    ev.preventDefault()
    dragOver.value = false
  }

  function onDrop(ev: DragEvent): void {
    ev.preventDefault()
    dragOver.value = false
    const file = ev.dataTransfer?.files?.[0]
    if (file) void handleUploadFile(file)
  }

  async function handleUploadFile(file: File): Promise<void> {
    if (ui.value === 'analyzing' || ui.value === 'requesting' || uploading.value) return
    if (recording.value) {
      toast('正在录音，先点结束再上传')
      return
    }

    uploadError.value = ''
    micError.value = ''
    const looksLikeAudio = file.type.startsWith('audio/') || AUDIO_EXT.test(file.name)
    if (!looksLikeAudio) {
      uploadError.value = '这不是音频文件，请选择 wav / mp3 / m4a 等录音。'
      toast('请选择音频文件')
      return
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      uploadError.value = '文件太大了，请选择 25MB 以内的录音。'
      toast('文件太大啦')
      return
    }

    uploading.value = true
    statusTitle.value = '正在读取音频文件…'
    statusHint.value = '解码完成后会按录音一样分析。'

    try {
      // 解码音频文件不需要上下文处于 running，避免在没有用户手势时等待 resume 卡住
      const w = window as typeof window & { webkitAudioContext?: typeof AudioContext }
      const AC = w.AudioContext || w.webkitAudioContext
      if (!AC) throw new Error('AudioContext unsupported')
      const ctx = sharedCtx ?? new AC()
      sharedCtx = ctx
      const data = await file.arrayBuffer()
      let decoded: AudioBuffer
      try {
        decoded = await ctx.decodeAudioData(data.slice(0))
      } catch {
        throw new Error('decode_failed')
      }

      const channels = decoded.numberOfChannels
      const mono = new Float32Array(decoded.length)
      if (channels === 1) {
        mono.set(decoded.getChannelData(0))
      } else {
        for (let c = 0; c < channels; c++) {
          const chData = decoded.getChannelData(c)
          for (let i = 0; i < chData.length; i++) mono[i] += chData[i] / channels
        }
      }

      const ds = downsample(mono, decoded.sampleRate || TARGET_SR)
      const maxLen = Math.floor(MAX_REC_SEC * TARGET_SR)
      const trimmed = ds.length > maxLen
      const clipped = trimmed ? ds.subarray(0, maxLen) : ds

      if (clipped.length / TARGET_SR < 0.25) {
        uploadError.value = '这段声音太短了，至少要有半秒的叫声。'
        restoreIdleTexts()
        redrawCanvas()
        toast('音频太短啦')
        return
      }

      const prepared = new Float32Array(clipped)
      samples.value = prepared
      segments.value = []
      visSamples.value = prepared
      visSegments.value = []
      timer.value = formatDuration(prepared.length / TARGET_SR)
      redrawCanvas()
      if (trimmed) toast('录音较长，只分析了前 ' + MAX_REC_SEC + ' 秒')
      await processSamples(prepared, { save: true, demo: false, source: 'upload' })
    } catch (err) {
      console.error('[喵语翻译官] 读取音频失败', err)
      uploadError.value = '这个格式浏览器暂时解不开，换成 wav 或 mp3 再试试。'
      restoreIdleTexts()
      redrawCanvas()
      toast('无法读取这个音频文件')
    } finally {
      uploading.value = false
    }
  }

  /* ---------------------------------------------------------- events */

  function toggleRecord(): void {
    if (ui.value === 'analyzing' || ui.value === 'requesting') return
    if (recording.value) stopRecording(false)
    else void startRecording()
  }

  function cancelRecord(): void {
    if (recording.value) stopRecording(true)
  }

  function onKeydown(ev: KeyboardEvent): void {
    if (ev.key === 'Escape' && recording.value) stopRecording(true)
  }

  onMounted(() => {
    loadHistory()
    personalSamples.value = loadPersonal()
    setUI('idle')
    restoreIdleTexts()
    setResultState('empty')
    fitCanvas()
    redrawCanvas()
    window.addEventListener('keydown', onKeydown)
    if (window.ResizeObserver && canvasRef.value) {
      resizeObserver = new ResizeObserver(() => fitCanvas())
      resizeObserver.observe(canvasRef.value)
    } else {
      window.addEventListener('resize', fitCanvas)
    }
  })

  onUnmounted(() => {
    cancelAnimationFrame(rafId)
    window.clearTimeout(toastTimer)
    window.clearTimeout(toastHideTimer)
    resizeObserver?.disconnect()
    window.removeEventListener('keydown', onKeydown)
    window.removeEventListener('resize', fitCanvas)
    document.body.classList.remove('is-recording')
    teardownCapture()
  })

  return {
    // refs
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
    playCurrent,
    playDuration,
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
    personalSamples,
    trainingMode,
    trainLabel,
    modelNote,
    trainLabels,
    modelInfo,
    // computed
    result,
    candidates,
    evidence,
    meters,
    canPlay,
    playLabel,
    demoChips,
    timeline,
    // methods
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
    toggleTraining,
    resetPersonal,
    formatStamp,
  }
}
