/*!
 * MeowAnalyzer — 猫叫声声学特征分析与趣味解读引擎（TypeScript 版）
 * 纯函数、无 DOM 依赖。
 *
 * 说明：目前并不存在可靠的“猫语翻译”科学标准。本引擎提取音高、时长、
 * 音高走向、节奏、能量、频谱质心、噪声度与低频调制（呼噜）等声学特征，
 * 再用启发式规则给出趣味解读，结果仅供娱乐参考。
 */

export const TARGET_SR = 16000

export interface Pitch {
  f0: number
  clarity: number
}

export interface SpectrumStats {
  centroid: number
  flatness: number
}

export interface Modulation {
  strength: number
  modFreq: number
  ratio: number
  depth: number
}

export interface SegmentFull {
  start: number
  end: number
  dur: number
  f0: number
  f0Start: number
  f0End: number
  relRise: number
  clarity: number
  voicedRatio: number
  centroid: number
  flatness: number
  rms: number
  peak: number
  mod: Modulation
  type: 'meow' | 'purr' | 'noise'
}

export interface EvidenceChip {
  k: string
  v: string
}

export interface MeterValues {
  happy: number
  need: number
  urgent: number
  affection: number
}

export type MeterKey = keyof MeterValues

export interface Candidate {
  intent: IntentKey
  label: string
  tone: string
  phrase: string
  prob: number
}

export interface Interpretation {
  status: 'ok' | 'unclear'
  intent: IntentKey
  label: string
  tone: string
  badge: string
  phrase: string
  match: number
  candidates: Candidate[]
  meters: MeterValues
  evidence: EvidenceChip[]
}

export interface AggregateFeatures {
  dur: number
  totalDur: number
  f0: number
  rise: number
  E: number
  rms: number
  db: number
  clarity: number
  centroid: number
  flatness: number
  n: number
  gap: number
  purr: number
  modFreq: number
  noiseFrac: number
  hiss: number
  growl: number
}

export interface AnalysisFeatures {
  dur: number
  f0: number
  rise: number
  energy: number
  db: number
  clarity: number
  centroid: number
  flatness: number
  n: number
  gap: number
  purr: number
  modFreq: number
  noiseFrac: number
}

export interface AnalysisSegment {
  start: number
  end: number
  dur: number
  f0: number
  type: SegmentFull['type']
  clarity: number
  peak: number
}

export interface AnalysisSuccess {
  ok: true
  duration: number
  features: AnalysisFeatures
  segments: AnalysisSegment[]
  result: Interpretation
}

export interface AnalysisFailure {
  ok: false
  reason: 'too_short' | 'no_sound' | 'error'
}

export type AnalysisResult = AnalysisSuccess | AnalysisFailure

export type DemoKind = 'greet' | 'affection' | 'demand' | 'urgent' | 'complain' | 'purr' | 'hiss'

export const DEMO_META: Record<DemoKind, string> = {
  greet: '短促招呼',
  affection: '软糯撒娇',
  demand: '拉长讨饭',
  urgent: '急促连叫',
  complain: '低音抱怨',
  purr: '咕噜呼噜',
  hiss: '哈气警告',
}

export const DEMO_ORDER: DemoKind[] = ['greet', 'affection', 'demand', 'urgent', 'complain', 'purr', 'hiss']

export const INTENT_META = {
  greeting: {
    label: '打招呼', tone: '友好招呼', badge: 'greet',
    phrases: ['嗨～看到你啦，过来摸摸我！', '你回来啦？我可算等到你了。', '喂，看这边，我在这儿呢。'],
  },
  affection: {
    label: '撒娇', tone: '撒娇求贴贴', badge: 'love',
    phrases: ['摸摸我嘛，就一下下～', '人家想贴着你待一会儿。', '再陪我玩一会儿，好不好？'],
  },
  demand: {
    label: '提需求', tone: '有求于你', badge: 'need',
    phrases: ['我饿了，快给我开饭！', '门怎么关着，快打开呀。', '我的碗空了，你看着办吧。'],
  },
  complain: {
    label: '抱怨', tone: '委屈不满', badge: 'grumpy',
    phrases: ['我不高兴了，你最好知道原因。', '这个安排我不满意，重来。', '哼，你刚刚是不是忽略我了？'],
  },
  urgent: {
    label: '催促', tone: '着急催促', badge: 'urgent',
    phrases: ['快点快点，我等不及了！', '现在！立刻！马上！', '别磨蹭了，快跟我来！'],
  },
  content: {
    label: '很满足', tone: '舒服安心', badge: 'purr',
    phrases: ['好舒服……别停，继续摸。', '就这样待着，我很安心。', '呼噜呼噜，今天很满意。'],
  },
  alert: {
    label: '警告', tone: '警惕防御', badge: 'alert',
    phrases: ['离我远点，我现在很不舒服！', '别过来！我有点害怕，也有点生气。', '退后，这是我的底线。'],
  },
  unclear: {
    label: '没听太懂', tone: '声音不太典型', badge: 'unknown',
    phrases: ['这段声音有点模糊，我没太听懂……', '听起来不太像典型的猫叫，靠近一点再试试？'],
  },
} as const

export type IntentKey = keyof typeof INTENT_META

const METER_TABLE: Record<IntentKey, MeterValues> = {
  greeting:  { happy: 0.78, need: 0.38, urgent: 0.25, affection: 0.72 },
  affection: { happy: 0.84, need: 0.52, urgent: 0.18, affection: 0.92 },
  demand:    { happy: 0.42, need: 0.88, urgent: 0.56, affection: 0.52 },
  complain:  { happy: 0.22, need: 0.46, urgent: 0.42, affection: 0.22 },
  urgent:    { happy: 0.52, need: 0.82, urgent: 0.92, affection: 0.36 },
  content:   { happy: 0.95, need: 0.10, urgent: 0.05, affection: 0.90 },
  alert:     { happy: 0.06, need: 0.30, urgent: 0.88, affection: 0.08 },
  unclear:   { happy: 0.35, need: 0.30, urgent: 0.30, affection: 0.35 },
}

/* ---------------------------------------------------------------- utils */

const clamp = (v: number, a: number, b: number): number => Math.max(a, Math.min(b, v))
const gm = (x: number, mu: number, sig: number): number => Math.exp(-0.5 * Math.pow((x - mu) / sig, 2))
const ramp = (x: number, lo: number, hi: number): number => clamp((x - lo) / (hi - lo), 0, 1)
const mean = (arr: number[]): number => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0)

function median(arr: number[]): number {
  if (!arr.length) return 0
  const s = arr.slice().sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/* ------------------------------------------------------------ resampling */

/** 把任意采样率的单声道 PCM 降到 16kHz（均值抽取，带简单低通效果）。 */
export function downsample(input: Float32Array, srcRate: number): Float32Array {
  if (!srcRate || srcRate === TARGET_SR) return new Float32Array(input)
  const ratio = srcRate / TARGET_SR
  const outLen = Math.floor(input.length / ratio)
  const out = new Float32Array(outLen)
  for (let i = 0; i < outLen; i++) {
    const start = i * ratio
    const end = Math.min(input.length, (i + 1) * ratio)
    const s = Math.floor(start)
    const e = Math.min(input.length, Math.max(s + 1, Math.ceil(end)))
    let sum = 0
    for (let j = s; j < e; j++) sum += input[j]
    out[i] = sum / (e - s)
  }
  return out
}

/* ------------------------------------------------------------------- FFT */

function fft(re: Float32Array, im: Float32Array): void {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t
      t = im[i]; im[i] = im[j]; im[j] = t
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len
    const wr = Math.cos(ang)
    const wi = Math.sin(ang)
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0
      const half = len >> 1
      for (let k = 0; k < half; k++) {
        const ur = re[i + k], ui = im[i + k]
        const xr = re[i + k + half], xi = im[i + k + half]
        const vr = xr * cr - xi * ci
        const vi = xr * ci + xi * cr
        re[i + k] = ur + vr; im[i + k] = ui + vi
        re[i + k + half] = ur - vr; im[i + k + half] = ui - vi
        const ncr = cr * wr - ci * wi
        ci = cr * wi + ci * wr
        cr = ncr
      }
    }
  }
}

/* -------------------------------------------------------------- features */

function rmsRange(x: Float32Array, start: number, len: number): number {
  let sum = 0
  for (let i = start; i < start + len; i++) sum += x[i] * x[i]
  return Math.sqrt(sum / Math.max(1, len))
}

/** 单帧基频估计：归一化自相关 + 抛物线插值。f0=0 表示未检测到明确周期。 */
function detectPitchFrame(x: Float32Array, start: number, len: number, sr: number): Pitch {
  let meanVal = 0
  for (let i = 0; i < len; i++) meanVal += x[start + i]
  meanVal /= len

  const buf = new Float32Array(len)
  for (let i = 0; i < len; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (len - 1))
    buf[i] = (x[start + i] - meanVal) * w
  }

  const lagMin = Math.max(2, Math.floor(sr / 2400))
  const lagMax = Math.min(len - 3, Math.ceil(sr / 85))
  if (lagMax <= lagMin) return { f0: 0, clarity: 0 }

  const rs = new Float32Array(lagMax + 2)
  let bestLag = -1, bestR = -1
  for (let lag = lagMin; lag <= lagMax; lag++) {
    let sum = 0, e1 = 0, e2 = 0
    const n = len - lag
    for (let i = 0; i < n; i++) {
      const a = buf[i], b = buf[i + lag]
      sum += a * b; e1 += a * a; e2 += b * b
    }
    const r = sum / (Math.sqrt(e1 * e2) + 1e-12)
    rs[lag] = r
    if (r > bestR) { bestR = r; bestLag = lag }
  }

  const clarity = Math.max(0, bestR)
  if (bestLag < 0 || bestR < 0.32) return { f0: 0, clarity }

  // 若更短的周期已有接近的峰值，优先取它（避免把基频误判为低八度）
  let chosen = bestLag
  for (let lag = lagMin + 1; lag < bestLag * 0.85; lag++) {
    if (rs[lag] >= 0.9 * bestR && rs[lag] >= rs[lag - 1] && rs[lag] >= rs[lag + 1]) {
      chosen = lag
      break
    }
  }

  let lagF = chosen
  if (chosen > lagMin && chosen < lagMax) {
    const a = rs[chosen - 1], b = rs[chosen], c = rs[chosen + 1]
    const denom = a - 2 * b + c
    if (Math.abs(denom) > 1e-9) lagF = chosen + 0.5 * (a - c) / denom
  }
  const f0 = sr / lagF
  return { f0: f0 >= 85 && f0 <= 2400 ? f0 : 0, clarity }
}

function spectrumStats(x: Float32Array, start: number, len: number, sr: number): SpectrumStats {
  const re = new Float32Array(len), im = new Float32Array(len)
  for (let i = 0; i < len; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (len - 1))
    const idx = start + i
    re[i] = (idx >= 0 && idx < x.length ? x[idx] : 0) * w
  }
  fft(re, im)
  const binHz = sr / len
  let sumP = 0, sumFP = 0, sumLog = 0, cnt = 0
  for (let k = 1; k < len / 2; k++) {
    const f = k * binHz
    if (f < 50 || f > 7600) continue
    const p = re[k] * re[k] + im[k] * im[k] + 1e-12
    sumP += p; sumFP += f * p; sumLog += Math.log(p); cnt++
  }
  if (sumP <= 0 || cnt === 0) return { centroid: 0, flatness: 0 }
  const centroid = sumFP / sumP
  const geo = Math.exp(sumLog / cnt)
  const arith = sumP / cnt
  return { centroid, flatness: clamp(geo / (arith + 1e-12), 0, 1) }
}

/** 包络调制分析：呼噜声约 20–35Hz 的周期性能量起伏 */
function modulationAnalysis(x: Float32Array, sr: number, s0: number, s1: number): Modulation {
  const win = Math.round(0.01 * sr)
  const hop = Math.round(0.005 * sr)
  const env: number[] = []
  for (let i = s0; i + win <= s1; i += hop) env.push(rmsRange(x, i, win))
  const empty: Modulation = { strength: 0, modFreq: 0, ratio: 0, depth: 0 }
  if (env.length < 26) return empty

  const cut = Math.floor(env.length * 0.12)
  const e = env.slice(cut, env.length - cut)
  const m = mean(e)
  if (m <= 1e-5) return empty
  let varSum = 0
  for (const v of e) varSum += (v - m) * (v - m)
  const depth = Math.sqrt(varSum / e.length) / m

  const N = 512
  const re = new Float32Array(N), im = new Float32Array(N)
  for (let i = 0; i < e.length && i < N; i++) re[i] = e[i] - m
  fft(re, im)
  const envSr = sr / hop
  const binHz = envSr / N
  let bandE = 0, totalE = 0, peakE = 0, peakF = 0
  for (let k = 1; k < N / 2; k++) {
    const f = k * binHz
    if (f < 1 || f > 90) continue
    const p = re[k] * re[k] + im[k] * im[k]
    totalE += p
    if (f >= 17 && f <= 38) {
      bandE += p
      if (p > peakE) { peakE = p; peakF = f }
    }
  }
  const ratio = totalE > 0 ? bandE / totalE : 0
  const dur = (s1 - s0) / sr
  const strength =
    clamp((ratio - 0.16) / 0.4, 0, 1) *
    clamp((dur - 0.35) / 0.5, 0, 1) *
    clamp(depth / 0.2, 0, 1)
  return { strength, modFreq: peakF, ratio, depth }
}

function analyzeSegment(x: Float32Array, sr: number, s0: number, s1: number): SegmentFull {
  const dur = (s1 - s0) / sr
  let sq = 0, peak = 0
  for (let i = s0; i < s1; i++) {
    const v = x[i]
    sq += v * v
    const a = Math.abs(v)
    if (a > peak) peak = a
  }
  const rms = Math.sqrt(sq / Math.max(1, s1 - s0))

  const fl = Math.round(0.04 * sr)
  const fh = Math.round(0.02 * sr)
  const allClarity: number[] = []
  const voiced: Pitch[] = []
  let attempts = 0
  for (let i = s0; i + fl <= s1; i += fh) {
    attempts++
    const p = detectPitchFrame(x, i, fl, sr)
    allClarity.push(p.clarity)
    if (p.f0 > 0 && p.clarity >= 0.45) voiced.push(p)
  }
  if (attempts === 0) {
    const p = detectPitchFrame(x, Math.max(0, s1 - fl), fl, sr)
    allClarity.push(p.clarity)
    if (p.f0 > 0 && p.clarity >= 0.45) voiced.push(p)
    attempts = 1
  }
  const clarity = mean(allClarity)
  const voicedRatio = voiced.length / attempts
  const f0arr = voiced.map((v) => v.f0)
  const f0 = median(f0arr)
  let f0Start = f0, f0End = f0
  if (voiced.length >= 2) {
    const k = Math.min(3, Math.max(1, Math.floor(voiced.length / 3)))
    f0Start = mean(f0arr.slice(0, k))
    f0End = mean(f0arr.slice(-k))
  }
  const relRise = f0 > 0 ? (f0End - f0Start) / Math.max(f0Start, 1) : 0

  const N = 1024
  const hop = Math.round(0.02 * sr)
  let cSum = 0, fSum = 0, cN = 0
  for (let i = s0; i + N <= s1; i += hop) {
    const st = spectrumStats(x, i, N, sr)
    cSum += st.centroid; fSum += st.flatness; cN++
  }
  if (cN === 0) {
    const st = spectrumStats(x, Math.max(0, s0 - Math.floor((N - (s1 - s0)) / 2)), N, sr)
    cSum += st.centroid; fSum += st.flatness; cN = 1
  }
  const centroid = cSum / cN
  const flatness = fSum / cN

  const mod = modulationAnalysis(x, sr, s0, s1)

  let type: SegmentFull['type'] = 'meow'
  if (mod.strength > 0.3 && dur > 0.35) type = 'purr'
  else if (clarity < 0.4 || voicedRatio < 0.25) type = 'noise'

  return {
    start: s0 / sr, end: s1 / sr, dur,
    f0: type === 'purr' ? 0 : f0,
    f0Start, f0End, relRise: type === 'purr' ? 0 : relRise,
    clarity, voicedRatio,
    centroid, flatness,
    rms, peak, mod, type,
  }
}

/* ---------------------------------------------------------- interpretation */

function pickPhrase(intent: IntentKey, key: number): string {
  const list = INTENT_META[intent].phrases
  return list[Math.abs(Math.floor(key)) % list.length]
}

function buildEvidence(F: AggregateFeatures): EvidenceChip[] {
  const chips: EvidenceChip[] = []
  chips.push({ k: '时长', v: F.dur.toFixed(2) + 's' + (F.n > 1 ? ' × ' + F.n + ' 声' : '') })
  if (F.purr > 0.35) {
    chips.push({ k: '呼噜振动', v: '约 ' + Math.round(F.modFreq) + ' Hz 周期' })
  } else if (F.f0 > 0) {
    chips.push({
      k: '音高',
      v: Math.round(F.f0) + ' Hz · ' + (F.f0 > 720 ? '偏高' : F.f0 >= 420 ? '中等' : '偏低'),
    })
    const pct = Math.round(F.rise * 100)
    chips.push({
      k: '走向',
      v: pct > 8 ? '上扬 +' + pct + '%' : pct < -8 ? '下坠 ' + pct + '%' : '基本平稳',
    })
  } else {
    chips.push({ k: '音高', v: '噪声型 · 无明显音高' })
  }
  chips.push({ k: '能量', v: F.db > -15 ? '响亮' : F.db > -24 ? '中等' : '轻柔' })
  chips.push({
    k: '音色',
    v: F.centroid > 2000
      ? (F.flatness > 0.2 ? '明亮偏沙' : '明亮')
      : F.centroid > 900 ? '圆润' : '低沉柔和',
  })
  if (F.n > 1) {
    chips.push({ k: '节奏', v: '间隔 ' + F.gap.toFixed(2) + 's · ' + (F.gap < 0.45 ? '急促' : '从容') })
  }
  return chips
}

export function interpret(F: AggregateFeatures): Interpretation {
  const { dur, f0, rise, E, clarity, centroid, flatness, n, gap, purr, modFreq } = F
  const tonal = clamp((clarity - 0.38) / 0.28, 0, 1)
  const voiced = f0 > 80 ? 1 : 0

  const hiss =
    clamp((0.4 - clarity) / 0.22, 0, 1) *
    clamp((centroid - 1600) / 2000, 0, 1) *
    ramp(flatness, 0.15, 0.35) *
    (1 - clamp(purr * 1.2, 0, 1))
  const growl =
    gm(f0, 155, 65) *
    gm(E, 0.72, 0.22) *
    (1 - clamp(purr * 1.2, 0, 1)) *
    ramp(dur, 0.3, 0.6)

  const s = {} as Record<IntentKey, number>
  s.content = 0.04 + 0.96 * clamp(purr * 1.1, 0, 1)
  s.alert = 0.04 + 0.96 * clamp(Math.max(hiss, growl), 0, 1)

  if (voiced && tonal > 0.02) {
    s.greeting = 0.05 + tonal * (
      gm(dur, 0.26, 0.13) * 0.34 +
      gm(f0, 860, 210) * 0.28 +
      ramp(rise, 0.04, 0.3) * 0.24 +
      (n <= 2 ? 0.14 : 0.02)
    )
    s.affection = 0.05 + tonal * (
      gm(dur, 0.55, 0.24) * 0.30 +
      gm(f0, 580, 150) * 0.28 +
      gm(rise, 0.08, 0.25) * 0.16 +
      gm(E, 0.46, 0.22) * 0.16 +
      gm(n, 1.6, 0.9) * 0.10
    )
    s.demand = 0.05 + tonal * (
      gm(dur, 1.0, 0.45) * 0.32 +
      gm(f0, 500, 140) * 0.26 +
      gm(rise, -0.14, 0.28) * 0.18 +
      gm(E, 0.64, 0.25) * 0.14 +
      (n >= 2 ? 0.06 + 0.04 * clamp((gap - 0.12) / 0.2, 0, 1) : 0.02)
    )
    s.urgent = 0.05 + tonal * (
      ramp(n, 1.4, 2.6) * 0.30 +
      gm(dur, 0.3, 0.15) * 0.22 +
      gm(f0, 760, 190) * 0.18 +
      gm(E, 0.75, 0.22) * 0.14 +
      gm(gap, 0.26, 0.16) * 0.16
    )
    s.complain = 0.05 + tonal * (
      gm(dur, 0.9, 0.38) * 0.28 +
      gm(f0, 360, 110) * 0.30 +
      gm(rise, -0.22, 0.25) * 0.20 +
      gm(E, 0.58, 0.24) * 0.12 +
      gm(gap, 0.55, 0.4) * 0.10
    )
  } else {
    s.greeting = s.affection = s.demand = s.urgent = s.complain = 0.02
  }

  for (const k of Object.keys(s) as IntentKey[]) s[k] = clamp(s[k], 0, 1)

  const names = (Object.keys(s) as IntentKey[]).sort((a, b) => s[b] - s[a])
  const top = names[0]
  const topScore = s[top]

  const probs = {} as Record<IntentKey, number>
  let denom = 0
  for (const k of names) { probs[k] = Math.pow(s[k], 3); denom += probs[k] }
  for (const k of names) probs[k] = denom > 0 ? probs[k] / denom : 1 / names.length

  const key = f0 * 3.1 + dur * 97 + n * 13 + centroid * 0.02 + modFreq * 1.7
  const status: Interpretation['status'] = topScore < 0.3 ? 'unclear' : 'ok'
  const intent: IntentKey = status === 'ok' ? top : 'unclear'

  const candidates: Candidate[] = names.slice(1, 4).map((k) => ({
    intent: k,
    label: INTENT_META[k].label,
    tone: INTENT_META[k].tone,
    phrase: pickPhrase(k, key + 7),
    prob: Math.round(probs[k] * 100),
  }))

  const meters: MeterValues = { happy: 0, need: 0, urgent: 0, affection: 0 }
  if (status === 'ok') {
    for (const k of names) {
      const w = probs[k]
      for (const m of Object.keys(meters) as MeterKey[]) meters[m] += w * METER_TABLE[k][m]
    }
    const eMod = (E - 0.5) * 0.18
    meters.urgent += eMod + (n > 2 && gap < 0.45 ? 0.06 : 0)
    meters.happy += purr * 0.08
    meters.affection += purr * 0.06 - (F.hiss ? 0.1 : 0)
  } else {
    for (const m of Object.keys(meters) as MeterKey[]) meters[m] = METER_TABLE.unclear[m]
  }
  for (const m of Object.keys(meters) as MeterKey[]) meters[m] = Math.round(clamp(meters[m], 0.04, 0.98) * 100)

  const meta = INTENT_META[intent]
  return {
    status,
    intent,
    label: meta.label,
    tone: meta.tone,
    badge: meta.badge,
    phrase: pickPhrase(intent, key),
    match: Math.round(clamp(status === 'ok' ? topScore * 100 : 100 - topScore * 60, 0, 100)),
    candidates: status === 'ok' ? candidates.filter((c) => c.prob >= 3) : [],
    meters,
    evidence: buildEvidence(F),
  }
}

/* ------------------------------------------------------------------ main */

/** 分析单声道 PCM；srcRate 为输入采样率。 */
export function analyze(input: Float32Array, srcRate: number): AnalysisResult {
  const sr = TARGET_SR
  const x = downsample(input, srcRate || sr)
  const totalSec = x.length / sr
  if (x.length < sr * 0.15) return { ok: false, reason: 'too_short' }

  const frameLen = Math.round(0.025 * sr)
  const hop = Math.round(0.01 * sr)
  const rms: number[] = []
  for (let i = 0; i + frameLen <= x.length; i += hop) rms.push(rmsRange(x, i, frameLen))
  if (!rms.length) return { ok: false, reason: 'too_short' }

  const sorted = rms.slice().sort((a, b) => a - b)
  const peak = sorted[sorted.length - 1]
  const floor = sorted[Math.floor(sorted.length * 0.2)]
  const thresh = Math.max(peak * 0.09, Math.min(floor * 3, peak * 0.5), 0.006)

  const active = rms.map((v) => v >= thresh)
  const rawSegs: [number, number][] = []
  let a = -1
  for (let i = 0; i <= active.length; i++) {
    const on = i < active.length && active[i]
    if (on && a < 0) a = i
    if (!on && a >= 0) { rawSegs.push([a, i - 1]); a = -1 }
  }
  if (!rawSegs.length) return { ok: false, reason: 'no_sound' }

  const maxGapFrames = Math.round(0.12 / 0.01)
  const merged: [number, number][] = [rawSegs[0].slice() as [number, number]]
  for (let i = 1; i < rawSegs.length; i++) {
    const prev = merged[merged.length - 1]
    if (rawSegs[i][0] - prev[1] - 1 <= maxGapFrames) prev[1] = rawSegs[i][1]
    else merged.push(rawSegs[i].slice() as [number, number])
  }

  const segmentsFull: SegmentFull[] = []
  for (const [i0, i1] of merged) {
    const s0 = i0 * hop
    const s1 = Math.min(x.length, i1 * hop + frameLen)
    if ((s1 - s0) / sr < 0.06) continue
    const seg = analyzeSegment(x, sr, s0, s1)
    if (seg.rms < 0.008) continue
    segmentsFull.push(seg)
  }
  if (!segmentsFull.length) return { ok: false, reason: 'no_sound' }

  let W = 0, f0Sum = 0, f0W = 0, riseSum = 0, clarSum = 0, cenSum = 0, flatSum = 0
  let energySum = 0, purr = 0, modFreq = 0, maxPeak = 0, noiseDur = 0
  for (const seg of segmentsFull) {
    const w = seg.dur
    W += w
    clarSum += seg.clarity * w
    cenSum += seg.centroid * w
    flatSum += seg.flatness * w
    energySum += seg.rms * seg.rms * w
    if (seg.f0 > 0) { f0Sum += seg.f0 * w; f0W += w; riseSum += seg.relRise * w }
    if (seg.mod.strength > purr) { purr = seg.mod.strength; modFreq = seg.mod.modFreq }
    maxPeak = Math.max(maxPeak, seg.peak)
    if (seg.type === 'noise') noiseDur += w
  }
  const n = segmentsFull.length
  let gap = 0
  if (n > 1) {
    let g = 0
    for (let i = 0; i < n - 1; i++) g += Math.max(0, segmentsFull[i + 1].start - segmentsFull[i].end)
    gap = g / (n - 1)
  }
  const rmsActive = Math.sqrt(energySum / W)
  const db = 20 * Math.log10(rmsActive + 1e-9)
  const E = clamp((db + 40) / 26, 0, 1)
  const f0 = f0W > 0 ? f0Sum / f0W : 0
  const F: AggregateFeatures = {
    dur: W / n,
    totalDur: W,
    f0,
    rise: f0W > 0 ? riseSum / f0W : 0,
    E,
    rms: rmsActive,
    db,
    clarity: clarSum / W,
    centroid: cenSum / W,
    flatness: flatSum / W,
    n,
    gap,
    purr,
    modFreq,
    noiseFrac: noiseDur / W,
    hiss: 0,
    growl: 0,
  }

  return {
    ok: true,
    duration: totalSec,
    features: {
      dur: F.dur, f0: F.f0, rise: F.rise, energy: F.E, db: F.db,
      clarity: F.clarity, centroid: F.centroid, flatness: F.flatness,
      n: F.n, gap: F.gap, purr: F.purr, modFreq: F.modFreq, noiseFrac: F.noiseFrac,
    },
    segments: segmentsFull.map((s) => ({
      start: s.start, end: s.end, dur: s.dur, f0: s.f0,
      type: s.type, clarity: s.clarity,
      peak: maxPeak > 0 ? s.peak / maxPeak : 0,
    })),
    result: interpret(F),
  }
}

/* ------------------------------------------------------- demo sound synth */

function normalizePeak(buf: Float32Array, peak: number): Float32Array {
  let mx = 0
  for (let i = 0; i < buf.length; i++) mx = Math.max(mx, Math.abs(buf[i]))
  if (mx > 0) {
    const g = peak / mx
    for (let i = 0; i < buf.length; i++) buf[i] *= g
  }
  return buf
}

interface SynthMeowOptions {
  dur: number
  f0: [number, number, number]
  peak?: number
  attack?: number
  release?: number
  formants?: [number, number, number][]
  breath?: number
  seed?: number
  amHz?: number
  amDepth?: number
}

/** 合成一段带共振峰包络的“喵”声，用作演示与自测 */
function synthMeow(opts: SynthMeowOptions): Float32Array {
  const {
    dur, f0, peak = 0.3, attack = 0.02, release = 0.12,
    formants = [[900, 350, 1], [2100, 700, 0.45]],
    breath = 0.012, seed = 1, amHz = 0, amDepth = 0,
  } = opts
  const sr = TARGET_SR
  const n = Math.round(dur * sr)
  const out = new Float32Array(n)
  const rnd = mulberry32(seed)
  let phase = 0
  for (let i = 0; i < n; i++) {
    const t = i / sr
    const u = t / dur
    let f: number
    if (u < 0.45) {
      const k = u / 0.45
      f = f0[0] + (f0[1] - f0[0]) * (k * k * (3 - 2 * k))
    } else {
      const k = (u - 0.45) / 0.55
      f = f0[1] + (f0[2] - f0[1]) * (k * k * (3 - 2 * k))
    }
    phase += (2 * Math.PI * f) / sr
    let s = 0
    const maxK = Math.min(26, Math.floor(7000 / f))
    for (let k = 1; k <= maxK; k++) {
      const fk = k * f
      let fw = 0.22
      for (const formant of formants) {
        fw += formant[2] * Math.exp(-0.5 * Math.pow((fk - formant[0]) / formant[1], 2))
      }
      s += (Math.sin(k * phase) * fw) / Math.pow(k, 1.15)
    }
    let env = 1
    if (t < attack) env = t / attack
    if (t > dur - release) env *= Math.max(0, (dur - t) / release)
    env *= 0.9 + 0.1 * Math.sin(Math.PI * u)
    if (amHz > 0) env *= 1 - amDepth + amDepth * (0.5 + 0.5 * Math.sin(2 * Math.PI * amHz * t))
    out[i] = s * env * 0.55 + (rnd() * 2 - 1) * breath * env
  }
  return normalizePeak(out, peak)
}

function synthPurr(dur: number): Float32Array {
  const sr = TARGET_SR
  const n = Math.round(dur * sr)
  const out = new Float32Array(n)
  const rnd = mulberry32(77)
  const base = 27
  for (let i = 0; i < n; i++) {
    const t = i / sr
    let s = 0
    for (let k = 1; k <= 26; k++) {
      const f = base * k
      if (f > 900) break
      s += Math.sin(2 * Math.PI * f * t + 0.15 * k) / Math.pow(k, 1.35)
    }
    const env = (t < 0.2 ? t / 0.2 : 1) * (t > dur - 0.3 ? Math.max(0, (dur - t) / 0.3) : 1)
    const am = 0.62 + 0.38 * Math.cos(2 * Math.PI * base * t)
    out[i] = s * env * am + (rnd() * 2 - 1) * 0.01 * env
  }
  return normalizePeak(out, 0.19)
}

function synthHiss(dur: number): Float32Array {
  const sr = TARGET_SR
  const n = Math.round(dur * sr)
  const out = new Float32Array(n)
  const rnd = mulberry32(99)
  let prev = 0
  for (let i = 0; i < n; i++) {
    const t = i / sr
    const x = rnd() * 2 - 1
    const hp = x - 0.88 * prev
    prev = x
    const env =
      (t < 0.05 ? t / 0.05 : 1) *
      (t > dur - 0.2 ? Math.max(0, (dur - t) / 0.2) : 1) *
      (0.86 + 0.14 * Math.sin(2 * Math.PI * 7 * t))
    out[i] = hp * env
  }
  return normalizePeak(out, 0.32)
}

interface ConcatPart {
  s: Float32Array
  gap: number
}

function concatParts(parts: ConcatPart[]): Float32Array {
  const sr = TARGET_SR
  const lead = Math.round(0.06 * sr)
  let total = lead
  for (const p of parts) total += p.s.length + Math.round(p.gap * sr)
  total += Math.round(0.05 * sr)
  const out = new Float32Array(total)
  let off = lead
  for (const p of parts) {
    out.set(p.s, off)
    off += p.s.length + Math.round(p.gap * sr)
  }
  return out
}

const DEMO_KINDS: Record<DemoKind, () => Float32Array> = {
  greet: () => concatParts([{
    s: synthMeow({
      dur: 0.22, f0: [640, 980, 860], peak: 0.34, attack: 0.015, release: 0.07,
      formants: [[1050, 420, 1], [2600, 800, 0.4]], seed: 11,
    }), gap: 0,
  }]),
  affection: () => concatParts([{
    s: synthMeow({
      dur: 0.52, f0: [540, 700, 520], peak: 0.2, attack: 0.04, release: 0.16,
      formants: [[820, 330, 1], [1900, 620, 0.45]], seed: 12,
    }), gap: 0,
  }]),
  demand: () => concatParts([
    {
      s: synthMeow({
        dur: 1.05, f0: [560, 480, 330], peak: 0.3, attack: 0.05, release: 0.25,
        formants: [[850, 350, 1], [1850, 650, 0.5]], seed: 13,
      }), gap: 0.5,
    },
    {
      s: synthMeow({
        dur: 1.15, f0: [580, 470, 310], peak: 0.28, attack: 0.05, release: 0.3,
        formants: [[850, 350, 1], [1850, 650, 0.5]], seed: 14,
      }), gap: 0,
    },
  ]),
  urgent: () => concatParts([0, 1, 2, 3].map((i) => ({
    s: synthMeow({
      dur: 0.26, f0: [760, 940, 830], peak: 0.4, attack: 0.015, release: 0.08,
      formants: [[1100, 420, 1], [2700, 800, 0.45]], seed: 20 + i,
    }), gap: 0.15,
  }))),
  complain: () => concatParts([{
    s: synthMeow({
      dur: 0.95, f0: [430, 370, 265], peak: 0.28, attack: 0.05, release: 0.2,
      formants: [[680, 300, 1], [1500, 550, 0.35]], seed: 31,
    }), gap: 0,
  }]),
  purr: () => concatParts([{ s: synthPurr(2.2), gap: 0 }]),
  hiss: () => concatParts([{ s: synthHiss(0.95), gap: 0 }]),
}

/** 生成演示音频（16kHz 单声道 Float32Array） */
export function synth(kind: DemoKind): Float32Array {
  const fn = DEMO_KINDS[kind]
  if (!fn) throw new Error('unknown demo kind: ' + kind)
  return fn()
}

/* --------------------------------------------- MFCC / model feature vector */

const melOf = (hz: number): number => 2595 * Math.log10(1 + hz / 700)
const hzOfMel = (mel: number): number => 700 * (Math.pow(10, mel / 2595) - 1)

/** 梅尔滤波器组：24 个三角滤波器，80–7600Hz。 */
function melFilterbank(sr: number, fftN: number, count = 24): Float32Array[] {
  const fMin = 80, fMax = Math.min(7600, sr / 2)
  const melMin = melOf(fMin), melMax = melOf(fMax)
  const points: number[] = []
  for (let i = 0; i <= count + 1; i++) points.push(hzOfMel(melMin + (melMax - melMin) * i / (count + 1)))
  const binHz = sr / fftN
  const bank: Float32Array[] = []
  for (let m = 1; m <= count; m++) {
    const left = points[m - 1], center = points[m], right = points[m + 1]
    const filter = new Float32Array(fftN / 2)
    for (let k = 0; k < fftN / 2; k++) {
      const f = k * binHz
      if (f >= left && f <= center && center > left) filter[k] = (f - left) / (center - left)
      else if (f > center && f <= right && right > center) filter[k] = (right - f) / (right - center)
    }
    bank.push(filter)
  }
  return bank
}

/** 逐帧 MFCC（前 13 阶），返回每帧向量数组。 */
function mfccFrames(x: Float32Array, sr: number, frameLen: number, hop: number, fftN = 512, numCeps = 13): number[][] {
  const bank = melFilterbank(sr, fftN)
  const frames: number[][] = []
  for (let i = 0; i + frameLen <= x.length; i += hop) {
    const re = new Float32Array(fftN), im = new Float32Array(fftN)
    for (let j = 0; j < frameLen; j++) {
      const w = 0.54 - 0.46 * Math.cos((2 * Math.PI * j) / (frameLen - 1))
      re[j] = x[i + j] * w
    }
    fft(re, im)
    const energy = new Float32Array(bank.length)
    for (let m = 0; m < bank.length; m++) {
      let s = 0
      const flt = bank[m]
      for (let k = 0; k < flt.length; k++) s += flt[k] * (re[k] * re[k] + im[k] * im[k])
      energy[m] = Math.log(s + 1e-10)
    }
    const cep: number[] = []
    for (let n = 0; n < numCeps; n++) {
      let s = 0
      for (let m = 0; m < energy.length; m++) s += energy[m] * Math.cos(Math.PI * n * (m + 0.5) / energy.length)
      cep.push(s / energy.length)
    }
    frames.push(cep)
  }
  return frames
}

function statOf(frames: number[][]): { mean: number[]; std: number[]; delta: number[] } {
  const cols = frames[0]?.length || 0
  const mean = new Array(cols).fill(0), std = new Array(cols).fill(0), delta = new Array(cols).fill(0)
  if (!frames.length) return { mean, std, delta }
  for (const fr of frames) for (let c = 0; c < cols; c++) mean[c] += fr[c]
  for (let c = 0; c < cols; c++) mean[c] /= frames.length
  for (const fr of frames) for (let c = 0; c < cols; c++) std[c] += (fr[c] - mean[c]) ** 2
  for (let c = 0; c < cols; c++) std[c] = Math.sqrt(std[c] / frames.length)
  for (let t = 1; t < frames.length; t++) {
    for (let c = 0; c < cols; c++) delta[c] += frames[t][c] - frames[t - 1][c]
  }
  for (let c = 0; c < cols; c++) delta[c] /= Math.max(1, frames.length - 1)
  return { mean, std, delta }
}

/** 模型特征字段名（训练与推理必须顺序一致）。 */
export const MODEL_FEATURES: string[] = [
  'dur', 'f0', 'rise', 'energy', 'db', 'clarity', 'centroid', 'flatness',
  'n', 'gap', 'purr', 'modFreq', 'noiseFrac',
  ...Array.from({ length: 13 }, (_, i) => 'mfcc' + i),
  ...Array.from({ length: 13 }, (_, i) => 'mfccStd' + i),
  ...Array.from({ length: 13 }, (_, i) => 'mfccDelta' + i),
]

/** 提取模型用完整特征向量（13 声学 + 39 MFCC 统计 = 52 维）。 */
export function extractModelFeatures(input: Float32Array, srcRate: number): number[] | null {
  const sr = TARGET_SR
  const x = downsample(input, srcRate || sr)
  if (x.length < sr * 0.15) return null
  const res = analyze(x, sr)
  if (!res.ok) return null
  const f = res.features
  const base = [
    f.dur, f.f0, f.rise, f.energy, f.db, f.clarity, f.centroid,
    f.flatness, f.n, f.gap, f.purr, f.modFreq, f.noiseFrac,
  ]
  const frames = mfccFrames(x, sr, Math.round(0.025 * sr), Math.round(0.01 * sr))
  if (!frames.length) return null
  const st = statOf(frames)
  return base.concat(st.mean, st.std, st.delta)
}
