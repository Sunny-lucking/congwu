/**
 * 情境模型特征（v3，95 维，整段 22.05kHz 口径）
 *
 * 与 training/exp_v2_extract.py 逐项对应：线性重采样到 22050Hz、中心补零 STFT
 * (n_fft=2048, hop=512, Hann)、128 梅尔滤波器取 log → 20 阶 MFCC + 一阶差分，
 * 谱质心/滚降/过零率/能量统计，整段时长，以及 YIN 音高统计。
 * 浏览器端纯 TS 实现，不依赖任何第三方库。
 */

export const CONTEXT_SR = 22050
const N_FFT = 2048
const HOP = 512
const N_MELS = 128
const N_MFCC = 20
const HALF_BINS = N_FFT / 2 + 1

/** 与 training/exp_v2_extract.py 的 FEATURE_NAMES 顺序一致（95 维）。 */
export const CONTEXT_FEATURES: string[] = [
  ...Array.from({ length: N_MFCC }, (_, i) => `mfcc${i}_mean`),
  ...Array.from({ length: N_MFCC }, (_, i) => `mfcc${i}_std`),
  ...Array.from({ length: N_MFCC }, (_, i) => `d1mfcc${i}_mean`),
  ...Array.from({ length: N_MFCC }, (_, i) => `d1mfcc${i}_std`),
  'cent_mean', 'cent_std', 'roll_mean', 'zcr_mean', 'zcr_std',
  'rms_mean', 'rms_std', 'rms_max', 'dur',
  'f0_median', 'f0_std', 'f0_slope', 'f0_p10', 'f0_p90', 'f0_jitter',
]

/* --------------------------------------------------------------- helpers */

function fftInPlace(re: Float32Array, im: Float32Array): void {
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
    const half = len >> 1
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0
      for (let k = 0; k < half; k++) {
        const a = i + k, b = a + half
        const xr = re[b], xi = im[b]
        const vr = xr * cr - xi * ci
        const vi = xr * ci + xi * cr
        const ur = re[a], ui = im[a]
        re[a] = ur + vr; im[a] = ui + vi
        re[b] = ur - vr; im[b] = ui - vi
        const ncr = cr * wr - ci * wi
        ci = cr * wi + ci * wr
        cr = ncr
      }
    }
  }
}

function resampleLinear(input: Float32Array, srcRate: number, dstRate: number): Float32Array {
  if (!srcRate || srcRate === dstRate) return new Float32Array(input)
  const m = Math.floor((input.length * dstRate) / srcRate)
  const out = new Float32Array(Math.max(0, m))
  const step = srcRate / dstRate
  const last = input.length - 1
  for (let i = 0; i < m; i++) {
    const p = i * step
    const i0 = Math.floor(p)
    const f = p - i0
    const a = input[Math.min(i0, last)]
    const b = input[Math.min(i0 + 1, last)]
    out[i] = a + (b - a) * f
  }
  return out
}

interface MelBand { start: number; weights: Float32Array }
let melCache: MelBand[] | null = null

/** Slaney mel 滤波器（与 librosa/exp_v2_extract.py 一致），只存非零频段。 */
function getMelBands(): MelBand[] {
  if (melCache) return melCache
  const fSp = 200 / 3
  const mMin = 1000 / fSp
  const logstep = Math.log(6.4) / 27
  const hzToMel = (f: number) => (f < 1000 ? f / fSp : mMin + Math.log(Math.max(f, 1e-9) / 1000) / logstep)
  const melToHz = (m: number) => (m < mMin ? m * fSp : 1000 * Math.exp(logstep * (m - mMin)))
  const fmax = CONTEXT_SR / 2
  const melMin = hzToMel(0)
  const melMax = hzToMel(fmax)
  const pts: number[] = []
  for (let i = 0; i <= N_MELS + 1; i++) pts.push(melToHz(melMin + ((melMax - melMin) * i) / (N_MELS + 1)))
  const binHz = CONTEXT_SR / N_FFT
  const bands: MelBand[] = []
  for (let m = 0; m < N_MELS; m++) {
    const lo = pts[m], ce = pts[m + 1], hi = pts[m + 2]
    const enorm = 2 / (hi - lo)
    const k0 = Math.max(0, Math.ceil(lo / binHz))
    const k1 = Math.min(HALF_BINS - 1, Math.floor(hi / binHz))
    const weights = new Float32Array(Math.max(0, k1 - k0 + 1))
    for (let k = k0; k <= k1; k++) {
      const f = k * binHz
      const down = (f - lo) / (ce - lo)
      const up = (hi - f) / (hi - ce)
      const w = Math.max(0, Math.min(down, up))
      weights[k - k0] = w * enorm
    }
    bands.push({ start: k0, weights })
  }
  melCache = bands
  return bands
}

let dctCache: Float64Array | null = null
function getDct(): Float64Array {
  if (dctCache) return dctCache
  const t = new Float64Array(N_MFCC * N_MELS)
  for (let r = 0; r < N_MFCC; r++) {
    for (let m = 0; m < N_MELS; m++) {
      t[r * N_MELS + m] = Math.cos((Math.PI * r * (2 * m + 1)) / (2 * N_MELS))
    }
  }
  dctCache = t
  return t
}

/* ------------------------------------------------------------------ stats */

function mean(a: Float64Array | number[]): number {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i]
  return a.length ? s / a.length : 0
}

function stdPop(a: Float64Array | number[]): number {
  const n = a.length
  if (!n) return 0
  const m = mean(a)
  let s = 0
  for (let i = 0; i < n; i++) s += (a[i] - m) * (a[i] - m)
  return Math.sqrt(s / n)
}

function percentile(sorted: Float64Array | number[], q: number): number {
  const n = sorted.length
  if (!n) return 0
  const pos = ((n - 1) * q) / 100
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

/* ---------------------------------------------------------------- YIN f0 */

/** YIN（150–1200Hz，frame 2048 / hop 512）：返回每帧 f0（Hz），与 exp_v2_extract.py 对齐。 */
function yinF0(y: Float32Array): Float64Array {
  const fl = 2048
  const hop = 512
  const sr = CONTEXT_SR
  const fmin = 150
  const fmax = 1200
  const thr = 0.1
  const tauMin = Math.floor(sr / fmax) // 18
  const tauMax = Math.ceil(sr / fmin) // 147
  const T = tauMax - tauMin + 1
  const pad = fl >> 1
  const yp = new Float64Array(pad + y.length + fl)
  for (let i = 0; i < y.length; i++) yp[pad + i] = y[i]
  const nFrames = 1 + Math.floor(y.length / hop)
  const out = new Float64Array(nFrames)
  const fr = new Float64Array(fl)
  const pre = new Float64Array(fl + 1)
  const cmnd = new Float64Array(T)
  const taus = new Int32Array(T)
  for (let i = 0; i < T; i++) taus[i] = tauMin + i
  for (let f = 0; f < nFrames; f++) {
    const off = f * hop
    pre[0] = 0
    for (let t = 0; t < fl; t++) {
      const v = yp[off + t]
      fr[t] = v
      pre[t + 1] = pre[t] + v * v
    }
    const et = pre[fl]
    let run = 0
    for (let ti = 0; ti < T; ti++) {
      const tau = taus[ti]
      const m = fl - tau
      let r = 0
      for (let t = 0; t < m; t++) r += fr[t] * fr[t + tau]
      let d = pre[m] + (et - pre[tau]) - 2 * r
      if (d < 0) d = 0
      run += d
      cmnd[ti] = run > 0 ? (d * (ti + 1)) / Math.max(run, 1e-12) : 1
    }
    let k = -1
    for (let i = 1; i < T - 1; i++) {
      if (cmnd[i] < thr) {
        k = i
        while (k + 1 < T - 1 && cmnd[k + 1] < cmnd[k]) k++
        break
      }
    }
    if (k < 0) {
      k = 0
      for (let i = 1; i < T; i++) if (cmnd[i] < cmnd[k]) k = i
    }
    let tauV = taus[k]
    if (k > 0 && k < T - 1) {
      const s0 = cmnd[k - 1], s1 = cmnd[k], s2 = cmnd[k + 1]
      const den = 2 * (2 * s1 - s2 - s0)
      if (Math.abs(den) > 1e-12) tauV += (s2 - s0) / den
    }
    const f0 = sr / Math.max(tauV, 1e-9)
    out[f] = f0 < 150 ? 150 : f0 > 1200 ? 1200 : f0
  }
  return out
}

function yinStats(y: Float32Array): number[] {
  const f0 = yinF0(y)
  const n = f0.length
  if (!n) return [0, 0, 0, 0, 0, 0]
  const sorted = Array.from(f0).sort((a, b) => a - b)
  const med = percentile(sorted, 50)
  const sd = stdPop(f0)
  const fm = mean(f0)
  const tm = ((n - 1) * hopSeconds()) / 2
  let cov = 0, vart = 0
  for (let i = 0; i < n; i++) {
    const dt = i * hopSeconds() - tm
    cov += dt * (f0[i] - fm)
    vart += dt * dt
  }
  const slope = n > 1 && vart > 0 ? cov / vart : 0
  let jit = 0
  if (n > 1) {
    const diffs = new Float64Array(n - 1)
    for (let i = 0; i < n - 1; i++) diffs[i] = f0[i + 1] - f0[i]
    jit = stdPop(diffs)
  }
  return [med, sd, slope, percentile(sorted, 10), percentile(sorted, 90), jit]
}

function hopSeconds(): number {
  return HOP / CONTEXT_SR
}

/* -------------------------------------------------------------- main path */

/** 提取 95 维情境模型特征；空音频返回 null。 */
export function extractContextFeatures(input: Float32Array, srcRate: number): number[] | null {
  if (!input || input.length === 0) return null
  const y = resampleLinear(input, srcRate || CONTEXT_SR, CONTEXT_SR)
  if (y.length === 0) return null

  // 不足 0.25s 补零（与训练一致：阈值 22050//4，补到 ceil(22050/4)）
  let yp: Float32Array = y
  if (yp.length < Math.floor(CONTEXT_SR / 4)) {
    const p = new Float32Array(Math.ceil(CONTEXT_SR / 4))
    p.set(yp)
    yp = p
  }
  const nFrames = 1 + Math.floor(yp.length / HOP)

  // 中心补零 1024
  const pad = N_FFT >> 1
  const padded = new Float32Array(pad + yp.length + pad)
  padded.set(yp, pad)

  const win = new Float32Array(N_FFT)
  for (let t = 0; t < N_FFT; t++) win[t] = 0.5 - 0.5 * Math.cos((2 * Math.PI * t) / N_FFT)

  const bands = getMelBands()
  const dct = getDct()
  const dctFactor = new Float64Array(N_MFCC)
  for (let r = 0; r < N_MFCC; r++) dctFactor[r] = r === 0 ? 1 / Math.sqrt(N_MELS) : Math.sqrt(2 / N_MELS)

  const logmelAll = new Float64Array(nFrames * N_MELS)
  const re = new Float32Array(N_FFT)
  const im = new Float32Array(N_FFT)
  const power = new Float64Array(HALF_BINS)
  const mag = new Float64Array(HALF_BINS)
  const cent = new Float64Array(nFrames)
  const roll = new Float64Array(nFrames)
  const zcr = new Float64Array(nFrames)
  const rms = new Float64Array(nFrames)
  const binHz = CONTEXT_SR / N_FFT
  let maxLog = -Infinity

  for (let fi = 0; fi < nFrames; fi++) {
    const off = fi * HOP
    let zc = 0
    let e = 0
    let prevNeg = padded[off] < 0
    for (let t = 0; t < N_FFT; t++) {
      const raw = padded[off + t]
      e += raw * raw
      if (t > 0) {
        const neg = raw < 0
        if (neg !== prevNeg) zc++
        prevNeg = neg
      }
      re[t] = raw * win[t]
      im[t] = 0
    }
    zcr[fi] = zc / (N_FFT - 1)
    rms[fi] = Math.sqrt(e / N_FFT)

    fftInPlace(re, im)

    let sumMag = 0, sumFMag = 0
    for (let k = 0; k < HALF_BINS; k++) {
      const p = re[k] * re[k] + im[k] * im[k]
      power[k] = p
      const mg = Math.sqrt(p)
      mag[k] = mg
      sumMag += mg
      sumFMag += k * binHz * mg
    }
    cent[fi] = sumMag > 0 ? sumFMag / sumMag : 0
    let total = sumMag
    let acc = 0
    let rk = HALF_BINS - 1
    const threshold = 0.85 * total
    for (let k = 0; k < HALF_BINS; k++) {
      acc += mag[k]
      if (acc >= threshold) { rk = k; break }
    }
    roll[fi] = rk * binHz

    for (let m = 0; m < N_MELS; m++) {
      const band = bands[m]
      let s = 0
      const w = band.weights
      for (let j = 0; j < w.length; j++) s += w[j] * power[band.start + j]
      const lm = 10 * Math.log10(Math.max(s, 1e-10))
      logmelAll[fi * N_MELS + m] = lm
      if (lm > maxLog) maxLog = lm
    }
  }

  // top_db=80 截断
  const floorLog = maxLog - 80
  for (let i = 0; i < logmelAll.length; i++) if (logmelAll[i] < floorLog) logmelAll[i] = floorLog

  // MFCC：20 × nFrames（行主序 r*nFrames + fi）
  const mfcc = new Float64Array(N_MFCC * nFrames)
  for (let fi = 0; fi < nFrames; fi++) {
    const base = fi * N_MELS
    for (let r = 0; r < N_MFCC; r++) {
      let s = 0
      const db = r * N_MELS
      for (let m = 0; m < N_MELS; m++) s += logmelAll[base + m] * dct[db + m]
      mfcc[r * nFrames + fi] = s * dctFactor[r]
    }
  }

  // 一阶差分（savgol width=9, polyorder=1, deriv=1, mode='interp'）
  const delta = new Float64Array(N_MFCC * nFrames)
  const W = 4
  const norm = 60
  for (let r = 0; r < N_MFCC; r++) {
    const row = r * nFrames
    if (nFrames >= 2 * W + 1) {
      let head = 0
      for (let i = 0; i < 9; i++) head += (i - W) * mfcc[row + i]
      head /= norm
      let tail = 0
      for (let i = 0; i < 9; i++) tail += (i - W) * mfcc[row + nFrames - 9 + i]
      tail /= norm
      for (let c = 0; c < nFrames; c++) {
        if (c < W) { delta[row + c] = head; continue }
        if (c >= nFrames - W) { delta[row + c] = tail; continue }
        let num = 0
        for (let d = 1; d <= W; d++) num += d * (mfcc[row + c + d] - mfcc[row + c - d])
        delta[row + c] = num / norm
      }
    }
  }

  const out: number[] = []
  const col = new Float64Array(nFrames)
  const pushStats = (mat: Float64Array) => {
    for (let r = 0; r < N_MFCC; r++) {
      for (let c = 0; c < nFrames; c++) col[c] = mat[r * nFrames + c]
      out.push(mean(col))
    }
    for (let r = 0; r < N_MFCC; r++) {
      for (let c = 0; c < nFrames; c++) col[c] = mat[r * nFrames + c]
      out.push(stdPop(col))
    }
  }
  pushStats(mfcc)
  pushStats(delta)

  out.push(mean(cent), stdPop(cent), mean(roll), mean(zcr), stdPop(zcr), mean(rms), stdPop(rms))
  let maxRms = 0
  for (let i = 0; i < nFrames; i++) if (rms[i] > maxRms) maxRms = rms[i]
  out.push(maxRms)
  out.push(yp.length / CONTEXT_SR)
  out.push(...yinStats(y))

  if (out.length !== 95) throw new Error('context feature length ' + out.length)
  return out
}
