import modelData from '../model.json'
import { CONTEXT_FEATURES, extractContextFeatures } from './contextFeatures.ts'
import type { Interpretation, IntentKey } from './analyzer.ts'

/** 紧凑树节点：内部节点 [特征下标, 阈值, 左子树, 右子树]；叶节点 [-1, p0, p1, p2]。 */
type ForestNode = number[]

type Params =
  | { type: 'logreg'; mean: number[]; scale: number[]; coef: number[][]; intercept: number[] }
  | { type: 'svc_rbf'; mean: number[]; scale: number[]; gamma: number; supportVectors: number[][]; dualCoef: number[][]; intercept: number[] }
  | { type: 'trees'; nClasses: number; trees: TreeNode[] }
  | { type: 'forest'; nClasses: number; mean?: number[]; scale?: number[]; trees: ForestNode[] }

interface TreeNode {
  leaf?: number
  proba?: number[]
  feature?: number
  threshold?: number
  left?: TreeNode
  right?: TreeNode
}

interface ModelData {
  version: number
  features: string
  classes: string[]
  model: string
  accuracy: number
  balancedAccuracy: number
  macroF1: number
  nSamples: number
  nCats: number
  params: Params
}

const model = modelData as unknown as ModelData

export const MODEL_INFO = {
  name: model.model,
  classes: model.classes,
  accuracy: Math.round(model.accuracy * 100),
  balancedAccuracy: Math.round(model.balancedAccuracy * 100),
  samples: model.nSamples,
  cats: model.nCats,
}

const CONTEXT_LABELS: Record<string, string> = {
  brushing: '被抚摸 / 撒娇',
  feeding: '等食物 / 讨饭',
  isolation: '独处 / 不安',
}

export const TRAIN_LABELS = [
  { key: 'brushing', label: CONTEXT_LABELS.brushing, hint: '摸它、梳毛时叫' },
  { key: 'feeding', label: CONTEXT_LABELS.feeding, hint: '饭前、饿了时叫' },
  { key: 'isolation', label: CONTEXT_LABELS.isolation, hint: '独处、陌生环境叫' },
]

const CONTEXT_TO_INTENT: Record<string, IntentKey> = {
  brushing: 'affection',
  feeding: 'demand',
  isolation: 'complain',
}

function standardize(v: number[]): number[] {
  const p = model.params
  if (p.type === 'trees' || p.type === 'forest') return v
  return v.map((x, i) => (x - p.mean[i]) / (p.scale[i] || 1))
}

/** 个性化近邻的距离度量：按训练集均值/标准差缩放（森林模型自身用原始特征）。 */
function normalizeForDistance(v: number[]): number[] {
  const p = model.params
  if (p.type === 'forest' && p.mean && p.scale) {
    return v.map((x, i) => (x - p.mean![i]) / (p.scale![i] || 1))
  }
  return standardize(v)
}

function softmax(logits: number[]): number[] {
  const max = Math.max(...logits)
  const exps = logits.map(l => Math.exp(l - max))
  const sum = exps.reduce((a, b) => a + b, 0)
  return exps.map(e => e / sum)
}

/** 通用模型：输出 3 类情境概率。 */
export function predictContext(vector: number[]): number[] {
  const v = standardize(vector)
  const p = model.params
  if (p.type === 'forest') {
    const votes = new Array(p.nClasses).fill(0)
    for (const tree of p.trees) {
      let node: ForestNode = tree
      while (node[0] >= 0) {
        node = (v[node[0]] <= node[1] ? node[2] : node[3]) as unknown as ForestNode
      }
      for (let c = 0; c < p.nClasses; c++) votes[c] += node[c + 1] ?? 0
    }
    const sum = votes.reduce((a, b) => a + b, 0) || 1
    return votes.map(x => x / sum)
  }
  if (p.type === 'logreg') {
    const logits = p.coef.map((row, c) => row.reduce((s, w, i) => s + w * v[i], p.intercept[c]))
    return softmax(logits)
  }
  if (p.type === 'svc_rbf') {
    const scores = model.classes.map(() => 0)
    for (let c = 0; c < p.dualCoef.length; c++) {
      const sv = p.supportVectors[c]
      let dist = 0
      for (let i = 0; i < v.length; i++) dist += (v[i] - sv[i]) ** 2
      const k = Math.exp(-p.gamma * dist)
      for (let j = 0; j < p.dualCoef[c].length; j++) scores[j] += p.dualCoef[c][j] * k
    }
    const logits = scores.map((s, j) => s + (p.intercept[j] || 0))
    return softmax(logits)
  }
  const votes = new Array(p.nClasses).fill(0)
  for (const tree of p.trees) {
    let node = tree
    while (node.feature !== undefined && node.threshold !== undefined && node.left && node.right) {
      node = (vector[node.feature] ?? 0) <= node.threshold ? node.left : node.right
    }
    if (node.proba) for (let c = 0; c < p.nClasses; c++) votes[c] += node.proba[c]
  }
  const sum = votes.reduce((a, b) => a + b, 0) || 1
  return votes.map(x => x / sum)
}

/* ------------------------------------------------------- personalization */

const PERSONAL_KEY = 'meow.personal.v3'

export interface PersonalSample {
  vector: number[]
  label: string
  ts: number
}

export function loadPersonal(): PersonalSample[] {
  try {
    const raw = localStorage.getItem(PERSONAL_KEY)
    if (!raw) return []
    const arr = JSON.parse(raw)
    return Array.isArray(arr) ? arr.filter(s => s && Array.isArray(s.vector) && s.vector.length === CONTEXT_FEATURES.length && typeof s.label === 'string') : []
  } catch {
    return []
  }
}

function savePersonal(samples: PersonalSample[]): void {
  try { localStorage.setItem(PERSONAL_KEY, JSON.stringify(samples)) } catch { /* 容量不足时忽略 */ }
}

export function addPersonalSample(vector: number[], label: string): PersonalSample[] {
  const samples = loadPersonal()
  samples.push({ vector, label, ts: Date.now() })
  if (samples.length > 60) samples.splice(0, samples.length - 60)
  savePersonal(samples)
  return samples
}

export function clearPersonal(): void {
  try { localStorage.removeItem(PERSONAL_KEY) } catch { /* ignore */ }
}

/** 个性化近邻：基于用户标注的样本，返回 3 类情境概率；样本不足时返回 null。 */
export function predictPersonal(vector: number[], samples: PersonalSample[]): number[] | null {
  if (samples.length < 2) return null
  const v = normalizeForDistance(vector)
  const scores = model.classes.map(() => 0)
  let weights = 0
  for (const s of samples) {
    const sv = normalizeForDistance(s.vector)
    let dist = 0
    for (let i = 0; i < v.length; i++) dist += (v[i] - sv[i]) ** 2
    const w = 1 / (1 + dist / v.length)
    const idx = model.classes.indexOf(s.label)
    if (idx >= 0) { scores[idx] += w; weights += w }
  }
  if (weights <= 0) return null
  return scores.map(s => s / weights)
}

/** 融合通用模型、个性化近邻与规则解读。 */
export function fuseInterpretation(
  base: Interpretation,
  vector: number[],
  personal: PersonalSample[],
): { result: Interpretation; modelProbs: number[] | null; personalProbs: number[] | null } {
  const modelProbs = predictContext(vector)
  const personalProbs = predictPersonal(vector, personal)

  // 通用模型跨猫准确率有限，且合成/陌生声偏移大；只在用户有足量个性化
  // 样本（>=3 条）时，才允许模型结论覆盖规则结果。否则仅展示情境倾向。
  if (!personalProbs) return { result: base, modelProbs, personalProbs: null }

  const probs = modelProbs.map((p, i) => p * 0.25 + personalProbs[i] * 0.75)
  const topIdx = probs.indexOf(Math.max(...probs))
  const confidence = probs[topIdx]
  if (confidence < 0.5) return { result: base, modelProbs, personalProbs }

  const mappedIntent = CONTEXT_TO_INTENT[model.classes[topIdx]] ?? base.intent
  const blended: Interpretation = {
    ...base,
    intent: mappedIntent,
    label: intentLabel(mappedIntent),
    match: Math.round(Math.min(99, base.match * 0.6 + confidence * 100 * 0.4)),
  }
  return { result: blended, modelProbs, personalProbs }
}

const LABELS: Record<string, string> = {
  greeting: '打招呼', affection: '撒娇', demand: '提需求', complain: '抱怨',
  urgent: '催促', content: '很满足', alert: '警告', unclear: '没听太懂',
}
function intentLabel(k: IntentKey): string { return LABELS[k] ?? k }

/** 录音后提取模型向量（失败返回 null）。 */
export function modelVector(samples: Float32Array, sr: number): number[] | null {
  return extractContextFeatures(samples, sr)
}

export function describeProbs(probs: number[] | null): string {
  if (!probs) return ''
  return model.classes
    .map((c, i) => `${CONTEXT_LABELS[c]} ${Math.round(probs[i] * 100)}%`)
    .filter((_, i) => probs[i] >= 0.1)
    .join(' · ')
}
