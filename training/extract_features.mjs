// 调用真实 analyzer.ts 的 extractModelFeatures() 提取 52 维特征
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { extractModelFeatures } from '../src/lib/analyzer.ts'

const dir = path.dirname(fileURLToPath(import.meta.url))
const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'manifest.json'), 'utf8'))

const rows = []
for (const m of manifest) {
  const buf = fs.readFileSync(path.join(dir, 'raw', m.raw))
  const samples = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4)
  const vector = extractModelFeatures(samples, m.sr)
  rows.push({ ...m, ok: !!vector, vector })
}

fs.writeFileSync(path.join(dir, 'features.json'), JSON.stringify(rows))
const ok = rows.filter(r => r.ok)
console.log('提取完成:', ok.length, '/', rows.length, '维度', ok[0]?.vector.length)
