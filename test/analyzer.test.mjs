import assert from 'node:assert/strict'
import { DEMO_ORDER, analyze, synth } from '../src/lib/analyzer.ts'

const expected = {
  greet: 'greeting',
  affection: 'affection',
  demand: 'demand',
  urgent: 'urgent',
  complain: 'complain',
  purr: 'content',
  hiss: 'alert',
}

let failures = 0
for (const kind of DEMO_ORDER) {
  const result = analyze(synth(kind), 16000)
  const intent = result.ok ? result.result.intent : 'FAILED:' + result.reason
  const ok = intent === expected[kind]
  if (!ok) failures++
  console.log(
    ok ? 'PASS' : 'FAIL',
    kind.padEnd(10),
    intent,
    result.ok ? result.result.match + '%' : '',
  )
}

assert.equal(failures, 0, failures + ' demo(s) failed')
console.log('\n失败数: 0')
