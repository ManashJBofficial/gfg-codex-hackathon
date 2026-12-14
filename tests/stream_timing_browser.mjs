import assert from 'node:assert/strict'
import { createRequire } from 'node:module'

const [base, streamPath] = process.argv.slice(2)
const origin = new URL(base)
assert.equal(origin.hostname, '127.0.0.1')
assert.equal(origin.protocol, 'http:')
assert.equal(process.env.ASKYOURFOOTAGE_STREAM_PROXY, '1')
const { chromium } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')
const browser = await chromium.launch({ channel: process.env.ASKYOURFOOTAGE_BROWSER_CHANNEL ?? 'msedge', timeout: 8000 })
try {
  const page = await browser.newPage()
  await page.goto(origin.origin, { waitUntil: 'domcontentloaded', timeout: 8000 })
  const events = await page.evaluate(async path => {
    const started = performance.now()
    const response = await fetch(path, {
      method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({ text: 'Measure gated stream', request_id: 'browser-stream-timing', cloud: false }),
      signal: AbortSignal.timeout(8500),
    })
    if (!response.ok || !response.body) throw new Error('SSE returned HTTP ' + response.status)
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer = ''
    const received = []
    try {
      for (;;) {
        const chunk = await reader.read()
        if (chunk.done) break
        buffer += chunk.value
        let boundary
        while ((boundary = buffer.indexOf('\n\n')) >= 0) {
          const payload = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)
          const name = /^event: (.+)$/m.exec(payload)?.[1]
          const phase = name === 'progress' ? JSON.parse(/^data: (.+)$/m.exec(payload)[1]).phase : undefined
          if (name) received.push({ event: name, phase, ms: Math.round(performance.now() - started) })
        }
      }
      return received
    } finally { await reader.cancel().catch(() => undefined) }
  }, streamPath)
  const progress = events.find(item => item.phase === 'retrieval')
  const heartbeat = events.find(item => item.event === 'heartbeat')
  const answer = events.find(item => item.event === 'answer_delta')
  const complete = events.find(item => item.event === 'complete')
  console.log(JSON.stringify({ progress, heartbeat, answer, complete }))
  assert.ok(progress && heartbeat && answer && complete, 'Expected progress and a completed answer')
  assert.ok(answer.ms - progress.ms >= 600, 'Progress and the verified answer arrived together')
  assert.ok(heartbeat.ms < answer.ms && answer.ms <= complete.ms)
} finally { await browser.close() }
