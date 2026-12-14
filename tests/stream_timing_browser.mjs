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

  const [, project, conversation] = /^\/api\/projects\/([^/]+)\/conversations\/([^/]+)\/messages\/stream$/.exec(streamPath)
  const chat = new URL('/projects/' + project + '/c/' + conversation, origin).href
  await page.goto(chat, { waitUntil: 'domcontentloaded', timeout: 8000 })
  await page.getByRole('button', { name: 'Continue', exact: true }).click({ timeout: 6000 })
  await page.getByRole('button', { name: 'Skip setup and use local search' }).click({ timeout: 6000 })
  await page.getByRole('heading', { name: 'Ask about your footage' }).waitFor({ timeout: 6000 })
  await page.goto(chat, { waitUntil: 'domcontentloaded', timeout: 8000 })
  const input = page.getByRole('textbox', { name: 'Ask about your footage' })
  const send = page.getByRole('button', { name: 'Send question' })
  await input.fill('Fail the stream', { timeout: 6000 })
  assert.equal(page.url(), chat, 'The recovery check must start in the saved conversation')
  await send.click({ timeout: 6000 })
  await page.getByRole('button', { name: 'Retry message' }).waitFor({ timeout: 6000 })
  const nextQuestion = 'Find the crate behind the counter.'
  const replacementRequest = page.waitForRequest(request =>
    new URL(request.url()).pathname === streamPath && request.method() === 'POST'
      && request.postDataJSON().text === nextQuestion, { timeout: 7000 })
  await input.fill(nextQuestion)
  await send.click({ timeout: 6000 })
  const requestId = (await replacementRequest).postDataJSON().request_id
  await page.waitForFunction(id => !localStorage.getItem('studio-conversation-request:' + id), conversation,
    { timeout: 7000 })
  await page.getByText(nextQuestion, { exact: true }).waitFor({ timeout: 6000 })
  assert.equal(page.url(), chat, 'Starting a new question after a failure should preserve the conversation URL')
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 8000 })
  await page.getByText(nextQuestion, { exact: true }).waitFor({ timeout: 6000 })
  await page.getByRole('button', { name: 'Dismiss pending message' }).waitFor({ state: 'hidden', timeout: 6000 })
  const historyUrl = new URL(streamPath.replace(/\/messages\/stream$/, ''), origin).href
  const historyResponse = await page.request.get(historyUrl)
  assert.ok(historyResponse.ok())
  const history = await historyResponse.json()
  assert.equal(history.pending_request, null)
  const saved = history.turns.at(-1)
  assert.equal(saved?.request_id, requestId, 'The replacement question must commit a turn')
  assert.equal(saved.user.text, nextQuestion)
  assert.ok(saved.assistant.citations.length > 0)
  console.log('Browser chat continued in the same conversation after a failed request and reload.')
} finally { await browser.close() }
