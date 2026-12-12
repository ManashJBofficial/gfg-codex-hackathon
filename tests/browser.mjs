import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { chromium } from 'playwright'

const base = process.env.DASHBOARD_URL ?? 'http://127.0.0.1:5173'
const fixture = resolve(process.argv[2] ?? '../runtime/acceptance/eval-silent.mp4')
const question = 'Where is the campfire next to the wooden house?'
const start = performance.now()
const seconds = () => (performance.now() - start) / 1000
const browser = await chromium.launch({
  channel: process.env.DASHBOARD_TEST_BROWSER ?? 'msedge',
  args: ['--disable-background-networking', '--disable-component-update', '--no-first-run'],
})
const page = await browser.newPage({ viewport: { width: 1370, height: 940 } })
await mkdir('../runtime/acceptance', { recursive: true })
try {
  await page.goto(base)
  await page.getByLabel('Absolute local video path').fill(fixture)
  const registration = page.waitForResponse(response => response.url().endsWith('/api/sources') &&
    response.request().method() === 'POST')
  await page.getByRole('button', { name: 'Register video' }).click()
  const registeredResponse = await registration
  assert.equal(registeredResponse.status(), 202, await registeredResponse.text())
  const registered = await registeredResponse.json()
  const registrationSeconds = seconds()
  const route = '/api/sources/' + registered.id
  let coverage
  let searchReadySeconds
  for (let i = 0; i < 150; i++) {
    coverage = await (await page.request.get(base + route)).json()
    if (coverage.search_ready && searchReadySeconds === undefined) searchReadySeconds = seconds()
    assert.notEqual(coverage.status, 'error', coverage.visual_error)
    assert.notEqual(coverage.context_status, 'error', coverage.context_error)
    if (coverage.context_ready) break
    await new Promise(resolve => setTimeout(resolve, 400))
  }
  const contextReadySeconds = seconds()
  assert.equal(coverage.context_ready, true)
  assert.equal(coverage.audio_status, 'silent')
  assert.ok(coverage.summary.body.summary.length > 0)
  await page.getByText(coverage.summary.body.summary, { exact: true }).waitFor()
  await page.getByLabel('Question about the selected video').fill(question)
  const finished = page.waitForResponse(response => response.url().endsWith('/query'), { timeout: 150_000 })
  await page.getByRole('button', { name: 'Investigate' }).click()
  const response = await finished
  assert.equal(response.status(), 200, await response.text())
  const result = await response.json()
  assert.equal(result.verdict, 'supported')
  assert.ok(result.clips.length > 0)
  const first = result.clips[0]
  const frame = first.evidence.find(item => item.kind === 'frame')
  assert.ok(frame)
  const image = page.getByRole('img', { name: /^Source frame at/ }).first()
  await image.scrollIntoViewIfNeeded()
  await image.evaluate(element => element.decode())
  assert.ok(await image.evaluate(element => element.naturalWidth > 0))
  const range = await page.request.get(base + coverage.playback, { headers: { Range: 'bytes=0-127' } })
  assert.equal(range.status(), 206)
  assert.equal((await range.body()).length, 128)
  await page.getByRole('button', { name: /^Play / }).first().click()
  const video = page.locator('video')
  await page.waitForFunction(min => {
    const player = document.querySelector('video')
    return player?.readyState >= 2 && player.currentTime >= min
  }, first.start / 1e6)
  const playingAt = await video.evaluate(element => element.currentTime)
  assert.ok(playingAt <= first.end / 1e6 + 0.6)
  await page.waitForFunction(max => {
    const player = document.querySelector('video')
    return player?.paused && player.currentTime >= max - 0.05
  }, first.end / 1e6, { timeout: 30_000 })
  const stoppedAt = await video.evaluate(element => element.currentTime)
  assert.ok(stoppedAt <= first.end / 1e6 + 0.7)
  const report = { registrationSeconds, searchReadySeconds, contextReadySeconds, coverage, result, playingAt, stoppedAt }
  await writeFile('../runtime/acceptance/browser-smoke.json', JSON.stringify(report, null, 2))
  await page.screenshot({ path: '../runtime/acceptance/browser-smoke.png', fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  console.log(JSON.stringify({ registrationSeconds, searchReadySeconds, contextReadySeconds,
    query: result.elapsed_seconds, candidateRetrieval: result.retrieval_seconds,
    start: first.start, end: first.end, playingAt, stoppedAt, cached: result.cached }))
} catch (error) {
  await page.screenshot({ path: '../runtime/acceptance/browser-error.png', fullPage: true }).catch(() => {})
  throw error
} finally {
  await browser.close()
}
