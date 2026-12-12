import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { chromium } from 'playwright'

const base = process.env.DASHBOARD_URL ?? 'http://127.0.0.1:8000'
const browser = await chromium.launch({ channel: process.env.DASHBOARD_TEST_BROWSER ?? 'msedge',
  args: ['--disable-background-networking', '--no-first-run'] })
const page = await browser.newPage({ viewport: { width: 1400, height: 980 } })
const artifacts = '../runtime/acceptance/phase2'
await mkdir(artifacts, { recursive: true })
try {
  await page.goto(base)
  await page.getByRole('navigation', { name: 'Registered videos' }).getByRole('button', { name: 'eval-silent.mp4' }).click()
  const prompt = page.getByLabel('Question about the selected video')
  await prompt.fill('When does the player open the inventory?')
  const investigation = page.waitForResponse(res => res.url().endsWith('/query'), { timeout: 150_000 })
  await page.getByRole('button', { name: 'Investigate' }).click()
  const response = await investigation
  assert.equal(response.status(), 200)
  const result = await response.json()
  assert.equal(result.verdict, 'supported')
  assert.ok(result.clips[0].evidence.some(image => image.phase === 'before'))
  assert.ok(result.clips[0].evidence.some(image => image.phase === 'after'))
  await page.getByText('Model and query timings', { exact: true }).click()
  await page.getByText(/768px/).waitFor()
  const clip = page.locator('.answer .result-clip').first()
  await clip.getByText('Verification packet', { exact: true }).click()
  await clip.getByText('after', { exact: true }).first().waitFor()
  const firstImage = clip.locator('img').first()
  await firstImage.scrollIntoViewIfNeeded()
  await firstImage.evaluate(img => img.decode())
  const frameHttp = await page.request.get(base + result.clips[0].evidence[0].image_url)
  assert.equal(frameHttp.status(), 200)
  await clip.getByRole('button', { name: /^Play / }).click()
  const { start, end } = result.clips[0]
  await page.waitForFunction(minimum => {
    const video = document.querySelector('video')
    return video?.readyState >= 2 && video.currentTime >= minimum
  }, start / 1e6)
  await page.waitForFunction(maximum => {
    const video = document.querySelector('video')
    return video?.paused && video.currentTime >= maximum - 0.05
  }, end / 1e6, { timeout: 35_000 })
  const stoppedAt = await page.locator('video').evaluate(video => video.currentTime)
  assert.ok(stoppedAt <= end / 1e6 + .7)
  await page.screenshot({ path: artifacts + '/browser-phase2.png', fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  console.log(JSON.stringify({ verdict: result.verdict, answer: result.answer, cached: result.cached,
    cacheMode: result.cache_mode, model: result.model_config, start, end, stoppedAt }))
} finally {
  await browser.close()
}
