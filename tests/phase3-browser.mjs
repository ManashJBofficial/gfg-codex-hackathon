import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { chromium } from 'playwright'

const base = process.env.DASHBOARD_URL ?? 'http://127.0.0.1:8003'
const output = '../runtime/acceptance/phase3'
const browser = await chromium.launch({ channel: process.env.DASHBOARD_TEST_BROWSER ?? 'msedge',
  args: ['--disable-background-networking', '--no-first-run'] })
await mkdir(output, { recursive: true })
const page = await browser.newPage({ viewport: { width: 1360, height: 960 } })
try {
  await page.goto(base)
  const rows = await (await page.request.get(base + '/api/sources')).json()
  const source = rows.find(row => row.filename.startsWith('day7-'))
  assert.equal(source.coverage.indexed_us, source.duration)
  assert.equal(source.context_status, 'partial')
  await page.getByRole('button', { name: source.filename }).click()
  await page.getByRole('heading', { name: source.filename }).waitFor()
  const question = page.getByLabel('Question about the selected video')
  await question.fill('Summarize the full video.')
  const pending = page.waitForResponse(res => res.url().endsWith('/query'))
  await page.getByRole('button', { name: 'Investigate' }).click()
  const query = await (await pending).json()
  assert.equal(query.intent, 'summary')
  assert.equal(query.cache_mode, 'indexed_summary')
  await page.getByText('Indexed summary', { exact: true }).waitFor()
  const evidence = await (await page.request.get(base + '/api/sources/' + source.id + '/context')).json()
  const frame = evidence.observations.flatMap(row => row.body.evidence).find(item => item.kind === 'frame')
  const thumbnail = await page.request.get(base + frame.image_url)
  const original = await page.request.get(base + frame.image_url + '?original=true')
  assert.equal(thumbnail.status(), 200)
  assert.equal(original.status(), 200)
  assert.ok((await original.body()).length > (await thumbnail.body()).length)
  const ranged = await page.request.get(base + source.playback, { headers: { Range: 'bytes=0-127' } })
  assert.equal(ranged.status(), 206)
  assert.equal((await ranged.body()).length, 128)
  const video = page.locator('video')
  const playback = await video.evaluate(async element => {
    const result = () => ({ readyState: element.readyState,
      mediaError: element.error?.code ?? null, duration: Number.isFinite(element.duration) ? element.duration : null })
    if (element.readyState > 0 || element.error) return result()
    return new Promise(resolve => {
      element.addEventListener('error', () => resolve(result()), { once: true })
      element.addEventListener('loadedmetadata', () => resolve(result()), { once: true })
      setTimeout(() => resolve(result()), 7000)
    })
  })
  await page.screenshot({ path: output + '/browser-phase3.png', fullPage: true })
  await page.setViewportSize({ width: 390, height: 844 })
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth))
  const checked = { indexedSeconds: source.coverage.indexed_us / 1e6,
    contextSeconds: source.coverage.observed_us / 1e6, byteRange: ranged.status(), playback,
    exactFrameBytes: (await original.body()).length, thumbnailBytes: (await thumbnail.body()).length }
  await writeFile(output + '/browser-proof.json', JSON.stringify(checked, null, 2))
  console.log(JSON.stringify(checked))
} finally {
  await browser.close()
}
