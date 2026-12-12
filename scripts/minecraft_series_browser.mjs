import assert from 'node:assert/strict'
import { readFile, writeFile } from 'node:fs/promises'
import { chromium } from 'playwright'

const data = process.env.VIDEO_BROWSER_DATA ?? '../runtime/acceptance/minecraft-series'
const manifest = JSON.parse(await readFile(`${data}/workspace.json`, 'utf8'))
const base = 'http://127.0.0.1:8010'
const browser = await chromium.launch({
  channel: process.env.DASHBOARD_TEST_BROWSER ?? 'msedge',
  args: ['--disable-background-networking', '--disable-component-update', '--no-first-run'],
  timeout: 12000,
})
try {
  const page = await browser.newPage()
  page.setDefaultTimeout(14000)
  await page.route('**/*', route => new URL(route.request().url()).origin === base
    ? route.continue() : route.abort())
  page.on('pageerror', error => console.error('Page error:', error.message))
  await page.goto(base)
  const selector = page.locator('select').filter({ has: page.locator('option[value="' + manifest.project + '"]') })
  try { await selector.selectOption(manifest.project) } catch (error) {
    console.error((await page.locator('body').innerText()).slice(0, 500)); throw error
  }
  const player = page.locator('video')
  await page.locator(`video[src="/api/sources/${manifest.day7}/media"]`).waitFor()
  await page.getByLabel('Search scope').selectOption('project')
  await page.getByLabel('Advanced indexed search').check()
  await page.getByLabel('Question about the footage').fill(process.argv[2] ?? 'Find the grindstone interface.')
  await page.getByRole('button', { name: 'Search index' }).click()
  const button = page.getByRole('button', { name: /Play day8-part1/ }).first()
  await button.waitFor()
  await button.click()
  await page.locator(`video[src="/api/sources/${manifest.day8}/media"]`).waitFor()
  let seekReady = true
  try {
    await page.waitForFunction(() => {
      const video = document.querySelector('video')
      return video?.readyState >= 1 && video.currentTime > 0
    }, null, { timeout: 10000 })
  } catch {
    seekReady = false
  }
  const state = await player.evaluate(video => ({
    src: video.getAttribute('src'), readyState: video.readyState, seconds: video.currentTime,
    mediaError: video.error && { code: video.error.code, message: video.error.message }
  }))
  assert.equal(state.src, `/api/sources/${manifest.day8}/media`)
  const result = { route: 'real project scoped local indexed search', switched: true, seekReady, ...state }
  await writeFile(`${data}/browser-playback.json`, JSON.stringify(result, null, 2))
  console.log(JSON.stringify(result))
} finally {
  await browser.close()
}
