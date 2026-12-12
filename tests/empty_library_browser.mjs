import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const { chromium, request } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')
const base = (process.env.ASKYOURFOOTAGE_URL ?? 'http://127.0.0.1:8061').replace(/\/$/, '')
const fixture = process.env.ASKYOURFOOTAGE_IMPORT_FIXTURE
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const outDir = resolve(repoRoot, 'runtime/acceptance/frontend-readiness/browser')
await mkdir(outDir, { recursive: true })
const checks = []
const consoleErrors = []
const pageErrors = []
const failedRequests = []
const failed = []
const start = performance.now()

function record(name, condition, detail) {
  checks.push({ name, status: condition ? 'passed' : 'failed', detail })
  if (!condition) failed.push(name)
  console.log((condition ? 'PASS ' : 'FAIL ') + name)
}

const api = await request.newContext({ baseURL: base + '/api' })
const initialSources = await (await api.get(base + '/api/sources')).json()
record('empty library has zero sources', initialSources.length === 0, initialSources.length)
assert.ok(fixture && resolve(fixture), 'ASKYOURFOOTAGE_IMPORT_FIXTURE is required')
const browser = await chromium.launch({
  channel: process.env.ASKYOURFOOTAGE_TEST_BROWSER ?? 'msedge',
  headless: true,
  args: ['--disable-background-networking', '--disable-component-update', '--no-first-run'],
})
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
page.setDefaultTimeout(60_000)
page.on('console', message => { if (message.type() === 'error') consoleErrors.push(message.text()) })
page.on('pageerror', error => pageErrors.push(String(error)))
page.on('requestfailed', request => failedRequests.push({
  url: request.url(), error: request.failure()?.errorText,
}))
try {
  await page.goto(base + '/', { waitUntil: 'networkidle' })
  record('page title', (await page.title()) === 'AskYourFootage', await page.title())
  record('empty library heading', await page.getByRole('heading', { name: 'Video library' }).isVisible())
  record('empty-library guidance visible', await page.getByText('Register a video to begin', { exact: true }).isVisible())
  record('Library project available', await page.locator('.project-controls .project-row select').first().isVisible())
  record('no source list before import', await page.locator('nav[aria-label="Registered videos"]').count() === 0)
  await page.screenshot({ path: resolve(outDir, 'empty-library.png'), fullPage: true })

  await page.locator('.project-controls .project-row select').first().selectOption('library')
  await page.locator('#local-path').fill(resolve(fixture))
  await page.waitForFunction(() => {
    const button = [...document.querySelectorAll('button')].find(item => item.textContent?.includes('Register video'))
    return button && !button.disabled
  }, null, { timeout: 10000 })
  await page.getByRole('button', { name: 'Register video' }).click()
  let imported = []
  for (let index = 0; index < 180; index++) {
    imported = await (await api.get(base + '/api/sources')).json()
    if (imported.length) break
    await page.waitForTimeout(500)
  }
  record('UI registration created a source', imported.length === 1, imported.length)
  const source = imported[0]
  const route = '/api/sources/' + source.id
  let view
  for (let index = 0; index < 180; index++) {
    view = await (await api.get(base + route)).json()
    if (['complete', 'error', 'paused'].includes(view.status)) break
    await page.waitForTimeout(500)
  }
  record('UI-imported source completed', view?.status === 'complete', view?.status)
  record('UI-imported source has visual coverage', (view?.coverage?.anchors ?? 0) > 0, view?.coverage)
  await page.locator('nav[aria-label="Registered videos"]').waitFor()
  record('source appears in UI library', await page.locator('nav[aria-label="Registered videos"] button').count() === 1,
    await page.locator('nav[aria-label="Registered videos"] button').count())
  await page.locator('nav[aria-label="Registered videos"] button').first().click()
  await page.locator('video').waitFor()
  record('source player available', await page.locator('video').count() === 1)
  const range = await page.request.get(base + route + '/media', { headers: { Range: 'bytes=0-31' } })
  record('UI-imported media range', range.status() === 206 && (await range.body()).length === 32,
    { status: range.status(), bytes: (await range.body()).length })
  await page.screenshot({ path: resolve(outDir, 'imported-library.png'), fullPage: true })

  await page.reload({ waitUntil: 'networkidle' })
  await page.locator('nav[aria-label="Registered videos"]').waitFor()
  record('UI-imported source survives reload', await page.locator('nav[aria-label="Registered videos"] button').count() === 1)
  record('no failed static assets', !failedRequests.some(row => row.url.includes('/assets/') && row.error))
  record('no console errors', consoleErrors.length === 0, consoleErrors)
  record('no uncaught page errors', pageErrors.length === 0, pageErrors)
  const unexpected = failedRequests.filter(row => !(
    row.error === 'net::ERR_ABORTED' &&
    (row.url.includes('/media') || row.url.endsWith('/api/health'))
  ))
  record('no unexpected failed requests', unexpected.length === 0, unexpected)
  const report = {
    base, elapsed_ms: Math.round(performance.now() - start), source_id: source.id,
    source_status: view?.status, checks, failed,
    console_errors: consoleErrors, page_errors: pageErrors,
    failed_requests: failedRequests, screenshots: [
      resolve(outDir, 'empty-library.png'), resolve(outDir, 'imported-library.png'),
    ],
  }
  await writeFile(resolve(outDir, 'empty-library-report.json'), JSON.stringify(report, null, 2))
  console.log(JSON.stringify({ failed: report.failed, console_errors: consoleErrors,
    page_errors: pageErrors }, null, 2))
  process.exitCode = failed.length ? 1 : 0
} catch (error) {
  await page.screenshot({ path: resolve(outDir, 'empty-library-error.png'), fullPage: true }).catch(() => {})
  record('empty-library browser execution', false, String(error))
  await writeFile(resolve(outDir, 'empty-library-report.json'), JSON.stringify({
    checks, failed, console_errors: consoleErrors, page_errors: pageErrors,
    failed_requests: failedRequests, error: String(error),
  }, null, 2))
  console.error(error)
  process.exitCode = 1
} finally {
  await api.dispose()
  await browser.close()
}
