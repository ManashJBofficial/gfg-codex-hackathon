import assert from 'node:assert/strict'
import { createRequire } from 'node:module'

const { chromium } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')
const base = new URL(process.env.ASKYOURFOOTAGE_URL ?? 'http://127.0.0.1:4280')
assert.equal(base.hostname, '127.0.0.1')
assert.equal(base.protocol, 'http:')

async function json(path) {
  const reply = await fetch(new URL(path, base), { signal: AbortSignal.timeout(5000) })
  assert.ok(reply.ok, 'Workspace API returned HTTP ' + reply.status)
  return reply.json()
}

let target
for (const { id } of await json('/api/projects')) {
  const { videos } = await json('/api/projects/' + encodeURIComponent(id))
  const ready = videos.find(video => video.readiness.conversation.ready)
  if (ready) {
    target = { project: id, source: ready.id }
    break
  }
}
assert.ok(target, 'The test requires an already indexed recording.')
const project = encodeURIComponent(target.project)
const source = encodeURIComponent(target.source)
const browser = await chromium.launch({ channel: process.env.ASKYOURFOOTAGE_BROWSER_CHANNEL ?? 'msedge', timeout: 15000 })
try {
  const page = await browser.newPage()
  page.setDefaultTimeout(12000)
  let targetRequests = 0
  page.on('request', request => {
    const url = new URL(request.url())
    if (url.pathname === '/api/sources/' + source + '/processing' ||
        url.pathname === '/api/processing' && url.searchParams.getAll('source_id').includes(target.source)) targetRequests++
  })
  const processing = '/#/processing/' + project + '/' + source
  await page.goto(new URL(processing, base).href)
  const card = page.locator('.focused-job')
  await card.locator('.job-status', { hasText: 'Ready to chat' }).waitFor()
  await card.getByText('Search preparation', { exact: true }).waitFor()
  assert.equal(await card.getByRole('status').count(), 0, 'Completed recording still has a skeleton.')
  const idleCount = targetRequests
  assert.ok(idleCount > 0, 'The browser did not request processing status through Vite.')

  await page.goto(new URL('/#/library/' + project, base).href)
  await page.getByRole('heading', { name: 'Library', exact: true }).waitFor()
  await page.goto(new URL(processing, base).href)
  await card.getByText('Search preparation', { exact: true }).waitFor()
  await new Promise(resolve => setTimeout(resolve, 13_000))
  assert.equal(targetRequests, idleCount, 'A completed recording was requested again during navigation or idle polling.')
  console.log('PASS live indexed recording, navigation and idle polling')

  const batch = '**/api/processing?*'
  await page.route(batch, route => route.fulfill({ status: 503, json: { detail: 'Synthetic status outage' } }))
  await page.reload()
  const retry = card.getByRole('button', { name: 'Retry status' })
  await retry.waitFor()
  assert.equal(await card.getByRole('status').count(), 0, 'Status error left a skeleton in place.')
  await card.getByText(/Synthetic status outage/).waitFor()
  await page.unroute(batch)
  await retry.click()
  await card.getByText('Search preparation', { exact: true }).waitFor()
  await retry.waitFor({ state: 'hidden' })
  console.log('PASS explicit status failure, no loading skeleton, retry recovery')
} finally {
  await browser.close()
}
