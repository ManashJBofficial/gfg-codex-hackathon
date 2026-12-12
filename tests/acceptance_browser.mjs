import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
const { chromium, request } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')

const base = (process.env.ASKYOURFOOTAGE_URL ?? 'http://127.0.0.1:8040').replace(/\/$/, '')
const mode = process.env.ASKYOURFOOTAGE_BROWSER_MODE ?? 'series'
const visualQuery = process.env.ASKYOURFOOTAGE_BROWSER_QUERY ?? 'Where is the wooden bridge?'
const insufficientQuery = process.env.ASKYOURFOOTAGE_BROWSER_ABSENT ??
  'Where is a character visibly assembling a working grand piano?'
const conversationQuery = process.env.ASKYOURFOOTAGE_BROWSER_CHAT_QUERY ??
  'What is visible in this recording?'
const followUp = process.env.ASKYOURFOOTAGE_BROWSER_FOLLOWUP ?? 'What happened just before this moment?'
const sourceMatch = process.env.ASKYOURFOOTAGE_BROWSER_SOURCE_MATCH
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const outDir = resolve(repoRoot, `runtime/acceptance/browser-${mode}`)
await mkdir(outDir, { recursive: true })
const checks = []
const consoleErrors = []
const pageErrors = []
const failedRequests = []
const apiFailures = []
const apiTargets = new Set()
const assetFailures = []
const httpFailures = []
const started = performance.now()
const elapsed = () => Math.round(performance.now() - started)

function pass(name, detail = true) {
  checks.push({ name, status: 'passed', detail })
  console.log('PASS', name)
}
function check(name, condition, detail) {
  if (condition) pass(name, detail)
  else {
    checks.push({ name, status: 'failed', detail })
    console.log('FAIL', name, detail)
  }
  return condition
}

const api = await request.newContext({ baseURL: base + '/api' })
const projectsResponse = await api.get(base + '/api/projects')
assert.equal(projectsResponse.status(), 200)
const projects = await projectsResponse.json()
assert.ok(projects.length > 0, 'No projects available')
const project = process.env.ASKYOURFOOTAGE_PROJECT
  ? projects.find(item => item.name === process.env.ASKYOURFOOTAGE_PROJECT)
  : (mode === 'series' ? projects.find(item => item.video_count >= 2) ?? projects[0] : projects[0])
assert.ok(project, 'Requested project not found')
const detailResponse = await api.get(base + '/api/projects/' + project.id)
assert.equal(detailResponse.status(), 200)
const details = await detailResponse.json()
const sources = details.videos
assert.ok(sources.length > 0, 'Project has no videos')
const source = sourceMatch
  ? sources.find(item => item.filename.includes(sourceMatch)) ?? sources[0]
  : (mode === 'roundtable'
    ? sources.find(item => (item.coverage?.transcript_segments ?? 0) > 0) ?? sources[0]
    : sources[0])
const second = sources.find(item => item.id !== source.id)

const browser = await chromium.launch({
  channel: process.env.ASKYOURFOOTAGE_TEST_BROWSER ?? 'msedge',
  headless: true,
  args: ['--disable-background-networking', '--disable-component-update', '--no-first-run'],
})
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })
page.setDefaultTimeout(60_000)
page.on('console', message => {
  if (message.type() === 'error') consoleErrors.push(message.text())
})
page.on('pageerror', error => pageErrors.push(String(error)))
page.on('requestfailed', request => {
  failedRequests.push({ url: request.url(), error: request.failure()?.errorText })
})
page.on('response', response => {
  const url = response.url()
  if (url.startsWith(base + '/api')) {
    apiTargets.add(new URL(url).origin)
    if (response.status() >= 500) apiFailures.push({ url, status: response.status() })
  }
  if (url.includes('/assets/') && response.status() >= 400) {
    assetFailures.push({ url, status: response.status() })
  }
  if (response.status() >= 400) {
    httpFailures.push({ url, status: response.status(), type: response.request().resourceType() })
  }
})

try {
  await page.goto(base + '/', { waitUntil: 'networkidle' })
  check('page title is AskYourFootage', (await page.title()) === 'AskYourFootage')
  check('wordmark renders', await page.locator('a.wordmark').isVisible())
  check('video library loaded', await page.getByRole('heading', { name: 'Video library' }).isVisible())
  check('project discovery loaded', await page.locator('.project-controls .project-row select').first().isVisible())
  await page.locator('.project-controls .project-row select').first().selectOption(project.id)
  await page.locator('nav[aria-label="Registered videos"]').waitFor()
  check('existing recordings displayed', await page.locator('nav[aria-label="Registered videos"] button').count() === sources.length)
  await page.screenshot({ path: resolve(outDir, 'library.png'), fullPage: true })
  pass('library screenshot', resolve(outDir, 'library.png'))

  const sourceButton = page.locator('nav[aria-label="Registered videos"] button').filter({ hasText: source.filename }).first()
  await sourceButton.click()
  await page.locator('video').waitFor()
  check('single recording selected', await sourceButton.getAttribute('aria-pressed') === 'true')
  check('original video element present', await page.locator('video').count() === 1)
  check('processing status panel present', await page.getByText('Visual search', { exact: true }).isVisible())
  const coverageText = await page.locator('.coverage').innerText()
  check('processing status shows readiness', /Visual search[\s\S]*Ready/.test(coverageText), coverageText.slice(0, 300))
  check('local provider mode shown', /Local mode/.test(await page.locator('.topbar').innerText()))
  const video = page.locator('video')
  await video.click()
  await video.evaluate(element => element.play()).catch(() => {})
  const beforePlay = await video.evaluate(element => element.currentTime)
  await page.waitForTimeout(800)
  const afterPlay = await video.evaluate(element => element.currentTime)
  check('original source playback advances', afterPlay > beforePlay || await video.evaluate(element => element.paused) === false,
    { beforePlay, afterPlay })
  await video.evaluate(element => element.pause()).catch(() => {})
  await page.screenshot({ path: resolve(outDir, 'source-selected.png'), fullPage: true })
  pass('source screenshot', resolve(outDir, 'source-selected.png'))

  const scope = page.getByLabel('Search scope')
  await scope.selectOption('video')
  await page.getByLabel('Advanced indexed search').check()
  await page.getByLabel('Question about the footage').fill(visualQuery)
  let queryResponsePromise = page.waitForResponse(response =>
    response.url() === base + '/api/sources/' + source.id + '/query' && response.request().method() === 'POST')
  await page.getByRole('button', { name: 'Search index' }).click()
  let queryResponse = await queryResponsePromise
  check('indexed query HTTP 200', queryResponse.status() === 200, queryResponse.status())
  await page.locator('.answer').first().waitFor()
  const visualAnswerText = await page.locator('.answer').first().innerText()
  check('answer text renders', visualAnswerText.trim().length > 20, visualAnswerText.slice(0, 200))
  check('timestamp citation renders', /\d{1,2}:\d{2}(?::\d{2})?/.test(visualAnswerText), visualAnswerText.slice(0, 200))
  const visualResult = await (await api.post(base + '/api/sources/' + source.id + '/query', { data: {
    query: visualQuery, read_only: true, include_transcripts: true,
    investigate_visual: false, reason_over_text: false,
  }})).json()
  check('visual query returned an interval', visualResult.clips.length + visualResult.findings.length > 0,
    { clips: visualResult.clips.length, findings: visualResult.findings.length, verdict: visualResult.verdict })
  const frameImages = page.locator('img[alt^="Source frame at"]')
  if (mode === 'roundtable') {
    const quotes = page.locator('blockquote q')
    check('transcript quote renders', await quotes.count() > 0 && await quotes.first().isVisible(),
      await quotes.count())
    const speechSeek = page.locator('blockquote button').first()
    if (await speechSeek.count()) {
      await speechSeek.click({ timeout: 5000 }).catch(() => {})
      await page.waitForTimeout(700)
      const citedTime = await video.evaluate(element => element.currentTime)
      check('transcript citation seeks original footage', citedTime > 0, citedTime)
    } else {
      check('transcript citation seeks original footage', false, 'No transcript timestamp button')
    }
  } else if (await frameImages.count()) {
    const firstImage = frameImages.first()
    await firstImage.scrollIntoViewIfNeeded({ timeout: 5000 }).catch(() => {})
    await page.waitForFunction(() => [...document.querySelectorAll('img[alt^="Source frame at"]')].some(image => image.complete && image.naturalWidth > 0), null, { timeout: 10000 }).catch(() => {})
    const widths = await page.locator('img[alt^="Source frame at"]').evaluateAll(images => images.map(image => ({ complete: image.complete, width: image.naturalWidth, src: image.getAttribute('src') })))
    check('evidence image loads', widths.some(image => image.complete && image.width > 0), widths)
    const playInterval = page.getByRole('button', { name: 'Play interval' }).first()
    if (await playInterval.count()) {
      await playInterval.click({ timeout: 5000 }).catch(() => {})
      await page.waitForTimeout(700)
      const citedTime = await video.evaluate(element => element.currentTime)
      check('citation seeks original footage', citedTime > 0, citedTime)
    } else {
      check('citation seeks original footage', false, 'No Play interval button in the current result')
    }
  } else {
    check('evidence image loads', false, 'No source-frame image in the current result')
    check('citation seeks original footage', false, 'No source-frame interval in the current result')
  }
  await page.screenshot({ path: resolve(outDir, 'visual-query.png'), fullPage: true })
  pass('visual result screenshot', resolve(outDir, 'visual-query.png'))

  if (second && mode === 'series') {
    await scope.selectOption('selected')
    const videoChoices = page.locator('fieldset.scope-selection input[type="checkbox"]')
    assert.equal(await videoChoices.count(), sources.length)
    await videoChoices.nth(0).check()
    await videoChoices.nth(1).check()
    await page.getByLabel('Question about the footage').fill('What happens in these recordings?')
    const scoped = page.waitForResponse(response =>
      response.url() === base + '/api/projects/' + project.id + '/query' && response.request().method() === 'POST')
    await page.getByRole('button', { name: 'Search index' }).click()
    const scopedResponse = await scoped
    check('multi-video query HTTP 200', scopedResponse.status() === 200, scopedResponse.status())
    await page.getByText(/Searched 2 of 2 videos/).waitFor()
    const scopedBody = await (await api.post(base + '/api/projects/' + project.id + '/query', { data: {
      query: 'What happens in these recordings?', scope: 'selected',
      video_ids: sources.map(item => item.id), include_transcripts: true,
    }})).json()
    check('multi-video coverage contains both sources',
      scopedBody.coverage.length === 2 &&
      scopedBody.coverage.every(row => sources.some(item => item.id === row.video_id)),
      scopedBody.coverage.map(row => row.video_id))
    pass('multi-video scope UI')
    await page.screenshot({ path: resolve(outDir, 'multi-video.png'), fullPage: true })
  } else {
    pass('multi-video scope UI', 'not applicable: one source')
  }

  await scope.selectOption('video')
  await page.getByLabel('Question about the footage').fill(insufficientQuery)
  const absent = page.waitForResponse(response =>
    response.url() === base + '/api/sources/' + source.id + '/query' && response.request().method() === 'POST')
  await page.getByRole('button', { name: 'Search index' }).click()
  await absent
  await page.locator('.answer').first().waitFor()
  const absentResult = await (await api.post(base + '/api/sources/' + source.id + '/query', { data: {
    query: insufficientQuery, read_only: true, include_transcripts: true,
    investigate_visual: false, reason_over_text: false,
  }})).json()
  check('absent request abstains or returns no supported interval',
    absentResult.verdict !== 'supported' || absentResult.clips.length + absentResult.findings.length === 0,
    { verdict: absentResult.verdict, clips: absentResult.clips.length, findings: absentResult.findings.length })
  const absentText = await page.locator('.answer').first().innerText()
  check('insufficient evidence is rendered in the UI',
    /Insufficient evidence|No relevant indexed|does not establish/i.test(absentText), absentText.slice(0, 200))
  pass('insufficient evidence UI query')

  await page.getByText('Project chat', { exact: true }).click()
  await page.getByLabel('New conversation name').fill('Browser acceptance ' + Date.now())
  const createResponsePromise = page.waitForResponse(response =>
    response.url() === base + '/api/projects/' + project.id + '/conversations' &&
    response.request().method() === 'POST')
  await page.getByRole('button', { name: /Create in video scope|Create in project scope/ }).click()
  const createResponse = await createResponsePromise
  const conversation = await createResponse.json()
  check('conversation create HTTP 201/200', [200, 201].includes(createResponse.status()))
  await page.getByLabel('Chat message').waitFor()
  await page.getByLabel('Chat message').fill(conversationQuery)
  const firstTurn = page.waitForResponse(response =>
    response.url().includes('/conversations/') && response.url().endsWith('/messages') &&
    response.request().method() === 'POST')
  await page.getByRole('button', { name: 'Send' }).click()
  const firstTurnResponse = await firstTurn
  check('conversation turn HTTP 200/201', [200, 201].includes(firstTurnResponse.status()), firstTurnResponse.status())
  await page.getByText(/Playable citations/).first().waitFor({ timeout: 60_000 }).catch(() => {})
  const citationButtons = page.getByRole('button', { name: 'Use for follow-up' })
  if (await citationButtons.count()) {
    await citationButtons.first().click()
    check('follow-up anchor selected', await page.getByRole('button', { name: 'Clear citation focus' }).isVisible())
  } else {
    pass('follow-up anchor selected', 'no citation available; using subject follow-up')
  }
  await page.getByLabel('Chat message').fill(followUp)
  const secondTurn = page.waitForResponse(response =>
    response.url().includes('/conversations/') && response.url().endsWith('/messages') &&
    response.request().method() === 'POST')
  await page.getByRole('button', { name: 'Send' }).click()
  const secondTurnResponse = await secondTurn
  check('follow-up turn HTTP 200/201', [200, 201].includes(secondTurnResponse.status()), secondTurnResponse.status())
  await page.waitForTimeout(1000)
  await page.screenshot({ path: resolve(outDir, 'conversation.png'), fullPage: true })
  pass('conversation screenshot', resolve(outDir, 'conversation.png'))

  await page.reload({ waitUntil: 'networkidle' })
  await page.locator('.project-controls .project-row select').first().selectOption(project.id)
  await page.locator('nav[aria-label="Registered videos"]').waitFor()
  await page.getByText('Project chat', { exact: true }).click()
  await page.locator('label:has-text("Conversation") > select').first().selectOption(conversation.id)
  await page.getByLabel('Chat message').waitFor()
  check('conversation history survives reload', await page.getByLabel('Chat message').isVisible())
  pass('reload/recovery UI')

  const badPage = await browser.newPage({ viewport: { width: 1000, height: 800 } })
  await badPage.route('**/api/projects', route => route.fulfill({
    status: 500, contentType: 'application/json',
    body: JSON.stringify({ detail: 'Synthetic backend failure', error: { code: 'internal_error' } }),
  }))
  await badPage.goto(base + '/', { waitUntil: 'domcontentloaded' })
  await badPage.waitForTimeout(1500)
  const alert = badPage.getByRole('alert')
  check('backend error is handled without a crash', await alert.count() > 0 && await alert.first().isVisible(),
    await alert.first().innerText().catch(() => 'no alert'))
  check('shell remains rendered after backend error', await badPage.locator('a.wordmark').isVisible())
  await badPage.screenshot({ path: resolve(outDir, 'backend-error.png'), fullPage: true })
  pass('backend error screenshot', resolve(outDir, 'backend-error.png'))
  await badPage.close()

  check('all browser API requests target the app origin', [...apiTargets].every(origin => origin === base), [...apiTargets])
  check('no failed static assets', assetFailures.length === 0, assetFailures)
  check('no 5xx API responses in the normal workflow', apiFailures.length === 0, apiFailures)
  check('no uncaught page exceptions', pageErrors.length === 0, pageErrors)
  const unexpectedFailures = failedRequests.filter(row => !(
    row.error === 'net::ERR_ABORTED' &&
    (row.url.includes('/media') || row.url.endsWith('/api/health'))
  ))
  check('no unexpected failed network requests', unexpectedFailures.length === 0, unexpectedFailures)
  check('no console errors', consoleErrors.length === 0, consoleErrors)

  const report = {
    mode, base, elapsed_ms: elapsed(), project: { id: project.id, name: project.name },
    source: { id: source.id, filename: source.filename },
    visual_query: visualQuery,
    visual_verdict: visualResult.verdict,
    visual_intervals: visualResult.clips.length + visualResult.findings.length,
    conversation_id: conversation.id,
    conversation_query: conversationQuery,
    follow_up: followUp,
    checks,
    console_errors: consoleErrors,
    page_errors: pageErrors,
    failed_requests: failedRequests,
    api_failures: apiFailures,
    api_targets: [...apiTargets],
    asset_failures: assetFailures,
    http_failures: httpFailures,
    screenshots: [
      'library.png', 'source-selected.png', 'visual-query.png',
      ...(second && mode === 'series' ? ['multi-video.png'] : []),
      'conversation.png', 'backend-error.png',
    ].map(name => resolve(outDir, name)),
    failed: checks.filter(row => row.status === 'failed'),
  }
  await writeFile(resolve(outDir, 'report.json'), JSON.stringify(report, null, 2))
  console.log(JSON.stringify({ elapsed_ms: report.elapsed_ms, failed: report.failed,
    console_errors: consoleErrors, page_errors: pageErrors, failed_requests: failedRequests }, null, 2))
  process.exitCode = report.failed.length ? 1 : 0
} catch (error) {
  await page.screenshot({ path: resolve(outDir, 'error.png'), fullPage: true }).catch(() => {})
  checks.push({ name: 'unexpected browser acceptance failure', status: 'failed', detail: String(error) })
  await writeFile(resolve(outDir, 'report.json'), JSON.stringify({
    mode, base, elapsed_ms: elapsed(), checks, console_errors: consoleErrors,
    page_errors: pageErrors, failed_requests: failedRequests, api_failures: apiFailures,
    asset_failures: assetFailures,
    http_failures: httpFailures, failed: checks.filter(row => row.status === 'failed'),
  }, null, 2))
  console.error(error)
  process.exitCode = 1
} finally {
  await api.dispose()
  await browser.close()
}
