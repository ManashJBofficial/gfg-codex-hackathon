import assert from 'node:assert/strict'
import { createRequire } from 'node:module'

const { chromium } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')
const [base, fixture, first, second, filePath] = process.argv.slice(2)
assert.equal(process.env.ASKYOURFOOTAGE_PROJECT_BROWSER, '1', 'Run with the isolated project test harness.')
assert.ok(base && fixture && first && second && filePath, 'The isolated harness must supply the fixture project and recordings.')
const origin = new URL(base)
assert.equal(origin.hostname, '127.0.0.1')
assert.equal(origin.protocol, 'http:')

async function json(path) {
  const response = await fetch(new URL(path, origin), { signal: AbortSignal.timeout(5000) })
  assert.ok(response.ok, 'Fixture API returned HTTP ' + response.status)
  return response.json()
}

const fixtureProject = await json('/api/projects/' + fixture)
assert.equal(fixtureProject.name, 'Studio')
const recording = fixtureProject.videos.find(video => video.id === first)
assert.ok(recording?.readiness.conversation.ready)
const secondRecording = fixtureProject.videos.find(video => video.id === second)
assert.equal(secondRecording?.path, filePath)

const browser = await chromium.launch({ channel: process.env.ASKYOURFOOTAGE_BROWSER_CHANNEL ?? 'msedge', timeout: 12000 })
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
  page.setDefaultTimeout(8000)
  const sidebar = page.getByRole('complementary', { name: 'Application sidebar' })
  const selector = sidebar.getByRole('combobox', { name: 'Current project' })
  const main = page.locator('main')
  async function switchProject(name) {
    await selector.click()
    await page.getByRole('option', { name: new RegExp('^' + name) }).click()
    await selector.getByText(name, { exact: true }).waitFor()
  }
  await page.goto(new URL('/#/chat/' + fixture, origin).href)
  await page.getByRole('heading', { name: 'A workspace for your footage' }).waitFor()
  assert.equal(await sidebar.count(), 0)
  assert.equal(await page.locator('.setup-rail li').count(), 4)
  if (process.env.ASKYOURFOOTAGE_SETUP_SCREENSHOT) {
    await page.screenshot({ path: process.env.ASKYOURFOOTAGE_SETUP_SCREENSHOT })
  }
  await page.getByRole('button', { name: 'Continue', exact: true }).click()
  await page.getByRole('heading', { name: 'Check this machine' }).waitFor()
  await page.reload()
  await page.getByRole('heading', { name: 'Check this machine' }).waitFor()
  await page.getByRole('button', { name: 'Skip setup and use local search' }).click()
  await main.getByRole('heading', { name: 'Ask about your footage' }).waitFor()
  await selector.click()
  await page.getByRole('option', { name: 'Create project' }).click()
  const create = page.getByRole('dialog', { name: 'Create project' })
  await create.getByLabel('Project name').fill('Browser selects')
  await create.getByLabel('Description (optional)').fill('Isolated acceptance')
  await create.getByRole('button', { name: 'Create project' }).click()
  await main.getByRole('heading', { name: 'Browser selects' }).waitFor()
  const project = new URL(page.url()).pathname.split('/')[2]

  await main.getByRole('button', { name: 'Add from Library' }).click()
  const library = page.getByRole('dialog', { name: 'Add from Library' })
  await library.getByText(recording.filename, { exact: true }).click()
  await library.getByRole('button', { name: 'Add selected recordings' }).click()
  await main.getByText(recording.filename, { exact: true }).waitFor()
  assert.deepEqual((await json('/api/projects/' + project)).videos.map(video => video.id), [first])
  await main.getByRole('button', { name: 'Edit project' }).click()
  const edit = page.getByRole('dialog', { name: 'Edit project' })
  await edit.getByLabel('Project name').fill('Browser renamed')
  await edit.getByRole('button', { name: 'Save changes' }).click()
  await main.getByRole('heading', { name: 'Browser renamed' }).waitFor()

  await main.getByRole('button', { name: 'Import into project' }).click()
  const importer = page.getByRole('dialog', { name: 'Add footage' })
  await importer.getByText('Enter paths manually', { exact: true }).click()
  await importer.getByLabel('Absolute file paths, one per line').fill(filePath)
  await importer.getByRole('button', { name: 'Import paths' }).click()
  await main.getByRole('heading', { name: 'Processing', exact: true }).waitFor()
  assert.deepEqual(new Set((await json('/api/projects/' + project)).videos.map(video => video.id)), new Set([first, second]))

  await sidebar.getByRole('link', { name: 'Discover', exact: true }).click()
  await main.getByRole('heading', { name: 'Discover', exact: true }).waitFor()
  const candidates = await json('/api/projects/' + project + '/discovery/workspace')
  assert.ok(candidates.items.every(item => [first, second].includes(item.video_id)))
  await sidebar.getByRole('link', { name: 'New chat', exact: true }).click()
  const chats = '/api/projects/' + project + '/conversations'
  assert.deepEqual(await json(chats), [], 'New Chat created an empty conversation.')
  const chatName = 'Find the studio monitor.'
  await page.route('**/projects/' + project + '/conversations/*', async route => {
    assert.equal(route.request().method(), 'PUT')
    assert.equal((await route.fetch()).status(), 201)
    await route.abort()
  }, { times: 1 })
  await main.getByRole('textbox', { name: 'Ask about your footage' }).fill(chatName)
  await main.getByRole('button', { name: 'Send question', exact: true }).click()
  await main.getByRole('button', { name: 'Retry starting chat' }).waitFor()
  await page.reload()
  await main.getByRole('button', { name: 'Retry starting chat' }).click()
  await main.locator('.answer-block').first().waitFor()
  const chatURL = page.url()
  const chatId = new URL(chatURL).pathname.split('/').at(-1)
  assert.match(new URL(chatURL).pathname, new RegExp('^/projects/' + project + '/c/[a-f0-9]{32}$'))
  assert.equal((await json(chats)).length, 1)
  assert.deepEqual(new Set((await json(chats + '/' + chatId)).video_ids), new Set([first, second]))
  await page.reload()
  await main.locator('.answer-block').first().waitFor()
  const jump = main.getByRole('button', { name: /^Jump to .* at / }).last()
  await jump.click()
  await page.locator('video[data-recording="' + first + '"]').waitFor()

  // Use a longer synthetic evidence list to exercise the scroll layout.
  const sessionPath = chats + '/' + chatId
  const session = await json(sessionPath)
  const answer = session.turns[0].assistant
  answer.citations = Array.from({ length: 8 }, (_, index) => ({
    id: 'layout-' + index, video_id: first, filename: recording.filename,
    label: String(index + 1), start: index * 500000, end: (index + 1) * 500000,
    text: 'Existing recording preview', playback_available: true,
    evidence: [{ id: 'fixture-transcript', kind: 'transcript' }],
  }))
  for (const [index, cite] of answer.citations.entries()) cite.text = 'Excerpt ' + String(index + 100)
  answer.citations.push({ ...answer.citations[0], label: '9', id: 'duplicate-track',
    evidence: [{ id: 'fixture-transcript-2', kind: 'transcript', track: 2 }] })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.setViewportSize({ width: 1280, height: 720 })
  await page.route(new URL(sessionPath, origin).href, route => route.fulfill({ json: session }), { times: 1 })
  await page.reload()
  await main.getByRole('button', { name: 'Show all 8' }).click()
  const fifth = main.locator('.evidence-card').nth(4)
  await page.waitForFunction(() => {
    const card = document.querySelectorAll('.evidence-card')[4]?.getBoundingClientRect()
    const pane = document.querySelector('.chat-scroll').getBoundingClientRect()
    return card && card.top >= pane.top && card.bottom <= pane.bottom
  })
  await fifth.locator('.frame-visible[src*="playback-thumbnail"]').waitFor()
  await fifth.getByRole('button', { name: /^Jump to .* at / }).click()
  await page.waitForFunction(source => {
    const video = document.querySelector('video[data-recording="' + source + '"]')
    return video && Math.abs(video.currentTime - 2) <= .1
  }, first)
  await main.getByRole('button', { name: 'Show fewer' }).click()
  assert.equal(await main.locator('.evidence-card').count(), 4)
  await main.getByText('2 supporting references', { exact: true }).click()
  await main.getByText('Audio track 2', { exact: true }).waitFor()
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.reload()
  await main.locator('.answer-block').first().waitFor()

  await page.route('**/conversations/' + chatId + '/messages/stream', route => route.fulfill({
    status: 503, json: { detail: 'Interrupted test request' },
  }), { times: 1 })
  await main.getByRole('textbox', { name: 'Ask about your footage' }).fill('What happened next?')
  await main.getByRole('button', { name: 'Send question', exact: true }).click()
  await main.getByRole('button', { name: 'Retry message' }).waitFor()
  await page.reload()
  await main.getByRole('button', { name: 'Retry message' }).click()
  await main.locator('.answer-block').nth(1).waitFor()
  assert.equal((await json(chats + '/' + chatId)).turns.length, 2)

  let requestSent
  let continueRequest
  const sent = new Promise(resolve => { requestSent = resolve })
  const proceed = new Promise(resolve => { continueRequest = resolve })
  await page.route('**/conversations/' + chatId + '/messages/stream', async route => {
    requestSent()
    await proceed
    await route.continue()
  }, { times: 1 })
  await main.getByRole('textbox', { name: 'Ask about your footage' }).fill('What happened before that?')
  await main.getByRole('button', { name: 'Send question', exact: true }).click()
  await sent
  await main.locator('.chat-activity').getByText('Connecting…', { exact: true }).waitFor()
  await main.getByText('What happened before that?', { exact: true }).waitFor()
  await switchProject('Studio')
  const settled = page.waitForResponse(response => response.url().endsWith('/' + chatId + '/messages/stream'))
  continueRequest()
  assert.equal((await settled).status(), 200)
  await page.goBack()
  await main.locator('.answer-block').nth(2).waitFor()
  assert.equal(page.url(), chatURL)
  await page.goForward()
  await main.getByRole('heading', { name: 'Ask about your footage', exact: true }).waitFor()
  await page.goto(chatURL)
  await main.locator('.answer-block').nth(1).waitFor()

  await switchProject('Studio')
  await main.getByRole('heading', { name: 'Ask about your footage' }).waitFor()
  assert.equal(await sidebar.getByRole('link', { name: chatName, exact: true }).count(), 0)
  await switchProject('Browser renamed')
  await sidebar.getByRole('link', { name: chatName, exact: true }).waitFor()
  await page.goto(origin.href)
  await selector.getByText('Browser renamed', { exact: true }).waitFor()
  await sidebar.getByRole('link', { name: chatName, exact: true }).click()
  await main.locator('.answer-block').first().waitFor()

  const recent = sidebar.getByRole('link', { name: chatName, exact: true })
  await recent.hover()
  await page.getByRole('tooltip').filter({ hasText: chatName }).waitFor()
  const actions = sidebar.locator('.chat-nav-row')
    .filter({ has: page.getByRole('link', { name: chatName, exact: true }) }).getByLabel('Conversation actions')
  await actions.click()
  await sidebar.getByRole('button', { name: 'Rename conversation' }).click()
  const longTitle = 'Studio monitor review and the other detailed moments discussed across both recordings'
  await page.getByLabel('Conversation title').fill(longTitle)
  await page.getByRole('button', { name: 'Save title' }).click()
  const renamed = sidebar.getByRole('link', { name: longTitle, exact: true })
  await renamed.waitFor()
  assert.equal(await renamed.locator('span').evaluate(label =>
    label.scrollWidth > label.clientWidth && getComputedStyle(label).textOverflow === 'ellipsis'), true)
  await main.getByRole('heading', { name: longTitle, exact: true }).waitFor()
  await sidebar.getByRole('button', { name: 'Search chats' }).click()
  await page.getByLabel('Search titles and questions').fill('What happened next?')
  await page.getByRole('dialog').getByRole('link', { name: longTitle }).click()
  await main.getByLabel('Conversation actions').click()
  await main.getByRole('button', { name: 'Delete conversation' }).click()
  await page.getByRole('dialog', { name: 'Delete conversation?' }).getByRole('button', { name: 'Delete conversation' }).click()
  await main.getByRole('heading', { name: 'Ask about your footage' }).waitFor()
  await page.goto(chatURL)
  await main.getByRole('heading', { name: 'Conversation not found' }).waitFor()
  assert.equal((await page.request.get(new URL('/api/unknown-chat-test', origin).href)).status(), 404)
  assert.equal((await page.request.get(new URL('/assets/missing-chat.js', origin).href)).status(), 404)

  const standalone = 'ec'.repeat(16)
  const standaloneApi = new URL('/api/projects/library/conversations/' + standalone, origin).href
  const librarySource = await page.request.post(new URL('/api/projects/library/videos', origin).href, {
    data: { video_id: first },
  })
  assert.equal(librarySource.status(), 201, await librarySource.text())
  const standaloneChat = await page.request.put(standaloneApi, {
    data: { name: 'Library conversation', scope: 'video', video_ids: [first] },
  })
  assert.equal(standaloneChat.status(), 201, await standaloneChat.text())
  await page.goto(new URL('/c/' + standalone, origin).href)
  await main.getByRole('heading', { name: 'Library conversation', exact: true }).waitFor()
  assert.equal((await page.request.delete(standaloneApi)).status(), 204)
  await switchProject('Browser renamed')

  await sidebar.getByRole('link', { name: 'Projects', exact: true }).click()
  await main.getByRole('button', { name: 'Remove ' + secondRecording.filename + ' from project' }).click()
  await page.getByRole('alertdialog').getByRole('button', { name: 'Remove from project' }).click()
  await main.getByRole('button', { name: 'Remove ' + secondRecording.filename + ' from project' }).waitFor({ state: 'hidden' })
  assert.ok((await json('/api/projects/' + fixture)).videos.some(video => video.id === second))
  assert.ok((await json('/api/library')).items.some(video => video.id === second))

  await main.getByRole('button', { name: 'Delete project' }).click()
  await page.getByRole('alertdialog').getByRole('button', { name: 'Delete project' }).click()
  await selector.getByText('Browser renamed', { exact: true }).waitFor({ state: 'hidden' })
  assert.ok(!(await json('/api/projects')).some(item => item.id === project))
  assert.ok((await json('/api/library')).items.some(video => video.id === first))
  await sidebar.getByRole('link', { name: 'Settings', exact: true }).click()
  await main.getByRole('button', { name: 'Reopen setup' }).click()
  await page.getByRole('heading', { name: 'A workspace for your footage' }).waitFor()
  await page.getByRole('button', { name: 'Skip setup and use local search' }).click()
  await main.getByRole('heading', { name: 'Ask about your footage' }).waitFor()
  console.log('PASS project creation, edit, import, shared membership, chat isolation, remembered selection and deletion')
} finally {
  await browser.close()
}
