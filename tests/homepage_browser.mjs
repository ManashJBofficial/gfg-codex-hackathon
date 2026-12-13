import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const { chromium } = createRequire(new URL('../frontend/package.json', import.meta.url))('playwright')
const base = new URL(process.env.ASKYOURFOOTAGE_URL ?? 'http://127.0.0.1:4280')
assert.equal(base.protocol, 'http:')
assert.equal(base.hostname, '127.0.0.1')
const projects = await fetch(new URL('/api/projects', base), { signal: AbortSignal.timeout(5000) }).then(reply => reply.json())
const project = projects.find(item => item.visual_complete > 0)
assert.ok(project, 'Open a workspace with an already indexed recording.')
const path = new URL('/#/chat/' + encodeURIComponent(project.id), base).href
const output = new URL('../runtime/acceptance/homepage-review/', import.meta.url)
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ channel: process.env.ASKYOURFOOTAGE_BROWSER_CHANNEL ?? 'msedge', timeout: 15000 })
try {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' })
  page.setDefaultTimeout(9000)
  const screenshot = name => page.screenshot({ path: fileURLToPath(new URL(name + '.png', output)), animations: 'disabled' })
  await page.goto(path)
  const composer = page.locator('.new-composer .studio-composer')
  const input = composer.getByRole('textbox', { name: 'Ask about your footage' })
  const send = composer.getByRole('button', { name: 'Send question' })
  await input.waitFor()
  const empty = await composer.boundingBox()
  const heading = await page.getByRole('heading', { name: 'Ask about your footage' })
    .evaluate(node => Number.parseFloat(getComputedStyle(node).fontSize))
  assert.ok(heading >= 32 && heading <= 40, 'Desktop heading outside 32–40px')
  assert.ok(empty.height >= 110 && empty.height <= 140, 'Desktop empty composer outside 110–140px')
  assert.ok(await send.isDisabled())
  const [add, scope, reasoning, arrow] = await Promise.all([
    composer.getByRole('button', { name: 'Add footage' }).boundingBox(),
    composer.getByRole('button', { name: /^Choose recordings/ }).boundingBox(),
    composer.locator('.composer-mode').boundingBox(),
    send.boundingBox(),
  ])
  const centers = [add, scope, reasoning, arrow].map(box => box.y + box.height / 2)
  assert.ok(Math.max(...centers) - Math.min(...centers) < 2, 'Toolbar controls are on different rows')
  await screenshot('expanded')

  await input.fill('First line\nSecond line\nThird line\nFourth line\nFifth line')
  assert.ok((await composer.boundingBox()).height > empty.height + 15, 'Composer did not grow with multiline input')
  await page.getByRole('button', { name: 'Find key moments', exact: true }).click()
  assert.match(await input.inputValue(), /distinct turning points/)
  await input.clear()
  await composer.getByRole('button', { name: 'Add footage' }).click()
  await page.getByRole('dialog', { name: 'Add footage' }).getByRole('button', { name: 'Close dialog' }).click()

  await composer.getByRole('button', { name: /^Choose recordings/ }).click()
  const chooser = page.getByRole('dialog', { name: 'Choose recordings' })
  await chooser.getByRole('button', { name: 'Select recordings', exact: true }).click()
  await chooser.locator('.source-picker-item:not(.unavailable-source)').first().getByRole('checkbox').click()
  await chooser.getByRole('button', { name: 'Done', exact: true }).click()
  await composer.locator('.composer-source .source-thumbnail').waitFor()

  await page.getByRole('button', { name: 'Open video explorer' }).click()
  const player = page.getByRole('region', { name: 'Video explorer' }).locator('video[data-recording]')
  await player.waitFor()
  await page.waitForFunction(() => document.querySelector('video[data-recording]')?.readyState >= 2)
  await player.evaluate(video => { video.currentTime = Math.min(15, video.duration / 2) })
  await page.waitForFunction(() => {
    const video = document.querySelector('video[data-recording]')
    return video && !video.seeking && video.currentTime > 0 && video.readyState >= 2
  })
  await screenshot('explorer')
  await page.getByRole('region', { name: 'Video explorer' }).getByRole('button', { name: 'Hide video explorer' }).click()

  await page.getByRole('button', { name: 'Collapse sidebar' }).click()
  const sidebar = page.getByRole('complementary', { name: 'Application sidebar' })
  const library = sidebar.getByRole('link', { name: 'Library', exact: true })
  await library.hover()
  await page.locator('.studio-tooltip').filter({ hasText: 'Library' }).waitFor()
  await screenshot('collapsed-tooltip')
  await input.hover()
  await page.locator('.studio-tooltip').waitFor({ state: 'hidden' })
  await screenshot('collapsed')
  await sidebar.getByRole('combobox', { name: 'Current project' }).click()
  await page.getByRole('option', { name: 'Create project', exact: true }).waitFor()
  await page.keyboard.press('Escape')

  await page.setViewportSize({ width: 390, height: 844 })
  await input.click()
  const [narrowMode, narrowSend] = await Promise.all([
    composer.locator('.composer-mode').boundingBox(), send.boundingBox(),
  ])
  assert.ok(narrowMode.x + narrowMode.width <= narrowSend.x, 'Narrow reasoning control overlaps Send')
  await screenshot('narrow')
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)
  assert.equal(overflow, false, 'Narrow homepage has horizontal page overflow')
  console.log('PASS: ' + heading + 'px heading, ' + Math.round(empty.height) +
    'px empty composer, single toolbar, natural growth, source picker, explorer and compact sidebar')
} finally {
  await browser.close()
}
