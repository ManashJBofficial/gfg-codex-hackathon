import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtemp, readFile, rmdir, unlink } from 'node:fs/promises'
import { extname, join, resolve } from 'node:path'
import { chromium } from 'playwright'

const build = resolve(process.argv[2] ?? '../runtime/acceptance/projects-web')
const fixture = await mkdtemp(resolve('../runtime/acceptance/project-player-'))
const base = 'http://127.0.0.1:48186'
const project = {
  id: 'library', name: 'Studio series', description: '', auto_ingest: true, automatic_reasoning: false,
  status: 'ready', video_count: 2, visual_complete: 2, semantic_complete: 0,
}
const sources = ['red', 'blue'].map((id, index) => ({
  id, filename: id + '.mp4', path: join(fixture, id + '.mp4'), fingerprint: id,
  visual_version: 'fixture', duration: 3e6, status: 'complete', audio_status: 'silent', context_status: 'pending',
  context_ready: false, search_ready: true, original_available: true, playback: '/api/sources/' + id + '/media',
  position: index + 1, recorded_on: null, ingestion: { state: 'local_only' },
  coverage: { indexed_us: 3e6, anchors: 3, changes: 0, observed_us: 0, observation_count: 0, planned_observations: 1,
    transcript_segments: 0 },
  sampling: { note: '' }, summary: null,
}))
let browser
try {
  for (const source of sources) {
    execFileSync('ffmpeg', ['-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
      'color=' + source.id + ':size=160x90:rate=10:d=3', '-c:v', 'libx264', '-threads', '1',
      '-movflags', '+faststart', '-an', source.path], { timeout: 10000 })
  }
  browser = await chromium.launch({
    channel: process.env.DASHBOARD_TEST_BROWSER ?? 'msedge',
    args: ['--disable-background-networking', '--disable-component-update', '--no-first-run'],
    timeout: 12000,
  })
  const page = await browser.newPage()
  page.setDefaultTimeout(10000)
  let scopedRequest
  let chat = null
  let turns = []
  const coverage = sources.map(source => ({
    video_id: source.id, filename: source.filename, duration_us: source.duration, indexed_us: source.duration,
    observed_us: 0, transcript_segments: 0, playback: source.playback, playback_available: true, state: 'searched',
  }))
  await page.route(base + '/**', async route => {
    const pathname = new URL(route.request().url()).pathname
    const reply = json => route.fulfill({ json })
    if (pathname === '/api/projects') return reply([project])
    if (pathname === '/api/projects/library') return reply({ ...project, videos: sources })
    if (pathname === '/api/projects/library/conversations') {
      if (route.request().method() === 'POST') {
        chat = { id: 'fixture-chat', ...route.request().postDataJSON() }
        return reply(chat)
      }
      return reply(chat ? [chat] : [])
    }
    if (pathname === '/api/projects/library/conversations/fixture-chat') {
      return reply({ ...chat, turns, next_before: null })
    }
    if (pathname === '/api/projects/library/conversations/fixture-chat/messages') {
      const message = route.request().postDataJSON()
      const turn = {
        turn: 1, user: { text: message.text }, assistant: {
          answer: 'The red square appears around one second.', stale: false,
          citations: [{ id: 'red-window', video_id: 'red', filename: 'red.mp4', start: 1e6, end: 2e6,
            text: 'A red square appears.', playback_available: true }],
        },
      }
      turns = [turn]
      return reply(turn)
    }
    if (pathname === '/api/projects/library/discovery') return reply({
      suggested_questions: [{ question: 'Where does the blue square appear?', answer: 'A blue square appears.',
        citations: [{ id: 'blue-window', video_id: 'blue', start: 1e6, end: 2e6 }] }],
    })
    if (pathname === '/api/projects/library/ask') {
      const question = route.request().postDataJSON()
      return reply({ query: question.query, mode: 'local', notice: '', uncertainty: '',
        answer: 'The closing scene shows the red square.',
        ranges: [{ video_id: 'red', start: 1e6, end: 3e6 }],
        findings: [{ id: 'red-ending', video_id: 'red', start: 1e6, end: 2e6,
          answer: 'An indexed red square.' }],
      })
    }
    if (pathname === '/api/projects/library/query') {
      scopedRequest = route.request().postDataJSON()
      return reply({
        project_id: 'library', query: scopedRequest.query, searched_videos: 2, coverage,
        elapsed_seconds: .02, incomplete: false, truncated: false, suggestions: [],
        findings: [{
          id: 'blue-window', kind: 'ai_observation', video_id: 'blue', coverage: coverage[1],
          start: 1e6, end: 2e6, answer: 'A blue square appears.',
          evidence: [{ id: 'blue-frame', kind: 'frame', time: 1e6 }],
        }],
      })
    }
    const video = sources.find(source => source.playback === pathname)
    if (video) return route.fulfill({ path: video.path, contentType: 'video/mp4' })
    if (pathname.endsWith('/audio')) return reply({
      tracks: [], suggested_tracks: [], results: [], checkpoints: [], status: 'silent', transcript_segments: 0,
    })
    if (pathname.endsWith('/multimodal')) return reply(null)
    if (pathname.startsWith('/api/')) return reply({})
    const file = join(build, pathname === '/' ? 'index.html' : pathname)
    const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' }
    return route.fulfill({ body: await readFile(file), contentType: mime[extname(file)] })
  })
  await page.goto(base)
  await page.locator('video[src="/api/sources/red/media"]').waitFor()
  await page.getByLabel('Question about the footage').fill('Tell me about the ending.')
  await page.getByRole('button', { name: 'Ask', exact: true }).click()
  await page.getByText('The closing scene shows the red square.', { exact: true }).waitFor()
  await page.getByText('red.mp4 · searched 0:01.0–0:03.0', { exact: true }).waitFor()
  console.log('The primary Ask control rendered a conversational answer and its searched time range.')
  await page.getByLabel('Search scope').selectOption('project')
  await page.getByLabel('Question about the footage').fill('Where does the blue square appear?')
  await page.getByLabel('Advanced indexed search').check()
  await page.getByRole('button', { name: 'Search index' }).click()
  const play = page.getByRole('button', { name: 'Play blue.mp4' })
  await play.waitFor()
  assert.equal(scopedRequest.scope, 'project')
  await play.click()
  await page.waitForFunction(() => {
    const player = document.querySelector('video')
    return player?.getAttribute('src') === '/api/sources/blue/media' &&
      player.readyState >= 1 && player.currentTime >= .98
  })
  console.log('Project scope submitted and the cross-video citation opened blue.mp4 at 1 second.')
  await page.getByText('Project chat', { exact: true }).click()
  await page.getByLabel('New conversation name').fill('Fixture conversation')
  await page.getByRole('button', { name: 'Create in project scope' }).click()
  await page.getByLabel('Chat message').fill('Where does the red square appear?')
  await page.getByRole('button', { name: 'Send', exact: true }).click()
  await page.getByRole('button', { name: /red\.mp4 · 0:01/ }).click()
  await page.waitForFunction(() => {
    const player = document.querySelector('video')
    return player?.getAttribute('src') === '/api/sources/red/media' && player.currentTime >= .98
  })
  await page.getByText('Project discovery', { exact: true }).click()
  await page.getByRole('button', { name: 'Play cited interval at 0:01.0' }).waitFor()
  console.log('Project chat rendered a saved turn, its citation opened red.mp4, and discovery rendered an answer-first question.')
} finally {
  await browser?.close()
  for (const source of sources) await unlink(source.path).catch(() => {})
  await rmdir(fixture)
}
