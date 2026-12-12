import { useEffect, useState } from 'react'
import { api, errorMessage, timestamp } from './api'

type ClipRef = { id: string; start: number; end: number; track?: number; text?: string }
type Claim = { text: string; references: ClipRef[] }
type AudioState = {
  tracks: { index: number; codec_name?: string; channels?: number; tags?: { title?: string; handler_name?: string } }[]
  suggested_tracks: number[]
  status: string
  error?: string
  duration: number
  transcript_segments: number
  checkpoints: { track: number; start: number; end: number; status: string }[]
  job?: { phase: string; error?: string; selected_tracks?: number[] | null; progress?: { completed: number; total: number; device?: string } }
  results: (ClipRef & { answer?: string })[]
}
type Context = {
  complete: boolean
  total?: number
  pending?: number
  failures?: {start: number; end: number; error: string}[]
  overview?: string
  uncertainty?: string
  questions?: { question: string; answer: string; references: ClipRef[] }[]
  episodes: { start: number; end: number; title: string; activity: Claim; discussion: Claim;
              objectives: Claim[]; events: Claim[]; outcomes: Claim[]; uncertainty: string }[]
}

export function AudioIntelligence({ id, play, ask }: {
  id: string; play: (start: number, end: number) => void; ask: (query: string) => void
}) {
  const [state, setState] = useState<AudioState | null>(null)
  const [context, setContext] = useState<Context | null>(null)
  const [selected, setSelected] = useState<number[] | null>(null)
  const [query, setQuery] = useState('')
  const [submitted, setSubmitted] = useState('')
  const [offset, setOffset] = useState(0)
  const [notice, setNotice] = useState('')
  const path = '/sources/' + id
  useEffect(() => {
    let active = true
    async function refresh() {
      try {
        const audio = await api<AudioState>(path + '/audio?q=' + encodeURIComponent(submitted) + '&offset=' + offset)
        if (active) setState(audio)
        if (!audio.job || audio.job.phase !== 'transcribing') {
          const saved = await api<Context | null>(path + '/multimodal')
          if (active) setContext(saved)
        }
      } catch (error) { if (active) setNotice(errorMessage(error)) }
    }
    void refresh()
    const timer = window.setInterval(refresh, 5000)
    return () => { active = false; window.clearInterval(timer) }
  }, [path, submitted, offset])

  async function action(route: string, body?: unknown, method = 'POST') {
    try {
      await api(path + route, body, method)
      setNotice('Request accepted.')
    } catch (error) { setNotice(errorMessage(error)) }
  }

  if (!state) return null
  const chosen = selected ?? state.job?.selected_tracks ?? state.suggested_tracks
  const busy = state.job?.phase === 'transcribing' || state.job?.phase === 'multimodal'
  return <details className="execution-detail">
    <summary>Audio and multimodal context · {context?.complete ? 'Multimodal overview ready' : 'Multimodal overview pending'}</summary>
    <p>{state.status} · {state.transcript_segments} speech segments
      {state.job?.phase === 'multimodal' && ' · building multimodal context'}</p>
    {state.job?.progress && <p>{state.job.progress.completed}/{state.job.progress.total} audio windows processed this run
      {state.job.progress.device ? ' · ' + state.job.progress.device.toUpperCase() : ''}</p>}
    {state.tracks.length ? <>
      <fieldset disabled={busy}><legend>Audio tracks for local transcription</legend>
        {state.tracks.map(track => {
          const covered = state.checkpoints.filter(row => row.track === track.index)
            .reduce((total, row) => total + row.end - row.start, 0)
          return <label key={track.index} style={{ display: 'block' }}>
            <input type="checkbox" checked={chosen.includes(track.index)} onChange={event =>
              setSelected(event.target.checked ? [...chosen, track.index] : chosen.filter(n => n !== track.index))} />
            {' '}Track {track.index} · {track.tags?.title || track.tags?.handler_name || track.codec_name}
            {' · '}{track.channels ?? '?'} channels · {timestamp(covered)} / {timestamp(state.duration)}
          </label>
        })}
      </fieldset>
      <button type="button" disabled={busy || !chosen.length}
        onClick={() => void action('/audio', { tracks: chosen })}>Transcribe selected tracks</button>
      <form onSubmit={event => { event.preventDefault(); setOffset(0); setSubmitted(query.trim()) }}>
        <input aria-label="Search local transcript" value={query} onChange={event => setQuery(event.target.value)} />
        <button type="submit">Search transcript</button>
      </form>
      {state.results.map(item => <p key={item.id}>
        <button type="button" onClick={() => play(item.start, item.end)}>{timestamp(item.start)}</button>
        {' '}Track {item.track} · {item.text || item.answer}
      </p>)}
      {!submitted && <>
        <button type="button" disabled={!offset} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous excerpts</button>
        <button type="button" disabled={offset + 50 >= state.transcript_segments}
          onClick={() => setOffset(offset + 50)}>Next excerpts</button>
      </>}
    </> : <p>No audio tracks.</p>}
    {(state.job?.error || state.error || notice) && <p role="status">{state.job?.error || state.error || notice}</p>}
    {context && <>
      <h3>Multimodal overview</h3>
      {context.total !== undefined && <p role="status">
        {context.episodes.length}/{context.total} episodes saved · {context.pending ?? 0} pending ·{' '}
        {context.failures?.length ?? 0} failed
      </p>}
      {!!context.failures?.length && <details><summary>Failed intervals</summary>
        {context.failures.map(failure => <p key={failure.start}>
          {timestamp(failure.start)}–{timestamp(failure.end)} · {failure.error}
        </p>)}
      </details>}
      <p>{context.overview || 'Episode checkpoints saved. Overview pending.'}</p>
      {context.uncertainty && <p>{context.uncertainty}</p>}
      {context.episodes.map(episode => <details key={episode.start}>
        <summary>{timestamp(episode.start)}–{timestamp(episode.end)} · {episode.title}</summary>
        <button type="button" onClick={() => play(episode.start, episode.end)}>Play episode</button>
        {[( ['Visible activity', episode.activity] as const), (['Discussion', episode.discussion] as const),
          ...episode.objectives.map(value => ['Stated goal', value] as const),
          ...episode.events.map(value => ['Visible event', value] as const),
          ...episode.outcomes.map(value => ['Visible outcome', value] as const),
        ].map(([label, value], index) => value.text && <p key={index}>
          <strong>{label}</strong>{' '}{value.text}{' '}
          {value.references.map(ref => <button type="button" key={ref.id} onClick={() => play(ref.start, ref.end)}>
            {timestamp(ref.start)}</button>)}
        </p>)}
        {episode.uncertainty && <p>{episode.uncertainty}</p>}
      </details>)}
      {context.questions?.filter(item => item.answer && item.references.length).map(item => <details key={item.question}><summary>{item.question}</summary>
        <button type="button" onClick={() => ask(item.question)}>Open saved answer</button>
        <p>{item.answer}</p>
        {item.references.map(ref => <button type="button" key={ref.id} onClick={() => play(ref.start, ref.end)}>
          {timestamp(ref.start)}–{timestamp(ref.end)}</button>)}
      </details>)}
    </>}
  </details>
}
