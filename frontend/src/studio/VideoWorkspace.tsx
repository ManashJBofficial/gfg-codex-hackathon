import { useEffect, useRef, useState } from 'react'
import * as Tabs from '@radix-ui/react-tabs'
import { api, errorMessage } from '../api'
import type { Observation } from '../api'
import { clock, framePath, mediaPath, recordingName, sourcePath, useResource } from './data'
import type { PlaybackInterval, Recording, Seek } from './data'
import { Empty, Icon, Problem, SearchField, Skeleton, SkeletonCards, SkeletonRows } from './ui'
import { previewMode, previewPlaylistPath } from './preview'
import { processingCaption, useProcessing } from './processingState'

type Segment = { id: string; track: number; start: number; end: number; text: string }
type Transcript = { items: Segment[]; next_offset: number | null; status: string }
type Chapter = { id: string; title: string; start: number; end: number; description: string }
type Marker = { start: number; end: number; title: string; kind: 'chapter' | 'evidence' | 'cut' }

function TranscriptPane({ id, at, seek, context }: {
  id: string; at: number; seek: (start: number) => void; context?: { start: number; end: number }
}) {
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [extra, setExtra] = useState<Transcript>()
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const params = new URLSearchParams({ q: query, limit: '60' })
  if (context) {
    params.set('start_us', String(context.start))
    params.set('end_us', String(context.end))
  }
  const route = sourcePath(id) + '/transcript?' + params
  const page = useResource<Transcript>(route)
  const active = useRef<HTMLButtonElement>(null)
  const items = [...(page.data?.items ?? []), ...(extra?.items ?? [])]
  const offset = extra ? extra.next_offset : page.data?.next_offset
  const current = items.find(item => item.start <= at && at < item.end)?.id
  useEffect(() => {
    const button = active.current
    const list = button?.parentElement
    if (!button || !list) return
    const row = button.getBoundingClientRect()
    const box = list.getBoundingClientRect()
    if (row.top < box.top || row.bottom > box.bottom) list.scrollTop += row.top - box.top - 6
  }, [current])

  async function more(next: number) {
    setPending(true)
    setError('')
    try {
      const result = await api<Transcript>(route + '&offset=' + next)
      setExtra(previous => ({ ...result, items: [...(previous?.items ?? []), ...result.items] }))
    } catch (error) { setError(errorMessage(error)) }
    finally { setPending(false) }
  }
  return <div className="transcript-pane">
    <form className="row" onSubmit={event => {
      event.preventDefault()
      if (pending) return
      setExtra(undefined); setError(''); setQuery(search.trim())
    }}>
      <SearchField value={search} onChange={event => setSearch(event.target.value)} maxLength={200}
        placeholder="Search transcript" aria-label="Search transcript" />
      <button className="studio-button" disabled={pending} aria-label="Find in transcript"><Icon name="search" size={15} /></button>
    </form>
    <Problem message={error || page.error} />
    <div className="transcript-list">
      {page.loading && <SkeletonRows label="Loading transcript" />}
      {items.map(line => <button type="button" className={current === line.id ? 'transcript-line current' : 'transcript-line'}
        ref={current === line.id ? active : undefined} key={line.id}
        onClick={() => seek(line.start)} title={'Audio track ' + line.track}>
        <time>{clock(line.start)}</time><span>{line.text}</span></button>)}
      {page.data && !items.length && <p className="studio-muted">
        {query ? 'No matching transcript lines.' : context ? 'No indexed speech in this interval.' : 'No transcript is indexed for this recording.'}</p>}
    </div>
    {typeof offset === 'number' && <button type="button" className="studio-button"
      disabled={pending} onClick={() => void more(offset)}>{pending ? 'Loading…' : 'Load more transcript'}</button>}
  </div>
}

function Timeline({ recording, at, markers, seek }: {
  recording: Recording; at: number; markers: Marker[]; seek: (start: number) => void
}) {
  const duration = recording.duration
  const position = (time: number) => Math.min(100, Math.max(0, time / Math.max(1, duration) * 100))
  return <div className="timeline-row">
    <div className="row spread timeline-title"><span><Icon name="film" size={15} />{recordingName(recording)}</span>
      <time>{clock(at)} / {clock(duration)}</time></div>
    <div className="timeline-track">
      <input type="range" min={0} max={Math.max(1, duration)} step={1} value={Math.min(at, duration)}
        disabled={recording.original_available === false || duration <= 0}
        aria-label={'Seek in ' + recordingName(recording)}
        aria-valuetext={clock(at)} onChange={event => seek(Number(event.currentTarget.value))}
        onKeyDown={event => {
          const directions: Partial<Record<string, number>> = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }
          const direction = directions[event.key]
          if (direction === undefined) return
          event.preventDefault()
          seek(Math.max(0, Math.min(duration, at + direction * 5_000_000)))
        }} />
      <div className="timeline-markers">
        {markers.map((marker, index) => <button type="button" key={marker.kind + marker.start + ':' + index}
          className={'timeline-marker ' + marker.kind} style={{
            left: position(marker.start) + '%',
            width: Math.max(0.6, position(marker.end) - position(marker.start)) + '%',
          }}
          title={clock(marker.start) + ' ' + marker.title}
          aria-label={recordingName(recording) + ' at ' + clock(marker.start) + ', ' + marker.title}
          disabled={recording.original_available === false} onClick={() => seek(marker.start)} />)}
      </div>
    </div>
    <div className="timeline-ticks" aria-hidden="true">
      {[0, .25, .5, .75, 1].map(tick => <span key={tick}>{clock(tick * duration)}</span>)}
    </div>
  </div>
}

export function VideoWorkspaceLoading() {
  return <aside className="video-workspace" aria-label="Recording workspace" aria-busy="true">
    <div className="source-switch"><Skeleton className="skeleton-source" /></div>
    <div className="player-panel"><Skeleton className="skeleton-player" /></div>
    <div className="recording-timelines"><SkeletonRows label="Loading recording workspace" rows={2} /></div>
  </aside>
}

export function VideoWorkspace({ sources, request, evidence = [], full = false, preview, visible = true }: {
  sources: Recording[]; request?: Seek; evidence?: PlaybackInterval[]; full?: boolean; visible?: boolean;
  preview?: { start: number; end: number }
}) {
  const [selected, setSelected] = useState<Seek | undefined>(request)
  const [positions, setPositions] = useState<Record<string, number>>({})
  const [tab, setTab] = useState<'transcript' | 'chapters' | 'frames'>('transcript')
  const [mediaError, setMediaError] = useState<string>()
  const { jobs } = useProcessing()
  const player = useRef<HTMLVideoElement>(null)
  const clipEnd = useRef<number | undefined>(undefined)
  const selectedSource = sources.find(source => source.id === selected?.sourceId) ?? sources[0]
  const id = selectedSource?.id
  const mode = selectedSource ? previewMode(selectedSource) : 'direct'
  const at = id ? positions[id] ?? 0 : 0
  const chapters = useResource<{ items: Chapter[] }>(id ? sourcePath(id) + '/chapters' : null)
  const observations = useResource<{ items: Observation[] }>(id && tab === 'frames' ? sourcePath(id) + '/observations?limit=24' : null)

  useEffect(() => {
    if (request) {
      setMediaError(undefined)
      setSelected(request)
    }
  }, [request])

  useEffect(() => {
    if (!visible) player.current?.pause()
  }, [visible])

  function applySeek(element: HTMLVideoElement, target: Seek) {
    if (target.sourceId !== element.dataset.recording || !element.readyState) return
    const seconds = Math.max(0, target.start / 1_000_000)
    element.currentTime = Number.isFinite(element.duration) ? Math.min(element.duration, seconds) : seconds
    clipEnd.current = target.play && target.end !== undefined ? target.end / 1_000_000 : undefined
    if (target.play && visible) void element.play().catch(() => {
      if (player.current === element) setMediaError('Playback could not start automatically. Use the player’s play control.')
    })
  }

  useEffect(() => {
    if (selected && player.current) applySeek(player.current, selected)
  }, [selected, id])

  useEffect(() => {
    if (!id || !selectedSource || selectedSource.original_available === false || mode === 'direct') return
    const video = player.current
    if (!video) return
    let cancelled = false
    let hls: import('hls.js').default | undefined
    setMediaError(undefined)
    void import('hls.js').then(({ default: Hls }) => {
      if (cancelled || player.current !== video) return
      if (!Hls.isSupported()) {
        setMediaError('This browser could not start the compatible preview player.')
        return
      }
      hls = new Hls({ backBufferLength: 30, maxBufferLength: 24 })
      hls.on(Hls.Events.ERROR, (_event, data) => {
        if (data.fatal && !cancelled) {
          setMediaError('The compatible preview could not be played. Check the original recording.')
        }
      })
      hls.loadSource(previewPlaylistPath(id))
      hls.attachMedia(video)
    }).catch(() => {
      if (!cancelled) setMediaError('The compatible preview could not be loaded.')
    })
    return () => { cancelled = true; hls?.destroy() }
  }, [id, mode, selectedSource?.original_available])

  function seek(sourceId: string, start: number) {
    setMediaError(undefined)
    setSelected({ sourceId, start })
    setPositions(previous => ({ ...previous, [sourceId]: start }))
  }

  if (!selectedSource || !id) return <div className="video-workspace"><Empty title="No recording to play" /></div>
  const source = selectedSource
  const context = preview ? { start: Math.max(0, preview.start - 12_000_000),
    end: Math.min(source.duration, preview.end + 12_000_000) } : undefined
  const frames = (observations.data?.items ?? []).flatMap(item => {
    const frame = item.body.evidence.find(ref => ref.kind === 'frame' && ref.time !== undefined)
    return frame ? [{ id: frame.id, start: frame.time ?? item.start }] : []
  })
  const markers = (recording: Recording): Marker[] => [
    ...evidence.filter(item => item.source_id === recording.id && item.playback_available).map(item => ({
      start: item.start, end: item.end, title: item.role === 'suggested_cut' ? 'Suggested cut'
        : item.role === 'candidate' ? 'Selected interval' : 'Cited evidence',
      kind: item.role === 'suggested_cut' ? 'cut' as const : 'evidence' as const,
    })),
    ...(recording.id === id ? chapters.data?.items ?? [] : []).map(chapter => ({
      start: chapter.start, end: chapter.end, title: chapter.title, kind: 'chapter' as const,
    })),
  ].filter(item => item.start >= 0 && item.start <= recording.duration && item.end >= item.start).slice(0, 60)

  return <aside className={full ? 'video-workspace explorer-player' : 'video-workspace'} aria-label="Recording workspace">
    <div className="source-switch" aria-label="Recordings">
      {sources.map(item => <button className="source-tab" key={item.id} type="button" aria-pressed={id === item.id}
        onClick={() => seek(item.id, positions[item.id] ?? 0)} title={recordingName(item)}>
        <Icon name="film" size={16} /><span>{recordingName(item)}</span>
        {jobs[item.id] && !jobs[item.id].readiness.ready && <small className="source-status">{processingCaption(item, jobs[item.id])}</small>}
      </button>)}
    </div>
    <div className="player-panel">
      {source.original_available === false ? <Empty title="Original recording unavailable">
        <p>Restore the original file to play this recording.</p></Empty>
        : <video key={id} ref={player} data-recording={id} controls playsInline preload="metadata"
          {...(mode === 'direct' ? { src: mediaPath(id) } : {})}
          aria-label={'Play ' + recordingName(source)}
          onLoadedMetadata={event => {
            setMediaError(undefined)
            clipEnd.current = undefined
            if (selected) applySeek(event.currentTarget, selected)
          }}
          onError={() => setMediaError(mode === 'direct'
            ? 'This browser could not play the original recording. Check the file and browser codec support.'
            : 'The compatible preview could not be played. Check the original recording.')}
          onTimeUpdate={event => {
            const seconds = event.currentTarget.currentTime
            setPositions(previous => ({ ...previous, [id]: Math.round(seconds * 1_000_000) }))
            if (clipEnd.current !== undefined && seconds >= clipEnd.current) {
              event.currentTarget.pause()
              clipEnd.current = undefined
            }
          }} />}
    </div>
    {mode === 'hls' && source.original_available !== false &&
      <p className="workspace-note">Playing a browser-compatible preview; the original recording is unchanged.</p>}
    {mediaError && <div className="player-problem"><Problem message={mediaError} /></div>}
    <section className="recording-timelines" aria-label="Recording timelines">
      <div className="row spread wrap"><h2>Recording timelines</h2><div className="timeline-legend">
        <span className="chapter">Chapter</span><span className="evidence">Evidence</span><span className="cut">Suggested cut</span></div></div>
      {sources.map(item => <Timeline key={item.id} recording={item} at={positions[item.id] ?? 0}
        markers={markers(item)} seek={time => seek(item.id, time)} />)}
    </section>
    <Tabs.Root className="media-inspect" value={tab} onValueChange={value => {
      if (value === 'transcript' || value === 'chapters' || value === 'frames') setTab(value)
    }}>
      <Tabs.List className="inspector-tabs" aria-label="Recording details">
        <Tabs.Trigger value="transcript">Transcript</Tabs.Trigger>
        <Tabs.Trigger value="chapters">Chapters</Tabs.Trigger>
        <Tabs.Trigger value="frames">Frames</Tabs.Trigger>
      </Tabs.List>
      <Tabs.Content value="transcript"><TranscriptPane key={id} id={id} at={at} context={context}
        seek={time => seek(id, time)} /></Tabs.Content>
      <Tabs.Content value="chapters"><div className="inspector-content">
        <Problem message={chapters.error} />
        {chapters.loading && <SkeletonRows label="Loading chapters" />}
        {chapters.data?.items.map(chapter => <button key={chapter.id} type="button" className="transcript-line"
          onClick={() => seek(id, chapter.start)}><time>{clock(chapter.start)}</time><span>{chapter.title}</span></button>)}
        {chapters.data?.items.length === 0 && <p className="studio-muted">No chapters are indexed.</p>}
      </div></Tabs.Content>
      <Tabs.Content value="frames"><div className="inspector-content">
        <Problem message={observations.error} />
        {observations.loading && <SkeletonCards label="Loading indexed frames" className="frame-strip" />}
        <div className="frame-strip">{frames.map((frame, index) => <button key={frame.id + index} type="button"
          onClick={() => seek(id, frame.start)} aria-label={'Seek to indexed frame at ' + clock(frame.start)}>
          <img src={framePath(frame.id)} alt="" loading="lazy" /><time>{clock(frame.start)}</time></button>)}</div>
        {observations.data && !frames.length && <p className="studio-muted">No observation frames are indexed.</p>}
      </div></Tabs.Content>
    </Tabs.Root>
  </aside>
}
