import { Fragment, StrictMode, useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { createRoot } from 'react-dom/client'
import { api, errorMessage, percent, timestamp } from './api'
import type { Clip, Evidence, Investigation, Model, Observation, Overview, Project, ProjectDetails, Scope, ScopedResult, Source } from './api'
import { ProjectControls } from './ProjectControls'
import { ProjectChat, ProjectDiscovery } from './ProjectChat'
import { AudioIntelligence } from './AudioIntelligence'
import { AnswerText } from './AnswerText'
import { PRODUCT_NAME } from './branding'
import './style.css'

document.title = PRODUCT_NAME

type QueryState = { busy?: boolean; error?: string; result?: Investigation }
type AssistantAnswer = { query: string; answer: string; mode: string; notice: string; uncertainty: string
  visual_investigation?: boolean
  ranges: { video_id: string; start: number; end: number }[]
  findings: { id: string; video_id: string; start: number; end: number; answer: string;
    label?: string; title?: string; why?: string; angle?: string; hook?: string; editorial?: boolean;
    recommended_clip?: { video_id: string; start: number; end: number } | null;
    segments?: { video_id: string; start: number; end: number; labels?: string[] }[] }[] }

function FrameStrip({ evidence, seek }: { evidence: Evidence[]; seek: (start: number) => void }) {
  const frames = [...new Map(evidence.filter(item => item.kind === 'frame').map(item => [item.id, item])).values()]
    .sort((a, b) => (a.time ?? 0) - (b.time ?? 0))
  const speech = evidence.filter(item => item.kind === 'transcript')
  return <>
    {frames.length > 0 && <div className="frame-strip">
      {frames.map(frame => <button type="button" key={frame.id} onClick={() => seek(frame.time ?? 0)}
        title="Seek to the evidence frame">
        <img src={frame.image_url} alt={'Source frame at ' + timestamp(frame.time ?? 0)} loading="lazy" />
        <span>{(frame.role || frame.phase) && <strong className="frame-phase">{frame.role || frame.phase} </strong>}{timestamp(frame.time ?? 0)}</span>
      </button>)}
    </div>}
    {speech.map(item => <blockquote key={item.id}>
      <button type="button" onClick={() => seek(item.start ?? 0)}>{timestamp(item.start ?? 0)}</button>
      <q>{item.text}</q>
    </blockquote>)}
  </>
}

function completeCopy(value: string, limit: number) {
  const text = value.trim()
  if (value.length < limit - 2 || /[.!?。！？]$/.test(text)) return text
  const ends = [...text.matchAll(/[.!?。！？](?=\s|$)/g)]
  const last = ends.at(-1)
  return last ? text.slice(0, last.index + 1) : text.replace(/\s+\S*$/, '') + '…'
}

function boundaryLabel(bounds: (number | null)[]) {
  return bounds.map(time => time === null ? 'unknown' : timestamp(time)).join('–')
}

function ResultClip({ clip, play, seek }: {
  clip: Clip; play: (start: number, end: number) => void; seek: (start: number) => void
}) {
  return <article className="result-clip">
    <div className="clip-heading">
      <button type="button" className="play" onClick={() => play(clip.start, clip.end)}>
        <span aria-hidden="true">▶</span> Play {timestamp(clip.start)}–{timestamp(clip.end)}
      </button>
      <span className={'verdict ' + clip.verdict}>{clip.verdict}</span>
    </div>
    {clip.verdict === 'supported' && clip.basis === 'visible_change' && clip.sequence &&
      <p>{clip.sequence}</p>}
    {clip.verdict === 'supported' && clip.basis === 'visible_change' && (clip.actor || clip.target) &&
      <dl className="clip-entities">
      {clip.actor && <><dt>Actor</dt><dd>{clip.actor}</dd></>}
      {clip.target && <><dt>Target</dt><dd>{clip.target}</dd></>}
    </dl>}
    <FrameStrip evidence={[...clip.evidence, ...(clip.boundary_evidence ?? [])]} seek={seek} />
    {Boolean(clip.sampled_frames?.length) && <details>
      <summary>Verification packet</summary>
      <FrameStrip evidence={clip.sampled_frames ?? []} seek={seek} />
    </details>}
    {clip.uncertainty && <p className="muted">{completeCopy(clip.uncertainty, 100)}</p>}
    {clip.boundary && <details>
      <summary>Approximate boundaries</summary>
      <p className="muted">
        Onset {boundaryLabel(clip.boundary.onset)}. Ending {boundaryLabel(clip.boundary.ending)}.
        {' '}{clip.boundary.uncertainty}
      </p>
    </details>}
  </article>
}

function App() {
  const [projects, setProjects] = useState<Project[]>([])
  const [projectId, setProjectId] = useState('')
  const [project, setProject] = useState<ProjectDetails | null>(null)
  const [refreshKey, setRefreshKey] = useState(0)
  const [stageOnly, setStageOnly] = useState(false)
  const [scope, setScope] = useState<Scope>('video')
  const [checkedVideos, setCheckedVideos] = useState<string[]>([])
  const [scoped, setScoped] = useState<{ key: string; busy?: boolean; error?: string; result?: ScopedResult }>()
  const [assistant, setAssistant] = useState<{ key: string; busy?: boolean; error?: string; result?: AssistantAnswer }>()
  const [indexedOnly, setIndexedOnly] = useState(false)
  const scopedAbort = useRef<AbortController | null>(null)
  const [selected, setSelected] = useState<string>('')
  const [path, setPath] = useState('')
  const [adding, setAdding] = useState(false)
  const [notice, setNotice] = useState('')
  const [serviceError, setServiceError] = useState('')
  const [model, setModel] = useState<Model | null>(null)
  const [observations, setObservations] = useState<Observation[]>([])
  const [overview, setOverview] = useState<Overview | null>(null)
  const [questions, setQuestions] = useState<Record<string, QueryState>>({})
  const [question, setQuestion] = useState('')
  const [clipEnd, setClipEnd] = useState<number | null>(null)
  const [scriptedSeek, setScriptedSeek] = useState<number | null>(null)
  const [playbackError, setPlaybackError] = useState('')
  const queryAbort = useRef<Record<string, AbortController>>({})
  const player = useRef<HTMLVideoElement>(null)
  const pendingSeek = useRef<{ videoId: string; start: number; end?: number; play: boolean } | null>(null)
  const activeProject = project?.id === projectId ? project : null
  const sources = activeProject?.videos ?? []
  const source = sources.find(item => item.id === selected)
  const scopedIds = sources.filter(item => checkedVideos.includes(item.id)).map(item => item.id)
  const chatSources = scope === 'video' ? sources.filter(item => item.id === selected)
    : scope === 'selected' ? sources.filter(item => scopedIds.includes(item.id)) : sources
  const blockedChat = chatSources.find(item => !item.readiness?.conversation.ready)
  const chatReady = chatSources.length > 0 && !blockedChat
  const scopeKey = JSON.stringify([projectId, scope, scope === 'selected' ? scopedIds : []])
  const scopedState = scoped?.key === scopeKey ? scoped : undefined
  const scopedResult = scopedState?.result
  const assistantKey = JSON.stringify([scopeKey, scope === 'video' ? selected : ''])
  const assistantState = assistant?.key === assistantKey ? assistant : undefined
  const refreshProjects = () => setRefreshKey(value => value + 1)
  const investigation = questions[selected]
  const contextCount = source?.coverage.observation_count

  useEffect(() => {
    let live = true
    const checkModel = () => {
      void api<{ reasoner: Model }>('/health').then(data => {
        if (live) setModel(data.reasoner)
      }).catch(() => {})
    }
    checkModel()
    const modelPoll = window.setInterval(checkModel, 12000)
    return () => {
      live = false
      window.clearInterval(modelPoll)
    }
  }, [])

  useEffect(() => {
    let live = true
    void api<Project[]>('/projects').then(data => {
      if (!live) return
      setProjects(data)
      setProjectId(current => current && data.some(item => item.id === current)
        ? current : data.find(item => item.id === 'library')?.id ?? data[0]?.id ?? '')
      setServiceError('')
    }).catch(error => { if (live) setServiceError(errorMessage(error)) })
    return () => { live = false }
  }, [refreshKey])

  useEffect(() => {
    if (!projectId) return
    let live = true
    const refresh = () => {
      void api<ProjectDetails>('/projects/' + projectId).then(data => {
        if (!live) return
        setProject(data)
        setSelected(current => data.videos.some(item => item.id === current) ? current : data.videos[0]?.id ?? '')
        setServiceError('')
      }).catch(error => { if (live) setServiceError(errorMessage(error)) })
    }
    refresh()
    const poll = window.setInterval(refresh, 2500)
    return () => { live = false; window.clearInterval(poll) }
  }, [projectId, refreshKey])

  useEffect(() => () => scopedAbort.current?.abort(), [assistantKey])

  useEffect(() => {
    let live = true
    setOverview(null)
    if (selected && contextCount) {
      void api<Overview | null>('/sources/' + selected + '/overview')
        .then(data => { if (live) setOverview(data) }).catch(() => {})
      void api<{ observations: Observation[] }>('/sources/' + selected + '/context')
        .then(data => { if (live) setObservations(data.observations) })
        .catch(() => { if (live) setObservations([]) })
    } else {
      setObservations([])
    }
    return () => { live = false }
  }, [selected, contextCount])

  useEffect(() => {
    const cue = pendingSeek.current?.videoId === selected ? pendingSeek.current : null
    setClipEnd(cue?.end ?? null)
    setScriptedSeek(cue?.start ?? null)
    setPlaybackError('')
    if (!cue) pendingSeek.current = null
  }, [selected])

  async function register(event: FormEvent) {
    event.preventDefault()
    if (!path.trim() || !projectId) return
    setAdding(true)
    setNotice('')
    try {
      const batch = await api<{ videos: Source[]; errors: { path: string; error: string }[] }>(
        '/projects/' + projectId + '/import',
        { paths: path.split(/\r?\n/).map(item => item.trim()).filter(Boolean), start_ingestion: stageOnly ? false : undefined },
      )
      for (const added of batch.videos) {
        const previous = sources.find(item => item.id === added.id)
        if (previous && (previous.fingerprint !== added.fingerprint || previous.visual_version !== added.visual_version)) {
          setQuestions(current => ({ ...current, [added.id]: {} }))
        }
      }
      if (batch.videos.length) {
        setObservations([])
        setSelected(batch.videos[0].id)
      }
      refreshProjects()
      setPath(batch.errors.map(item => item.path).join('\n'))
      if (batch.errors.length) setNotice(batch.errors.map(item => item.error).join(' '))
    } catch (error) {
      setNotice(errorMessage(error))
    } finally {
      setAdding(false)
    }
  }

  async function ask(event: FormEvent) {
    event.preventDefault()
    const query = question.trim()
    if (!indexedOnly) {
      if (!query || assistantState?.busy || !chatReady) return
      const abort = new AbortController()
      scopedAbort.current = abort
      setAssistant({ key: assistantKey, busy: true })
      try {
        const result = await api<AssistantAnswer>('/projects/' + projectId + '/ask', {
          query, scope, video_ids: scope === 'video' ? [selected] : scope === 'selected' ? scopedIds : [],
        }, 'POST', abort.signal)
        if (scopedAbort.current === abort) setAssistant({ key: assistantKey, result })
      } catch (error) {
        if (scopedAbort.current === abort) setAssistant({ key: assistantKey, error: abort.signal.aborted ? undefined : errorMessage(error) })
      }
      return
    }
    if (scope === 'video') { await runQuestion(query, false); return }
    if (!query || scopedState?.busy || (scope === 'selected' && !scopedIds.length)) return
    const abort = new AbortController()
    scopedAbort.current = abort
    setScoped({ key: scopeKey, busy: true })
    try {
      const result = await api<ScopedResult>('/projects/' + projectId + '/query',
        { query, scope, video_ids: scope === 'selected' ? scopedIds : [] }, 'POST', abort.signal)
      if (scopedAbort.current === abort) setScoped({ key: scopeKey, result })
    } catch (error) {
      if (scopedAbort.current === abort) setScoped({ key: scopeKey, error: abort.signal.aborted ? undefined : errorMessage(error) })
    }
  }

  async function runQuestion(query: string, investigateVisual: boolean) {
    const id = selected
    setIndexedOnly(true)
    setScope('video')
    if (!query || !source || (!source.search_ready && !source.coverage.transcript_segments) || investigation?.busy) return
    const abort = new AbortController()
    queryAbort.current[id] = abort
    setQuestions(current => ({ ...current, [id]: {
      busy: true, result: investigateVisual ? current[id]?.result : undefined,
    } }))
    try {
      const result = await api<Investigation>('/sources/' + id + '/query',
        { query, investigate_visual: investigateVisual, reason_over_text: !investigateVisual }, 'POST', abort.signal)
      setQuestions(current => ({ ...current, [id]: { result } }))
    } catch (error) {
      const message = abort.signal.aborted ? 'Investigation cancelled.' : errorMessage(error)
      setQuestions(current => ({ ...current, [id]: { error: message, result: current[id]?.result } }))
    } finally {
      delete queryAbort.current[id]
    }
  }

  async function resume() {
    setNotice('')
    try {
      const route = !source?.ingestion && source?.semantic_run ? '/sources/' + selected + '/semantic-run'
        : '/projects/' + projectId + '/videos/' + selected + '/resume'
      await api(route, {})
      setNotice('Resume requested.')
    } catch (error) {
      setNotice(errorMessage(error))
    }
  }

  function position(start: number, end?: number) {
    setClipEnd(end ?? null)
    setScriptedSeek(start)
    setPlaybackError('')
    const element = player.current
    if (!element) return
    if (element.readyState === 0) {
      pendingSeek.current = { videoId: selected, start, end, play: end !== undefined }
      element.load()
      return
    }
    element.currentTime = start / 1_000_000
    if (end !== undefined) void element.play().catch(() => setPlaybackError('Use the player controls to start playback.'))
  }

  function select(id: string) {
    if (id !== selected) setObservations([])
    setNotice('')
    setSelected(id)
  }

  function selectProject(id: string) {
    setProjectId(id)
    setSelected('')
    setCheckedVideos([])
    setScope('video')
    setNotice('')
  }

  function openCitation(videoId: string, start: number, end?: number) {
    if (!sources.some(item => item.id === videoId && item.original_available)) return
    if (videoId === selected) { position(start, end); return }
    pendingSeek.current = { videoId, start, end, play: end !== undefined }
    select(videoId)
  }

  const speechStage = source?.ingestion?.stages.speech
  const audioDevices = speechStage?.progress?.device || speechStage?.hardware?.checkpoint_devices?.join(', ')
    || speechStage?.hardware?.actual_device
  const result = indexedOnly && scope === 'video' ? investigation?.result : undefined
  const busy = indexedOnly ? (scope === 'video' ? investigation?.busy : scopedState?.busy) : assistantState?.busy
  return <div className="app-shell">
    <header className="topbar">
      <div className="topbar-inner">
        <a className="wordmark" href="/" aria-label={`${PRODUCT_NAME} home`}><span aria-hidden="true">▰</span> {PRODUCT_NAME}</a>
        <span className="model-state">
          <i className={model?.state === 'available' ? 'ready-dot' : ''} />
          {model?.processing_mode === 'cloud'
            ? ['Cloud enabled', model.provider === 'deepseek' ? 'DeepSeek' : model.provider, model.model].join(' · ')
            : 'Local mode'}
        </span>
      </div>
    </header>
    <main>
      <section aria-label="Video library" className="library">
        <div className="library-line">
          <h1>Video library</h1>
          <form onSubmit={register} className="path-form project-import">
            <label htmlFor="local-path" className="sr-only">Absolute local video path</label>
            <textarea id="local-path" value={path} onChange={event => setPath(event.target.value)} rows={2}
              placeholder="Paste absolute paths, one per line" required spellCheck={false} />
            <button type="submit" disabled={adding || !projectId}>{adding ? 'Registering…' : 'Register video'}</button>
            <label><input type="checkbox" checked={stageOnly} onChange={event => setStageOnly(event.target.checked)} /> Hold ingestion</label>
          </form>
        </div>
        <ProjectControls projects={projects} active={activeProject} projectId={projectId} current={selected}
          select={selectProject} refresh={refreshProjects} />
        {sources.length > 0 && <nav aria-label="Registered videos" className="source-list">
          {sources.map(item => <button type="button" key={item.id} aria-pressed={item.id === selected} aria-label={item.filename}
            onClick={() => select(item.id)} title={item.path}>{item.filename}
            <small>{(item.ingestion?.state ?? item.status).replaceAll('_', ' ')}{item.recorded_on && ' · ' + item.recorded_on}</small></button>)}
        </nav>}
        {serviceError && <p role="alert" className="error">Backend unavailable. {serviceError}</p>}
        {notice && <p role="status" className="notice">{notice}</p>}
      </section>
      {!source && <section className="empty"><h2>Register a video to begin</h2>
        <p>The index reads footage from its original location. Silent videos work without a transcript.</p>
      </section>}
      {source && <div className="workspace">
        <section className="viewer" aria-label="Selected video overview">
          <div className="section-heading"><h2>{source.filename}</h2><span>{timestamp(source.duration)}</span></div>
          <div className="player-wrap">
            {source.original_available ? <video key={source.id} ref={player} src={source.playback} controls preload="metadata"
              aria-label={source.filename}
              onLoadedMetadata={() => {
                const cue = pendingSeek.current
                if (!cue || cue.videoId !== source.id || !player.current) return
                pendingSeek.current = null
                setClipEnd(cue.end ?? null)
                setScriptedSeek(cue.start)
                player.current.currentTime = cue.start / 1_000_000
                if (cue.play) void player.current.play().catch(() => setPlaybackError('Use the player controls to start playback.'))
              }}
              onTimeUpdate={() => {
                const element = player.current
                if (element && clipEnd !== null && element.currentTime >= clipEnd / 1_000_000) {
                  element.pause()
                  setClipEnd(null)
                }
              }}
              onError={() => setPlaybackError('The browser could not play this source. Check the file and its browser codec support.')}
            /> : <p className="missing-source">The original file moved or changed. Restore the original or relocate the index to the unchanged file.</p>}
          </div>
          {playbackError && <p role="status" className="error">{playbackError}</p>}
          <div className="timeline" aria-label="Observation timeline">
            {observations.length ? observations.map(item => <button type="button" key={item.id}
              className={scriptedSeek !== null && scriptedSeek >= item.start && scriptedSeek < item.end ? 'current' : ''}
              onClick={() => position(item.start, item.end)} title={completeCopy(item.body.environment, 105)}>{timestamp(item.start)}</button>)
              : <span>Observation markers will appear here</span>}
          </div>

          <div className="coverage">
            <div>
              <span>Visual search</span>
              <strong>{source.search_ready ? 'Ready' : source.status === 'error' ? 'Indexing error' : 'Indexing'}</strong>
              <progress value={percent(source.coverage.indexed_us, source.duration)} max={100}
                aria-label="Visual indexing progress" />
              <small>{percent(source.coverage.indexed_us, source.duration)}% scanned · {source.coverage.anchors} anchors</small>
            </div>
            <div>
              <span>Video context</span>
              <strong>{source.context_ready ? 'Ready' : source.context_status === 'error' ? 'Needs attention'
                : source.context_status === 'partial' ? 'Partial' : 'Incomplete'}</strong>
              <progress value={source.coverage.observation_count} max={source.coverage.planned_observations}
                aria-label="Context observations complete" />
              <small>{source.coverage.observation_count}/{source.coverage.planned_observations} observations</small>
            </div>
            <div>
              <span>Audio</span>
              <strong>{source.audio_status === 'silent' ? 'No audio stream' : source.audio_status === 'disabled' ? 'Transcription off'
                : source.audio_status === 'working' ? 'Transcribing' : source.audio_status === 'complete'
                  ? source.coverage.transcript_segments + ' segments' : source.audio_status === 'error'
                    ? 'Transcription error' : 'Pending'}</strong>
              {source.audio_error && <small>{source.audio_error}</small>}
            </div>
          </div>
          {source.semantic_run && <div aria-label="Semantic run progress" className="execution-detail">
            <p><strong>{source.semantic_run.phase === 'summarizing' ? 'Building summary' :
              source.semantic_run.phase === 'observations' ? 'Processing observations' :
              source.semantic_run.phase === 'complete' ? 'Semantic processing complete' :
              source.semantic_run.phase === 'paused' ? 'Semantic processing paused' : 'Semantic processing stopped on error'}
            </strong>{' · '}{source.semantic_run.completed}/{source.semantic_run.total} windows</p>
            <p className="muted">
              {source.semantic_run.phase === 'summarizing'
                ? `${source.semantic_run.summary_done}/${source.semantic_run.summary_total} summary nodes · `
                : source.semantic_run.windows_per_minute !== null
                  ? `${source.semantic_run.windows_per_minute.toFixed(2)} windows/min · ` : ''}
              {source.semantic_run.estimated_seconds !== null &&
                `ETA ${Math.ceil(source.semantic_run.estimated_seconds / 60)} min · `}
              {source.semantic_run.failures} failures · {source.semantic_run.calls} saved API calls ·{' '}
              {source.semantic_run.input_tokens.toLocaleString()} input /{' '}
              {source.semantic_run.output_tokens.toLocaleString()} output tokens
            </p>
          </div>}
          {source.context_status === 'working' && <button type="button" onClick={async () => {
            try {
              await api('/sources/' + selected + '/pause-context', {})
              setNotice('Context pause requested.')
            } catch (error) { setNotice(errorMessage(error)) }
          }}>Pause context</button>}
          {source.context_status === 'paused' && <button type="button" onClick={resume}>Resume context</button>}
          {source.ingestion && <div className="status-action" role="status">
            <p>Ingestion {source.ingestion.state.replaceAll('_', ' ')}
              {Object.entries(source.ingestion.stages).filter(([, stage]) => stage.state === 'running')
                .map(([name]) => ' · ' + name).join('')}
            </p>
            {(speechStage?.progress || audioDevices) && <p>Audio
              {speechStage?.progress && ' · ' + speechStage.progress.completed + '/' + speechStage.progress.total + ' windows this run'}
              {audioDevices && ' · ' + audioDevices.toUpperCase()}
            </p>}
            {source.readiness?.fusion_progress.total != null && <p>
              {source.readiness.fusion_progress.completed}/{source.readiness.fusion_progress.total} episodes saved ·{' '}
              {source.readiness.fusion_progress.pending ?? 0} pending · {source.readiness.fusion_progress.failures.length} failed
            </p>}
            {source.readiness?.conversation.blockers.map(blocker =>
              <p key={blocker.stage}>{blocker.reason}</p>)}
          </div>}
          {(source.visual_error || source.context_error || source.audio_error ||
            ['paused', 'partial', 'error', 'cancelled'].includes(source.ingestion?.state ?? '')) && <div className="status-action">
            {(source.visual_error || source.context_error) && <p className="error">{source.visual_error || source.context_error}</p>}
            <button type="button" onClick={resume}>Resume indexing</button>
          </div>}
          <AudioIntelligence key={selected} id={selected} play={position}
            ask={value => { setQuestion(value); void runQuestion(value, false) }} />
          <section className="overview">
            <h2>Visual overview</h2>
            {overview && <section aria-label="Discover this video">
              <h3>{overview.title}</h3><p>{overview.overview}</p>
              <details><summary>Major activities</summary><ul>{overview.activities.map(item =>
                <li key={item}>{item}</li>)}</ul></details>
              <h3>Chapters</h3>
              {overview.chapters.map(chapter => <details key={chapter.start}>
                <summary>{timestamp(chapter.start)}–{timestamp(chapter.end)} · {chapter.title}</summary>
                <p>{chapter.description}</p>
                <button type="button" onClick={() => position(chapter.start, chapter.end)}>Play chapter</button>
                <ul>{chapter.highlights.map(item => <li key={item.id}>
                  <button type="button" onClick={() => position(item.start, item.end)}>{timestamp(item.start)}</button>
                  {' '}{item.description}
                  <FrameStrip evidence={item.evidence} seek={start => position(start)} />
                </li>)}</ul>
                {chapter.uncertainty && <p className="muted">{chapter.uncertainty}</p>}
              </details>)}
              <details><summary>Notable moments</summary><ul>{overview.notable.map(item =>
                <li key={item.id}><button type="button" onClick={() => position(item.start, item.end)}>
                  {timestamp(item.start)}</button>{' '}{item.description}</li>)}</ul></details>
              <details><summary>Uncertainties</summary><ul>{overview.uncertainties.map(item =>
                <li key={item}>{item}</li>)}</ul></details>

            </section>}
            {!overview && (source.summary
              ? <><h3>{source.summary.body.title}</h3><p>{source.summary.body.summary}</p>
                {source.summary.body.reasoning_model && <small>{source.summary.body.reasoning_model}</small>}
                {source.summary.body.uncertainty && <p className="muted">{source.summary.body.uncertainty}</p>}</>
              : <p className="muted">The video summary appears after the observation pass.</p>)}
            {observations.length > 0 && <details className="observations">
              <summary>Raw observations ({observations.length})</summary>
              {observations.map(item => <details key={item.id}>
                <summary><time>{timestamp(item.start)}</time> {completeCopy(item.body.environment, 105) || completeCopy(item.body.progression, 145)}</summary>
                <p>{completeCopy(item.body.progression, 145)}</p>
                {(item.body.reasoning_model || item.model) && <small>{item.body.reasoning_model || item.model}</small>}
                {[...item.body.activities, ...item.body.state_changes, ...(item.body.events ?? [])].length > 0 &&
                  <ul>{[...item.body.activities, ...item.body.state_changes, ...(item.body.events ?? [])].map((entry, index) => <li key={index}>{entry}</li>)}</ul>}
                {item.body.processing && <p className="muted">
                  {timestamp(item.start)}–{timestamp(item.end)} · {(item.body.processing.elapsed_ms / 1000).toFixed(2)} s processing
                  {item.body.processing.embedded && ' · MiniLM indexed'}
                  {item.body.processing.model_calls.map((call, index) => <Fragment key={index}>
                    {' · API '}{(call.wall_ms / 1000).toFixed(2)} s
                    {call.usage?.total_tokens !== undefined &&
                      `, ${call.usage.total_tokens} tokens (${call.usage.prompt_tokens ?? '—'} in / ${call.usage.completion_tokens ?? '—'} out)`}
                  </Fragment>)}
                </p>}
                <FrameStrip evidence={item.body.evidence} seek={start => position(start)} />
                {item.body.uncertainty && <p className="muted">{item.body.uncertainty}</p>}
              </details>)}
            </details>}
          </section>
        </section>

        <aside className="questions" aria-label="Video investigation">
          <h2>{scope === 'video' ? 'Ask your video' : 'Ask your project'}</h2>
          <form onSubmit={ask}>
            <label>Search scope <select value={scope} onChange={event => setScope(event.target.value as Scope)}>
              <option value="video">Current video</option>
              <option value="selected">Selected videos</option>
              <option value="project">Entire project</option>
            </select></label>
            {scope === 'selected' && <fieldset className="scope-selection">
              <legend>Videos to search</legend>
              {sources.map(item => <label key={item.id}>
                <input type="checkbox" checked={checkedVideos.includes(item.id)} onChange={event => {
                  const checked = event.target.checked
                  setCheckedVideos(current => checked ? [...current, item.id] : current.filter(id => id !== item.id))
                }} /> {item.filename}
              </label>)}
            </fieldset>}
            <label htmlFor="video-question" className="sr-only">Question about the footage</label>
            <textarea id="video-question" placeholder="What happens in the footage?" value={question}
              required maxLength={600} rows={3} onChange={event => setQuestion(event.target.value)} />
            <label><input type="checkbox" checked={indexedOnly} onChange={event => setIndexedOnly(event.target.checked)} /> Advanced indexed search</label>
            {!indexedOnly && blockedChat && <p role="status">
              {blockedChat.filename} · {blockedChat.readiness?.conversation.blockers[0]?.reason ?? 'Checking chat readiness…'}
            </p>}
            <button type="submit" disabled={!question.trim() || busy ||
                (!indexedOnly && !chatReady) ||
                (indexedOnly && scope === 'video' && !source.search_ready && !source.coverage.transcript_segments) ||
                (scope === 'selected' && !scopedIds.length)}>
              {busy ? 'Working…' : indexedOnly ? 'Search index' : 'Ask'}
            </button>
            {busy && <button type="button" onClick={() =>
              indexedOnly && scope === 'video' ? queryAbort.current[selected]?.abort() : scopedAbort.current?.abort()}>
              Cancel investigation
            </button>}
          </form>
          {scope === 'video' && !source.search_ready && !source.coverage.transcript_segments &&
            <p className="muted">Search opens when the first evidence is indexed.</p>}
          {scope === 'video' && indexedOnly && model?.state === 'unavailable' && <p role="status" className="error">{model.message}</p>}
          {scope === 'video' && investigation?.busy && <p role="status" className="muted">
            {result ? 'Checking original frames. Indexed findings are still available below.' : 'Searching the local index.'}
          </p>}
          {indexedOnly && scope === 'video' && investigation?.error && <p role="alert" className="error">{investigation.error}</p>}
          {indexedOnly && scope !== 'video' && scopedState?.error && <p role="alert" className="error">{scopedState.error}</p>}
          {!indexedOnly && assistantState?.error && <p role="alert" className="error">{assistantState.error}</p>}
          {!indexedOnly && assistantState?.result && <section className="answer" aria-live="polite">
            <h3>{assistantState.result.query}</h3>
            {!assistantState.result.findings.some(hit => hit.editorial) &&
              <AnswerText answer={assistantState.result.answer} />}
            <small>{assistantState.result.mode === 'deepseek' ? 'DeepSeek · authorized indexed context' : 'Local indexed context'}</small>
            {assistantState.result.notice && <p className="muted">{assistantState.result.notice}</p>}
            {assistantState.result.uncertainty && <p className="muted">{assistantState.result.uncertainty}</p>}
            {assistantState.result.visual_investigation && scope === 'video' && !assistantState.result.findings.length &&
              <button type="button" onClick={() => void runQuestion(assistantState.result!.query, true)}>Inspect original frames</button>}
            {assistantState.result.ranges.map(range => <p key={range.video_id + range.start}>
              {sources.find(item => item.id === range.video_id)?.filename} · searched {timestamp(range.start)}–{timestamp(range.end)}
            </p>)}
            {!!assistantState.result.findings.length && <details open={assistantState.result.findings.length <= 8 ||
              assistantState.result.findings.some(hit => hit.editorial)}>
              <summary>{assistantState.result.findings.some(hit => hit.editorial) ? 'Recommendations and playable intervals' :
                'Playable evidence (' + assistantState.result.findings.length + ')'}</summary>
              {assistantState.result.findings.filter(hit => sources.some(item => item.id === hit.video_id)).map((hit, index) =>
              <article className="result-clip" key={hit.video_id + hit.id + index}>
                {hit.title && hit.title !== hit.answer.replace(/\.$/, '') && <strong>{hit.title}</strong>}
                <p>{hit.answer}</p>{hit.why && <p>Why it works · {hit.why}</p>}
                {hit.hook && <p className="muted">Suggested hook · {hit.hook}</p>}
                {hit.angle && <p className="muted">Suggested angle · {hit.angle}</p>}
                {hit.editorial && (hit.recommended_clip
                  ? <button type="button" onClick={() => {
                      const clip = hit.recommended_clip!
                      openCitation(clip.video_id, clip.start, clip.end)
                    }}>Play suggested clip · {timestamp(hit.recommended_clip.start)}–{timestamp(hit.recommended_clip.end)}</button>
                  : <p className="muted">The cited evidence needs a shorter cut.</p>)}
                {hit.editorial && !!hit.segments?.length && <details>
                  <summary>Supporting intervals ({hit.segments.length})</summary>
                  {hit.segments.filter(segment => sources.some(item => item.id === segment.video_id)).map(segment =>
                    <button type="button" key={segment.video_id + ':' + segment.start + ':' + segment.end}
                      onClick={() => openCitation(segment.video_id, segment.start, segment.end)}>
                      {timestamp(segment.start)}–{timestamp(segment.end)}
                    </button>)}
                </details>}
                {assistantState.result!.visual_investigation && scope === 'video' &&
                  <button type="button" onClick={() => void runQuestion(
                    assistantState.result!.query + ' around ' + timestamp(hit.start + (hit.end - hit.start) / 2),
                    true)}>Verify this interval</button>}
                {!hit.editorial && (hit.segments ?? [{ ...hit, labels: hit.label ? [hit.label] : [] }])
                  .filter(segment => sources.some(item => item.id === segment.video_id))
                  .map(segment => <button type="button" key={segment.video_id + ':' + segment.start + ':' + segment.end}
                    onClick={() => openCitation(segment.video_id, segment.start, segment.end)}>
                    {!!segment.labels?.length && '[' + segment.labels.join(', ') + '] '}
                    {sources.find(item => item.id === segment.video_id)?.filename}
                    {' · '}{timestamp(segment.start)}–{timestamp(segment.end)}
                  </button>)}
              </article>)}
            </details>}
          </section>}
          {indexedOnly && scope !== 'video' && scopedResult && <section className="answer" aria-live="polite">
            <h3>{scopedResult.query}</h3>
            <p className="muted">Searched {scopedResult.searched_videos} of {scopedResult.coverage.length} videos
              {' · '}{scopedResult.elapsed_seconds.toFixed(2)} s
              {scopedResult.incomplete && ' · Partial search'}{scopedResult.truncated && ' · Results limited'}</p>
            {scopedResult.project_context ? <p>{scopedResult.project_context.answer}</p>
              : scopedResult.findings.length === 0 && <p>No relevant indexed findings in the searched videos.</p>}
            {!!scopedResult.project_context?.relationships.length && <details>
              <summary>Relationships in the project index</summary>
              <ul>{scopedResult.project_context.relationships.filter(link =>
                sources.some(item => item.id === link.left.video_id) &&
                sources.some(item => item.id === link.right.video_id)).map(link =>
                <li key={link.kind + link.left.id + link.right.id}>
                  <strong>{link.kind.replaceAll('_', ' ')} · {link.state}</strong>
                  <p>{link.left.text}</p><p>{link.right.text}</p>
                  <small>{link.explanation} {link.uncertainty}</small>
                </li>)}</ul>
            </details>}
            {[...scopedResult.findings, ...scopedResult.suggestions].filter(hit =>
              sources.some(item => item.id === hit.video_id)).map((hit, index) =>
              <article className="result-clip" key={hit.video_id + ':' + hit.id + ':' + index}>
                <p className="muted">{hit.coverage.filename} · {hit.kind.replaceAll('_', ' ')}
                  {' · '}{timestamp(hit.start)}–{timestamp(hit.end)}</p>
                <p>{hit.answer}</p>
                {hit.uncertainty && <p className="muted">{hit.uncertainty}</p>}
                <p className="muted">{percent(hit.coverage.indexed_us, hit.coverage.duration_us)}% visual
                  {' · '}{percent(hit.coverage.observed_us, hit.coverage.duration_us)}% semantic coverage
                  {' · '}{hit.coverage.transcript_segments} speech segments</p>
                {hit.coverage.playback_available ? <button type="button"
                  onClick={() => openCitation(hit.video_id, hit.start, hit.end)}>Play {hit.coverage.filename}</button>
                  : <p className="muted">Original file unavailable. Indexed evidence is still visible.</p>}
                <div>{hit.citations?.map(cite => <button type="button"
                  key={cite.id} disabled={!hit.coverage.playback_available}
                  onClick={() => openCitation(hit.video_id, cite.start, cite.end)}>
                  {timestamp(cite.start)}–{timestamp(cite.end)}
                </button>)}</div>
                <FrameStrip evidence={hit.evidence} seek={start => openCitation(hit.video_id, start)} />
              </article>)}
            <details><summary>Search coverage by video</summary>
              <ul>{scopedResult.coverage.filter(item => sources.some(video => video.id === item.video_id)).map(item =>
                <li key={item.video_id}>{item.filename} · {item.state.replaceAll('_', ' ')}
                  {' · '}{percent(item.indexed_us, item.duration_us)}% visually indexed
                  {item.detail && ' · ' + item.detail}</li>)}</ul>
            </details>
          </section>}
          {result && <section className="answer" aria-live="polite">
            <div className="answer-meta"><span>{result.filename}</span>
              <span className={'verdict ' + result.verdict}>
                {result.verdict === 'indexed' ? 'Indexed findings' :
                  result.verdict === 'supported' ? 'Supported' : 'Insufficient evidence'}
              </span>
            </div>
            <h3>{result.query}</h3>
            <p>{result.intent === 'context' ? result.answer : completeCopy(result.answer, 150)}</p>
            {result.uncertainty && <p className="muted">{result.uncertainty}</p>}
            {result.citations && <div>{result.citations.map(ref => <button key={ref.id} type="button"
              onClick={() => position(ref.start, ref.end)}>{timestamp(ref.start)}–{timestamp(ref.end)}</button>)}</div>}
            <div className="query-metadata">
              {typeof result.elapsed_seconds === 'number' &&
                <span>{result.elapsed_seconds.toFixed(result.cached || result.cache_mode === 'local_index' ? 3 : 1)} s</span>}
              <span>{result.cache_mode === 'verified_finding' ? 'Reused verified finding' :
                result.cache_mode === 'indexed_summary' ? 'Indexed summary' :
                result.cache_mode === 'indexed_observation' ? 'Indexed observation' :
                result.cache_mode === 'local_index' ? 'Local index search' :
                result.cache_mode === 'structured_overview' ? 'Saved video overview' :
                result.cache_mode === 'context_answer' ? 'Reasoned from indexed text' :
                result.cached ? 'Cached answer' : 'Fresh investigation'}</span>
            </div>
            {result.model_config && <details className="execution-detail">
              <summary>Model and query timings</summary>
              <p className="muted">{result.model_config.version} · {result.model_config.strategy} packet
                · {result.model_config.frames} frames · {result.model_config.pixels}px · up to {result.model_config.image_tokens} vision tokens per image</p>
              {result.profile && <dl className="clip-entities">
                {Object.entries(result.profile.stages_ms).map(([stage, milliseconds]) =>
                  <Fragment key={stage}><dt>{stage.replaceAll('_', ' ')}</dt><dd>{milliseconds.toFixed(1)} ms</dd></Fragment>)}
              </dl>}
            </details>}
            {result.findings?.map(finding => <article key={finding.id} className="result-clip">
              <p className="muted">{finding.kind === 'verified_event' ? 'Previously verified event' : finding.kind === 'transcript'
                  ? 'Indexed speech' : finding.kind === 'episode' ? 'Multimodal episode'
                    : finding.kind === 'chapter' ? 'Indexed chapter' : 'AI observation'}
                {' · '}{timestamp(finding.start)}–{timestamp(finding.end)}</p>
              {finding.title && <strong>{finding.title}</strong>}
              <p>{finding.answer}</p>
              {finding.match === 'related' && <p className="muted">{finding.relationship}</p>}
              {finding.kind === 'ai_observation' && <small>Observation window · exact timing unverified</small>}
              <p><button type="button" onClick={() => position(finding.start, finding.end)}>Play interval</button></p>
              <FrameStrip evidence={finding.evidence} seek={start => position(start)} />
            </article>)}
            {result.cache_mode === 'local_index' && result.candidates.length > 0 && <details>
              <summary>Unverified visual suggestions</summary>
              {result.candidates.map(candidate => <button key={candidate.start} type="button"
                onClick={() => position(candidate.start, candidate.end)}>
                {timestamp(candidate.start)}–{timestamp(candidate.end)}
              </button>)}
            </details>}
            {result.can_investigate && <button type="button" disabled={investigation?.busy}
              onClick={() => void runQuestion(result.query, true)}>Inspect original frames</button>}
            {result.evidence && <FrameStrip evidence={result.evidence} seek={start => position(start)} />}
            {result.observation_model && <p className="muted">{result.observation_model}</p>}
            {result.clips.map((clip, index) => <ResultClip key={index} clip={clip}
              seek={start => position(start)} play={position} />)}
            <details className="inspection-log">
              <summary>Inspected {result.inspected_intervals ?? result.checked.length} of {result.candidates.length} intervals{result.cached ? ' · cached' : ''}</summary>
              {result.checked.map((clip, index) => <ResultClip key={index} clip={clip}
                seek={start => position(start)} play={position} />)}
            </details>
            <p className="muted">{result.coverage}</p>
          </section>}
          {!result && !investigation?.busy && <p className="muted">{source.sampling.note}</p>}
          <ProjectChat key={projectId} project={projectId} current={selected} scope={scope}
            videoIds={scopedIds} sources={sources} openCitation={openCitation} />
          <ProjectDiscovery key={'discovery-' + projectId} project={projectId} openCitation={openCitation} />
        </aside>
      </div>}
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
