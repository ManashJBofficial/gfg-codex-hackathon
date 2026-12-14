import { useEffect, useMemo, useRef, useState } from 'react'
import { api, errorMessage } from '../api'
import type { Evidence, ProjectVideo, ProjectDetails } from '../api'
import { chatPath, clockPrecise, projectPath, recordingName, sourcePath, useResource } from './data'
import type { Conversation, PlaybackInterval, Seek, Turn } from './data'
import { MediaFrame, MediaTime } from './MediaFrame'
import type { FramePreview } from './MediaFrame'
import { chatReadiness, useProcessing } from './processingState'
import { page } from './route'
import { SourceChooser } from './SourceChooser'
import { Dialog, Empty, Icon, Problem, SearchField, Select, Skeleton } from './ui'
import { VideoWorkspace } from './VideoWorkspace'

const tabs = [
  { value: 'moments', name: 'Key moments' },
  { value: 'frames', name: 'Indexed frames' },
  { value: 'ideas', name: 'Shorts ideas' },
  { value: 'reviewed', name: 'Reviewed cuts' },
  { value: 'speech', name: 'Transcript matches' },
] as const
type Mode = typeof tabs[number]['value']
type Item = {
  id: string; video_id: string; start: number; end: number; kind: string; title?: string;
  description: string; evidence: Evidence[]; preview_frame?: FramePreview | null;
  why?: string; angle?: string; hook?: string; payoff?: string; conversation_id?: string
}
type Entry = { item: Item; recording: ProjectVideo }
type LegacyMoment = Omit<Item, 'description'> & { text: string }
type LegacyDiscovery = { significant: { record: LegacyMoment }[]; short_form: {
  title: string; why: string; angle?: string; citations: LegacyMoment[]
}[] }
type TranscriptMatch = { id: string; start: number; end: number; text: string; track: number }
const allRecordings = 'all'
const entryKey = (item: Item) => JSON.stringify([item.video_id, item.id, item.start, item.end])

function evidenceLabel(item: Item) {
  const frame = item.evidence.some(ref => ref.kind === 'frame')
  const speech = item.evidence.some(ref => ref.kind === 'transcript')
  return frame && speech ? 'Frames + speech' : frame ? 'Visual evidence' : speech ? 'Transcript' : 'Indexed evidence'
}

function provenance(item: Item, mode: Mode) {
  if (mode === 'ideas') return 'Unreviewed idea'
  if (mode === 'reviewed') return 'Reviewed cut'
  if (mode === 'speech') return 'Transcript match'
  if (item.kind === 'reviewed_moment') return 'AI-reviewed moment'
  if (item.kind === 'indexed_visual_change') return 'Detected visual change'
  if (item.kind === 'indexed_frame') return 'Indexed frame'
  if (item.kind === 'ai_observation') return 'AI observation'
  if (item.kind === 'verified_event') return 'Verified event'
  if (item.kind === 'visual_change_candidate') return 'Visual change candidate'
  return 'Indexed moment'
}

function excerpt(item: Item, mode: Mode) {
  if (mode === 'ideas') return item.why ?? ''
  if (!item.title) return ''
  const title = item.title.trim().replace(/(?:\.\.\.|[.…])$/, '')
  const text = item.description.trim()
  return title && text.toLowerCase().startsWith(title.toLowerCase())
    ? text.slice(title.length).replace(/^[\s.,:;!?–-]+/, '') : text
}

function DiscoveryCard({ entry, mode, featured, onPreview }: {
  entry: Entry; mode: Mode; featured?: boolean; onPreview: () => void
}) {
  const { item, recording } = entry
  const description = excerpt(item, mode)
  return <article className={'discovery-result' + (featured ? ' featured-result' : '')}>
    <div className="discovery-frame">
      <MediaFrame frame={item.preview_frame} speech={mode === 'speech'} />
      {item.preview_frame?.cited === false && <span className="discovery-frame-label">Source preview</span>}
    </div>
    <div className="discovery-result-body">
      <div className="discovery-type"><span>{provenance(item, mode)}</span><span>{evidenceLabel(item)}</span></div>
      <h2 className="clamp-two">{item.title || item.description}</h2>
      <p className="discovery-excerpt clamp-three">{description}</p>
      <p className="discovery-recording truncate" title={recordingName(recording)}><Icon name="film" size={14} />
        <span className="truncate">{recordingName(recording)}</span></p>
      <MediaTime start={item.start} end={item.end} />
      <button type="button" className="studio-button discovery-card-action" onClick={onPreview}
        aria-label={'Preview ' + (item.title || provenance(item, mode)) + ' at ' + clockPrecise(item.start)}>
        <Icon name="play" size={15} />Preview
      </button>
    </div>
  </article>
}

function DiscoverySkeleton() {
  return <div role="status" className="discovery-grid"><span className="sr-only">Loading discovery results</span>
    {Array.from({ length: 4 }, (_, index) => <div className="discovery-result" key={index}>
      <Skeleton className="discovery-frame" />
      <div className="discovery-result-body">
        <Skeleton className="skeleton-short" /><Skeleton className="discovery-skeleton-title" />
        <Skeleton className="discovery-skeleton-excerpt" /><Skeleton className="skeleton-short" />
        <Skeleton /><Skeleton className="discovery-skeleton-button" />
      </div>
    </div>)}
  </div>
}

function MomentPreview({ entry, mode, project, close, open, draft }: {
  entry: Entry; mode: Mode; project: string; close: () => void;
  open: (target: Seek) => void; draft: (text: string, sources?: string[]) => void
}) {
  const { item, recording } = entry
  const request = useMemo<Seek>(() => ({
    sourceId: item.video_id, start: item.start, end: item.end, play: mode === 'reviewed',
  }), [item.video_id, item.start, item.end, mode])
  const evidence: PlaybackInterval[] = [{
    source_id: item.video_id, start: item.start, end: item.end,
    role: mode === 'reviewed' ? 'suggested_cut' : 'candidate', evidence_ids: item.evidence.map(ref => ref.id),
    playback_available: recording.original_available !== false,
  }]
  const title = item.title || provenance(item, mode)
  return <Dialog title={title} onClose={close} className="moment-dialog">
    <div className="row spread wrap moment-source">
      <span>{recordingName(recording)}</span><MediaTime start={item.start} end={item.end} />
    </div>
    <VideoWorkspace sources={[recording]} request={request} preview={item} evidence={evidence} full />
    <section className="moment-details">
      <div className="row wrap discovery-type"><span>{provenance(item, mode)}</span><span>{evidenceLabel(item)}</span></div>
      {item.description && item.description !== title && <p>{item.description}</p>}
      {item.preview_frame?.time !== undefined && <p className="workspace-note">
        {item.preview_frame.cited ? 'Cited frame at ' : 'Indexed preview frame at '}{clockPrecise(item.preview_frame.time)}
      </p>}
      {item.hook && <p><strong>Suggested hook</strong> {item.hook}</p>}
      {item.why && <p><strong>Why it may work</strong> {item.why}</p>}
      {item.angle && <p><strong>Suggested angle</strong> {item.angle}</p>}
      {item.payoff && <p><strong>Payoff</strong> {item.payoff}</p>}
    </section>
    <div className="row wrap moment-actions">
      <button className="studio-button primary" type="button" onClick={() => { close(); open(request) }}>
        <Icon name="film" size={15} />Open recording</button>
      <button className="studio-button" type="button" onClick={() => {
        close(); draft('What happens from ' + clockPrecise(item.start) + ' to ' + clockPrecise(item.end) + '?', [item.video_id])
      }}><Icon name="chat" size={15} />Ask about this interval</button>
      {item.conversation_id && <a className="studio-button" href={page('chat', project, item.conversation_id)} onClick={close}>Open source chat</a>}
    </div>
  </Dialog>
}

export function Discover({ project, open, draft, allowCloud, allowSpeech, onSaved }: {
  project: ProjectDetails; open: (target: Seek) => void; draft: (text: string, sources?: string[]) => void
  allowCloud: boolean; allowSpeech: boolean; onSaved: () => void
}) {
  const { jobs } = useProcessing()
  const [mode, setMode] = useState<Mode>('moments')
  const [recordingFilter, setRecordingFilter] = useState(allRecordings)
  const [sort, setSort] = useState('default')
  const [evidenceFilter, setEvidenceFilter] = useState('all')
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [previewId, setPreviewId] = useState<string>()
  const [choosing, setChoosing] = useState(false)
  const [analysisWhole, setAnalysisWhole] = useState(true)
  const [analysisIds, setAnalysisIds] = useState<string[]>([])
  const [running, setRunning] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [lastRun, setLastRun] = useState<{ chatId: string; message: string }>()
  const pending = useRef<AbortController>(null)
  useEffect(() => () => pending.current?.abort(), [])
  const ready = project.videos.filter(video => chatReadiness(video, jobs[video.id])?.ready)
  const readyById = new Map(ready.map(video => [video.id, video]))
  const excluded = project.videos.length - ready.length
  const selected = readyById.has(recordingFilter) ? recordingFilter : allRecordings
  const isSpeech = mode === 'speech'
  const params = new URLSearchParams({ kind: mode, limit: '20' })
  if (selected !== allRecordings) params.set('video_id', selected)
  if (isSpeech) params.set('q', query)
  const route = ready.length && (!isSpeech || (selected !== allRecordings && query))
    ? projectPath(project.id) + '/discovery/workspace?' + params : null
  const readyKey = ready.map(video => video.id).sort().join(',')
  const result = useResource<{ items: Item[]; indexed_frames?: Item[] }>(route, 0, readyKey)
  const legacy = result.status === 404
  const legacyDiscovery = useResource<LegacyDiscovery>(legacy && (mode === 'moments' || mode === 'ideas')
    ? projectPath(project.id) + '/discovery?limit=20' : null, 0, readyKey)
  const legacySpeech = useResource<{ items: TranscriptMatch[] }>(legacy && isSpeech && selected !== allRecordings && query
    ? sourcePath(selected) + '/transcript?' + new URLSearchParams({ q: query, limit: '20' }) : null)
  function legacyItem(row: LegacyMoment) {
    const frame = row.evidence.find(ref => ref.kind === 'frame' && ref.time !== undefined &&
      row.start <= ref.time && ref.time < row.end)
    return { ...row, description: row.text, preview_frame: frame && { ...frame, cited: true } }
  }
  let items = result.data?.items ?? []
  if (legacy) {
    if (mode === 'moments') items = (legacyDiscovery.data?.significant ?? []).map(({ record }) => legacyItem(record))
    if (mode === 'ideas') items = (legacyDiscovery.data?.short_form ?? []).flatMap(({ title, why, angle, citations }) => {
      const [record] = citations
      return record ? [{ ...legacyItem(record), title, why, angle }] : []
    })
    if (isSpeech) items = (legacySpeech.data?.items ?? []).map(line => ({
      ...line, video_id: selected, kind: 'transcript_match', description: line.text,
      evidence: [{ ...line, kind: 'transcript' }],
    }))
  }
  const entries = items.flatMap(item => {
    const recording = readyById.get(item.video_id)
    return recording && (selected === allRecordings || selected === item.video_id)
      && !['transcript', 'source_utterances'].includes(item.kind) ? [{ item, recording }] : []
  })
  const visible = entries.filter(({ item }) => isSpeech || evidenceFilter === 'all' || item.evidence.some(ref => ref.kind === evidenceFilter))
  if (sort === 'time') visible.sort((a, b) => a.recording.position - b.recording.position || a.item.start - b.item.start)
  if (sort === 'duration') visible.sort((a, b) => (a.item.end - a.item.start) - (b.item.end - b.item.start))
  const featured = mode === 'moments' && sort === 'default' && visible.length >= 4
    ? visible.find(({ item }) => item.kind === 'verified_event' && item.preview_frame?.cited) : undefined
  const frames = (result.data?.indexed_frames ?? []).flatMap(item => {
    const recording = readyById.get(item.video_id)
    return recording && (selected === allRecordings || selected === item.video_id) ? [{ item, recording }] : []
  })
  const preview = [...visible, ...frames].find(({ item }) => entryKey(item) === previewId)
  const recordingOptions = [
    ...(isSpeech ? [] : [{ id: allRecordings, name: 'All ready recordings' }]),
    ...ready.map(recording => ({ id: recording.id, name: recordingName(recording) })),
  ]
  const targets = selected === allRecordings ? ready.map(recording => recording.id) : [selected]
  const canAsk = targets.length > 0 && (targets.length <= 64 || targets.length === project.videos.length)
  const analysisSources = analysisWhole ? ready.map(recording => recording.id) : analysisIds.filter(id => readyById.has(id))
  const projectScope = analysisWhole && !excluded

  async function analyze() {
    if (!allowCloud || !analysisSources.length || (!projectScope && analysisSources.length > 64) || pending.current) return
    const abort = new AbortController()
    pending.current = abort
    setChoosing(false)
    setRunning(true)
    setAnalysisError('')
    setLastRun(undefined)
    try {
      const scope = projectScope ? 'project' : analysisSources.length === 1 ? 'video' : 'selected'
      const chat = await api<Conversation>(chatPath(project.id), {
        name: 'Discover moments', scope, video_ids: projectScope ? [] : analysisSources, include_transcripts: allowSpeech,
      }, 'POST', abort.signal)
      onSaved()
      const turn = await api<Turn>(chatPath(project.id, chat.id) + '/messages', {
        text: 'Identify five distinct significant moments from the selected footage. Explain what changed using the cited evidence.',
        cloud: true,
      }, 'POST', abort.signal)
      setLastRun({ chatId: chat.id, message: turn.assistant.notice || turn.assistant.answer })
      setRecordingFilter(analysisSources.length === 1 ? analysisSources[0] : allRecordings)
      setEvidenceFilter('all')
      result.refresh()
      onSaved()
    } catch (error) {
      if (!abort.signal.aborted) setAnalysisError(errorMessage(error))
    } finally {
      pending.current = null
      if (!abort.signal.aborted) setRunning(false)
    }
  }

  function chooseAnalysis() {
    setAnalysisWhole(selected === allRecordings)
    setAnalysisIds(selected === allRecordings ? [] : [selected])
    setChoosing(true)
  }

  return <div className="studio-page discovery-page">
    <header className="page-heading row spread wrap">
      <div><h1>Discover</h1><p>Browse your footage by moment, clip idea, or line of speech.</p></div>
      {mode === 'moments' && <button className="studio-button primary" type="button" disabled={!ready.length || running || legacy}
        onClick={chooseAnalysis}><Icon name={running ? 'activity' : 'spark'} />{running ? 'Reviewing evidence…' : 'Discover moments'}</button>}
      {mode === 'ideas' && <button className="studio-button primary" type="button" disabled={!canAsk} onClick={() => draft(
        'Suggest three distinct Shorts, each 30 to 55 seconds, with a hook and payoff.',
        selected === allRecordings && !excluded ? undefined : targets,
      )}><Icon name="scissors" />Ask for Shorts</button>}
    </header>
    <nav className="discovery-tabs" aria-label="Discovery results">
      {tabs.map(tab => <button type="button" key={tab.value} aria-pressed={mode === tab.value}
        onClick={() => { setMode(tab.value); setPreviewId(undefined); setSort('default'); setEvidenceFilter('all') }}>{tab.name}</button>)}
    </nav>
    {excluded > 0 && <div className="discovery-readiness row spread wrap">
      <p><Icon name="clock" size={15} /> {excluded} {excluded === 1 ? 'recording is' : 'recordings are'} still getting ready for discovery.</p>
      <a href={page('processing', project.id)}>View recording status</a>
    </div>}
    {ready.length > 0 && <div className="discovery-controls row wrap">
      <Select label="Recording" value={isSpeech && selected === allRecordings ? '' : selected} options={recordingOptions}
        placeholder="Choose a recording" icon="film" onChange={value => { setRecordingFilter(value); setPreviewId(undefined) }} />
      {isSpeech ? <form className="row discovery-search" onSubmit={event => { event.preventDefault(); setQuery(search.trim()) }}>
        <SearchField value={search} onChange={event => setSearch(event.target.value)} maxLength={200}
          placeholder="Find words in the transcript" aria-label="Search transcript matches" />
        <button className="studio-button" disabled={selected === allRecordings || !search.trim()}>Search</button>
      </form> : mode !== 'frames' && <Select label="Evidence filter" value={evidenceFilter} options={[
        { id: 'all', name: 'All evidence' }, { id: 'frame', name: 'Visual evidence' }, { id: 'transcript', name: 'Speech evidence' },
      ]} onChange={setEvidenceFilter} />}
      <Select label="Sort results" value={sort} options={[
        { id: 'default', name: mode === 'reviewed' ? 'Recently reviewed' : isSpeech ? 'Match order' : 'Index order' },
        { id: 'time', name: 'Source order' }, { id: 'duration', name: 'Shortest first' },
      ]} onChange={setSort} />
    </div>}
    {mode === 'ideas' && ready.length > 0 && <p className="workspace-note">Ideas point to source intervals. Ask for Shorts to request reviewed cuts.</p>}
    {mode === 'frames' && <p className="workspace-note">Browse frames sampled during indexing, including detected changes. Play the recording to see what happened.</p>}
    {mode === 'moments' && <div aria-live="polite">
      {running && <p className="workspace-note">Reviewing indexed evidence in the selected recordings.</p>}
      <Problem message={analysisError} />
      {lastRun && <p className="workspace-note">{lastRun.message}{' '}
        <a href={page('chat', project.id, lastRun.chatId)}>Open analysis chat</a></p>}
    </div>}
    <Problem message={legacy ? legacyDiscovery.error || legacySpeech.error : result.error} />
    {legacy && (mode === 'reviewed' || mode === 'frames') && <p className="workspace-note">
      This view needs the current backend. You can open recordings and saved chats from the sidebar.
    </p>}
    {(result.loading || legacyDiscovery.loading || legacySpeech.loading) && <DiscoverySkeleton />}
    {featured && <DiscoveryCard entry={featured} mode={mode} featured onPreview={() => setPreviewId(entryKey(featured.item))} />}
    {!!visible.length && <div className="discovery-grid">
      {visible.filter(entry => entry !== featured).map(entry => <DiscoveryCard key={entryKey(entry.item)}
        entry={entry} mode={mode} onPreview={() => setPreviewId(entryKey(entry.item))} />)}
    </div>}
    {!ready.length ? <Empty title={project.videos.length ? 'Discovery is waiting for ready recordings' : 'No recordings in this project'} />
      : !route ? <Empty icon="search" title="Search a recording’s transcript"><p>Choose a recording and enter words to find.</p></Empty>
        : (result.data || legacyDiscovery.data || legacySpeech.data) && !visible.length && <Empty icon={isSpeech ? 'search' : 'film'} title={
          entries.length ? 'No results match the evidence filter' : mode === 'reviewed' ? 'No current reviewed cuts'
            : isSpeech ? 'No transcript matches' : mode === 'ideas' ? 'No indexed Shorts ideas'
              : mode === 'frames' ? 'No sampled frames available' : 'No moments identified yet'
        }>{mode === 'reviewed' && <p>Reviewed cuts from saved chats appear here while their evidence is current.</p>}
          {mode === 'moments' && !entries.length && <p>Browse indexed frames or search the transcript. Use Discover moments to ask AI to review indexed descriptions and speech.</p>}
        </Empty>}
    {mode === 'moments' && !!frames.length && <section className="indexed-frame-section" aria-labelledby="indexed-frame-heading">
      <header className="row spread wrap">
        <h2 id="indexed-frame-heading">Indexed frames</h2>
        <button type="button" className="studio-button" onClick={() => setMode('frames')}>Browse indexed frames</button>
      </header>
      <div className="discovery-grid">{frames.map(entry => <DiscoveryCard key={entryKey(entry.item)}
        entry={entry} mode="frames" onPreview={() => setPreviewId(entryKey(entry.item))} />)}</div>
    </section>}
    {preview && <MomentPreview key={entryKey(preview.item)} entry={preview}
      mode={frames.includes(preview) ? 'frames' : mode}
      project={project.id} close={() => setPreviewId(undefined)} open={open} draft={draft} />}
    {choosing && <SourceChooser project={project.id} recordings={project.videos} whole={analysisWhole}
      selected={analysisIds} setWhole={setAnalysisWhole} toggle={id => setAnalysisIds(ids =>
        ids.includes(id) ? ids.filter(item => item !== id) : [...ids, id])}
      onClose={() => setChoosing(false)} onPreview={id => open({ sourceId: id, start: 0 })}
      title="Discover moments" scopeLabel="Discovery scope" footer={<>
        <p className="workspace-note">{legacy ? 'Start the current backend to save discoveries here.'
          : !allowCloud ? 'Enable cloud reasoning and indexed context sharing in Settings to run this analysis.'
            : analysisSources.length > 64 && !projectScope ? 'Select up to 64 ready recordings or the entire project.'
              : allowSpeech ? 'Your AI provider reviews indexed context, including authorized speech. Usage may be billed. Supported moments are saved to this project.'
                : 'Your AI provider reviews indexed visual context. Usage may be billed. Supported moments are saved to this project.'}</p>
        <div className="row spread wrap">
          {!allowCloud && <a className="studio-button" href={page('settings', project.id)}>Open Settings</a>}
          <button type="button" className="studio-button primary"
            disabled={!allowCloud || legacy || !analysisSources.length || (!projectScope && analysisSources.length > 64)}
            onClick={() => void analyze()}>Analyze {analysisSources.length} {analysisSources.length === 1 ? 'recording' : 'recordings'}</button>
        </div>
      </>} />}
  </div>
}
