import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails } from '../api'
import { AnswerText } from '../AnswerText'
import { cloudBlocker, Composer, ReasoningMode } from './Composer'
import type { CloudAccess } from './Composer'
import { chatPath, clock, clockPrecise, recordingName, useResource } from './data'
import type { Citation, Seek, Session, Turn } from './data'
import { Empty, Icon, Problem, Skeleton, SkeletonRows, Tooltip } from './ui'
import { VideoWorkspace, VideoWorkspaceLoading } from './VideoWorkspace'
import { chatReadiness, useProcessing } from './processingState'
import { page } from './route'
import { MediaFrame } from './MediaFrame'
import { ExplorerSplit } from './ExplorerSplit'
import { ConversationActions } from './ConversationActions'
import { groupEvidenceMoments } from './evidenceMoments'

import { chatRequest, discardChatRequest, dismissChatRequest, queueQuestion, reasoningPreference, rememberReasoning, restoreChatRequest, runChatRequest,
  stopChatRequest, useChatRequests } from './chatRequests'
import type { Anchor } from './chatRequests'

function EvidenceImage({ cite }: { cite: Pick<Citation, 'evidence' | 'video_id' | 'start' | 'end'> }) {
  const frame = cite.evidence?.find(item => item.kind === 'frame' && item.time !== undefined
    && Math.abs(item.time - cite.start) <= 350_000)
  return <span className="evidence-image">
    <MediaFrame frame={frame} playback={{ sourceId: cite.video_id, at: cite.start }} />
    {cite.end > cite.start && <span className="evidence-duration" title="Duration">{clockPrecise(cite.end - cite.start)}</span>}
  </span>
}

function CiteTile({ cite, seek, follow, focused, tileRef }: {
  cite: Citation; seek: (target: Seek) => void; follow?: () => void; focused: boolean;
  tileRef?: (node: HTMLDivElement | null) => void
}) {
  return <div className="evidence-card" ref={tileRef}>
    <button className="evidence-jump" type="button" disabled={!cite.playback_available}
      onClick={() => seek({ sourceId: cite.video_id, start: cite.start })}
      aria-label={'Jump to ' + cite.filename + ' at ' + clock(cite.start)}>
      <EvidenceImage cite={cite} />
      <span className="evidence-description">
        <span className="evidence-time"><Icon name="play" size={13} /> {clockPrecise(cite.start)}–{clockPrecise(cite.end)}
          {cite.label && <span className="evidence-label">[{cite.label}]</span>}</span>
        <strong className="truncate" title={cite.filename}>{cite.filename}</strong>
        <span className="clamp-two">{cite.text}</span>
      </span>
    </button>
    {follow && <Tooltip label="Use evidence for follow-up"><button className="icon-button evidence-follow" type="button" aria-pressed={focused}
      onClick={follow} aria-label="Use evidence for follow-up"><Icon name="link" size={16} /></button></Tooltip>}
  </div>
}

function ChatTurn({ turn, anchor, seek, focus, activity, reveal, names, retryLonger, retryLongerDisabled }: {
  turn: Turn; anchor?: Anchor; seek: (target: Seek) => void; focus: (anchor: Anchor) => void; activity?: ReactNode;
  reveal: (node: HTMLElement | null) => void; names: Map<string, string>;
  retryLonger?: () => void; retryLongerDisabled?: boolean
}) {
  const [expanded, setExpanded] = useState(false)
  const [copyStatus, setCopyStatus] = useState('')
  const added = useRef<HTMLDivElement | null>(null)
  const evidenceId = useId()
  useLayoutEffect(() => {
    if (expanded && added.current) reveal(added.current)
  }, [expanded, reveal])
  const { assistant, contract } = turn
  const citations = assistant.stale ? [] : assistant.citations ?? []
  const moments = groupEvidenceMoments(citations)
  const limits = [...new Set([...(contract?.limitations ?? []), assistant.notice, assistant.uncertainty].filter(Boolean))]
  const status = contract?.outcome === 'partial' ? 'Partial evidence'
    : contract?.outcome === 'insufficient_evidence' ? 'Insufficient evidence' : ''
  const clips = assistant.stale ? [] : assistant.recommendations ?? []
  const execution = assistant.execution
  const hybrid = execution?.mode === 'hybrid' || (!execution && ['deepseek', 'openai-compatible'].includes(assistant.mode ?? ''))
  const localFallback = !activity && execution?.mode === 'local' && execution?.requested_mode === 'hybrid'
    && execution?.fallback?.some(reason => reason === 'deadline' || reason === 'citation_validation')
  return <article className="chat-turn">
    <p className="user-question">{turn.user.text}</p>
    {activity}
    {(assistant.answer || citations.length > 0 || clips.length > 0) && <div className="answer-block">
      <header className="row answer-byline"><strong>AskYourFootage</strong>
        {status && <span className="answer-status">{status}</span>}</header>
      <div className="answer-prose"><AnswerText answer={assistant.answer} reference={label => {
        const citation = citations.find(item => item.label === label && item.playback_available)
        return citation ? { title: 'Jump to ' + citation.filename + ' at ' + clock(citation.start),
          open: () => seek({ sourceId: citation.video_id, start: citation.start }) } : undefined
      }} /></div>
      {localFallback && assistant.notice && <p className="workspace-note" role="status">{assistant.notice}</p>}
      {assistant.stale && <p className="workspace-note">Historical answer. Its evidence has changed.</p>}
      {!!clips.length && <div className="recommendations">{clips.map(clip => {
        const proof = contract?.suggested_cuts?.find(item =>
          item.source_id === clip.video_id && item.start === clip.start && item.end === clip.end)
        return <div className="recommendation" key={clip.video_id + ':' + clip.start + ':' + clip.end}>
          <button type="button" className="evidence-jump clip-jump" disabled={!proof?.playback_available}
            onClick={() => seek({ sourceId: clip.video_id, start: clip.start, end: clip.end, play: true })}>
            <EvidenceImage cite={{ ...clip, evidence: clip.evidence ?? [] }} />
            <span className="evidence-description">
              <span className="evidence-time"><Icon name="play" size={13} /> {clockPrecise(clip.start)}–{clockPrecise(clip.end)}</span>
              <strong className="clamp-two">{clip.title}</strong>
              {names.has(clip.video_id) && <span className="truncate">{names.get(clip.video_id)}</span>}
            </span>
          </button>
          {clip.description && <p>{clip.description}</p>}
          {clip.hook && <p><strong>Suggested hook</strong> {clip.hook}</p>}
          {clip.payoff && <p><strong>Payoff</strong> {clip.payoff}</p>}
          {clip.why && <p><strong>Why it works</strong> {clip.why}</p>}
        </div>
      })}</div>}
      {citations.length > 0 && <section className="answer-evidence" aria-label="Answer evidence">
        <div className="row spread"><h3>Evidence</h3>
          {moments.length > 4 && <button type="button" className="evidence-toggle" aria-expanded={expanded} aria-controls={evidenceId}
            onClick={() => { reveal(null); setExpanded(!expanded) }}>
            {expanded ? 'Show fewer' : 'Show all ' + moments.length}<Icon name="chevron" size={14} /></button>}</div>
        <div className="evidence-list" id={evidenceId}>{(expanded ? moments : moments.slice(0, 4)).map((moment, position) => {
          const lead = moment.find(item => item.citation.playback_available) ?? moment[0]
          return <div className="evidence-moment" key={moment[0].index}
            ref={position === 4 ? node => { added.current = node } : undefined}>
            <CiteTile cite={lead.citation} seek={seek}
              follow={!activity && lead.index < 8 ? () => focus({ turn: turn.turn, index: lead.index }) : undefined}
              focused={anchor?.turn === turn.turn && anchor.index === lead.index} />
            {(moment.length > 1 || lead.citation.evidence.length > 1) && <details className="evidence-support">
              <summary>{moment.length > 1 ? moment.length + ' supporting references' : 'Supporting evidence'}</summary>
              <ul>{moment.map(({ citation, index }) => {
                const tracks = [...new Set(citation.evidence.flatMap(ref => ref.track === undefined ? [] : [ref.track]))]
                return <li key={index}>
                  <button type="button" className="evidence-toggle" disabled={!citation.playback_available}
                    onClick={() => seek({ sourceId: citation.video_id, start: citation.start })}>
                    {citation.label ? '[' + citation.label + '] ' : ''}{clockPrecise(citation.start)}–{clockPrecise(citation.end)}
                  </button>
                  <span>{citation.text}</span>
                  {tracks.length > 0 && <small>{tracks.length === 1 ? 'Audio track ' : 'Audio tracks '}{tracks.join(', ')}</small>}
                  {!activity && index < 8 && index !== lead.index && <Tooltip label="Use evidence for follow-up">
                    <button type="button" className="icon-button" aria-label="Use evidence for follow-up"
                      aria-pressed={anchor?.turn === turn.turn && anchor.index === index}
                      onClick={() => focus({ turn: turn.turn, index })}><Icon name="link" size={15} /></button>
                  </Tooltip>}
                  {citation.evidence.length > 1 && <ul className="evidence-source-refs">
                    {citation.evidence.map(ref => {
                      const at = ref.start ?? ref.time
                      return <li key={ref.id} data-evidence-id={ref.id}>
                        {at !== undefined && <button type="button" className="evidence-toggle" disabled={!citation.playback_available}
                          onClick={() => seek({ sourceId: citation.video_id, start: at })}>{clockPrecise(at)}</button>}
                        <span>{ref.kind === 'frame' ? 'Indexed frame' : ref.text || 'Transcript excerpt'}</span>
                        {ref.track !== undefined && <small>Audio track {ref.track}</small>}
                      </li>
                    })}
                  </ul>}
                </li>
              })}</ul>
            </details>}
          </div>
        })}</div>
      </section>}
      {!activity && <div className="answer-tools row wrap">
        {assistant.answer && <Tooltip label="Copy answer"><button className="icon-button copy-answer" type="button" aria-label="Copy answer"
          onClick={() => void navigator.clipboard.writeText(assistant.answer)
            .then(() => setCopyStatus('Copied'), () => setCopyStatus('Could not copy'))}>
          <Icon name={copyStatus === 'Copied' ? 'check' : 'copy'} size={15} /></button></Tooltip>}
        <span className="copy-status" role="status">{copyStatus}</span>
        {localFallback && retryLonger && <button className="studio-button" type="button" disabled={retryLongerDisabled}
          onClick={retryLonger}>Retry with longer budget</button>}
      {(execution || assistant.mode) && <details className="answer-limits">
        <summary>{hybrid ? 'Hybrid reasoning' : 'Local search'}{execution?.requested_mode === 'hybrid' && !hybrid ? ' · local fallback' : ''}</summary>
        <p>{citations.length} evidence {citations.length === 1 ? 'citation' : 'citations'}
          {assistant.elapsed_seconds !== undefined ? ' · ' + assistant.elapsed_seconds.toFixed(2) + ' s' : ''}</p>
        {execution?.requested_model && <p>{hybrid ? 'Requested model' : 'Configured model'} · {execution.requested_model}</p>}
        {!!execution?.reported_models.length && <p>Provider-reported model · {execution.reported_models.join(', ')}</p>}
        {execution?.usage && <p>{execution.usage.reported_input_tokens.toLocaleString()} input tokens · {execution.usage.reported_output_tokens.toLocaleString()} output tokens</p>}
        {execution?.estimated_usd !== undefined && <p>Estimated provider cost · ${execution.estimated_usd.toFixed(6)}</p>}
        {execution?.reused && <p>Reused a previously saved answer.</p>}
        {!!execution?.fallback.length && <p>Fallback · {execution.fallback.map(code => ({
          http_401: 'Provider rejected the API key', http_403: 'Provider denied access', http_402: 'Insufficient provider balance',
          rate_limit: 'Provider rate limit', authorization: 'Sharing permission is missing', provider_transport: 'Provider unavailable',
          provider_configuration: 'Provider configuration is inactive', provider_timeout: 'Provider timed out',
          no_supported_cloud_answer: 'Cloud reasoning produced no supported answer',
        }[code] ?? code.replaceAll('_', ' '))).join(', ')}</p>}
      </details>}
      {limits.length > 0 && <details className="answer-limits"><summary>Evidence notes</summary>
        {limits.map(note => <p key={note}>{note}</p>)}</details>}
      </div>}
    </div>}
  </article>
}

export function ChatWorkspace({ project, id, title, onChange, cloudAccess, chatWithReady }: {
  project: ProjectDetails; id: string; title?: string; onChange: () => void;
  cloudAccess?: CloudAccess; chatWithReady: (ids: string[]) => void
}) {
  const path = chatPath(project.id, id)
  const history = useResource<Session>(path)
  const [text, setText] = useState('')
  const [modeChoice, setCloud] = useState(() => reasoningPreference(project.id, id))
  const cloud = modeChoice ?? Boolean(cloudAccess?.defaultCloud)
  const [anchor, setAnchor] = useState<Anchor>()
  const [seek, setSeek] = useState<Seek>()
  const [explorer, setExplorer] = useState<'closed' | 'open' | 'hidden'>('closed')
  const [earlier, setEarlier] = useState<Session>()
  const [error, setError] = useState('')
  const [paging, setPaging] = useState(false)
  const [resolvingPending, setResolvingPending] = useState(false)
  const scrolling = useRef<HTMLDivElement>(null)
  const transcript = useRef<HTMLDivElement>(null)
  const followLatest = useRef(true)
  const [away, setAway] = useState(false)
  const explorerToggle = useRef<HTMLButtonElement>(null)
  useChatRequests()
  const { pending, running, stopping, preview, completed } = chatRequest(project.id, id)
  const session = history.data
  const sources = project.videos.filter(item => session?.scope === 'project' || session?.video_ids.includes(item.id))
  const names = new Map(sources.map(source => [source.id, recordingName(source)]))
  const reasoningBlocker = cloudBlocker(cloudAccess)
  const { jobs } = useProcessing()
  const readySources = sources.filter(item => chatReadiness(item, jobs[item.id])?.ready)
  const blocker = sources.find(item => !chatReadiness(item, jobs[item.id])?.ready)
  const ready = Boolean(session && sources.length && !blocker &&
    (session.scope === 'project' || session.video_ids.length === sources.length))
  const messages = new Map<number, Turn>()
  for (const turn of [...(earlier?.turns ?? []), ...(completed && session ? [completed] : []), ...(session?.turns ?? [])]) {
    messages.set(turn.turn, turn)
  }
  const turns = [...messages.values()].sort((a, b) => a.turn - b.turn)
  const latest = turns.at(-1)?.turn
  const evidence = turns.filter(turn => !turn.assistant.stale).flatMap(turn => [
    ...(turn.contract?.evidence ?? []), ...(turn.contract?.suggested_cuts ?? []),
  ])

  useEffect(() => {
    if (session?.pending_request) restoreChatRequest(project.id, id, session.pending_request)
  }, [project.id, id, session?.pending_request])

  useLayoutEffect(() => {
    const panel = scrolling.current
    const content = transcript.current
    if (!panel || !content) return
    const resize = new ResizeObserver(() => {
      if (followLatest.current) panel.scrollTop = panel.scrollHeight
      else if (panel.scrollHeight <= panel.clientHeight) setAway(false)
    })
    resize.observe(panel)
    resize.observe(content)
    return () => resize.disconnect()
  }, [])

  function observeScroll() {
    const panel = scrolling.current
    if (!panel) return
    const near = panel.scrollHeight - panel.clientHeight - panel.scrollTop <= 72
    followLatest.current = near
    setAway(!near)
  }

  const reveal = useCallback((node: HTMLElement | null) => {
    const panel = scrolling.current
    if (!panel) return
    followLatest.current = false
    if (!node) return
    const viewport = panel.getBoundingClientRect()
    const card = node.getBoundingClientRect()
    const delta = card.bottom > viewport.bottom - 12 ? card.bottom - viewport.bottom + 12
      : card.top < viewport.top ? card.top - viewport.top - 12 : 0
    setAway(panel.scrollHeight - panel.clientHeight - panel.scrollTop > 72)
    if (delta) panel.scrollBy({ top: delta, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
  }, [])

  function scrollToLatest() {
    const panel = scrolling.current
    if (!panel) return
    panel.scrollTo({ top: panel.scrollHeight, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth' })
  }

  useEffect(() => {
    if (completed) { history.refresh(); onChange() }
  }, [completed, history.refresh, onChange])

  useEffect(() => {
    if (pending && !running && session?.turns.some(turn => turn.request_id === pending.question.request_id)) {
      discardChatRequest(id)
    }
  }, [pending, running, session, id])

  async function send(query: string) {
    const question = query.trim()
    if (!question || !ready || running || resolvingPending) return
    setError('')
    try {
      if (pending) {
        setResolvingPending(true)
        await dismissChatRequest(project.id, id)
      }
      queueQuestion(project.id, id, question, !reasoningBlocker && cloud, anchor)
      followLatest.current = true
      setText('')
      setAnchor(undefined)
      void runChatRequest(project.id, id)
    } catch (error) {
      setError(errorMessage(error))
      if (pending) history.refresh()
    } finally { setResolvingPending(false) }
  }

  function retry() {
    if (pending && !running && (pending.creation || session)) {
      void runChatRequest(project.id, id, undefined, true)
    }
  }

  async function dismiss() {
    if (resolvingPending) return
    setResolvingPending(true)
    try {
      await dismissChatRequest(project.id, id)
      history.refresh()
    } catch (error) { setError(errorMessage(error)); history.refresh() }
    finally { setResolvingPending(false) }
  }

  async function retryLocally() {
    if (!pending || running || resolvingPending || !ready) return
    setResolvingPending(true)
    setError('')
    try {
      await dismissChatRequest(project.id, id)
      queueQuestion(project.id, id, pending.question.text, false, pending.question.anchor)
      void runChatRequest(project.id, id)
    } catch (error) {
      setError(errorMessage(error))
      history.refresh()
    } finally { setResolvingPending(false) }
  }

  function retryLonger(question: string) {
    if (!ready || running || resolvingPending || pending) return
    setError('')
    queueQuestion(project.id, id, question, true, undefined, true)
    followLatest.current = true
    void runChatRequest(project.id, id)
  }

  async function retryLongerPending() {
    if (!pending || running || resolvingPending || !ready || pending.creation) return
    setResolvingPending(true)
    setError('')
    try {
      await dismissChatRequest(project.id, id)
      queueQuestion(project.id, id, pending.question.text, pending.question.cloud, pending.question.anchor, true)
      followLatest.current = true
      void runChatRequest(project.id, id)
    } catch (error) {
      setError(errorMessage(error))
      history.refresh()
    } finally { setResolvingPending(false) }
  }

  async function stop() {
    try { await stopChatRequest(project.id, id) }
    catch (error) { setError(errorMessage(error)) }
  }

  async function loadEarlier(before: number) {
    setPaging(true)
    setError('')
    try {
      const response = await api<Session>(path + '?before=' + before)
      setEarlier(previous => ({ ...response, turns: [...response.turns, ...(previous?.turns ?? [])] }))
    } catch (error) { setError(errorMessage(error)) }
    finally { setPaging(false) }
  }

  const before = earlier ? earlier.next_before : session?.next_before
  const selectedCitation = anchor && messages.get(anchor.turn)?.assistant.citations[anchor.index]
  const explorerOpen = explorer === 'open'

  function showEvidence(target: Seek) {
    setSeek(target)
    setExplorer('open')
  }

  function closeExplorer() {
    setExplorer('hidden')
    explorerToggle.current?.focus()
  }

  function useCitation(reference: Anchor) {
    setAnchor(reference)
    const citation = messages.get(reference.turn)?.assistant.citations[reference.index]
    if (citation?.playback_available) showEvidence({ sourceId: citation.video_id, start: citation.start })
  }

  return <div className="chat-workspace">
    <header className="workspace-header"><div className="row workspace-breadcrumb"><Icon name="layers" />
      <span>{project.name}</span><span aria-hidden="true">/</span><h1>{title ?? session?.name ?? 'Conversation'}</h1></div>
      <div className="row workspace-header-actions">
        <span className="scope-pill"><Icon name="film" size={15} />{sources.length} {sources.length === 1 ? 'recording' : 'recordings'}</span>
        {session && <ConversationActions project={project.id} id={id} name={title ?? session.name} current
          changed={() => { history.refresh(); onChange() }} />}
        <Tooltip label={explorerOpen ? 'Hide video explorer' : 'Show video explorer'}>
          <button type="button" className="icon-button" ref={explorerToggle} aria-controls="chat-video-explorer"
            aria-expanded={explorerOpen} aria-label={explorerOpen ? 'Hide video explorer' : 'Show video explorer'}
            onClick={() => explorerOpen ? closeExplorer() : setExplorer('open')}><Icon name="explorer" size={18} /></button>
        </Tooltip>
      </div>
    </header>
    <ExplorerSplit id="chat-video-explorer" open={explorerOpen} close={closeExplorer}
      explorer={explorer !== 'closed' && (history.loading ? <VideoWorkspaceLoading />
        : <VideoWorkspace sources={sources} request={seek} evidence={evidence} visible={explorerOpen} />)}>
      <section className="chat-column" aria-label="Conversation">
        <div className="chat-scroll" ref={scrolling} onScroll={observeScroll} tabIndex={0}
          role="region" aria-label="Conversation messages">
          <div className="chat-transcript" ref={transcript}>
          {history.loading && <div className="conversation-loading">
            <Skeleton className="skeleton-question" /><SkeletonRows label="Loading conversation" rows={4} /></div>}
          {history.status === 404 && !pending ? <Empty icon="chat" title="Conversation not found">
            <a href={page('chat', project.id)}>Start a new chat</a>
          </Empty> : <Problem message={history.error} />}
          {typeof before === 'number' && <button type="button" className="studio-button" disabled={paging}
            onClick={() => void loadEarlier(before)}>{paging ? 'Loading…' : 'Load earlier messages'}</button>}
          {!history.loading && !history.error && !turns.length && !pending &&
            <Empty icon="chat" title="Start the conversation"><p>Ask a question about this footage to see the answer and its sources.</p></Empty>}
          {turns.map(turn => <ChatTurn key={turn.turn} turn={turn} anchor={anchor} seek={showEvidence}
            focus={useCitation} reveal={reveal} names={names}
            retryLonger={() => retryLonger(turn.user.text)}
            retryLongerDisabled={running || Boolean(pending) || resolvingPending} />)}
          {pending && <ChatTurn turn={{
            turn: (latest ?? 0) + 1, user: { text: pending.question.text }, contract: preview?.contract,
            assistant: { answer: preview?.answer ?? '', citations: preview?.citations ?? [],
              recommendations: preview?.recommendations },
          }} seek={showEvidence} focus={useCitation} reveal={reveal} names={names} activity={running
            ? <details className="chat-activity">
              <summary><Icon name="activity" size={14} /><span role="status">
                {stopping ? 'Stopping generation…' : preview?.activities.at(-1) ?? 'Connecting…'}
              </span></summary>
              {!!preview?.activities.length && <ol>{preview.activities.map((label, index) =>
                <li key={label + index}>{label}</li>)}</ol>}
            </details>
            : <div className="chat-readiness"><Problem message={pending.error || 'The response was interrupted.'} />
                <div className="row wrap">
                  {pending.retryable !== false && <button className="studio-button" type="button"
                    disabled={resolvingPending || (!pending.creation && !session)} onClick={retry}>Retry message</button>}
                  {pending.question.cloud && !pending.creation && <button className="studio-button" type="button"
                    disabled={!ready || resolvingPending} onClick={() => void retryLocally()}>Retry with Local search</button>}
                  {pending.question.cloud && !pending.creation && pending.retryable !== false &&
                    <button className="studio-button" type="button" disabled={!ready || resolvingPending}
                      onClick={() => void retryLongerPending()}>Retry with longer budget</button>}
                  <button className="studio-button" type="button" disabled={resolvingPending}
                    onClick={() => void dismiss()}>Dismiss pending message</button>
                </div>
              </div>} />}
          </div>
        </div>
        <div className="follow-up-box">
          {away && <Tooltip label="Scroll to latest message"><button type="button" className="icon-button chat-latest"
            aria-label="Scroll to latest message" onClick={event => {
              if (event.detail === 0) scrolling.current?.focus({ preventScroll: true })
              scrollToLatest()
            }}><Icon name="down" size={17} /></button></Tooltip>}
          <Problem message={error} />
          {blocker && <div className="chat-readiness">
            <p className="workspace-note" role="status">This conversation includes footage that isn’t ready for chat.
              {' '}{chatReadiness(blocker, jobs[blocker.id])?.blockers[0]?.reason ?? 'Checking readiness.'}</p>
            <div className="row wrap">
              <a className="studio-button" href={page('processing', project.id, blocker.id)}>View recording status</a>
              {readySources.length > 0 && <button type="button" className="studio-button"
                onClick={() => chatWithReady(readySources.map(source => source.id))}>New chat with ready recordings</button>}
            </div>
          </div>}
          {selectedCitation && <div className="anchor-strip row wrap"><Icon name="link" size={15} />
            <span>Following up from {clock(selectedCitation.start)}</span>
            <button type="button" className="studio-button" onClick={() => setText('What happened next?')}>What happened next?</button>
            <button type="button" className="icon-button" aria-label="Clear follow-up reference" onClick={() => setAnchor(undefined)}>
              <Icon name="close" size={15} /></button></div>}
          <Composer text={text} setText={setText} submit={() => void send(text)} disabled={!ready || resolvingPending} busy={running}
            cancel={stopping ? undefined : () => void stop()} placeholder="Ask a follow-up about this footage…"
            mode={<ReasoningMode blocked={reasoningBlocker} cloud={cloud} disabled={running} onChange={value => {
              rememberReasoning(project.id, id, value)
              setCloud(value)
            }} />} />
        </div>
      </section>
    </ExplorerSplit>
  </div>
}
