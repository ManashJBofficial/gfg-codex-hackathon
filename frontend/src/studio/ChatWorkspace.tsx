import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails } from '../api'
import { AnswerText } from '../AnswerText'
import { cloudBlocker, Composer, ReasoningMode } from './Composer'
import type { CloudAccess } from './Composer'
import { chatPath, clock, recordingName, useResource } from './data'
import type { Citation, Seek, Session, Turn } from './data'
import { Confirm, Dialog, Empty, Icon, Problem, Skeleton, SkeletonRows, Tooltip } from './ui'
import { VideoWorkspace, VideoWorkspaceLoading } from './VideoWorkspace'
import { chatReadiness, useProcessing } from './processingState'
import { openPage, page } from './route'
import { MediaFrame } from './MediaFrame'
import { ExplorerSplit } from './ExplorerSplit'

import { chatRequest, discardChatRequest, dismissChatRequest, queueQuestion, reasoningPreference, rememberReasoning, restoreChatRequest, runChatRequest,
  stopChatRequest, useChatRequests } from './chatRequests'
import type { Anchor } from './chatRequests'

function CiteTile({ cite, seek, follow, focused }: {
  cite: Citation; seek: (target: Seek) => void; follow?: () => void; focused: boolean
}) {
  const frame = cite.evidence?.find(item => item.kind === 'frame')
  return <div className="evidence-card">
    <button className="evidence-jump" type="button" disabled={!cite.playback_available}
      onClick={() => seek({ sourceId: cite.video_id, start: cite.start })}
      aria-label={'Jump to ' + cite.filename + ' at ' + clock(cite.start)}>
      <span className="evidence-image"><MediaFrame frame={frame}
        speech={cite.evidence?.some(item => item.kind === 'transcript')} /></span>
      <span className="evidence-description">
        <span className="evidence-time"><Icon name="play" size={13} /> {clock(cite.start)}–{clock(cite.end)}
          {cite.label && <span className="evidence-label">[{cite.label}]</span>}</span>
        <strong className="truncate" title={cite.filename}>{cite.filename}</strong>
        <span className="clamp-two">{cite.text}</span>
      </span>
    </button>
    {follow && <Tooltip label="Use evidence for follow-up"><button className="icon-button evidence-follow" type="button" aria-pressed={focused}
      onClick={follow} aria-label="Use evidence for follow-up"><Icon name="link" size={16} /></button></Tooltip>}
  </div>
}

function ChatTurn({ turn, anchor, seek, focus, activity }: {
  turn: Turn; anchor?: Anchor; seek: (target: Seek) => void; focus: (anchor: Anchor) => void; activity?: ReactNode
}) {
  const [expanded, setExpanded] = useState(false)
  const { assistant, contract } = turn
  const citations = assistant.stale ? [] : assistant.citations ?? []
  const limits = [...new Set([...(contract?.limitations ?? []), assistant.notice, assistant.uncertainty].filter(Boolean))]
  const status = contract?.outcome === 'partial' ? 'Partial evidence'
    : contract?.outcome === 'insufficient_evidence' ? 'Insufficient evidence' : ''
  const clips = assistant.stale ? [] : assistant.recommendations ?? []
  const execution = assistant.execution
  const hybrid = execution?.mode === 'hybrid' || (!execution && ['deepseek', 'openai-compatible'].includes(assistant.mode ?? ''))
  return <article className="chat-turn">
    <p className="user-question">{turn.user.text}</p>
    {activity}
    {(assistant.answer || citations.length > 0 || clips.length > 0) && <div className="answer-block">
      <header className="row"><span className="answer-mark"><Icon name="play" size={15} /></span><strong>AskYourFootage</strong>
        {status && <span className="answer-status">{status}</span>}</header>
      <div className="answer-prose">{activity ? <p className="stream-answer">{assistant.answer}</p> : <AnswerText answer={assistant.answer} reference={label => {
        const citation = citations.find(item => item.label === label && item.playback_available)
        return citation ? { title: 'Jump to ' + citation.filename + ' at ' + clock(citation.start),
          open: () => seek({ sourceId: citation.video_id, start: citation.start }) } : undefined
      }} />}</div>
      {assistant.stale && <p className="workspace-note">Historical answer. Its evidence has changed.</p>}
      {!activity && (execution || assistant.mode) && <details className="answer-limits">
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
      {!!clips.length && <div className="recommendations">{clips.map(clip => {
        const proof = contract?.suggested_cuts?.find(item =>
          item.source_id === clip.video_id && item.start === clip.start && item.end === clip.end)
        return <div className="recommendation" key={clip.video_id + ':' + clip.start + ':' + clip.end}>
          <div className="row spread wrap"><strong>{clip.title}</strong><button type="button" className="studio-button"
            disabled={!proof?.playback_available}
            onClick={() => seek({ sourceId: clip.video_id, start: clip.start, end: clip.end, play: true })}>
            <Icon name="play" size={14} />{clock(clip.start)}–{clock(clip.end)}</button></div>
          {clip.description && <p>{clip.description}</p>}
          {clip.hook && <p><strong>Suggested hook</strong> {clip.hook}</p>}
          {clip.payoff && <p><strong>Payoff</strong> {clip.payoff}</p>}
          {clip.why && <p><strong>Why it works</strong> {clip.why}</p>}
        </div>
      })}</div>}
      {citations.length > 0 && <section className="answer-evidence" aria-label="Answer evidence">
        <div className="row spread"><h3>Evidence</h3>
          {citations.length > 4 && <button type="button" className="studio-button" aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}>{expanded ? 'Show fewer' : 'Show all ' + citations.length}</button>}</div>
        {(expanded ? citations : citations.slice(0, 4)).map((cite, index) =>
          <CiteTile key={cite.id + ':' + index} cite={cite} seek={seek}
            follow={!activity && index < 8 ? () => focus({ turn: turn.turn, index }) : undefined}
            focused={anchor?.turn === turn.turn && anchor.index === index} />)}
      </section>}
    </div>}
  </article>
}

export function ChatWorkspace({ project, id, onChange, cloudAccess, chatWithReady }: {
  project: ProjectDetails; id: string; onChange: () => void;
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
  const [editingTitle, setEditingTitle] = useState<string>()
  const [deleting, setDeleting] = useState(false)
  const [saving, setSaving] = useState(false)
  const [switchingMode, setSwitchingMode] = useState(false)
  const [actionError, setActionError] = useState('')
  const scrolling = useRef<HTMLDivElement>(null)
  const explorerToggle = useRef<HTMLButtonElement>(null)
  useChatRequests()
  const { pending, running, stopping, preview, completed } = chatRequest(project.id, id)
  const session = history.data
  const sources = project.videos.filter(item => session?.scope === 'project' || session?.video_ids.includes(item.id))
  const reasoningBlocker = cloudBlocker(cloudAccess, sources, session?.include_speech)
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

  useEffect(() => {
    const panel = scrolling.current
    if (panel) panel.scrollTop = panel.scrollHeight
  }, [latest, pending?.question.text, preview?.answer.length])

  useEffect(() => {
    if (completed) { history.refresh(); onChange() }
  }, [completed, history.refresh, onChange])

  useEffect(() => {
    if (pending && !running && session?.turns.some(turn => turn.request_id === pending.question.request_id)) {
      discardChatRequest(id)
    }
  }, [pending, running, session, id])

  function send(query: string) {
    const question = query.trim()
    if (!question || !ready || running || pending) return
    setError('')
    try {
      queueQuestion(project.id, id, question, !reasoningBlocker && cloud, anchor)
      setText('')
      setAnchor(undefined)
      void runChatRequest(project.id, id)
    } catch (error) {
      setError(errorMessage(error))
    }
  }

  async function changeTitle() {
    if (!editingTitle?.trim() || saving) return
    setSaving(true)
    setActionError('')
    try {
      await api(path, { name: editingTitle.trim() }, 'PATCH')
      setEditingTitle(undefined)
      history.refresh()
      onChange()
    } catch (error) { setActionError(errorMessage(error)) }
    finally { setSaving(false) }
  }

  async function remove() {
    if (saving || running) return
    setDeleting(false)
    setSaving(true)
    setError('')
    const locationAtDelete = location.href
    try {
      await api(path, undefined, 'DELETE')
      discardChatRequest(id)
      onChange()
      if (location.href === locationAtDelete) openPage('chat', project.id)
    } catch (error) { setError(errorMessage(error)) }
    finally { setSaving(false) }
  }

  function retry() {
    if (pending && !running && (pending.creation || session)) {
      void runChatRequest(project.id, id, undefined, true)
    }
  }

  async function dismiss() {
    try {
      await dismissChatRequest(project.id, id)
      history.refresh()
    } catch (error) { setError(errorMessage(error)) }
  }

  async function retryLocally() {
    if (!pending || running || switchingMode || !ready) return
    setSwitchingMode(true)
    setError('')
    try {
      await dismissChatRequest(project.id, id)
      rememberReasoning(project.id, id, false)
      setCloud(false)
      queueQuestion(project.id, id, pending.question.text, false, pending.question.anchor)
      void runChatRequest(project.id, id)
    } catch (error) {
      setError(errorMessage(error))
    } finally { setSwitchingMode(false) }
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
      <span>{project.name}</span><span aria-hidden="true">/</span><h1>{session?.name ?? 'Conversation'}</h1></div>
      <div className="row workspace-header-actions">
        <span className="scope-pill"><Icon name="film" size={15} />{sources.length} {sources.length === 1 ? 'recording' : 'recordings'}</span>
        {session && <details className="chat-actions">
          <summary className="icon-button" aria-label="Conversation actions"><span aria-hidden="true">···</span></summary>
          <div>
            <button type="button" className="studio-button" onClick={event => {
              event.currentTarget.closest('details')?.removeAttribute('open')
              setActionError('')
              setEditingTitle(session.name)
            }}>Rename conversation</button>
            <button type="button" className="studio-button" disabled={running || saving} onClick={event => {
              event.currentTarget.closest('details')?.removeAttribute('open')
              setDeleting(true)
            }}>Delete conversation</button>
          </div>
        </details>}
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
        <div className="chat-scroll" ref={scrolling} aria-live="polite">
          {history.loading && <div className="conversation-loading">
            <Skeleton className="skeleton-question" /><SkeletonRows label="Loading conversation" rows={4} /></div>}
          {history.status === 404 && !pending ? <Empty icon="chat" title="Conversation not found">
            <a href={page('chat', project.id)}>Start a new chat</a>
          </Empty> : <Problem message={history.error} />}
          {typeof before === 'number' && <button type="button" className="studio-button" disabled={paging}
            onClick={() => void loadEarlier(before)}>{paging ? 'Loading…' : 'Load earlier messages'}</button>}
          {!history.loading && !history.error && !turns.length && !pending &&
            <Empty icon="chat" title="Start the conversation"><p>Ask a question about this footage to see the answer and its sources.</p></Empty>}
          {turns.map(turn => <ChatTurn key={turn.turn} turn={turn} anchor={anchor} seek={showEvidence} focus={useCitation} />)}
          {pending && <ChatTurn turn={{
            turn: (latest ?? 0) + 1, user: { text: pending.question.text }, contract: preview?.contract,
            assistant: { answer: preview?.answer ?? '', citations: preview?.citations ?? [],
              recommendations: preview?.recommendations },
          }} seek={showEvidence} focus={useCitation} activity={running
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
                    disabled={switchingMode || (!pending.creation && !session)} onClick={retry}>Retry message</button>}
                  {pending.question.cloud && !pending.creation && <button className="studio-button" type="button"
                    disabled={!ready || switchingMode} onClick={() => void retryLocally()}>Use Local search</button>}
                  <button className="studio-button" type="button" disabled={switchingMode}
                    onClick={() => void dismiss()}>Dismiss pending message</button>
                </div>
              </div>} />}
        </div>
        <div className="follow-up-box">
          <Problem message={error} />
          {blocker && <div className="chat-readiness">
            <p className="workspace-note" role="status">This conversation includes footage that isn’t ready for chat.
              {' '}{chatReadiness(blocker, jobs[blocker.id])?.blockers[0]?.reason ?? 'Checking readiness.'}</p>
            <div className="row wrap">
              <a className="studio-button" href={page('processing', project.id, blocker.id)}>View processing</a>
              {readySources.length > 0 && <button type="button" className="studio-button"
                onClick={() => chatWithReady(readySources.map(source => source.id))}>New chat with ready recordings</button>}
            </div>
          </div>}
          {selectedCitation && <div className="anchor-strip row wrap"><Icon name="link" size={15} />
            <span>Following up from {clock(selectedCitation.start)}</span>
            <button type="button" className="studio-button" onClick={() => setText('What happened next?')}>What happened next?</button>
            <button type="button" className="icon-button" aria-label="Clear follow-up reference" onClick={() => setAnchor(undefined)}>
              <Icon name="close" size={15} /></button></div>}
          <Composer text={text} setText={setText} submit={() => send(text)} disabled={!ready || Boolean(pending)} busy={running}
            cancel={stopping ? undefined : () => void stop()} placeholder="Ask a follow-up about this footage…"
            mode={<ReasoningMode blocked={reasoningBlocker} cloud={cloud} disabled={running} onChange={value => {
              rememberReasoning(project.id, id, value)
              setCloud(value)
            }} />} />
        </div>
      </section>
    </ExplorerSplit>
    {editingTitle !== undefined && <Dialog title="Rename conversation" busy={saving} onClose={() => setEditingTitle(undefined)}>
      <form className="dialog-inner" onSubmit={event => { event.preventDefault(); void changeTitle() }}>
        <label>Conversation title<input autoFocus value={editingTitle} maxLength={100}
          onChange={event => setEditingTitle(event.target.value)} /></label>
        <Problem message={actionError} />
        <button className="studio-button primary" disabled={saving || !editingTitle.trim()}>Save title</button>
      </form>
    </Dialog>}
    {deleting && <Confirm title="Delete conversation?" message="This deletes the saved messages and their citations from this chat."
      action="Delete conversation" destructive onClose={() => setDeleting(false)} onAccept={() => void remove()} />}
  </div>
}
