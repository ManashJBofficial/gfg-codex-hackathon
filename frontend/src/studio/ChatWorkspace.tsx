import { useEffect, useRef, useState } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails } from '../api'
import { AnswerText } from '../AnswerText'
import { Composer } from './Composer'
import { chatPath, clock, recordingName, useResource } from './data'
import type { Citation, Seek, Session, Turn } from './data'
import type { FirstMessage } from './NewChat'
import { Checkbox, Empty, Icon, Problem, Skeleton, SkeletonRows, Tooltip } from './ui'
import { VideoWorkspace, VideoWorkspaceLoading } from './VideoWorkspace'
import { chatReadiness, useProcessing } from './processingState'
import { page } from './route'
import { MediaFrame } from './MediaFrame'
import { ExplorerSplit } from './ExplorerSplit'

type Anchor = { turn: number; index: number }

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

function ChatTurn({ turn, anchor, seek, focus }: {
  turn: Turn; anchor?: Anchor; seek: (target: Seek) => void; focus: (anchor: Anchor) => void
}) {
  const [expanded, setExpanded] = useState(false)
  const { assistant, contract } = turn
  const citations = assistant.stale ? [] : assistant.citations ?? []
  const limits = [...new Set([...(contract?.limitations ?? []), assistant.notice, assistant.uncertainty].filter(Boolean))]
  const status = contract?.outcome === 'partial' ? 'Partial evidence'
    : contract?.outcome === 'insufficient_evidence' ? 'Insufficient evidence' : ''
  const clips = assistant.stale ? [] : assistant.recommendations ?? []
  return <article className="chat-turn">
    <p className="user-question">{turn.user.text}</p>
    <div className="answer-block">
      <header className="row"><span className="answer-mark"><Icon name="play" size={15} /></span><strong>AskYourFootage</strong>
        {status && <span className="answer-status">{status}</span>}</header>
      <div className="answer-prose"><AnswerText answer={assistant.answer} reference={label => {
        const citation = citations.find(item => item.label === label && item.playback_available)
        return citation ? { title: 'Jump to ' + citation.filename + ' at ' + clock(citation.start),
          open: () => seek({ sourceId: citation.video_id, start: citation.start }) } : undefined
      }} /></div>
      {assistant.stale && <p className="workspace-note">Historical answer. Its evidence has changed.</p>}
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
            follow={index < 8 ? () => focus({ turn: turn.turn, index }) : undefined}
            focused={anchor?.turn === turn.turn && anchor.index === index} />)}
      </section>}
    </div>
  </article>
}

export function ChatWorkspace({ project, id, first, usedFirst, onChange, allowCloud = false, chatWithReady }: {
  project: ProjectDetails; id: string; first?: FirstMessage; usedFirst: () => void; onChange: () => void;
  allowCloud?: boolean; chatWithReady: (ids: string[]) => void
}) {
  const path = chatPath(project.id, id)
  const history = useResource<Session>(path)
  const [text, setText] = useState(first?.text ?? '')
  const [cloud, setCloud] = useState(first?.cloud ?? false)
  const [anchor, setAnchor] = useState<Anchor>()
  const [seek, setSeek] = useState<Seek>()
  const [explorer, setExplorer] = useState<'closed' | 'open' | 'hidden'>('closed')
  const [earlier, setEarlier] = useState<Session>()
  const [sent, setSent] = useState<Turn[]>([])
  const [error, setError] = useState('')
  const [pendingText, setPendingText] = useState('')
  const [paging, setPaging] = useState(false)
  const scrolling = useRef<HTMLDivElement>(null)
  const explorerToggle = useRef<HTMLButtonElement>(null)
  const sending = useRef<AbortController | undefined>(undefined)
  const previousRequest = useRef<{ payload: string; id: string } | undefined>(undefined)
  const initial = useRef(false)
  const session = history.data
  const sources = project.videos.filter(item => session?.scope === 'project' || session?.video_ids.includes(item.id))
  const { jobs } = useProcessing()
  const readySources = sources.filter(item => chatReadiness(item, jobs[item.id])?.ready)
  const blocker = sources.find(item => !chatReadiness(item, jobs[item.id])?.ready)
  const ready = Boolean(session && sources.length && !blocker &&
    (session.scope === 'project' || session.video_ids.length === sources.length))
  const messages = new Map<number, Turn>()
  for (const turn of [...(earlier?.turns ?? []), ...(session?.turns ?? []), ...sent]) messages.set(turn.turn, turn)
  const turns = [...messages.values()].sort((a, b) => a.turn - b.turn)
  const latest = turns.at(-1)?.turn
  const evidence = turns.filter(turn => !turn.assistant.stale).flatMap(turn => [
    ...(turn.contract?.evidence ?? []), ...(turn.contract?.suggested_cuts ?? []),
  ])

  useEffect(() => () => sending.current?.abort(), [])
  useEffect(() => {
    const panel = scrolling.current
    if (panel) panel.scrollTop = panel.scrollHeight
  }, [latest, pendingText])

  async function send(query: string, requestedCloud = cloud) {
    const question = query.trim()
    if (!question || !ready || sending.current) return
    const abort = new AbortController()
    const useCloud = allowCloud && requestedCloud
    const memo = JSON.stringify([question, anchor, useCloud])
    const cachedRequest = previousRequest.current
    const request = cachedRequest?.payload === memo ? cachedRequest :
      { payload: memo, id: crypto.randomUUID() }
    previousRequest.current = request
    sending.current = abort
    setPendingText(question)
    setError('')
    try {
      const turn = await api<Turn>(path + '/messages', { text: question, anchor, cloud: useCloud,
        request_id: request.id }, 'POST', abort.signal)
      setSent(previous => [...previous, turn])
      setText('')
      setAnchor(undefined)
      previousRequest.current = undefined
      onChange()
    } catch (error) {
      if (!abort.signal.aborted) setError(errorMessage(error))
    } finally {
      sending.current = undefined
      setPendingText('')
    }
  }

  useEffect(() => {
    if (first?.chatId === id && ready && !initial.current) {
      initial.current = true
      usedFirst()
      if (text === first.text) void send(first.text, first.cloud)
    }
  // First-message handoff runs once for each mounted conversation.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [first, id, ready])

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
        <Tooltip label={explorerOpen ? 'Hide video explorer' : 'Show video explorer'}>
          <button type="button" className="icon-button" ref={explorerToggle} aria-controls="chat-video-explorer"
            aria-expanded={explorerOpen} aria-label={explorerOpen ? 'Hide video explorer' : 'Show video explorer'}
            onClick={() => explorerOpen ? closeExplorer() : setExplorer('open')}><Icon name="panel" size={18} /></button>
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
          <Problem message={history.error} />
          {typeof before === 'number' && <button type="button" className="studio-button" disabled={paging}
            onClick={() => void loadEarlier(before)}>{paging ? 'Loading…' : 'Load earlier messages'}</button>}
          {!history.loading && !history.error && !turns.length && !pendingText &&
            <Empty icon="chat" title="Start the conversation"><p>Ask a question about this footage to see the answer and its sources.</p></Empty>}
          {turns.map(turn => <ChatTurn key={turn.turn} turn={turn} anchor={anchor} seek={showEvidence} focus={useCitation} />)}
          {pendingText && <article className="chat-turn"><p className="user-question">{pendingText}</p>
            <p className="inline-activity" role="status"><Icon name="activity" size={15} />Searching the selected recordings…</p></article>}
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
          <Composer text={text} setText={setText} submit={() => void send(text)} disabled={!ready} busy={Boolean(pendingText)}
            cancel={() => sending.current?.abort()} placeholder="Ask a follow-up about this footage…">
            {allowCloud ? <Checkbox className="scope-pill" checked={cloud} disabled={Boolean(pendingText)}
              onChange={setCloud}>Use cloud reasoning</Checkbox>
              : <span className="scope-pill"><Icon name="shield" size={15} />Local search</span>}
          </Composer>
        </div>
      </section>
    </ExplorerSplit>
  </div>
}
