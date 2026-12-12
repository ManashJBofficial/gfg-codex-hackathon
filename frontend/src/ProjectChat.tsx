import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { api, errorMessage, timestamp } from './api'
import type { Scope, Source } from './api'
import { AnswerText } from './AnswerText'

type Citation = { id: string; video_id: string; filename: string; start: number; end: number; label?: string;
  text: string; playback_available: boolean }
type Turn = { turn: number; user: { text: string };
  assistant: { answer: string; stale: boolean; citations: Citation[]; notice?: string; uncertainty?: string;
    recommendations?: { title: string; video_id: string; start: number; end: number }[] } }
type Conversation = { id: string; name: string; scope: Scope; video_ids: string[] }
type History = Conversation & { turns: Turn[]; next_before: number | null }
type Anchor = { turn: number; index: number }
type Props = { project: string; current: string; scope: Scope; videoIds: string[]; sources: Source[];
  openCitation: (video: string, start: number, end?: number) => void }

export function ProjectChat({ project, current, scope, videoIds, sources, openCitation }: Props) {
  const root = '/projects/' + project + '/conversations'
  const [open, setOpen] = useState(false)
  const [chats, setChats] = useState<Conversation[]>([])
  const [active, setActive] = useState('')
  const [history, setHistory] = useState<History | null>(null)
  const [name, setName] = useState('')
  const [text, setText] = useState('')
  const [anchor, setAnchor] = useState<Anchor>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const chatSources = history?.scope === 'project' ? sources
    : sources.filter(source => history?.video_ids.includes(source.id))
  const blocked = chatSources.find(source => !source.readiness?.conversation.ready)
  const ready = !!history && chatSources.length > 0 && !blocked &&
    (history.scope === 'project' || chatSources.length === history.video_ids.length)

  useEffect(() => {
    if (!open) return
    let live = true
    void api<Conversation[]>(root).then(value => { if (live) setChats(value) })
      .catch(err => { if (live) setError(errorMessage(err)) })
    return () => { live = false }
  }, [open, root])

  useEffect(() => {
    if (!open || !active) return
    let live = true
    setHistory(null)
    setAnchor(undefined)
    setText('')
    void api<History>(root + '/' + active).then(value => { if (live) setHistory(value) })
      .catch(err => { if (live) setError(errorMessage(err)) })
    return () => { live = false }
  }, [active, open, root])

  async function action(fn: () => Promise<void>) {
    setBusy(true)
    setError('')
    try { await fn() } catch (err) { setError(errorMessage(err)) }
    finally { setBusy(false) }
  }

  function create(event: FormEvent) {
    event.preventDefault()
    if (!name.trim()) return
    void action(async () => {
      const ids = scope === 'video' ? [current] : scope === 'selected' ? videoIds : []
      const chat = await api<Conversation>(root, { name: name.trim(), scope, video_ids: ids })
      setChats(existing => [chat, ...existing])
      setActive(chat.id)
      setName('')
    })
  }

  function send(event: FormEvent) {
    event.preventDefault()
    if (!text.trim() || !ready) return
    void action(async () => {
      await api<Turn>(root + '/' + active + '/messages', { text: text.trim(), anchor })
      setHistory(await api<History>(root + '/' + active))
      setText('')
      setAnchor(undefined)
    })
  }

  return <details onToggle={event => setOpen(event.currentTarget.open)} className="status-action">
    <summary>Project chat</summary>
    <label>Conversation <select value={active} disabled={busy} onChange={event => setActive(event.target.value)}>
      <option value="">Choose a conversation</option>
      {chats.map(chat => <option key={chat.id} value={chat.id}>{chat.name}</option>)}
    </select></label>
    <form onSubmit={create} className="project-row">
      <label>New conversation name <input value={name} onChange={event => setName(event.target.value)} maxLength={100} required /></label>
      <button disabled={busy || (scope === 'selected' && !videoIds.length)}>Create in {scope} scope</button>
    </form>
    {history && <>
      <form key={history.id + history.name} onSubmit={event => {
        event.preventDefault()
        const value = String(new FormData(event.currentTarget).get('name') ?? '').trim()
        if (!value) return
        void action(async () => {
          const updated = await api<Conversation>(root + '/' + active, { name: value }, 'PATCH')
          setHistory(previous => previous && { ...previous, name: updated.name })
          setChats(existing => existing.map(chat => chat.id === updated.id ? { ...chat, name: updated.name } : chat))
        })
      }}>
        <label>Conversation name <input name="name" defaultValue={history.name} maxLength={100} required /></label>
        <button disabled={busy}>Rename</button>
      </form>
      <button type="button" disabled={busy || (scope === 'selected' && !videoIds.length)}
        onClick={() => void action(async () => {
          const ids = scope === 'video' ? [current] : scope === 'selected' ? videoIds : []
          await api(root + '/' + active + '/scope', { scope, video_ids: ids }, 'PATCH')
          setHistory(await api<History>(root + '/' + active))
          setAnchor(undefined)
        })}>Use current scope for this conversation</button>
      {history.next_before !== null && <button type="button" disabled={busy} onClick={() => void action(async () => {
        const previous = await api<History>(root + '/' + active + '?before=' + history.next_before)
        setHistory(value => value && { ...value, turns: [...previous.turns, ...value.turns], next_before: previous.next_before })
      })}>Load earlier messages</button>}
      <div aria-live="polite">{history.turns.map(turn =>
        <article key={turn.turn} className="result-clip">
          <strong>{turn.user.text}</strong>
          {turn.assistant.stale && <p className="muted">Historical answer. Search again for current evidence.</p>}
          <AnswerText answer={turn.assistant.answer} />
          {turn.assistant.notice && <small>{turn.assistant.notice}</small>}
          {turn.assistant.uncertainty && <small>{turn.assistant.uncertainty}</small>}
          {turn.assistant.recommendations?.map(clip => <p key={clip.video_id + clip.start + clip.title}>
            <button type="button" onClick={() => openCitation(clip.video_id, clip.start, clip.end)}>
              Play suggested clip · {clip.title} · {timestamp(clip.start)}–{timestamp(clip.end)}
            </button>
          </p>)}
          {!!turn.assistant.citations.length && <details open={!turn.assistant.recommendations?.length &&
            turn.assistant.citations.length <= 8}>
            <summary>Playable citations ({turn.assistant.citations.length})</summary>
            {turn.assistant.citations.map((cite, index) => <div key={cite.id + ':' + index}>
            <button type="button" disabled={!cite.playback_available}
              onClick={() => openCitation(cite.video_id, cite.start, cite.end)}>
              {cite.label && '[' + cite.label + '] '}{cite.filename} · {timestamp(cite.start)}–{timestamp(cite.end)}
            </button>
            <button type="button" aria-pressed={anchor?.turn === turn.turn && anchor.index === index}
              onClick={() => setAnchor({ turn: turn.turn, index })}>Use for follow-up</button>
          </div>)}</details>}
        </article>)}</div>
      <form onSubmit={send}>
        <label>Chat message <textarea value={text} onChange={event => setText(event.target.value)} maxLength={600} required /></label>
        {anchor && <button type="button" onClick={() => setAnchor(undefined)}>Clear citation focus</button>}
        {!ready && <p role="status">{blocked?.readiness?.conversation.blockers[0]?.reason
          ?? 'The conversation scope is unavailable or still processing.'}</p>}
        <button disabled={busy || !text.trim() || !ready}>Send</button>
      </form>
    </>}
    {error && <p role="alert" className="error">{error}</p>}
  </details>
}

type Discovery = { suggested_questions: { question: string; answer: string;
  citations: { id: string; video_id: string; start: number; end: number }[] }[] }

export function ProjectDiscovery({ project, openCitation }: Pick<Props, 'project' | 'openCitation'>) {
  const [result, setResult] = useState<Discovery>()
  const [error, setError] = useState('')
  return <details className="status-action" onToggle={event => {
    if (event.currentTarget.open) {
      setError('')
      void api<Discovery>('/projects/' + project + '/discovery?limit=6').then(setResult)
        .catch(err => setError(errorMessage(err)))
    }
  }}>
    <summary>Project discovery</summary>
    {result?.suggested_questions.map((item, index) => <article className="result-clip" key={index}>
      <strong>{item.question}</strong><p>{item.answer}</p>
      {item.citations.map(cite => <button key={cite.id} type="button"
        onClick={() => openCitation(cite.video_id, cite.start, cite.end)}>
        Play cited interval at {timestamp(cite.start)}
      </button>)}
    </article>)}
    {result?.suggested_questions.length === 0 && <p>Discovery questions appear when cited knowledge is indexed.</p>}
    {error && <p role="alert" className="error">{error}</p>}
  </details>
}
