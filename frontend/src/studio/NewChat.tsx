import { useState } from 'react'
import type { Project, ProjectDetails, Scope } from '../api'
import { api, errorMessage } from '../api'
import { chatPath } from './data'
import type { Conversation } from './data'
import { Composer } from './Composer'
import { RecordingTile } from './Recordings'
import { ProjectSelect } from './Shell'
import { Empty, Icon, Problem } from './ui'
import type { IconName } from './ui'

const prompts: { label: string; prompt: string; icon: IconName }[] = [
  { label: 'Find key moments', prompt: 'Find three distinct turning points and cite the evidence for each.', icon: 'search' },
  { label: 'Understand the footage', prompt: 'Give me a concise overview of what happened in the selected recordings.', icon: 'spark' },
  { label: 'Trace what changed', prompt: 'Summarize how the activity changes from the beginning to the end.', icon: 'layers' },
  { label: 'Suggest Shorts', prompt: 'Suggest three Shorts of 30 to 55 seconds with a hook and payoff.', icon: 'scissors' },
]

export type FirstMessage = { chatId: string; text: string; cloud: boolean }

export function NewChat({ project, projects, active, selectProject, addFootage, created, initialText = '',
  initialSources = [], allowCloud = false }: {
  project: string; projects: Project[]; active: ProjectDetails; selectProject: (id: string) => void;
  addFootage: (done: (ids: string[]) => void) => void; created: (first: FirstMessage) => void;
  initialText?: string; initialSources?: string[]; allowCloud?: boolean
}) {
  const [text, setText] = useState(initialText)
  const [ids, setIds] = useState(initialSources)
  const [whole, setWhole] = useState(!initialSources.length)
  const [cloud, setCloud] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const videos = active.videos
  const selected = videos.filter(source => ids.includes(source.id)).map(source => source.id)
  const scoped = whole ? videos : videos.filter(source => selected.includes(source.id))
  const blocker = scoped.find(source => source.readiness?.conversation.ready === false)
  const selectionTooLarge = !whole && selected.length > 64
  const scope: Scope = whole ? 'project' : selected.length === 1 ? 'video' : 'selected'

  async function submit() {
    const query = text.trim()
    if (!query || !scoped.length || blocker || selectionTooLarge || busy) return
    setBusy(true)
    setError('')
    try {
      const name = query.split('\n')[0].slice(0, 88).trim()
      const chat = await api<Conversation>(chatPath(project), { name, scope, video_ids: whole ? [] : selected })
      created({ chatId: chat.id, text: query, cloud: allowCloud && cloud })
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  function select(id: string) {
    setWhole(false)
    setIds(values => values.includes(id) ? values.filter(value => value !== id) : [...values, id])
  }

  function openImport() {
    addFootage(imported => {
      setWhole(false)
      setIds(values => [...new Set([...values, ...imported])])
    })
  }

  return <div className="new-workspace">
    <header className="new-hero">
      <span className="hero-mark"><Icon name="play" size={29} /></span>
      <h1>Ask anything about your footage</h1>
      <p>Find moments, understand what happened, and jump straight to the evidence.</p>
      <div className="row hero-project">
        <ProjectSelect projects={projects} project={project} onChange={selectProject} />
        <span className="hero-count">{videos.length} {videos.length === 1 ? 'recording' : 'recordings'}</span>
      </div>
    </header>
    <section className="new-footage" aria-labelledby="new-footage-title">
      <div className="row spread wrap"><h2 id="new-footage-title">Select footage</h2>
        <div className="row">
          {videos.length > 0 && <button type="button" className="studio-button" aria-pressed={whole}
            onClick={() => setWhole(!whole)}>Entire project</button>}
          <button type="button" className="studio-button" onClick={openImport}><Icon name="upload" size={15} /> Add footage</button>
        </div>
      </div>
      {videos.length ? <div className="footage-grid">
        {videos.map(source => <RecordingTile key={source.id} recording={source} selected={whole || selected.includes(source.id)}
          onClick={() => select(source.id)} />)}
      </div> : <Empty title="This project has no footage">
        <p>Add existing recordings from your computer to start a conversation.</p></Empty>}
    </section>
    <div className="new-composer">
      <Composer text={text} setText={setText} submit={() => void submit()} busy={busy}
        disabled={!scoped.length || Boolean(blocker) || selectionTooLarge} placeholder="Ask a question about your recordings…">
        <span className="scope-pill"><Icon name={whole ? 'layers' : 'film'} size={15} />
          {whole ? 'Entire project' : selected.length ? selected.length + (selected.length === 1 ? ' recording' : ' recordings') : 'Select recordings'}
        </span>
        {allowCloud ? <label className="scope-pill"><input type="checkbox" checked={cloud}
          onChange={event => setCloud(event.target.checked)} />Use cloud reasoning</label>
          : <span className="scope-pill"><Icon name="shield" size={15} />Local search</span>}
      </Composer>
      <Problem message={error} />
      {selectionTooLarge && <p className="workspace-note" role="status">Select up to 64 recordings or use the entire project.</p>}
      {blocker && <p className="studio-muted workspace-note" role="status">
        {blocker.display_name || blocker.filename} · {blocker.readiness?.conversation.blockers[0]?.reason ?? 'Preparing for chat.'}
      </p>}
    </div>
    <section className="new-suggestions" aria-label="Try asking">
      <h2>Try asking</h2>
      <div className="prompt-grid">{prompts.map(item => <button key={item.label} type="button" className="prompt-card"
        onClick={() => setText(item.prompt)}><Icon name={item.icon} /><span>{item.label}</span><Icon name="arrow" size={15} /></button>)}</div>
    </section>
  </div>
}
