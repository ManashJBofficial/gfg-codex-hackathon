import { useState } from 'react'
import type { Project, ProjectDetails, Scope } from '../api'
import { api, errorMessage } from '../api'
import { chatPath, recordingName } from './data'
import type { Conversation } from './data'
import { Composer } from './Composer'
import { RecordingTile } from './Recordings'
import { ProjectSelect } from './Shell'
import { Checkbox, Icon, Problem, SearchField } from './ui'
import type { IconName } from './ui'
import { chatReadiness, useProcessing } from './processingState'
import { page } from './route'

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
  addFootage: () => void; created: (first: FirstMessage) => void;
  initialText?: string; initialSources?: string[]; allowCloud?: boolean
}) {
  const [text, setText] = useState(initialText)
  const [ids, setIds] = useState(initialSources)
  const [whole, setWhole] = useState(!initialSources.length)
  const [cloud, setCloud] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('')
  const { jobs } = useProcessing()
  const videos = active.videos
  const readyVideos = videos.filter(source => chatReadiness(source, jobs[source.id])?.ready)
  const readyIds = new Set(readyVideos.map(source => source.id))
  const excluded = videos.filter(source => !readyIds.has(source.id))
  const visible = videos.length > 6 && filter.trim()
    ? videos.filter(source => recordingName(source).toLowerCase().includes(filter.trim().toLowerCase())) : videos
  const selected = (whole ? readyVideos : readyVideos.filter(source => ids.includes(source.id))).map(source => source.id)
  const scope: Scope = whole && !excluded.length ? 'project' : selected.length === 1 ? 'video' : 'selected'
  const selectionTooLarge = scope !== 'project' && selected.length > 64

  async function submit() {
    const query = text.trim()
    if (!query || !selected.length || selectionTooLarge || busy) return
    setBusy(true)
    setError('')
    try {
      const name = query.split('\n')[0].slice(0, 88).trim()
      const chat = await api<Conversation>(chatPath(project), { name, scope, video_ids: scope === 'project' ? [] : selected })
      created({ chatId: chat.id, text: query, cloud: allowCloud && cloud })
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  function select(id: string) {
    if (!readyIds.has(id)) return
    setWhole(false)
    setIds(values => values.includes(id) ? values.filter(value => value !== id) : [...values, id])
  }

  return <div className="new-workspace">
    <header className="new-hero">
      <div className="row hero-project">
        <ProjectSelect projects={projects} project={project} onChange={selectProject} />
        <span className="hero-count">{videos.length ? readyVideos.length + ' of ' + videos.length + ' ready to chat' : 'No recordings yet'}</span>
      </div>
      <h1>{videos.length ? 'Ask about your footage' : 'Start with a recording'}</h1>
      <p>{videos.length ? 'Find a moment, ask what happened, or follow a story across recordings.'
        : 'Choose a video from this computer. Once it’s indexed, you can search it, ask questions and jump to the evidence.'}</p>
    </header>
    {!videos.length ? <div className="first-import">
      <div className="first-import-symbol"><Icon name="film" size={25} /></div>
      <div><h2>Add footage to {active.name}</h2><p>Original recordings stay on this device.</p></div>
      <button type="button" className="studio-button primary" onClick={addFootage}><Icon name="plus" size={16} />Add footage</button>
    </div> : <>
    <section className="new-footage" aria-labelledby="new-footage-title">
      <div className="row spread wrap"><h2 id="new-footage-title">Footage in this chat</h2>
        <button type="button" className="studio-button" onClick={addFootage}><Icon name="plus" size={15} /> Add footage</button>
      </div>
      <div className="row spread wrap footage-controls">
        <div className="segmented" role="group" aria-label="Chat scope">
          <button type="button" aria-pressed={whole} onClick={() => setWhole(true)}>
            {excluded.length ? 'All ready recordings' : 'Entire project'}
          </button>
          <button type="button" aria-pressed={!whole} onClick={() => setWhole(false)}>Select recordings</button>
        </div>
        {videos.length > 6 && <SearchField value={filter} onChange={event => setFilter(event.target.value)}
          aria-label="Filter project recordings" placeholder="Filter recordings…" maxLength={200} />}
      </div>
      {visible.length ? <div className="footage-grid" aria-label="Project recordings">
        {visible.map(source => <RecordingTile key={source.id} recording={source} selected={!whole && selected.includes(source.id)}
          blockedInProject={readyIds.has(source.id) ? undefined : project} onClick={() => select(source.id)} />)}
      </div> : <p className="workspace-note" role="status">No recordings match the filter.</p>}
    </section>
    {excluded.length > 0 && <details className="scope-exclusions">
      <summary>{excluded.length} {excluded.length === 1 ? 'recording is' : 'recordings are'} excluded until ready</summary>
      <ul>{excluded.map(source => <li key={source.id}>
        <a href={page('processing', project, source.id)}>{recordingName(source)}</a>
        <span>{chatReadiness(source, jobs[source.id])?.blockers[0]?.reason ?? 'Checking readiness'}</span>
      </li>)}</ul>
    </details>}
    <div className="new-composer">
      <Composer inputId="new-question" text={text} setText={setText} submit={() => void submit()} busy={busy}
        disabled={!selected.length || selectionTooLarge} placeholder="Ask a question about your recordings…">
        <span className="scope-pill"><Icon name={whole ? 'layers' : 'film'} size={15} />
          {scope === 'project' ? 'Entire project' : selected.length
            ? selected.length + (selected.length === 1 ? ' ready recording' : ' ready recordings') : 'No ready recordings selected'}
        </span>
        {allowCloud ? <Checkbox className="scope-pill" checked={cloud} onChange={setCloud}>Use cloud reasoning</Checkbox>
          : <span className="scope-pill"><Icon name="shield" size={15} />Local search</span>}
      </Composer>
      <Problem message={error} />
      {selectionTooLarge && <p className="workspace-note" role="status">Select up to 64 ready recordings.</p>}
    </div>
    <section className="new-suggestions" aria-label="Try asking">
      <h2>Try asking</h2>
      <div className="prompt-grid">{prompts.map(item => <button key={item.label} type="button" className="prompt-card"
        onClick={() => { setText(item.prompt); document.getElementById('new-question')?.focus({ preventScroll: true }) }}>
        <Icon name={item.icon} size={15} /><span>{item.label}</span></button>)}</div>
    </section>
    </>}
  </div>
}
