import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Evidence, Project, ProjectDetails } from '../api'
import { clock, framePath, projectPath, recordingName, useResource } from './data'
import type { Conversation, Seek } from './data'
import { RecordingTile } from './Recordings'
import { page } from './route'
import { Dialog, Empty, Icon, Problem } from './ui'

export function Projects({ project, projects, chats, choose, add, startChat }: {
  project: ProjectDetails; projects: Project[]; chats: Conversation[]; choose: (id: string) => void;
  add: () => void; startChat: () => void
}) {
  const [creating, setCreating] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return <div className="studio-page">
    <header className="page-heading row spread wrap">
      <div><h1>Projects</h1><p>Organize related footage and keep its conversations together.</p></div>
      <button type="button" className="studio-button primary" onClick={() => setCreating(true)}><Icon name="plus" />New project</button>
    </header>
    <div className="project-options" aria-label="Switch project">{projects.map(item => <button key={item.id} type="button"
      className="studio-button" aria-pressed={item.id === project.id} onClick={() => choose(item.id)}>
      <Icon name="layers" size={16} />{item.name}</button>)}</div>
    <section className="studio-section">
      <div className="row spread wrap">
        <div><h2>{project.name}</h2>{project.description && <p className="studio-muted">{project.description}</p>}</div>
        <div className="row wrap"><button type="button" className="studio-button" onClick={add}><Icon name="upload" />Add recordings</button>
          <button type="button" className="studio-button primary" onClick={startChat}><Icon name="chat" />Open project chat</button></div>
      </div>
      {project.videos.length ? <div className="library-grid">{project.videos.map(recording =>
        <RecordingTile key={recording.id} recording={recording}
          onClick={() => { location.hash = page('recording', project.id, recording.id) }} />)}</div>
        : <Empty title="No recordings in this project" />}
    </section>
    <section className="studio-section"><h2>Project chats</h2>
      {chats.length ? chats.map(chat => <a className="nav-link" key={chat.id} href={page('chat', project.id, chat.id)}>
        <Icon name="chat" size={16} /><span>{chat.name}</span></a>) : <p className="studio-muted">No conversations yet.</p>}
    </section>
    {creating && <Dialog title="New project" onClose={() => { if (!busy) setCreating(false) }}>
      <form className="dialog-form" onSubmit={async event => {
        event.preventDefault()
        const data = new FormData(event.currentTarget)
        setBusy(true)
        setError('')
        try {
          const created = await api<Project>('/projects', {
            name: String(data.get('name') ?? '').trim(), description: String(data.get('description') ?? '').trim(),
            automatic_reasoning: false,
          })
          setCreating(false)
          choose(created.id)
        } catch (error) { setError(errorMessage(error)) }
        finally { setBusy(false) }
      }}>
        <label>Project name<input required maxLength={100} name="name" autoFocus /></label>
        <label>Description<textarea maxLength={1000} name="description" rows={3} /></label>
        <Problem message={error} />
        <button className="studio-button primary" disabled={busy}>Create project</button>
      </form>
    </Dialog>}
  </div>
}

type Moment = { id: string; video_id: string; start: number; end: number; title?: string; text: string; evidence: Evidence[] }
type Candidate = { title: string; why: string; angle?: string; citations: Moment[] }
type Discovery = { partial: boolean; significant: { record: Moment; why: string }[]; short_form: Candidate[] }

export function Discover({ project, open, draft }: {
  project: ProjectDetails; open: (target: Seek) => void; draft: (text: string, sources?: string[]) => void
}) {
  const [shorts, setShorts] = useState(false)
  const result = useResource<Discovery>(projectPath(project.id) + '/discovery?limit=12')
  const cards: Candidate[] = shorts ? result.data?.short_form ?? [] : result.data?.significant.map(item => ({
    title: item.record.title ?? item.record.text, why: item.why, citations: [item.record],
  })) ?? []

  return <div className="studio-page">
    <header className="page-heading row spread wrap"><div><h1>Discover</h1><p>Explore interesting moments and edit ideas from this project.</p></div>
      <button className="studio-button primary" type="button" onClick={() =>
        draft('Suggest three distinct Shorts, each 30 to 55 seconds, with a hook and payoff.')}>
        <Icon name="scissors" />Ask for Shorts</button></header>
    <div className="segmented"><button type="button" aria-pressed={!shorts} onClick={() => setShorts(false)}>Key moments</button>
      <button type="button" aria-pressed={shorts} onClick={() => setShorts(true)}>Shorts ideas</button></div>
    {shorts && <p className="workspace-note">These are indexed ideas. Open chat to request reviewed cuts.</p>}
    {result.data?.partial && <p className="workspace-note">Project knowledge is still being prepared.</p>}
    <Problem message={result.error} />
    {result.loading && <p role="status" className="studio-muted">Finding indexed moments…</p>}
    {!cards.length && result.data && <Empty icon="spark" title="No indexed moments yet"><p>Suggestions appear as recordings are indexed.</p></Empty>}
    <div className="discovery-grid">{cards.map((card, index) => {
      const moment = card.citations[0]
      const recording = project.videos.find(item => item.id === moment?.video_id)
      const frame = moment?.evidence?.find(ref => ref.kind === 'frame')
      return <article className="discovery-card" key={moment?.id ?? index}>
        <div className="discovery-image">{frame ? <img src={framePath(frame.id)} alt="" loading="lazy" /> : <Icon name="film" size={27} />}
          {moment && <span className="thumb-duration">{clock(moment.start)}–{clock(moment.end)}</span>}</div>
        <div className="discovery-copy">
          <h2>{card.title}</h2>
          {recording && <p className="studio-muted">{recordingName(recording)}</p>}
          <p>{shorts ? card.why : moment?.text}</p>
          {card.angle && <p className="studio-muted">{card.angle}</p>}
          <div className="row wrap">
            {moment && recording?.original_available && <button type="button" className="studio-button" onClick={() =>
              open({ sourceId: moment.video_id, start: moment.start })}><Icon name="play" size={15} />Jump to moment</button>}
            {moment && recording && <button type="button" className="studio-button"
              onClick={() => draft('What happened around ' + clock(moment.start) + '?', [recording.id])}>Ask about this</button>}
          </div>
        </div>
      </article>
    })}</div>
  </div>
}
