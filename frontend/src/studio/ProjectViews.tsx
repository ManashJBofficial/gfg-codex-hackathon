import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import type { Conversation } from './data'
import { RecordingTile } from './Recordings'
import { page } from './route'
import { Dialog, Empty, Icon, Problem } from './ui'
import { useFeedback } from './feedback'
import { chatReadiness, useProcessing } from './processingState'

export function Projects({ project, projects, chats, choose, add, startChat }: {
  project: ProjectDetails; projects: Project[]; chats: Conversation[]; choose: (id: string) => void;
  add: () => void; startChat: () => void
}) {
  const [creating, setCreating] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const notify = useFeedback()
  const { jobs } = useProcessing()
  const ready = project.videos.filter(video => chatReadiness(video, jobs[video.id])?.ready).length
  return <div className="studio-page">
    <header className="page-heading row spread wrap">
      <div><h1>Projects</h1><p>Organize related footage and keep its conversations together.</p></div>
      <button type="button" className="studio-button primary" onClick={() => setCreating(true)}><Icon name="plus" />New project</button>
    </header>
    <div className="project-options" aria-label="Switch project">{projects.map(item => <button key={item.id} type="button"
      className="studio-button" aria-pressed={item.id === project.id} onClick={() => choose(item.id)}>
      <Icon name="layers" size={16} /><span title={item.name}>{item.name}</span></button>)}</div>
    <section className="studio-section">
      <div className="row spread wrap">
        <div><h2>{project.name}</h2>{project.description && <p className="studio-muted">{project.description}</p>}
          {project.videos.length > 0 && <p className="workspace-note">{ready} of {project.videos.length} ready to chat</p>}</div>
        <div className="row wrap"><button type="button" className="studio-button" onClick={add}><Icon name="upload" />Add recordings</button>
          {ready > 0 ? <button type="button" className="studio-button primary" onClick={startChat}><Icon name="chat" />
            {ready < project.videos.length ? 'Chat with ready recordings' : 'Open project chat'}</button>
            : project.videos.length > 0 && <a className="studio-button" href={page('processing', project.id)}>View processing</a>}</div>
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
          notify('Project created')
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
