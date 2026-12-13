import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import { projectPath, recordingName } from './data'
import type { Conversation, Recording } from './data'
import { RecordingTile } from './Recordings'
import { page } from './route'
import { Confirm, Empty, Icon, Problem } from './ui'
import { useFeedback } from './feedback'
import { chatReadiness, useProcessing } from './processingState'
import { libraryProject, projectCoverage, ProjectEditor, projectLabel } from './ProjectEditor'
import { AddFromLibrary } from './ProjectMembership'

export function Projects({ project, projects, chats, choose, create, refresh, deleted, add, startChat }: {
  project: ProjectDetails; projects: Project[]; chats: Conversation[]; choose: (id: string) => void;
  create: () => void; refresh: () => void; deleted: (id: string) => void; add: () => void; startChat: () => void
}) {
  const [editing, setEditing] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [adding, setAdding] = useState(false)
  const [removing, setRemoving] = useState<Recording>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const notify = useFeedback()
  const { jobs } = useProcessing()
  const ready = project.videos.filter(video => chatReadiness(video, jobs[video.id])?.ready).length
  const builtIn = project.id === libraryProject
  async function deleteProject() {
    setBusy(true)
    setError('')
    try {
      await api(projectPath(project.id), undefined, 'DELETE')
      notify('Project deleted')
      deleted(project.id)
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }
  async function removeRecording(recording: Recording) {
    setBusy(true)
    setError('')
    try {
      await api(projectPath(project.id) + '/videos/' + encodeURIComponent(recording.id), undefined, 'DELETE')
      refresh()
      notify('Recording removed from project')
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }
  return <div className="studio-page">
    <header className="page-heading row spread wrap">
      <div><h1>Projects</h1><p>Organize related footage and keep its conversations together.</p></div>
      <button type="button" className="studio-button primary" onClick={create}><Icon name="plus" />Create project</button>
    </header>
    <div className="project-options" aria-label="Switch project">{projects.map(item => <button key={item.id} type="button"
      className="studio-button project-tile" aria-pressed={item.id === project.id} onClick={() => choose(item.id)}>
      <Icon name={item.id === libraryProject ? 'film' : 'layers'} size={17} />
      <span><strong className="truncate" title={projectLabel(item)}>{projectLabel(item)}</strong>
        <small>{projectCoverage(item)}</small></span>
    </button>)}</div>
    <Problem message={error} />
    <section className="studio-section">
      <div className="row spread wrap">
        <div><h2>{projectLabel(project)}</h2>{project.description && <p className="studio-muted">{project.description}</p>}
          {builtIn && <p className="workspace-note">Default chat workspace. Open Library to browse all imported recordings.</p>}
          {project.videos.length > 0 && <p className="workspace-note">{ready} of {project.videos.length} ready to chat</p>}</div>
        <div className="row wrap">
          <button type="button" className="studio-button" onClick={() => setAdding(true)}><Icon name="plus" size={16} />Add from Library</button>
          <button type="button" className="studio-button" onClick={add}><Icon name="upload" size={16} />Import into project</button>
          {ready > 0 ? <button type="button" className="studio-button primary" onClick={startChat}><Icon name="chat" />
            {ready < project.videos.length ? 'Chat with ready recordings' : 'Open project chat'}</button>
            : project.videos.length > 0 && <a className="studio-button" href={page('processing', project.id)}>View processing</a>}</div>
      </div>
      {project.videos.length ? <div className="library-grid">{project.videos.map(recording =>
        <div className="project-recording" key={recording.id}>
          <RecordingTile recording={recording} onClick={() => { location.hash = page('recording', project.id, recording.id) }} />
          <button type="button" className="studio-button" disabled={busy} onClick={() => setRemoving(recording)}
            aria-label={'Remove ' + recordingName(recording) + ' from project'}>Remove from project</button>
        </div>)}</div>
        : <Empty title="No recordings in this project" />}
    </section>
    <section className="studio-section"><h2>Project chats</h2>
      {chats.length ? chats.map(chat => <a className="nav-link" key={chat.id} href={page('chat', project.id, chat.id)}>
        <Icon name="chat" size={16} /><span>{chat.name}</span></a>) : <p className="studio-muted">No conversations yet.</p>}
    </section>
    {!builtIn && <section className="studio-section project-management">
      <h2>Project settings</h2>
      <div className="row wrap">
        <button type="button" className="studio-button" disabled={busy} onClick={() => setEditing(true)}>Edit project</button>
        <button type="button" className="studio-button" disabled={busy} onClick={() => setConfirmDelete(true)}>Delete project</button>
      </div>
    </section>}
    {editing && <ProjectEditor project={project} close={() => setEditing(false)} saved={() => {
      setEditing(false); refresh(); notify('Project updated')
    }} />}
    {confirmDelete && <Confirm title={'Delete ' + project.name + '?'}
      message="This deletes the project and its chat history. Recordings are still available in Library and in any other projects that use them."
      action="Delete project" destructive onClose={() => setConfirmDelete(false)} onAccept={() => void deleteProject()} />}
    {adding && <AddFromLibrary project={project} close={() => setAdding(false)} added={count => {
      refresh(); notify(count === 1 ? 'Recording added to project' : count + ' recordings added to project')
    }} />}
    {removing && <Confirm title="Remove recording from project?"
      message={recordingName(removing) + ' will still be available in Library and in any other projects that use it. Affected chat evidence may become historical.'}
      action="Remove from project" destructive onClose={() => setRemoving(undefined)}
      onAccept={() => void removeRecording(removing)} />}
  </div>
}
