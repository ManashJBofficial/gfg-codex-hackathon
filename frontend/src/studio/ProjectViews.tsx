import { useState } from 'react'
import * as Tabs from '@radix-ui/react-tabs'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import { projectPath, recordingName } from './data'
import type { Conversation, Recording } from './data'
import { MediaCard } from './MediaCard'
import { page } from './route'
import { Confirm, Empty, Icon, Problem, SearchField, Skeleton, SkeletonRows } from './ui'
import { useFeedback } from './feedback'
import { chatReadiness, useProcessing } from './processingState'
import { libraryProject, ProjectEditor, projectLabel } from './ProjectEditor'
import { AddFromLibrary } from './ProjectMembership'

const projectStates: Record<string, string> = {
  empty: 'Empty', processing: 'Indexing', attention: 'Needs attention', ready: 'Indexed', partial: 'Partially indexed',
}

function ProjectStats({ project, ready, conversations = project.conversation_count }: {
  project: Project; ready?: number; conversations?: number
}) {
  return <dl className="project-stats">
    <div><dt>Recordings</dt><dd>{project.video_count.toLocaleString()}</dd></div>
    {ready !== undefined
      ? <div><dt>Ready to chat</dt><dd>{ready.toLocaleString()}</dd></div>
      : <div><dt>Indexed</dt><dd>{project.visual_complete.toLocaleString()}</dd></div>}
    {conversations !== undefined && <div><dt>Conversations</dt><dd>{conversations.toLocaleString()}</dd></div>}
  </dl>
}

export function Projects({ projects, loading, error, refresh, create }: {
  projects: Project[]; loading: boolean; error?: string; refresh: () => void; create: () => void
}) {
  const [search, setSearch] = useState('')
  const query = search.trim().toLocaleLowerCase()
  const visible = projects.filter(project => (projectLabel(project) + ' ' + project.description)
    .toLocaleLowerCase().includes(query))
  return <div className="studio-page management-page projects-directory">
    <header className="page-heading row spread wrap">
      <div><h1>Projects</h1><p>Keep related recordings and their conversations in one place.</p></div>
      <button type="button" className="studio-button primary" onClick={create}><Icon name="plus" size={17} />Create project</button>
    </header>
    <div className="project-filters"><SearchField aria-label="Search projects" placeholder="Search projects"
      value={search} onChange={event => setSearch(event.target.value)} /></div>
    {error && <div className="row wrap"><Problem message={error} />
      <button type="button" className="studio-button" onClick={refresh}>Retry</button></div>}
    {loading && !projects.length ? <div className="project-directory-grid" role="status" aria-label="Loading projects">
      {[0, 1, 2].map(index => <div className="project-card project-card-loading" key={index}>
        <Skeleton className="project-emblem" /><Skeleton className="project-loading-title" /><Skeleton className="project-loading-stats" />
      </div>)}
    </div> : visible.length ? <div className="project-directory-grid">{visible.map(project => {
      const builtIn = project.id === libraryProject
      return <a className="project-card" data-default={builtIn || undefined} key={project.id} href={page('project', project.id)}>
        <div className="project-card-top">
          <span className="project-emblem"><Icon name={builtIn ? 'film' : 'folder'} size={22} /></span>
          <span className="project-state" data-state={project.status}>{builtIn ? 'Built-in' : projectStates[project.status] ?? project.status}</span>
        </div>
        <div className="project-card-title"><h2 className="clamp-two" title={projectLabel(project)}>{projectLabel(project)}</h2>
          <Icon name="arrow" size={17} /></div>
        {(builtIn || project.description) && <p className="project-card-description clamp-two">
          {builtIn ? 'The built-in space for recordings and conversations.' : project.description}
        </p>}
        {project.video_count === 0
          ? <p className="project-card-empty"><Icon name="film" size={14} /><span>No recordings yet</span></p>
          : <ProjectStats project={project} />}
      </a>
    })}</div> : !error && <Empty icon="folder" title={query ? 'No matching projects' : 'No projects yet'}>
      {query ? <button type="button" className="studio-button" onClick={() => setSearch('')}>Clear search</button>
        : <button type="button" className="studio-button" onClick={create}>Create project</button>}
    </Empty>}
  </div>
}

function Actions({ label, items }: { label: string; items: { label: string; run: () => void; danger?: boolean }[] }) {
  return <details className="project-actions chat-actions"
    onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false }}
    onKeyDown={event => {
      if (event.key !== 'Escape') return
      event.currentTarget.querySelector('summary')?.focus()
      event.currentTarget.open = false
    }}>
    <summary className="icon-button" title={label} aria-label={label}><Icon name="more" size={17} /></summary>
    <div>{items.map(item => <button key={item.label} className={item.danger ? 'danger-text' : undefined} type="button"
      onClick={event => {
        const menu = event.currentTarget.closest('details')
        menu?.querySelector('summary')?.focus()
        menu?.removeAttribute('open')
        item.run()
      }}>{item.label}</button>)}</div>
  </details>
}

export function ProjectWorkspace({ project, chats, chatsLoading, chatsError, reloadChats, refresh, deleted, add, startChat }: {
  project: ProjectDetails; chats: Conversation[]; chatsLoading: boolean; chatsError?: string; reloadChats: () => void;
  refresh: () => void; deleted: (id: string) => void; add: () => void; startChat: (sources?: string[]) => void
}) {
  const [tab, setTab] = useState('overview')
  const [editing, setEditing] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [adding, setAdding] = useState(false)
  const [removing, setRemoving] = useState<Recording>()
  const [busy, setBusy] = useState(false)
  const [pending, setPending] = useState('')
  const [error, setError] = useState('')
  const notify = useFeedback()
  const { jobs } = useProcessing()
  const ready = project.videos.filter(video => chatReadiness(video, jobs[video.id])?.ready).length
  const builtIn = project.id === libraryProject
  const empty = project.videos.length === 0
  async function deleteProject() {
    if (busy) return
    setBusy(true)
    setPending('Deleting project…')
    setError('')
    try {
      await api(projectPath(project.id), undefined, 'DELETE')
      notify('Project deleted')
      deleted(project.id)
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false); setPending('') }
  }
  async function removeRecording(recording: Recording) {
    if (busy) return
    setBusy(true)
    setPending('Removing ' + recordingName(recording) + ' from this workspace…')
    setError('')
    try {
      await api(projectPath(project.id) + '/videos/' + encodeURIComponent(recording.id), undefined, 'DELETE')
      refresh()
      notify('Recording removed from project')
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false); setPending('') }
  }
  const recordings = (items: Recording[]) => items.length ? <div className="project-recording-grid">{items.map(recording =>
    <MediaCard key={recording.id} recording={recording} project={project.id} memberships={[projectLabel(project)]}
      onChat={() => startChat([recording.id])}
      menu={[
        { label: 'View recording status', href: page('processing', project.id, recording.id) },
        { label: 'Remove from project', run: () => setRemoving(recording), danger: true },
      ]} />
  )}</div> : <Empty icon="film" title="No recordings in this workspace">
    <button type="button" className="studio-button primary" onClick={add}><Icon name="upload" size={16} />Import footage</button>
  </Empty>
  const conversations = (items: Conversation[], includeAction = true) => {
    if (chatsError) return <div className="row wrap">
      <Problem message={chatsError} /><button type="button" className="studio-button" onClick={reloadChats}>Retry conversations</button>
    </div>
    if (chatsLoading && !chats.length) return <SkeletonRows label="Loading project conversations" />
    if (items.length) return <div className="project-chats">{items.map(chat => <a key={chat.id} href={page('chat', project.id, chat.id)}>
      <Icon name="chat" size={16} /><span className="truncate" title={chat.name}>{chat.name}</span>
      {chat.turns !== undefined && <small>{chat.turns} {chat.turns === 1 ? 'turn' : 'turns'}</small>}<Icon name="arrow" size={15} />
    </a>)}</div>
    if (!includeAction) return <div className="project-conversations-empty compact">
      <div>
        <h3>No conversations yet</h3>
        <p>{ready > 0
          ? 'Ask a question about the recordings in this workspace. Answers cite footage and keep evidence linked.'
          : 'Start a conversation once at least one recording is ready to chat.'}</p>
      </div>
      {ready > 0
        ? <button type="button" className="studio-button" onClick={() => startChat()}><Icon name="chat" size={15} />Start a conversation</button>
        : <a className="studio-button" href={page('processing', project.id)}>View recording status</a>}
    </div>
    return <div className="project-conversations-empty">
      <span className="project-empty-icon small"><Icon name="chat" size={19} /></span>
      <div>
        <h3>No conversations yet</h3>
        <p>{ready > 0
          ? 'Ask a question about the recordings in this workspace. Answers cite footage and keep evidence linked.'
          : 'Conversations become available when at least one recording is ready to chat.'}</p>
      </div>
      {ready > 0
        ? <button type="button" className="studio-button primary" onClick={() => startChat()}><Icon name="chat" size={15} />Start a conversation</button>
        : <a className="studio-button" href={page('processing', project.id)}>View recording status</a>}
    </div>
  }
  return <div className={'studio-page management-page project-workspace' + (empty ? ' project-workspace-empty' : '')}>
    <a href={page('projects')} className="back-link project-back"><Icon name="back" size={15} />All projects</a>
    <header className="page-heading project-workspace-header">
      <div className="project-identity">
        <span className="project-emblem" data-default={builtIn || undefined}><Icon name={builtIn ? 'film' : 'folder'} size={24} /></span>
        <div><h1>{projectLabel(project)}</h1>
          {builtIn ? <p>The built-in space for recordings and conversations. Browse all imported footage in Library.</p>
            : project.description && <p>{project.description}</p>}</div>
      </div>
      <div className="row wrap project-workspace-actions">
        {!empty && <>
          <button type="button" className="studio-button" onClick={() => setAdding(true)}><Icon name="plus" size={16} />Add from Library</button>
          <button type="button" className="studio-button" onClick={add}><Icon name="upload" size={16} />Import footage</button>
          {ready > 0 ? <button type="button" className="studio-button primary" onClick={() => startChat()}><Icon name="chat" size={16} />
            {ready < project.videos.length ? 'Chat with ready recordings' : 'Start a conversation'}</button>
            : <a className="studio-button" href={page('processing', project.id)}>View recording status</a>}
        </>}
        {!builtIn && <Actions label="Project actions" items={[
          { label: 'Edit project', run: () => setEditing(true) },
          { label: 'Delete project', run: () => setConfirmDelete(true), danger: true },
        ]} />}
      </div>
    </header>
    <Problem message={error} />
    {pending && <p className="workspace-status" role="status"><Icon name="activity" size={14} /><span>{pending}</span></p>}
    {empty
      ? <section className="project-empty-state" aria-labelledby="project-empty-title">
        <span className="project-empty-icon"><Icon name={builtIn ? 'film' : 'folder'} size={26} /></span>
        <div className="project-empty-copy">
          <h2 id="project-empty-title">{builtIn ? 'Your workspace is ready for footage' : 'Start this workspace with footage'}</h2>
          <p>Import recordings from this computer, or add footage that is already in your Library. Original files stay where they are, and verification and indexing run locally.</p>
          <div className="row wrap project-empty-actions">
            <button type="button" className="studio-button primary" onClick={add}><Icon name="upload" size={16} />Import footage</button>
            <button type="button" className="studio-button" onClick={() => setAdding(true)}><Icon name="plus" size={16} />Add from Library</button>
          </div>
          <ul className="project-empty-notes">
            <li><Icon name="shield" size={15} /><span>Files stay in their original location.</span></li>
            <li><Icon name="activity" size={15} /><span>Verification and indexing are local.</span></li>
            <li><Icon name="chat" size={15} /><span>Ready recordings can be used in conversation right away.</span></li>
          </ul>
        </div>
      </section>
      : <>
        <section className="project-summary" aria-label="Workspace summary">
          <ProjectStats project={project} ready={ready}
            conversations={chatsLoading || chatsError ? project.conversation_count : chats.length} />
          <div className="project-summary-copy">
            <h2>{ready === 0 ? 'Preparing for questions' : ready < project.videos.length ? 'Partly ready for questions' : 'Ready for questions'}</h2>
            <p><Icon name={ready === project.videos.length ? 'check' : 'clock'} size={15} />
              {ready} of {project.video_count} {project.video_count === 1 ? 'recording' : 'recordings'} ready to chat</p>
            {ready < project.videos.length && <a href={page('processing', project.id)}>Review recording status</a>}
          </div>
        </section>
        <Tabs.Root className="project-tabs" value={tab} onValueChange={setTab}>
          <Tabs.List className="project-tab-list" aria-label="Project workspace">
            <Tabs.Trigger value="overview">Overview</Tabs.Trigger>
            <Tabs.Trigger value="recordings">Recordings</Tabs.Trigger>
            <Tabs.Trigger value="conversations">Conversations</Tabs.Trigger>
          </Tabs.List>
          <Tabs.Content value="overview" className="project-panel">
            <section className="project-lane"><div className="row spread wrap"><h2>Recordings</h2>
              {project.videos.length > 3 && <button type="button" className="studio-button" onClick={() => setTab('recordings')}>View all recordings</button>}
            </div>{recordings(project.videos.slice(0, 3))}</section>
            <section className="project-lane"><div className="row spread wrap"><h2>Recent conversations</h2>
              {chats.length > 4 && <button type="button" className="studio-button" onClick={() => setTab('conversations')}>View all conversations</button>}
            </div>{conversations(chats.slice(0, 4), false)}</section>
          </Tabs.Content>
          <Tabs.Content value="recordings" className="project-panel">{recordings(project.videos)}</Tabs.Content>
          <Tabs.Content value="conversations" className="project-panel">{conversations(chats)}</Tabs.Content>
        </Tabs.Root>
      </>}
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
