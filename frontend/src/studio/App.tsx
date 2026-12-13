import { useEffect, useState } from 'react'
import type { Project, ProjectDetails } from '../api'
import type { WorkspaceConsentStatus } from '../../../docs/api/contracts'
import { chatPath, projectPath, useResource } from './data'
import type { Conversation, Seek } from './data'
import { page, useRoute } from './route'
import { Shell } from './Shell'
import { ImportDialog } from './Recordings'
import { NewChat } from './NewChat'
import type { FirstMessage } from './NewChat'
import { ChatWorkspace } from './ChatWorkspace'
import { Explorer, Library } from './Library'
import { Discover, Projects } from './ProjectViews'
import { Processing, Settings } from './Operations'
import type { Capabilities } from './Operations'
import { Empty, Problem } from './ui'

type Draft = { project: string; text: string; sources: string[]; revision: number }
type ImportTarget = { project: string; select?: (ids: string[]) => void }

export function App() {
  const route = useRoute()
  const projects = useResource<Project[]>('/projects', 12000)
  const all = projects.data ?? []
  const remembered = localStorage.getItem('studio-project')
  const projectId = route.project || all.find(item => item.id === remembered)?.id ||
    all.find(item => item.id === 'library')?.id || all[0]?.id || ''
  const project = useResource<ProjectDetails>(projectId ? projectPath(projectId) : null, 4500)
  const chats = useResource<Conversation[]>(projectId ? chatPath(projectId) : null)
  const caps = useResource<Capabilities>('/system/capabilities')
  const consent = useResource<WorkspaceConsentStatus>('/system/cloud-consent', 12000)
  const allowCloud = Boolean(caps.data?.credentials_configured &&
    consent.data?.effective_modalities.includes('context') && consent.data.effective_modalities.includes('transcripts'))
  const [first, setFirst] = useState<FirstMessage>()
  const [draft, setDraft] = useState<Draft>()
  const [importing, setImporting] = useState<ImportTarget>()
  const [explore, setExplore] = useState<{ projectId: string; target: Seek }>()
  const active = project.data

  useEffect(() => { if (active) localStorage.setItem('studio-project', active.id) }, [active?.id])

  function refresh() { projects.refresh(); project.refresh() }

  function changeProject(id: string) {
    setDraft(undefined)
    setFirst(undefined)
    location.hash = page(route.screen === 'recording' ? 'library' : route.screen, id)
  }

  function startDraft(text = '', sources: string[] = []) {
    setDraft(previous => ({ project: projectId, text, sources, revision: (previous?.revision ?? 0) + 1 }))
    location.hash = page('chat', projectId)
  }

  function openExplorer(target: Seek) {
    setExplore({ projectId, target })
    location.hash = page('recording', projectId, target.sourceId)
  }

  function importFootage(select?: (ids: string[]) => void) {
    setImporting({ project: projectId, select })
  }

  function created(message: FirstMessage) {
    setDraft(undefined)
    setFirst(message)
    chats.refresh()
    location.hash = page('chat', projectId, message.chatId)
  }

  const startupError = project.error || projects.error
  const currentDraft = draft?.project === projectId ? draft : undefined
  let view
  if (!active) view = <div className="studio-page">
    <Problem message={startupError} />
    {startupError ? <button type="button" className="studio-button" onClick={refresh}>Retry connection</button>
      : <Empty title={projects.loading || project.loading ? 'Opening your workspace…' : 'No projects available'} />}
  </div>
  else if (route.screen === 'chat' && route.item) view = <ChatWorkspace key={projectId + '/' + route.item}
    project={active} id={route.item} first={first?.chatId === route.item ? first : undefined}
    usedFirst={() => setFirst(undefined)} onChange={chats.refresh} allowCloud={allowCloud} />
  else if (route.screen === 'library') view = <Library key={projectId} project={active} add={done => importFootage(() => done())} />
  else if (route.screen === 'recording' && route.item) view = <Explorer key={projectId + '/' + route.item}
    project={active} id={route.item} refresh={refresh} chat={sources => startDraft('', sources)}
    request={explore?.projectId === projectId && explore.target.sourceId === route.item ? explore.target : undefined} />
  else if (route.screen === 'projects') view = <Projects key={projectId} project={active} projects={all}
    chats={chats.data ?? []} choose={id => { projects.refresh(); changeProject(id) }}
    add={() => importFootage()} startChat={() => startDraft()} />
  else if (route.screen === 'discover') view = <Discover key={projectId} project={active} open={openExplorer} draft={startDraft} />
  else if (route.screen === 'processing') view = <Processing key={projectId} project={active}
    add={() => importFootage()} refresh={refresh} />
  else if (route.screen === 'settings') view = <Settings consent={consent.data} capabilities={caps.data}
    refresh={() => { consent.refresh(); caps.refresh(); project.refresh() }} />
  else view = <NewChat key={projectId + ':' + (currentDraft?.revision ?? 0)} project={projectId}
    projects={all} active={active} selectProject={changeProject} addFootage={importFootage}
    created={created} initialText={currentDraft?.text} initialSources={currentDraft?.sources} allowCloud={allowCloud} />

  return <Shell route={route} project={projectId} projects={all} chats={chats.data ?? []} changeProject={changeProject}>
    {startupError && active && <div className="workspace-problem"><Problem message={startupError} /></div>}
    {view}
    {importing && <ImportDialog project={importing.project} onClose={() => setImporting(undefined)} onImported={videos => {
      importing.select?.(videos.map(item => item.id)); refresh()
    }} />}
  </Shell>
}
