import { useCallback, useEffect, useState } from 'react'
import type { Project, ProjectDetails } from '../api'
import type { WorkspaceConsentStatus } from '../../../docs/api/contracts'
import { chatPath, projectPath, useResource } from './data'
import type { Conversation, Seek } from './data'
import { useRoute } from './route'
import { Shell } from './Shell'
import { ImportDialog, importErrors } from './Recordings'
import type { Imported } from './Recordings'
import { NewChat } from './NewChat'
import { ChatWorkspace } from './ChatWorkspace'
import { Explorer, Library } from './Library'
import { Discover } from './Discover'
import { Projects, ProjectWorkspace } from './ProjectViews'
import { Settings } from './Operations'
import { Setup } from './Setup'
import type { SetupState } from './Setup'
import { Processing } from './Processing'
import type { Capabilities } from './Operations'
import { Empty, Problem, Skeleton, SkeletonCards, SkeletonRows } from './ui'
import { useFeedback } from './feedback'
import { ProcessingProvider } from './processingState'
import { libraryProject, ProjectEditor, projectLabel } from './ProjectEditor'

type Draft = { project: string; text: string; sources: string[]; revision: number }
type RecentImport = Imported & { project: string }

export function App() {
  const { route, navigate } = useRoute()
  const notify = useFeedback()
  const projects = useResource<Project[]>('/projects')
  const all = projects.data ?? []
  const remembered = localStorage.getItem('studio-project')
  const preferred = all.find(item => item.id !== libraryProject)?.id ?? all[0]?.id ?? ''
  const projectId = route.project || remembered || preferred
  const project = useResource<ProjectDetails>(projectId ? projectPath(projectId) : null)
  const chats = useResource<Conversation[]>(projectId ? chatPath(projectId) : null)
  const caps = useResource<Capabilities>('/system/capabilities')
  const consent = useResource<WorkspaceConsentStatus>('/system/cloud-consent', 12000)
  const setup = useResource<SetupState>('/system/setup')
  const [showSetup, setShowSetup] = useState(false)
  const providerReady = setup.status === 404 || Boolean(setup.data?.provider.verified && !setup.data.provider.restart_required)
  const allowCloudContext = Boolean(providerReady && caps.data?.credentials_configured && consent.data?.effective_modalities.includes('context'))
  const allowCloud = allowCloudContext && Boolean(consent.data?.effective_modalities.includes('transcripts'))
  const cloudAccess = {
    context: allowCloudContext,
    transcripts: allowCloud,
    defaultCloud: Boolean(setup.data?.default_cloud),
    needsConnection: Boolean(setup.data?.provider.has_key && !allowCloudContext),
    unavailable: !caps.data || !consent.data ? 'Cloud availability is being checked.'
      : !consent.data.cloud_enabled ? 'Connect and verify a provider in Settings to enable hybrid reasoning.'
        : !caps.data.credentials_configured ? 'The configured cloud provider has no credentials.'
          : !providerReady ? 'Verify and apply the configured model in Settings.'
            : 'Allow indexed context sharing in Settings to enable cloud reasoning.',
  }
  const [draft, setDraft] = useState<Draft>()
  const [importing, setImporting] = useState<string>()
  const [recentImport, setRecentImport] = useState<RecentImport>()
  const [processingInvalidation, setProcessingInvalidation] = useState(0)
  const [creatingProject, setCreatingProject] = useState(false)
  const [explore, setExplore] = useState<{ projectId: string; target: Seek }>()
  const active = project.data

  useEffect(() => { if (active) localStorage.setItem('studio-project', active.id) }, [active?.id])
  useEffect(() => {
    if (route.project || project.status !== 404 || !projects.data || projects.data.some(item => item.id === projectId)) return
    const fallback = projects.data.find(item => item.id === remembered)?.id || preferred
    if (!fallback || fallback === projectId) return
    localStorage.setItem('studio-project', fallback)
    navigate({ screen: route.screen === 'recording' ? 'library' : route.screen, project: fallback }, true)
  }, [project.status, projects.data, projectId, remembered, preferred, route.project, route.screen, navigate])
  useEffect(() => {
    const sync = () => { project.refresh(); projects.refresh() }
    window.addEventListener('focus', sync)
    return () => window.removeEventListener('focus', sync)
  }, [project.refresh, projects.refresh])

  function refresh() { projects.refresh(); project.refresh() }
  const refreshChats = useCallback(() => { chats.refresh(); projects.refresh() }, [chats.refresh, projects.refresh])
  function refreshSetup() { setup.refresh(); caps.refresh(); consent.refresh(); project.refresh() }

  function changeProject(id: string, screen?: typeof route.screen) {
    if (id === projectId && !screen) return
    localStorage.setItem('studio-project', id)
    setDraft(undefined)
    setExplore(undefined)
    navigate({ screen: screen ?? (route.screen === 'recording' ? 'library' : route.screen), project: id })
  }

  function projectCreated(saved: Project) {
    setCreatingProject(false)
    projects.refresh()
    changeProject(saved.id, 'project')
    notify('Project created')
  }

  function projectDeleted(id: string) {
    refresh()
    if (localStorage.getItem('studio-project') !== id) return
    const remaining = all.filter(item => item.id !== id)
    const next = remaining.find(item => item.id !== libraryProject)?.id ?? remaining[0]?.id ?? libraryProject
    changeProject(next, 'projects')
  }

  function startDraft(text = '', sources: string[] = []) {
    setDraft(previous => ({ project: projectId, text, sources, revision: (previous?.revision ?? 0) + 1 }))
    navigate({ screen: 'chat', project: projectId })
  }

  function openExplorer(target: Seek) {
    setExplore({ projectId, target })
    navigate({ screen: 'recording', project: projectId, item: target.sourceId })
  }

  function importFootage() { setImporting(projectId) }

  function imported(result: Imported) {
    if (!importing) return
    const unique = [...new Set(result.videos.map(item => item.id))]
    const reused = unique.filter(id => result.videos.filter(item => item.id === id).every(item => item.reused_registration)).length
    const message = unique.length === 1 ? '1 recording registered' : unique.length + ' recordings registered'
    setRecentImport({ ...result, project: importing })
    setImporting(undefined)
    setProcessingInvalidation(value => value + 1)
    refresh()
    notify(reused ? message + ' · ' + reused + ' already in library' : message)
    navigate({ screen: 'processing', project: importing, item: unique[0] })
  }

  function created(id: string) {
    setDraft(undefined)
    navigate({ screen: 'chat', project: projectId, item: id })
  }

  const startupError = project.error || projects.error
  const currentDraft = draft?.project === projectId ? draft : undefined
  let view
  if (route.notFound || project.status === 404 && route.project) view = <div className="studio-page">
    <Empty title={route.notFound ? 'Page not found' : 'Project not found'}><a href="/">Back to workspace</a></Empty>
  </div>
  else if (route.screen === 'projects') view = <Projects projects={all} loading={projects.loading} error={projects.error}
    refresh={projects.refresh} create={() => setCreatingProject(true)} />
  else if (route.screen === 'settings') view = <Settings state={setup.data} error={setup.error} projects={all} capabilities={caps.data}
    refresh={refreshSetup} reopen={() => setShowSetup(true)} />
  else if (!active) view = <div className="studio-page">
    <Problem message={startupError} />
    {startupError ? <button type="button" className="studio-button" onClick={refresh}>Retry connection</button>
      : projects.loading || project.loading ? <div className="workspace-loading">
        <div role="status"><span className="sr-only">Opening workspace</span><Skeleton className="skeleton-heading" /></div>
        {route.screen === 'chat' && !route.item && <Skeleton className="skeleton-composer" />}
        {['processing', 'settings'].includes(route.screen) ? <SkeletonRows label="Loading workspace details" />
          : <SkeletonCards label="Loading workspace recordings" />}
      </div> : <Empty title="No projects available" />}
  </div>
  else if (route.screen === 'chat' && route.item) view = <ChatWorkspace key={projectId + '/' + route.item}
    project={active} id={route.item} title={chats.data?.find(chat => chat.id === route.item)?.name}
    onChange={refreshChats} cloudAccess={cloudAccess}
    chatWithReady={sources => startDraft('', sources)} />
  else if (route.screen === 'library') view = <Library key={projectId} project={active} projects={all} add={importFootage}
    create={() => setCreatingProject(true)} chat={sources => startDraft('', sources)} refresh={refresh} />
  else if (route.screen === 'recording' && route.item) view = <Explorer key={projectId + '/' + route.item}
    project={active} id={route.item} refresh={refresh} chat={sources => startDraft('', sources)}
    request={explore?.projectId === projectId && explore.target.sourceId === route.item ? explore.target : undefined} />
  else if (route.screen === 'project') view = <ProjectWorkspace key={projectId} project={active}
    chats={chats.data ?? []} chatsLoading={chats.loading} chatsError={chats.error} reloadChats={chats.refresh}
    refresh={refresh} deleted={projectDeleted} add={importFootage} startChat={(sources = []) => startDraft('', sources)} />
  else if (route.screen === 'discover') view = <Discover key={projectId} project={active} open={openExplorer}
    draft={startDraft} allowCloud={allowCloudContext} allowSpeech={allowCloud} onSaved={chats.refresh} />
  else if (route.screen === 'processing') view = <Processing key={projectId} project={active}
    add={importFootage} target={route.item} registered={recentImport?.project === projectId ? recentImport.videos : []}
    importWarning={recentImport?.project === projectId ? importErrors(recentImport.errors) : ''}
    dismissWarning={() => setRecentImport(undefined)} />
  else view = <NewChat key={projectId + ':' + (currentDraft?.revision ?? 0)} active={active} addFootage={importFootage}
    created={created} onChange={refreshChats} initialText={currentDraft?.text} initialSources={currentDraft?.sources}
    cloudAccess={cloudAccess} />

  if (showSetup || (setup.status !== 404 && !setup.data?.completed)) {
    return <Setup key={showSetup ? 'reopen' : setup.data ? 'first' : 'connecting'} state={setup.data}
      error={setup.error} retry={refreshSetup} changed={refreshSetup} reopening={showSetup}
      close={() => { setShowSetup(false); if (!showSetup) navigate({ screen: 'chat', project: projectId }, true) }} />
  }
  return <ProcessingProvider projectSources={active?.videos.map(video => video.id) ?? []} invalidation={processingInvalidation}>
  <Shell route={route} project={projectId} projects={all} chats={chats.data ?? []} videos={active?.videos ?? []}
    chatsLoading={chats.loading} chatsChanged={refreshChats} reopenSetup={() => setShowSetup(true)}
    changeProject={changeProject} createProject={() => setCreatingProject(true)} projectEditorOpen={creatingProject}>
    {startupError && active && <div className="workspace-problem"><Problem message={startupError} /></div>}
    {view}
    {importing && <ImportDialog project={importing} destination={active && active.id === importing ? projectLabel(active) : undefined}
      nativePicker={caps.data?.native_recording_picker}
      onClose={() => setImporting(undefined)} onImported={imported} />}
    {creatingProject && <ProjectEditor close={() => setCreatingProject(false)} saved={projectCreated} />}
  </Shell>
  </ProcessingProvider>
}
