import { useEffect, useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails, Source } from '../api'
import type { LibraryPage } from '../../../docs/api/contracts'
import { clock, projectPath, recordingName, sourcePath, useResource } from './data'
import type { Recording, Seek } from './data'
import { RecordingStatus } from './Recordings'
import { Empty, Icon, Problem, SearchField, Select, Skeleton, SkeletonRows } from './ui'
import { page } from './route'
import { VideoWorkspace } from './VideoWorkspace'
import { chatReadiness, recordingPhase, useProcessing, useWatchProcessing } from './processingState'
import { AddToProject } from './ProjectMembership'
import { libraryProject, projectLabel } from './ProjectEditor'
import { MediaCard, MediaSkeleton } from './MediaCard'
import type { MediaView } from './MediaCard'
import { useFeedback } from './feedback'

type StatusFilter = 'all' | 'ready' | 'indexing' | 'paused' | 'attention'
type SortOption = 'default' | 'name' | 'name-desc' | 'longest' | 'shortest' | 'ready'

const statusOptions = [
  { id: 'all', name: 'All statuses' },
  { id: 'ready', name: 'Ready to chat' },
  { id: 'indexing', name: 'Indexing' },
  { id: 'paused', name: 'Paused' },
  { id: 'attention', name: 'Needs attention' },
]

export function Library({ project, projects, add, create, chat, refresh, version = 0 }: {
  project: ProjectDetails; projects: Project[]; add: () => void; create: () => void;
  chat: (sources: string[]) => void; refresh: () => void; version?: number
}) {
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState(false)
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all')
  const [sort, setSort] = useState<SortOption>('default')
  const [view, setView] = useState<MediaView>(() => localStorage.getItem('studio-library-view') === 'list' ? 'list' : 'grid')
  const [extra, setExtra] = useState<LibraryPage>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [adding, setAdding] = useState<Recording>()
  const notify = useFeedback()
  const { jobs, errors } = useProcessing()
  const hasProjects = projects.some(item => item.id !== libraryProject)
  useEffect(() => {
    const wait = setTimeout(() => { setQuery(search.trim()); setExtra(undefined) }, 250)
    return () => clearTimeout(wait)
  }, [search])
  const url = '/library?' + new URLSearchParams({ q: query, limit: '36' })
  const library = useResource<LibraryPage>(filter ? null : url, 0, String(version))
  const items: Recording[] = filter ? project.videos.filter(recording => recordingName(recording).toLowerCase().includes(search.trim().toLowerCase()))
    : [...(library.data?.items ?? []), ...(extra?.items ?? [])]
  const unique = [...new Map(items.map(item => [item.id, item])).values()]
  useWatchProcessing(filter ? [] : unique.map(item => item.id))
  const next = extra ? extra.next_offset : library.data?.next_offset
  const phaseOf = (recording: Recording) => recordingPhase(recording, jobs[recording.id], errors[recording.id])
  const visible = unique.filter(recording => statusFilter === 'all' || phaseOf(recording) === statusFilter)
  if (sort !== 'default') {
    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })
    const byName = (a: Recording, b: Recording) => collator.compare(recordingName(a), recordingName(b)) || a.id.localeCompare(b.id)
    if (sort === 'name') visible.sort(byName)
    else if (sort === 'name-desc') visible.sort((a, b) => byName(b, a))
    else if (sort === 'longest') visible.sort((a, b) => b.duration - a.duration)
    else if (sort === 'shortest') visible.sort((a, b) => a.duration - b.duration)
    else if (sort === 'ready') visible.sort((a, b) => Number(phaseOf(b) === 'ready') - Number(phaseOf(a) === 'ready'))
  }
  const projectNames = new Map(projects.map(item => [item.id, projectLabel(item)]))
  const loading = !filter && library.loading
  const problem = error || library.error
  const memberOf = (recording: Recording) => {
    const ids = recording.project_ids ?? (project.videos.some(video => video.id === recording.id) ? [project.id] : [])
    return ids.flatMap(id => {
      const name = projectNames.get(id) ?? (id === project.id ? projectLabel(project) : undefined)
      return name ? [name] : []
    })
  }
  const inProject = (recording: Recording) => project.videos.some(video => video.id === recording.id)
  const searching = Boolean(search.trim()) || statusFilter !== 'all'
  const filtersActive = searching || filter
  const total = filter ? project.videos.length : unique.length
  const countLabel = loading ? 'Loading recordings…'
    : visible.length === total ? total + (total === 1 ? ' recording' : ' recordings')
      : visible.length + ' of ' + total + (total === 1 ? ' recording' : ' recordings')
  const sortOptions = [
    { id: 'default', name: filter ? 'Project order' : 'Recently added' },
    { id: 'name', name: 'Name A–Z' },
    { id: 'name-desc', name: 'Name Z–A' },
    { id: 'longest', name: 'Longest first' },
    { id: 'shortest', name: 'Shortest first' },
    { id: 'ready', name: 'Ready first' },
  ]

  function changeView(nextView: MediaView) {
    setView(nextView)
    localStorage.setItem('studio-library-view', nextView)
  }

  function clearFilters() {
    setSearch('')
    setQuery('')
    setStatusFilter('all')
    setFilter(false)
    setExtra(undefined)
    setError('')
  }

  async function more(offset: number) {
    setBusy(true)
    setError('')
    try {
      const result = await api<LibraryPage>(url + '&offset=' + offset)
      setExtra(previous => ({ ...result, items: [...(previous?.items ?? []), ...result.items] }))
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  return <div className="studio-page management-page library-page">
    <header className="page-heading library-header row spread wrap">
      <div>
        <h1>Library</h1>
        <p>All imported recordings, including footage in other projects.</p>
        <p className="library-destination"><Icon name="folder" size={14} />
          <span>New imports go to <strong>{projectLabel(project)}</strong>.</span></p>
      </div>
      <div className="row wrap library-header-actions">
        {!hasProjects && <button type="button" className="studio-button" onClick={create}>
          <Icon name="plus" size={16} />Create project</button>}
        <button type="button" className="studio-button primary" onClick={add}>
          <Icon name="upload" size={16} />Import recordings</button>
      </div>
    </header>
    <section className="library-controls" aria-label="Library controls">
      <div className="library-toolbar">
        <div className="library-toolbar-main">
          <div className="library-search">
            <SearchField aria-label="Search recordings" placeholder="Search recordings…" value={search} maxLength={200}
              disabled={busy} onChange={event => setSearch(event.target.value)} />
          </div>
          <div className="segmented library-scope" role="group" aria-label="Recording scope">
            <button type="button" aria-pressed={!filter} onClick={() => setFilter(false)}>All recordings</button>
            <button type="button" aria-pressed={filter} onClick={() => setFilter(true)}>Current project</button>
          </div>
        </div>
        <div className="library-toolbar-controls">
          <Select className="library-filter-select" label="Status filter" icon="sliders" value={statusFilter}
            options={statusOptions} onChange={value => setStatusFilter(value as StatusFilter)} />
          <Select className="library-sort-select" label="Sort recordings" icon="sort" value={sort}
            options={sortOptions} onChange={value => setSort(value as SortOption)} />
          <div className="segmented library-view-toggle" role="group" aria-label="Library view">
            <button type="button" aria-label="Grid view" title="Grid view" aria-pressed={view === 'grid'}
              onClick={() => changeView('grid')}><Icon name="grid" size={16} /></button>
            <button type="button" aria-label="List view" title="List view" aria-pressed={view === 'list'}
              onClick={() => changeView('list')}><Icon name="list" size={16} /></button>
          </div>
        </div>
      </div>
      <div className="library-summary" aria-live="polite">
        <span>{countLabel}</span>
        {filtersActive && !loading && <button type="button" className="library-clear" onClick={clearFilters}>Clear filters</button>}
      </div>
    </section>
    <Problem message={problem} />
    {loading && <MediaSkeleton view={view} />}
    {!loading && !problem && !visible.length && (searching
      ? <Empty className="library-empty" icon="search" title="No recordings match these filters">
        <p>Try a different name or status, or clear the current filters.</p>
        <div className="row wrap library-empty-actions">
          <button type="button" className="studio-button" onClick={clearFilters}>Clear filters</button>
        </div>
      </Empty>
      : filter
        ? <Empty className="library-empty" icon="film" title={'No recordings in ' + projectLabel(project)}>
          <p>Add recordings to this workspace from the Library, or browse all imported footage.</p>
          <div className="row wrap library-empty-actions">
            <button type="button" className="studio-button primary" onClick={() => setFilter(false)}>Show all recordings</button>
          </div>
        </Empty>
        : <Empty className="library-empty" icon="film" title="No recordings yet">
          <p>Import footage from this computer to start your Library. Files stay where they are and indexing runs locally.</p>
          <div className="row wrap library-empty-actions">
            <button type="button" className="studio-button primary" onClick={add}>
              <Icon name="upload" size={16} />Import recordings</button>
            {!hasProjects && <button type="button" className="studio-button" onClick={create}>
              <Icon name="plus" size={16} />Create project</button>}
          </div>
        </Empty>)}
    {!!visible.length && <div className={view === 'grid' ? 'library-grid' : 'library-list'}>
      {visible.map(recording => <MediaCard key={recording.id} recording={recording} project={project.id} view={view}
        memberships={memberOf(recording)}
        onChat={inProject(recording) ? () => chat([recording.id]) : undefined}
        chatUnavailable={'Add ' + recordingName(recording) + ' to ' + projectLabel(project) + ' to chat about it.'}
        menu={[
          ...(hasProjects ? [{ label: 'Add to project', run: () => setAdding(recording) }] : []),
          { label: 'View recording status', href: page('processing', project.id, recording.id) },
        ]} />)}
    </div>}
    {!filter && typeof next === 'number' && !problem && <div className="library-more">
      <button type="button" className="studio-button" onClick={() => void more(next)} disabled={busy}>
        {busy ? 'Loading…' : 'Load more recordings'}</button>
    </div>}
    {adding && <AddToProject recording={adding} projects={projects} activeId={project.id}
      close={() => setAdding(undefined)} added={() => { refresh(); library.refresh(); notify('Recording available in project') }} />}
  </div>
}

export function Explorer({ project, id, request, chat, refresh }: {
  project: ProjectDetails; id: string; request?: Seek; chat: (sources: string[]) => void; refresh: () => void
}) {
  const record = useResource<Source>(sourcePath(id))
  useWatchProcessing([id])
  const job = useProcessing().jobs[id]
  const knowledge = useResource<{ visual?: { overview: string }; multimodal?: { overview: string } }>(
    sourcePath(id) + '/knowledge')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const member = project.videos.some(video => video.id === id)
  async function add() {
    setBusy(true)
    setError('')
    try { await api(projectPath(project.id) + '/videos', { video_id: id }); refresh() }
    catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  const source = record.data
  const readiness = source && chatReadiness(source, job)
  const summary = knowledge.data?.multimodal ?? knowledge.data?.visual
  return <div className="studio-page">
    <a href={page('library', project.id)} className="back-link">‹ Library</a>
    <Problem message={record.error || error} />
    {record.loading && <div className="explorer-loading">
      <Skeleton className="skeleton-heading" /><Skeleton className="skeleton-player" />
      <SkeletonRows label="Loading recording" /></div>}
    {source && <>
      <header className="page-heading row spread wrap"><div><h1>{recordingName(source)}</h1>
        <p className="row">{clock(source.duration)} <RecordingStatus recording={source} /></p></div>
        {member ? readiness?.ready ? <button className="studio-button primary" type="button" onClick={() => chat([id])}>
          <Icon name="chat" />Chat about this recording</button> : <div className="explorer-readiness">
          <button className="studio-button primary" type="button" disabled>Chat about this recording</button>
          <a href={page('processing', project.id, id)}>{readiness?.blockers[0]?.reason ?? 'Checking readiness'} · View recording status</a>
        </div>
          : <button className="studio-button" type="button" disabled={busy} onClick={() => void add()}>
            <Icon name="plus" />Add to {project.name}</button>}
      </header>
      <VideoWorkspace sources={[source]} request={request} full />
      {summary && <section className="studio-section"><h2>{knowledge.data?.multimodal ? 'Recording overview' : 'Visual overview'}</h2>
        <p className="studio-muted">{summary.overview}</p></section>}
    </>}
  </div>
}
