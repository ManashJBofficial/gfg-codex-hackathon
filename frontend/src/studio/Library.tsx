import { useEffect, useState } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails, Source } from '../api'
import type { LibraryPage } from '../../../docs/api/contracts'
import { clock, projectPath, recordingName, sourcePath, useResource } from './data'
import type { Recording, Seek } from './data'
import { RecordingStatus, RecordingTile } from './Recordings'
import { Empty, Icon, Problem, SearchField, Skeleton, SkeletonCards, SkeletonRows } from './ui'
import { page } from './route'
import { VideoWorkspace } from './VideoWorkspace'
import { chatReadiness, useProcessing, useWatchProcessing } from './processingState'

export function Library({ project, add }: { project: ProjectDetails; add: () => void }) {
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState(false)
  const [extra, setExtra] = useState<LibraryPage>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    const wait = setTimeout(() => { setQuery(search.trim()); setExtra(undefined) }, 250)
    return () => clearTimeout(wait)
  }, [search])
  const url = '/library?' + new URLSearchParams({ q: query, limit: '36' })
  const library = useResource<LibraryPage>(filter ? null : url)
  const items: Recording[] = filter ? project.videos.filter(recording => recordingName(recording).toLowerCase().includes(search.trim().toLowerCase()))
    : [...(library.data?.items ?? []), ...(extra?.items ?? [])]
  const unique = [...new Map(items.map(item => [item.id, item])).values()]
  useWatchProcessing(filter ? [] : unique.map(item => item.id))
  const next = extra ? extra.next_offset : library.data?.next_offset

  async function more(offset: number) {
    setBusy(true)
    setError('')
    try {
      const result = await api<LibraryPage>(url + '&offset=' + offset)
      setExtra(previous => ({ ...result, items: [...(previous?.items ?? []), ...result.items] }))
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  return <div className="studio-page">
    <header className="page-heading row spread wrap"><div><h1>Library</h1><p>Your recordings and indexed footage.</p></div>
      <button type="button" className="studio-button primary" onClick={add}><Icon name="upload" />Import recordings</button></header>
    <div className="library-filters row wrap">
      <SearchField aria-label="Search recordings" placeholder="Search recordings…" value={search} maxLength={200}
        disabled={busy} onChange={event => setSearch(event.target.value)} />
      <div className="segmented"><button type="button" aria-pressed={!filter} onClick={() => setFilter(false)}>All recordings</button>
        <button type="button" aria-pressed={filter} onClick={() => setFilter(true)}>Current project</button></div>
    </div>
    <Problem message={error || library.error} />
    {library.loading && <SkeletonCards />}
    {!unique.length && !library.loading && !library.error && <Empty title={search ? 'No matching recordings' : 'No recordings here'}>
      {!search && <button type="button" className="studio-button" onClick={add}>Import recordings</button>}</Empty>}
    <div className="library-grid">{unique.map(recording => <RecordingTile key={recording.id} recording={recording}
      onClick={() => { location.hash = page('recording', project.id, recording.id) }} />)}</div>
    {!filter && typeof next === 'number' && <button type="button" className="studio-button"
      onClick={() => void more(next)} disabled={busy}>{busy ? 'Loading…' : 'Load more recordings'}</button>}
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
          <a href={page('processing', project.id, id)}>{readiness?.blockers[0]?.reason ?? 'Checking readiness'} · View processing</a>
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
