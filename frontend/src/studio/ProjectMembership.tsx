import { useEffect, useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import type { LibraryPage } from '../../../docs/api/contracts'
import { projectPath, recordingName, useResource } from './data'
import type { Recording } from './data'
import { libraryProject, projectCoverage, projectLabel } from './ProjectEditor'
import { RecordingStatus } from './Recordings'
import { SourceThumbnail } from './SourceChooser'
import { useWatchProcessing } from './processingState'
import { Checkbox, Dialog, Problem, SearchField, Select, SkeletonRows } from './ui'

function addRecording(project: string, id: string) {
  return api(projectPath(project) + '/videos', { video_id: id })
}

export function AddFromLibrary({ project, close, added }: {
  project: ProjectDetails; close: () => void; added: (count: number) => void
}) {
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState<{ done: number; total: number }>()
  const [error, setError] = useState('')
  const limit = 25
  const library = useResource<LibraryPage>('/library?' + new URLSearchParams({ q: query, offset: String(offset), limit: String(limit) }))
  const items: Recording[] = library.data?.items ?? []
  const members = new Set(project.videos.map(video => video.id))
  const pending = Object.entries(selected).filter(([id]) => !members.has(id))
  useWatchProcessing(items.map(item => item.id))
  useEffect(() => {
    const timer = setTimeout(() => { setQuery(search.trim()); setOffset(0) }, 200)
    return () => clearTimeout(timer)
  }, [search])

  async function submit() {
    if (busy || !pending.length) return
    setBusy(true)
    setError('')
    setProgress({ done: 0, total: pending.length })
    try {
      const failed: Record<string, string> = {}
      const problems: string[] = []
      let done = 0
      for (const [id, name] of pending) {
        try { await addRecording(project.id, id) }
        catch (failure) { failed[id] = name; problems.push(name + ' · ' + errorMessage(failure)) }
        done += 1
        setProgress({ done, total: pending.length })
      }
      const count = pending.length - problems.length
      if (count) added(count)
      if (problems.length) {
        setSelected(failed)
        setError(problems.join('\n'))
      } else close()
    } finally { setBusy(false); setProgress(undefined) }
  }

  return <Dialog title="Add from Library" className="source-picker-dialog" onClose={close} busy={busy}>
    <p className="studio-muted">Choose recordings to add to {projectLabel(project)}. Existing indexes are shared.</p>
    <SearchField aria-label="Find recordings in Library" placeholder="Search Library…" value={search} disabled={busy}
      maxLength={200} onChange={event => setSearch(event.target.value)} />
    <Problem message={error || library.error} />
    {library.loading && <SkeletonRows label="Loading Library recordings" />}
    {library.data && !items.length && <p className="workspace-note">{query ? 'No matching recordings.' : 'Library is empty.'}</p>}
    {items.length > 0 && <ul className="source-picker-list">
      {items.map(recording => {
        const member = members.has(recording.id)
        const name = recordingName(recording)
        return <li key={recording.id} className="source-picker-item">
          <Checkbox className="source-picker-check" checked={member || recording.id in selected} disabled={member || busy}
            onChange={checked => setSelected(previous => {
              const next = { ...previous }
              if (checked) next[recording.id] = name
              else delete next[recording.id]
              return next
            })}>
            <span className="source-picker-ident">
              <SourceThumbnail recording={recording} />
              <span className="attachment-copy"><strong className="truncate" title={name}>{name}</strong>
                {member ? <small>Already in project</small> : <RecordingStatus recording={recording} />}</span>
            </span>
          </Checkbox>
        </li>
      })}
    </ul>}
    {(offset > 0 || typeof library.data?.next_offset === 'number') && <div className="row">
      <button type="button" className="studio-button" disabled={!offset || busy} onClick={() => setOffset(value => value - limit)}>Previous</button>
      <button type="button" className="studio-button" disabled={typeof library.data?.next_offset !== 'number' || busy}
        onClick={() => setOffset(value => value + limit)}>Next</button>
    </div>}
    <div className="row spread wrap">
      <span className="workspace-note" role="status">{busy && progress
        ? 'Adding ' + Math.min(progress.done + 1, progress.total) + ' of ' + progress.total + (progress.total === 1 ? ' recording…' : ' recordings…')
        : pending.length + ' selected'}</span>
      <button type="button" className="studio-button primary" disabled={!pending.length || busy} onClick={() => void submit()}>
        {busy ? (progress && progress.done < progress.total ? 'Adding ' + (progress.done + 1) + ' of ' + progress.total + '…' : 'Adding…')
          : 'Add selected recordings'}
      </button>
    </div>
  </Dialog>
}

export function AddToProject({ recording, projects, activeId, close, added }: {
  recording: Recording; projects: Project[]; activeId: string; close: () => void; added: () => void
}) {
  const available = projects.filter(item => item.id !== libraryProject)
  const [target, setTarget] = useState(() => available.some(item => item.id === activeId) ? activeId : '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return <Dialog title="Add to project" onClose={close} busy={busy}>
    <p className="studio-muted">{recordingName(recording)}</p>
    <Select label="Destination project" placeholder="Choose a project" value={target} onChange={setTarget} icon="layers"
      options={available.map(item => ({ id: item.id, name: item.name, detail: projectCoverage(item) }))} />
    <Problem message={error} />
    <button type="button" className="studio-button primary" disabled={!target || busy} onClick={async () => {
      setBusy(true)
      setError('')
      try { await addRecording(target, recording.id); added(); close() }
      catch (failure) { setError(errorMessage(failure)) }
      finally { setBusy(false) }
    }}>{busy ? 'Adding recording…' : 'Add recording'}</button>
  </Dialog>
}
