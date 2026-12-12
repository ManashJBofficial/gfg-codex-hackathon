import { useState } from 'react'
import type { FormEvent } from 'react'
import { api, errorMessage } from './api'
import type { Project, ProjectDetails, ProjectVideo, Source } from './api'

type Props = {
  projects: Project[]
  active: ProjectDetails | null
  projectId: string
  current: string
  select: (id: string) => void
  refresh: () => void
}

function projectFields(form: HTMLFormElement) {
  const data = new FormData(form)
  return {
    name: String(data.get('name') ?? ''),
    description: String(data.get('description') ?? ''),
    auto_ingest: data.has('auto_ingest'),
    automatic_reasoning: data.has('automatic_reasoning'),
  }
}

export function ProjectControls({ projects, active, projectId, current, select, refresh }: Props) {
  const [creating, setCreating] = useState(false)
  const [available, setAvailable] = useState<Source[]>([])
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const route = '/projects/' + projectId

  async function change(action: () => Promise<unknown>) {
    setBusy(true)
    setMessage('')
    try {
      await action()
      refresh()
    } catch (error) {
      setMessage(errorMessage(error))
    } finally {
      setBusy(false)
    }
  }

  async function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = projectFields(event.currentTarget)
    await change(async () => {
      const project = await api<Project>('/projects', fields)
      select(project.id)
      setCreating(false)
    })
  }

  function move(video: ProjectVideo, delta: number) {
    if (!active) return
    const ids = active.videos.map(item => item.id)
    const from = ids.indexOf(video.id)
    const to = from + delta
    if (to < 0 || to >= ids.length) return
    ids.splice(from, 1)
    ids.splice(to, 0, video.id)
    void change(() => api(route + '/order', { video_ids: ids }, 'PUT'))
  }

  const video = active?.videos.find(item => item.id === current)
  return <div className="project-controls">
    <div className="project-row">
      <label>Project <select value={projectId} onChange={event => select(event.target.value)}>
        <option value="" disabled>Select a project</option>
        {projects.map(project => <option key={project.id} value={project.id}>{project.name}</option>)}
        {projectId && !projects.some(project => project.id === projectId) &&
          <option value={projectId}>{active?.name ?? 'Loading project…'}</option>}
      </select></label>
      <button type="button" onClick={() => setCreating(value => !value)}>
        {creating ? 'Cancel creation' : 'New project'}
      </button>
      {active && <span className="muted">{active.status} · {active.visual_complete}/{active.video_count} visually indexed
        · {active.semantic_complete} with complete semantic context</span>}
    </div>
    {creating && <form className="project-row" onSubmit={create}>
      <label>Name <input name="name" required maxLength={100} /></label>
      <label>Description <input name="description" maxLength={1000} /></label>
      <label><input type="checkbox" name="auto_ingest" defaultChecked /> Automatically ingest new recordings</label>
      <label><input type="checkbox" name="automatic_reasoning" defaultChecked /> Automatic reasoning when authorized</label>
      <button disabled={busy}>Create project</button>
    </form>}
    {active && <details className="project-management">
      <summary>Manage project</summary>
      <form className="project-row" key={active.id + active.name + active.description}
        onSubmit={event => {
          event.preventDefault()
          const fields = projectFields(event.currentTarget)
          void change(() => api(route, fields, 'PATCH'))
        }}>
        <label>Name <input name="name" defaultValue={active.name} required maxLength={100} /></label>
        <label>Description <input name="description" defaultValue={active.description} maxLength={1000} /></label>
        <label><input type="checkbox" name="auto_ingest" defaultChecked={active.auto_ingest} /> Automatically ingest new recordings</label>
        <label><input type="checkbox" name="automatic_reasoning" defaultChecked={active.automatic_reasoning} /> Automatic reasoning when authorized</label>
        <button disabled={busy}>Save project</button>
        <button type="button" disabled={busy} onClick={() => {
          if (window.confirm('Delete this project and its memberships? The recordings and indexes will stay registered.')) {
            void change(async () => { await api(route, undefined, 'DELETE'); select('') })
          }
        }}>Delete project</button>
      </form>
      <div className="project-row">
        <label>Add existing video <select value=""
          onFocus={() => { void api<Source[]>('/sources').then(setAvailable).catch(error => setMessage(errorMessage(error))) }}
          onChange={event => {
            const videoId = event.target.value
            if (videoId) void change(() => api(route + '/videos', { video_id: videoId }))
          }} disabled={busy}>
          <option value="">Choose an existing video</option>
          {available.filter(item => !active.videos.some(member => member.id === item.id)).map(item =>
            <option key={item.id} value={item.id}>{item.filename}</option>)}
        </select></label>
        {video && <>
          <label>Recording date <input type="date" key={video.id + video.recorded_on}
            defaultValue={video.recorded_on ?? ''} onBlur={event => {
              const value = event.target.value || null
              if (value !== video.recorded_on) {
                void change(() => api(route + '/videos/' + video.id, { recorded_on: value }, 'PATCH'))
              }
            }} /></label>
          <button type="button" disabled={busy || active.videos[0]?.id === video.id}
            onClick={() => move(video, -1)}>Move earlier</button>
          <button type="button" disabled={busy || active.videos.at(-1)?.id === video.id}
            onClick={() => move(video, 1)}>Move later</button>
          <button type="button" disabled={busy}
            onClick={() => void change(() => api(route + '/videos/' + video.id, undefined, 'DELETE'))}>
            Remove selected video
          </button>
        </>}
      </div>
    </details>}
    {message && <p className="error" role="alert">{message}</p>}
  </div>
}
