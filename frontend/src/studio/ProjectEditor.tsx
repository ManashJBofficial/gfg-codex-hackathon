import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project } from '../api'
import { projectPath } from './data'
import { Dialog, Problem } from './ui'

export const libraryProject = 'library'

export function projectLabel(project: Project) {
  return project.id === libraryProject ? 'Default workspace' : project.name
}

export function projectCoverage(project: Project) {
  const count = project.video_count
  return count ? count + (count === 1 ? ' recording' : ' recordings') + ' · ' + project.visual_complete + ' indexed' : 'Empty project'
}

export function ProjectEditor({ project, close, saved }: {
  project?: Project; close: () => void; saved: (project: Project) => void
}) {
  const [name, setName] = useState(project?.name ?? '')
  const [description, setDescription] = useState(project?.description ?? '')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  return <Dialog title={project ? 'Edit project' : 'Create project'} onClose={close} busy={busy}>
    <form className="dialog-form" onSubmit={async event => {
      event.preventDefault()
      if (busy || !name.trim()) return
      setBusy(true)
      setError('')
      const fields = { name: name.trim(), description: description.trim() }
      try {
        const updated = project ? await api<Project>(projectPath(project.id), fields, 'PATCH')
          : await api<Project>('/projects', { ...fields, automatic_reasoning: false })
        saved(updated)
      } catch (failure) { setError(errorMessage(failure)) }
      finally { setBusy(false) }
    }}>
      <label>Project name<input required maxLength={100} value={name} onChange={event => setName(event.target.value)} autoFocus /></label>
      <label>Description (optional)<textarea maxLength={1000} value={description} onChange={event => setDescription(event.target.value)} rows={3} /></label>
      <Problem message={error} />
      <div className="row dialog-actions">
        <button type="button" className="studio-button" disabled={busy} onClick={close}>Cancel</button>
        <button className="studio-button primary" disabled={busy || !name.trim()}>
          {busy ? 'Saving…' : project ? 'Save changes' : 'Create project'}
        </button>
      </div>
    </form>
  </Dialog>
}
