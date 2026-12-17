import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api, errorMessage } from '../api'
import { projectPath } from './data'
import type { Recording } from './data'
import type { Imported } from './Recordings'
import { page } from './route'
import { Icon, Problem } from './ui'

export type ImportFileStatus = 'waiting' | 'verifying' | 'registered' | 'failed'
export type ImportFile = {
  id: string
  path: string
  name: string
  status: ImportFileStatus
  error?: string
  code?: string
  reused?: boolean
  held?: boolean
  videoId?: string
}
export type ImportTask = {
  id: string
  projectId: string
  projectName: string
  hold: boolean
  enhanced?: boolean
  kind: 'files' | 'picker'
  stage: 'verifying' | 'completed'
  createdAt: number
  finishedAt?: number
  files: ImportFile[]
  videos: Recording[]
  error?: string
}
export type ImportTaskCounts = {
  total: number
  registered: number
  failed: number
  completed: number
  waiting: number
}
type LegacyResult = {
  videos: Recording[]
  errors: { path: string; error: string; code?: string }[]
  canceled?: boolean
}

export function normalizeImportPaths(paths: string[]) {
  return [...new Set(paths.map(path => path.trim()).filter(Boolean))]
}

function fileName(path: string) {
  return path.split(/[\\/]/).at(-1) || path
}

function taskId() {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2)
}

export function importTaskCounts(task: ImportTask): ImportTaskCounts {
  const registered = task.files.filter(file => file.status === 'registered').length
  const failed = task.files.filter(file => file.status === 'failed').length
  return {
    total: task.files.length,
    registered,
    failed,
    completed: registered + failed,
    waiting: task.files.filter(file => file.status === 'waiting').length,
  }
}

function formatElapsed(milliseconds: number) {
  const total = Math.max(0, Math.floor(milliseconds / 1000))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor(total / 60) % 60
  const seconds = (total % 60).toString().padStart(2, '0')
  return hours ? `${hours}:${minutes.toString().padStart(2, '0')}:${seconds}` : `${minutes}:${seconds}`
}

function projectLabelOrId(projectId: string, projectName?: string) {
  return projectName?.trim() || projectId
}

type StartFilesInput = { projectId: string; projectName?: string; paths: string[]; hold: boolean; enhanced?: boolean }
type StartPickerInput = { projectId: string; projectName?: string; hold: boolean; enhanced?: boolean }
type ImportTasksValue = {
  tasks: ImportTask[]
  activeCount: number
  startFiles: (input: StartFilesInput) => string
  startLegacyPicker: (input: StartPickerInput) => string
  retryTask: (id: string) => void
  dismissTask: (id: string) => void
  clearCompleted: () => void
}

const ImportTasksContext = createContext<ImportTasksValue | undefined>(undefined)

export function useImportTasks() {
  const value = useContext(ImportTasksContext)
  if (!value) throw new Error('useImportTasks must be used inside ImportTasksProvider.')
  return value
}

export function ImportTasksProvider({ onRegistered, onSettled, children }: {
  onRegistered: (projectId: string) => void
  onSettled: (task: ImportTask) => void
  children: ReactNode
}) {
  const [tasks, setTasks] = useState<ImportTask[]>([])
  const tasksRef = useRef<ImportTask[]>([])
  const callbacks = useRef({ onRegistered, onSettled })
  useEffect(() => { callbacks.current = { onRegistered, onSettled } }, [onRegistered, onSettled])

  const commit = useCallback((updater: (previous: ImportTask[]) => ImportTask[]) => {
    const next = updater(tasksRef.current)
    tasksRef.current = next
    setTasks(next)
  }, [])

  const addTask = useCallback((task: ImportTask) => {
    const all = [task, ...tasksRef.current]
    const active = all.filter(item => item.stage === 'verifying').sort((a, b) => b.createdAt - a.createdAt)
    const completed = all.filter(item => item.stage === 'completed').sort((a, b) => b.createdAt - a.createdAt).slice(0, 8)
    commit(() => [...active, ...completed])
  }, [commit])

  const runFiles = useCallback(async (id: string, projectId: string, hold: boolean) => {
    const queued = (tasksRef.current.find(task => task.id === id)?.files ?? [])
      .filter(file => file.status === 'waiting').map(file => file.id)
    for (const fileId of queued) {
      const file = tasksRef.current.find(task => task.id === id)?.files.find(item => item.id === fileId)
      if (!file || file.status !== 'waiting') continue
      commit(previous => previous.map(task => task.id === id ? {
        ...task,
        files: task.files.map(item => item.id === fileId
          ? { ...item, status: 'verifying', error: undefined, code: undefined } : item),
      } : task))
      let outcome: ImportFile
      let video: Recording | undefined
      try {
        const enhanced = tasksRef.current.find(task => task.id === id)?.enhanced
        const result = await api<Imported>(projectPath(projectId) + '/import', {
          ...(hold ? { start_ingestion: false } : {}), ...(enhanced ? { processing: 'enhanced' } : {}), paths: [file.path],
        })
        video = result.videos[0]
        if (video) {
          outcome = { ...file, status: 'registered', videoId: video.id, reused: Boolean(video.reused_registration),
            held: Boolean(hold && video.ingestion?.state === 'paused') }
        } else {
          outcome = { ...file, status: 'failed', error: result.errors[0]?.error || 'No recording was registered.', code: result.errors[0]?.code }
        }
      } catch (failure) {
        outcome = { ...file, status: 'failed', error: errorMessage(failure) }
      }
      commit(previous => previous.map(task => {
        if (task.id !== id) return task
        const known = task.videos.some(item => item.id === outcome.videoId)
        return {
          ...task,
          files: task.files.map(item => item.id === fileId ? outcome : item),
          videos: video && !known ? [...task.videos, video] : task.videos,
        }
      }))
      if (video) callbacks.current.onRegistered(projectId)
    }
    const current = tasksRef.current.find(task => task.id === id)
    if (!current) return
    const settled: ImportTask = { ...current, stage: 'completed', finishedAt: Date.now() }
    commit(previous => previous.map(task => task.id === id ? settled : task))
    callbacks.current.onSettled(settled)
  }, [commit])

  const runLegacy = useCallback(async (id: string, projectId: string, hold: boolean) => {
    try {
      const enhanced = tasksRef.current.find(task => task.id === id)?.enhanced
      const result = await api<LegacyResult>(projectPath(projectId) + '/import/local-picker',
        { ...(hold ? { start_ingestion: false } : {}), ...(enhanced ? { processing: 'enhanced' } : {}) })
      if (result.canceled) {
        commit(previous => previous.filter(task => task.id !== id))
        return
      }
      const files: ImportFile[] = []
      result.videos.forEach((video, index) => files.push({
        id: `registered-${index}-${video.id}`, path: video.filename, name: video.filename,
        status: 'registered', videoId: video.id, reused: Boolean(video.reused_registration),
        held: Boolean(hold && video.ingestion?.state === 'paused'),
      }))
      result.errors.forEach((issue, index) => files.push({
        id: `error-${index}-${issue.path}`, path: issue.path, name: fileName(issue.path),
        status: 'failed', error: issue.error, code: issue.code,
      }))
      const uniqueVideos = [...new Map(result.videos.map(video => [video.id, video])).values()]
      const current = tasksRef.current.find(task => task.id === id)
      if (!current) return
      const settled: ImportTask = {
        ...current, files, videos: uniqueVideos, stage: 'completed', finishedAt: Date.now(),
        error: files.length ? undefined : 'No recordings were registered.',
      }
      commit(previous => previous.map(task => task.id === id ? settled : task))
      if (uniqueVideos.length) callbacks.current.onRegistered(projectId)
      callbacks.current.onSettled(settled)
    } catch (failure) {
      const current = tasksRef.current.find(task => task.id === id)
      if (!current) return
      const settled: ImportTask = {
        ...current, files: [], stage: 'completed', finishedAt: Date.now(), error: errorMessage(failure),
      }
      commit(previous => previous.map(task => task.id === id ? settled : task))
      callbacks.current.onSettled(settled)
    }
  }, [commit])

  const startFiles = useCallback((input: StartFilesInput) => {
    const paths = normalizeImportPaths(input.paths)
    if (!paths.length || paths.length > 16) return ''
    const now = Date.now()
    const task: ImportTask = {
      id: taskId(), projectId: input.projectId, projectName: projectLabelOrId(input.projectId, input.projectName),
      hold: input.hold, enhanced: input.enhanced, kind: 'files', stage: 'verifying', createdAt: now,
      files: paths.map((path, index) => ({ id: `${index}:${path}`, path, name: fileName(path), status: 'waiting' })),
      videos: [],
    }
    addTask(task)
    void runFiles(task.id, task.projectId, task.hold)
    return task.id
  }, [addTask, runFiles])

  const startLegacyPicker = useCallback((input: StartPickerInput) => {
    const task: ImportTask = {
      id: taskId(), projectId: input.projectId, projectName: projectLabelOrId(input.projectId, input.projectName),
      hold: input.hold, enhanced: input.enhanced, kind: 'picker', stage: 'verifying', createdAt: Date.now(), files: [], videos: [],
    }
    addTask(task)
    void runLegacy(task.id, task.projectId, task.hold)
    return task.id
  }, [addTask, runLegacy])

  const retryTask = useCallback((id: string) => {
    const task = tasksRef.current.find(item => item.id === id)
    if (!task || task.stage === 'verifying') return
    const failed = task.files.filter(file => file.status === 'failed')
    if (failed.length) {
      const retried: ImportTask = {
        ...task, kind: 'files', stage: 'verifying', createdAt: Date.now(), finishedAt: undefined, error: undefined,
        files: task.files.map(file => file.status === 'failed'
          ? { ...file, status: 'waiting', error: undefined, code: undefined } : file),
      }
      commit(previous => previous.map(item => item.id === id ? retried : item))
      void runFiles(id, task.projectId, task.hold)
      return
    }
    if (task.kind === 'picker' || task.error) {
      const retried: ImportTask = {
        ...task, stage: 'verifying', createdAt: Date.now(), finishedAt: undefined, error: undefined, files: [], videos: [],
      }
      commit(previous => previous.map(item => item.id === id ? retried : item))
      if (task.kind === 'picker') void runLegacy(id, task.projectId, task.hold)
      else void runFiles(id, task.projectId, task.hold)
      return
    }
    if (task.files.some(file => file.status === 'waiting')) {
      const retried: ImportTask = { ...task, stage: 'verifying', createdAt: Date.now(), finishedAt: undefined, error: undefined }
      commit(previous => previous.map(item => item.id === id ? retried : item))
      void runFiles(id, task.projectId, task.hold)
    }
  }, [commit, runFiles, runLegacy])

  const dismissTask = useCallback((id: string) => {
    const task = tasksRef.current.find(item => item.id === id)
    if (!task || task.stage === 'verifying') return
    commit(previous => previous.filter(item => item.id !== id))
  }, [commit])

  const clearCompleted = useCallback(() => {
    commit(previous => previous.filter(task => task.stage === 'verifying'))
  }, [commit])

  const value = useMemo<ImportTasksValue>(() => ({
    tasks,
    activeCount: tasks.filter(task => task.stage === 'verifying').length,
    startFiles, startLegacyPicker, retryTask, dismissTask, clearCompleted,
  }), [tasks, startFiles, startLegacyPicker, retryTask, dismissTask, clearCompleted])

  return <ImportTasksContext.Provider value={value}>{children}</ImportTasksContext.Provider>
}

function taskTitle(task: ImportTask, counts: ImportTaskCounts) {
  const extraError = task.error && counts.total === 0 ? 1 : 0
  const failures = counts.failed + extraError
  if (task.stage === 'verifying') {
    if (task.kind === 'picker') return 'Waiting for Windows picker'
    const remaining = counts.total - counts.completed
    return `Verifying ${remaining} ${remaining === 1 ? 'recording' : 'recordings'}`
  }
  if (counts.registered && failures) return `${counts.registered} verified · ${failures} failed`
  if (counts.registered) return `${counts.registered} ${counts.registered === 1 ? 'recording' : 'recordings'} verified`
  return failures ? 'Import needs attention' : 'Import finished'
}

function taskAttention(task: ImportTask) {
  if (task.stage !== 'completed') return false
  return importTaskCounts(task).failed > 0 || Boolean(task.error)
}

function TaskCard({ task, now }: { task: ImportTask; now: number }) {
  const { retryTask, dismissTask } = useImportTasks()
  const counts = importTaskCounts(task)
  const active = task.stage === 'verifying'
  const extraError = task.error && counts.total === 0 ? 1 : 0
  const failures = counts.failed + extraError
  const heldCount = task.files.filter(file => file.status === 'registered' && file.held).length
  const elapsed = Math.max(0, (task.finishedAt ?? now) - task.createdAt)
  const waitingForPicker = active && task.kind === 'picker'
  return <section className="import-task" aria-label={taskTitle(task, counts)}>
    <div className="import-task-head">
      <div className="import-task-ident">
        <strong>{taskTitle(task, counts)}</strong>
        <span>{task.projectName} · {active
          ? `${waitingForPicker ? 'Waiting' : 'Elapsed'} ${formatElapsed(elapsed)}`
          : `Finished in ${formatElapsed(elapsed)}`}</span>
      </div>
      {!active && <button type="button" className="icon-button import-task-dismiss" title="Dismiss"
        aria-label={'Dismiss import for ' + task.projectName} onClick={() => dismissTask(task.id)}>
        <Icon name="close" size={15} /></button>}
    </div>
    {active && <div className="import-meter indeterminate" role="progressbar"
      aria-label={waitingForPicker ? 'Waiting for Windows file picker' : 'Verifying recordings'}
      aria-valuetext={waitingForPicker ? 'Verification starts after file selection'
        : `${counts.completed} of ${counts.total} files finished`}><span /></div>}
    <div className="import-task-progressrow" aria-live="polite">
      {active
        ? waitingForPicker
          ? <><span>Verification starts after selection</span><span>Elapsed {formatElapsed(elapsed)}</span></>
          : <><span>{counts.completed} of {counts.total} files finished</span><span>Elapsed {formatElapsed(elapsed)}</span></>
        : <span>{counts.total ? `${counts.registered} verified · ${counts.failed} failed` : task.error ? 'Request failed' : 'No files selected'}</span>}
      {!active && heldCount > 0 && <span className="import-held">
        {heldCount === counts.registered ? 'Processing held' : heldCount + ' held'}</span>}
    </div>
    {waitingForPicker && <p className="import-task-note">Choose recordings in the Windows file picker. Files are read and verified after you confirm the selection.</p>}
    {task.error && <Problem message={task.error} />}
    {task.files.length > 0 && <ul className="import-file-list" aria-label="Files in this import">
      {task.files.map(file => <li className="import-file" data-status={file.status} key={file.id}>
        <Icon name={file.status === 'registered' ? 'check' : file.status === 'failed' ? 'alert'
          : file.status === 'verifying' ? 'activity' : 'clock'} size={14} />
        <span className="import-file-main">
          <strong className="truncate" title={file.path}>{file.name}</strong>
          {file.status === 'failed' && <small>{file.error || 'Could not verify this file.'}</small>}
          {file.status === 'registered' && file.reused && <small>Already in Library · existing index reused</small>}
          {file.status === 'verifying' && <small>Reading the file to check duplicates and verify its video stream…</small>}
          {file.status === 'waiting' && <small>Waiting to verify</small>}
        </span>
        <span className="import-file-state">{file.status === 'registered' ? (file.reused ? 'Reused' : 'Verified')
          : file.status === 'failed' ? 'Failed' : file.status === 'verifying' ? 'Verifying' : 'Waiting'}</span>
      </li>)}
    </ul>}
    {!active && <div className="import-task-actions">
      {failures > 0 && <button type="button" className="studio-button" onClick={() => retryTask(task.id)}>
        <Icon name="retry" size={14} />{counts.failed > 0 ? `Retry failed (${counts.failed})`
          : task.kind === 'picker' ? 'Open picker again' : 'Try again'}</button>}
      {counts.registered > 0 && <a className="studio-button"
        href={task.videos[0] ? page('processing', task.projectId, task.videos[0].id) : page('processing', task.projectId)}>
        View recording status</a>}
    </div>}
  </section>
}

export function ImportCenter() {
  const { tasks, clearCompleted } = useImportTasks()
  const [collapsed, setCollapsed] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const active = tasks.filter(task => task.stage === 'verifying')
  const hasActive = active.length > 0
  useEffect(() => {
    if (!hasActive) return
    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 1000)
    return () => window.clearInterval(timer)
  }, [hasActive])
  const activeKey = active.map(task => task.id).join('|')
  const previousActive = useRef(activeKey)
  useEffect(() => {
    if (activeKey && activeKey !== previousActive.current) setCollapsed(false)
    if (!activeKey) setNow(Date.now())
    previousActive.current = activeKey
  }, [activeKey])
  const failedKey = tasks.filter(taskAttention).map(task => task.id + ':' + (task.finishedAt ?? 0)).join('|')
  const previousFailed = useRef(failedKey)
  useEffect(() => {
    if (failedKey && failedKey !== previousFailed.current) setCollapsed(false)
    previousFailed.current = failedKey
  }, [failedKey])
  if (!tasks.length) return null

  const completed = tasks.filter(task => task.stage === 'completed')
  const registeredTotal = completed.reduce((total, task) => total + importTaskCounts(task).registered, 0)
  const failedTotal = completed.reduce((total, task) => {
    const counts = importTaskCounts(task)
    return total + counts.failed + (task.error && counts.total === 0 ? 1 : 0)
  }, 0)
  const activeCounts = active.reduce((sum, task) => {
    const counts = importTaskCounts(task)
    return { completed: sum.completed + counts.completed, total: sum.total + counts.total }
  }, { completed: 0, total: 0 })
  const activeProjects = [...new Set(active.map(task => task.projectName))].join(', ')
  const title = active.length
    ? active.length === 1
      ? active[0].kind === 'picker' ? 'Choosing recordings' : 'Verifying recordings'
      : `Verifying ${active.length} import batches`
    : failedTotal ? 'Import needs attention' : 'Import complete'
  const detail = active.length
    ? activeProjects + (activeCounts.total ? ' · ' + activeCounts.completed + ' of ' + activeCounts.total + ' finished' : '')
    : `${registeredTotal} verified · ${failedTotal} failed`
  return <aside className={'import-center' + (collapsed ? ' collapsed' : '')} aria-label="Import activity">
    <header className="import-center-header">
      <span className={'import-center-icon' + (active.length ? ' active' : failedTotal ? ' attention' : '')}>
        <Icon name={active.length ? 'activity' : failedTotal ? 'alert' : 'check'} size={17} />
      </span>
      <div className="import-center-title" aria-live="polite">
        <strong>{title}</strong><span>{detail}</span>
      </div>
      {completed.length > 1 && <button type="button" className="import-center-clear" onClick={clearCompleted}>Clear finished</button>}
      <button type="button" className="icon-button import-center-toggle" aria-expanded={!collapsed}
        aria-label={collapsed ? 'Show import activity' : 'Hide import activity'} title={collapsed ? 'Show import activity' : 'Hide import activity'}
        onClick={() => setCollapsed(value => !value)}><Icon name={collapsed ? 'up' : 'chevron'} size={16} /></button>
    </header>
    {!collapsed && <div className="import-center-body">
      {tasks.map(task => <TaskCard key={task.id} task={task} now={now} />)}
    </div>}
  </aside>
}

export { formatElapsed }
