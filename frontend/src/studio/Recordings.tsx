import { useEffect, useRef, useState } from 'react'
import { api, errorMessage } from '../api'
import type { Observation } from '../api'
import { clock, framePath, mediaPath, projectPath, recordingName, sourcePath, useResource } from './data'
import type { Recording } from './data'
import { Dialog, Icon, Problem } from './ui'

export function Thumbnail({ recording }: { recording: Recording }) {
  const root = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (visible || !root.current) return
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) setVisible(true)
    }, { rootMargin: '120px' })
    observer.observe(root.current)
    return () => observer.disconnect()
  }, [visible])
  const indexed = useResource<{ items: Observation[] }>(visible && recording.context_status !== 'pending'
    ? sourcePath(recording.id) + '/observations?limit=1' : null)
  const frame = indexed.data?.items[0]?.body.evidence?.find(item => item.kind === 'frame')
  return <div className="recording-thumb" ref={root}>
    <span className="thumb-empty"><Icon name="film" size={24} /></span>
    {frame && !failed ? <img src={framePath(frame.id)} alt="" loading="lazy" onError={() => setFailed(true)} />
      : visible && !indexed.loading && !failed && recording.original_available !== false &&
        <video src={mediaPath(recording.id) + '#t=0.15'} preload="metadata" muted playsInline aria-hidden="true"
          onError={() => setFailed(true)} />}
    <span className="thumb-duration">{clock(recording.duration)}</span>
  </div>
}

export function RecordingStatus({ recording }: { recording: Recording }) {
  if (recording.original_available === false) return <span className="recording-status">Original unavailable</span>
  const status = recording.status === 'complete' ? 'Indexed'
    : recording.status === 'indexing' ? 'Indexing'
    : recording.status === 'error' ? 'Needs attention' : 'Awaiting index'
  return <span className={status === 'Indexed' ? 'recording-status ready' : 'recording-status'}>
    <Icon name={status === 'Indexed' ? 'check' : 'activity'} size={13} />{status}</span>
}

export function RecordingTile({ recording, selected, onClick }: {
  recording: Recording; selected?: boolean; onClick: () => void
}) {
  return <button type="button" className="recording-tile" aria-pressed={selected} onClick={onClick}>
    <Thumbnail recording={recording} />
    {selected !== undefined && <span className={selected ? 'tile-check selected' : 'tile-check'} aria-hidden="true">
      {selected && <Icon name="check" size={14} />}</span>}
    <span className="tile-text"><strong title={recordingName(recording)}>{recordingName(recording)}</strong>
      <RecordingStatus recording={recording} /></span>
  </button>
}

type Imported = { videos: Recording[]; errors: { path: string; error: string }[]; canceled?: boolean }

export function ImportDialog({ project, onClose, onImported }: {
  project: string; onClose: () => void; onImported: (videos: Recording[]) => void
}) {
  const [paths, setPaths] = useState('')
  const [hold, setHold] = useState(false)
  const [working, setWorking] = useState(false)
  const [error, setError] = useState('')
  async function register(native: boolean) {
    setWorking(true)
    setError('')
    try {
      const route = projectPath(project) + '/import'
      const options = hold ? { start_ingestion: false } : {}
      const result = await api<Imported>(native ? route + '/local-picker' : route, native ? options :
        { ...options, paths: paths.split(/\r?\n/).map(path => path.trim()).filter(Boolean) })
      if (result.videos.length) onImported(result.videos)
      if (result.errors.length) {
        setError(result.errors.map(item => item.path.split(/[\\/]/).at(-1) + ' · ' + item.error).join('\n'))
      } else if (!result.canceled) onClose()
    } catch (error) { setError(errorMessage(error)) }
    finally { setWorking(false) }
  }
  return <Dialog title="Add footage" onClose={() => { if (!working) onClose() }}>
    <p className="studio-muted">Select recordings from this computer. They stay in their original location.</p>
    <button className="studio-button primary" type="button" disabled={working} onClick={() => void register(true)}>
      <Icon name="upload" />{working ? 'Waiting for import…' : 'Browse recordings'}</button>
    <label className="hold-option"><input type="checkbox" checked={hold}
      onChange={event => setHold(event.target.checked)} /> Hold processing after import</label>
    <details className="advanced-import"><summary>Enter paths manually</summary>
      <form onSubmit={event => { event.preventDefault(); void register(false) }}>
        <label>Absolute file paths, one per line<textarea value={paths} onChange={event => setPaths(event.target.value)} rows={3} /></label>
        <button className="studio-button" disabled={working || !paths.trim()}>Import paths</button>
      </form>
    </details>
    <Problem message={error} />
  </Dialog>
}
