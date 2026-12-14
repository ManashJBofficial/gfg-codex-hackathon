import { useEffect, useRef, useState } from 'react'
import { api, ApiError, errorMessage } from '../api'
import { clock, mediaPath, projectPath, recordingName } from './data'
import type { Recording } from './data'
import { Checkbox, Dialog, Icon, Problem, Skeleton } from './ui'
import { chatReadiness, processingCaption, recordingPhase, useProcessing } from './processingState'
import { page } from './route'
import { MediaFrame } from './MediaFrame'

export function Thumbnail({ recording }: { recording: Recording }) {
  const root = useRef<HTMLDivElement>(null)
  const [visible, setVisible] = useState(false)
  const [failedFrame, setFailedFrame] = useState<string>()
  const [failedVideo, setFailedVideo] = useState(false)
  const job = useProcessing().jobs[recording.id]
  useEffect(() => {
    if (visible || !root.current) return
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) setVisible(true)
    }, { rootMargin: '120px' })
    observer.observe(root.current)
    return () => observer.disconnect()
  }, [visible])
  const frame = job?.thumbnail_id
  const playable = job?.capabilities?.playback ?? recording.original_available !== false
  return <div className="recording-thumb" ref={root}>
    <span className="thumb-empty"><Icon name="film" size={24} /></span>
    {!visible && !job && <Skeleton className="thumb-loading" />}
    {visible && frame && failedFrame !== frame ? <MediaFrame frame={{ id: frame }} onError={() => setFailedFrame(frame)} />
      : visible && !failedVideo && playable &&
        <video src={mediaPath(recording.id)} preload="metadata" muted playsInline aria-hidden="true"
          onLoadedMetadata={event => {
            const video = event.currentTarget
            if (Number.isFinite(video.duration) && video.duration > 0) video.currentTime = Math.min(.15, video.duration / 2)
          }} onError={() => setFailedVideo(true)} />}
    <span className="thumb-duration">{clock(recording.duration)}</span>
  </div>
}

export function RecordingStatus({ recording }: { recording: Recording }) {
  const { jobs, activeIds, errors } = useProcessing()
  const job = jobs[recording.id]
  const error = errors[recording.id]
  const readiness = chatReadiness(recording, job)
  const unavailable = job?.capabilities?.playback === false || (!job && recording.original_available === false)
  const status = unavailable ? 'Original unavailable' : processingCaption(recording, job, error)
  const phase = recordingPhase(recording, job, error)
  const working = activeIds.has(recording.id)
  const tone = working ? ' inline-activity' : phase === 'ready' ? ' ready'
    : phase === 'attention' ? ' attention' : phase === 'paused' ? ' paused' : ''
  return <span className={'recording-status' + tone} title={error ?? readiness?.blockers[0]?.reason}>
    <Icon name={working ? 'activity' : phase === 'attention' ? 'alert' : phase === 'ready' ? 'check' : 'clock'} size={13} />
    <span className="truncate">{status}</span></span>
}

export function RecordingTile({ recording, selected, onClick, blockedInProject }: {
  recording: Recording; selected?: boolean; onClick: () => void; blockedInProject?: string
}) {
  const job = useProcessing().jobs[recording.id]
  const reason = chatReadiness(recording, job)?.blockers[0]?.reason ?? 'Waiting for chat readiness.'
  const preview = <>
    <Thumbnail recording={recording} />
    {selected !== undefined && !blockedInProject && <span className={selected ? 'tile-check selected' : 'tile-check'} aria-hidden="true">
      {selected && <Icon name="check" size={14} />}</span>}
    <span className="tile-text"><strong className="clamp-two" title={recordingName(recording)}>{recordingName(recording)}</strong>
      <RecordingStatus recording={recording} /></span>
  </>
  return blockedInProject ? <div className="recording-tile unavailable-tile">
    {preview}
    <p className="tile-blocker" title={reason}>{reason}</p>
    <a className="tile-processing-link" href={page('processing', blockedInProject, recording.id)}>View recording status</a>
  </div> : <button type="button" className="recording-tile" aria-pressed={selected} onClick={onClick}>{preview}</button>
}

export type Imported = { videos: Recording[]; errors: { path: string; error: string }[] }
export function importErrors(errors: Imported['errors']) {
  return errors.map(item => item.path.split(/[\\/]/).at(-1) + ' · ' + item.error).join('\n')
}

export function ImportDialog({ project, destination, onClose, onImported, nativePicker = true }: {
  project: string; destination?: string; onClose: () => void; onImported: (result: Imported) => void; nativePicker?: boolean
}) {
  const [paths, setPaths] = useState('')
  const [hold, setHold] = useState(false)
  const [phase, setPhase] = useState<'picking' | 'registering' | 'legacy-picker'>()
  const [files, setFiles] = useState(0)
  const [started, setStarted] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [error, setError] = useState('')
  const working = Boolean(phase)
  useEffect(() => {
    if (phase !== 'registering') return
    const timer = window.setInterval(() => setElapsed(Math.floor((performance.now() - started) / 1000)), 1000)
    return () => window.clearInterval(timer)
  }, [phase, started])

  async function register(native: boolean) {
    if (working) return
    setError('')
    try {
      const route = projectPath(project) + '/import'
      const options = hold ? { start_ingestion: false } : {}
      let chosen = paths.split(/\r?\n/).map(path => path.trim()).filter(Boolean)
      if (native) {
        setPhase('picking')
        try {
          const selection = await api<{ paths: string[]; canceled: boolean }>(route + '/choose', {})
          if (selection.canceled) return
          chosen = selection.paths
        } catch (failure) {
          if (!(failure instanceof ApiError) || failure.status !== 404) throw failure
          setPhase('legacy-picker')
          const result = await api<Imported & { canceled?: boolean }>(route + '/local-picker', options)
          if (!result.canceled && result.videos.length) onImported(result)
          else if (!result.canceled) setError(importErrors(result.errors) || 'No recordings were registered.')
          return
        }
      }
      chosen = [...new Set(chosen)]
      if (!chosen.length || chosen.length > 16) {
        setError('Choose between 1 and 16 recordings per import.')
        return
      }
      setFiles(chosen.length)
      setElapsed(0)
      setStarted(performance.now())
      setPhase('registering')
      const result = await api<Imported>(route, { ...options, paths: chosen })
      if (result.videos.length) onImported(result)
      else setError(importErrors(result.errors) || 'No recordings were registered.')
    } catch (error) { setError(errorMessage(error)) }
    finally { setPhase(undefined) }
  }
  return <Dialog title="Add footage" onClose={onClose} busy={working}>
    <p className="studio-muted">{destination ? 'Import into ' + destination + '. ' : ''}
      Select recordings from this computer. They stay in their original location.</p>
    {nativePicker && <button className="studio-button primary" type="button" disabled={working} onClick={() => void register(true)}>
      <Icon name="upload" />Browse recordings</button>}
    <Checkbox className="hold-option" checked={hold} onChange={setHold} disabled={working}>Hold processing after import</Checkbox>
    <details className="advanced-import" open={!nativePicker || undefined}><summary>Enter paths manually</summary>
      <form onSubmit={event => { event.preventDefault(); void register(false) }}>
        <label>Absolute file paths, one per line<textarea value={paths} disabled={working}
          onChange={event => setPaths(event.target.value)} rows={3} /></label>
        <button className="studio-button" disabled={working || !paths.trim()}>Import paths</button>
      </form>
    </details>
    {phase && <div className="import-activity" role="status">
      <p className="inline-activity"><Icon name="activity" size={16} />
        {phase === 'picking' ? 'Choose recordings in the Windows file picker'
          : phase === 'legacy-picker' ? 'Choose recordings in Windows and wait for file verification'
            : 'Verifying ' + files + (files === 1 ? ' recording' : ' recordings')} </p>
      {phase === 'registering' && <p>Reading each file to check for duplicates and verify its video stream. Large files can take longer.</p>}
    </div>}
    {phase === 'registering' && <p className="workspace-note">Registration elapsed {clock(elapsed * 1_000_000)}</p>}
    <Problem message={error} />
  </Dialog>
}
