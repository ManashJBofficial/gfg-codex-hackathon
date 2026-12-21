import { useEffect, useRef, useState } from 'react'
import { api, ApiError, errorMessage } from '../api'
import { clock, mediaPath, playbackThumbnailPath, projectPath, recordingName, useResource } from './data'
import type { Recording } from './data'
import { Checkbox, Dialog, Icon, Problem, Skeleton } from './ui'
import { chatReadiness, processingCaption, recordingPhase, useProcessing } from './processingState'
import { page } from './route'
import { MediaFrame } from './MediaFrame'
import { previewMode } from './preview'
import { normalizeImportPaths, useImportTasks } from './importTasks'
import { processingPreference, providerName, rememberProcessing, useEnhancement } from './enhancement'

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
  const direct = previewMode(recording) === 'direct'
  return <div className="recording-thumb" ref={root}>
    <span className="thumb-empty"><Icon name="film" size={24} /></span>
    {!visible && !job && <Skeleton className="thumb-loading" />}
    {visible && frame && failedFrame !== frame ? <MediaFrame frame={{ id: frame }} onError={() => setFailedFrame(frame)} />
      : visible && !failedVideo && playable && direct
        ? <video src={mediaPath(recording.id)} preload="metadata" muted playsInline aria-hidden="true"
          onLoadedMetadata={event => {
            const video = event.currentTarget
            if (Number.isFinite(video.duration) && video.duration > 0) video.currentTime = Math.min(.15, video.duration / 2)
          }} onError={() => setFailedVideo(true)} />
        : visible && !failedVideo && playable
          ? <img src={playbackThumbnailPath(recording.id, Math.min(500_000, Math.floor(recording.duration / 2)))}
            alt="" loading="lazy" onError={() => setFailedVideo(true)} />
          : null}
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

export type Imported = { videos: Recording[]; errors: { path: string; error: string; code?: string }[] }
export function importErrors(errors: Imported['errors']) {
  return errors.map(item => item.path.split(/[\\/]/).at(-1) + ' · ' + item.error).join('\n')
}

export function ImportDialog({ project, projectName, onClose, nativePicker = true }: {
  project: string; projectName?: string; onClose: () => void; nativePicker?: boolean
}) {
  const { startFiles, startLegacyPicker } = useImportTasks()
  const requiredModels = useResource<{ installed: boolean }>('/system/setup/required-models')
  const [paths, setPaths] = useState('')
  const [hold, setHold] = useState(false)
  const enhancement = useEnhancement()
  const [preferred, setPreferred] = useState(processingPreference)
  const enhancedAvailable = Boolean(enhancement.status?.available)
  const enhanced = preferred === 'enhanced' && enhancedAvailable
  const [picking, setPicking] = useState(false)
  const [error, setError] = useState('')
  const [pickerError, setPickerError] = useState(false)
  const route = projectPath(project) + '/import'

  function begin(chosen: string[]) {
    const normalized = normalizeImportPaths(chosen)
    if (!normalized.length || normalized.length > 16) {
      setPickerError(false)
      setError(normalized.length > 16
        ? 'Choose between 1 and 16 recordings per import.'
        : 'Choose at least one recording to import.')
      return false
    }
    startFiles({ projectId: project, projectName, paths: normalized, hold, enhanced })
    onClose()
    return true
  }

  async function chooseFiles() {
    if (picking) return
    setError('')
    setPickerError(false)
    setPicking(true)
    try {
      const selection = await api<{ paths: string[]; canceled: boolean }>(route + '/choose', {})
      setPicking(false)
      if (selection.canceled) return
      begin(selection.paths)
    } catch (failure) {
      if (failure instanceof ApiError && failure.status === 404) {
        // Older backend: the combined picker registers files before it responds.
        // Start it as a background task so the dialog still closes immediately.
        setPicking(false)
        startLegacyPicker({ projectId: project, projectName, hold, enhanced })
        onClose()
        return
      }
      setPicking(false)
      setPickerError(true)
      setError(errorMessage(failure))
    }
  }

  function importPaths() {
    setError('')
    setPickerError(false)
    begin(paths.split(/\r?\n/))
  }

  return <Dialog title="Add footage" onClose={onClose} busy={picking}>
    <p className="studio-muted">{projectName ? 'Import into ' + projectName + '. ' : ''}
      Select recordings from this computer. They stay in their original location, and verification continues in the background after this dialog closes.</p>
    {requiredModels.data && !requiredModels.data.installed && <p className="workspace-note import-models-warning" role="status">
      <Icon name="alert" size={15} /> Indexing needs these models. <a href={page('settings', project) + '?tab=system'}>Download required models in Settings → System</a>.
    </p>}
    <p className="import-privacy"><Icon name="shield" size={15} />
      <span>Each file is read locally to check for duplicates and verify a full SHA-256 fingerprint and its video stream.</span></p>
    {nativePicker && <button className={'studio-button primary import-browse' + (picking ? ' busy' : '')} type="button"
      disabled={picking} data-busy={picking || undefined} onClick={() => void chooseFiles()}>
      <Icon name={picking ? 'activity' : 'upload'} size={16} />
      {picking ? 'Waiting for file picker…' : pickerError ? 'Try file picker again' : 'Browse recordings'}</button>}
    <div className="import-processing">
      <span className="import-processing-label" id="import-processing-label">Processing</span>
      <div className="segmented" role="group" aria-labelledby="import-processing-label">
        <button type="button" aria-pressed={!enhanced} disabled={picking}
          onClick={() => { setPreferred('local'); rememberProcessing('local') }}>Local</button>
        <button type="button" aria-pressed={enhanced} disabled={picking || !enhancedAvailable}
          title={enhancedAvailable ? undefined : enhancement.status?.reason}
          onClick={() => enhancement.authorize(() => { setPreferred('enhanced'); rememberProcessing('enhanced') })}>Enhanced</button>
      </div>
      <p className="import-processing-note">{enhanced
        ? 'Local indexing first, then richer scene, activity and plan understanding with ' + providerName(enhancement.status?.provider) + '.'
        : enhancedAvailable ? 'Speech, visual search and chat stay on this computer. You can enhance recordings later.'
        : (enhancement.status?.reason || 'Speech, visual search and chat stay on this computer.')}</p>
    </div>
    <Checkbox className="hold-option" checked={hold} onChange={setHold} disabled={picking}>Hold processing after import</Checkbox>
    {hold && <p className="workspace-note">Recordings are added without starting indexing. Resume them when ready from Recording status.</p>}
    <details className="advanced-import" open={!nativePicker || undefined}><summary>Enter paths manually</summary>
      <form onSubmit={event => { event.preventDefault(); importPaths() }}>
        <label>Absolute file paths, one per line<textarea value={paths} disabled={picking}
          placeholder={'D:\\Footage\\recording.mp4'} onChange={event => setPaths(event.target.value)} rows={3} /></label>
        <p className="import-hint">One absolute path per line · up to 16 files per import.</p>
        <button className="studio-button" disabled={picking || !paths.trim()}><Icon name="upload" size={15} />Import paths</button>
      </form>
    </details>
    {picking && <div className="import-activity" role="status">
      <p className="inline-activity"><Icon name="activity" size={16} />
        <span>Choose recordings in the Windows file picker</span></p>
      <p>Verification runs in the background after selection, so you can keep using the workspace while files are checked.</p>
    </div>}
    <Problem message={error} />
    {enhancement.dialog}
  </Dialog>
}
