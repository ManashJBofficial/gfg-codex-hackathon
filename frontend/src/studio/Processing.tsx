import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails, Source } from '../api'
import { clock, recordingName, sourcePath, useResource } from './data'
import type { Recording } from './data'
import { useFeedback } from './feedback'
import { chatReadiness, numberValue, processingCaption, ratio, stageNames, useProcessing, useWatchProcessing } from './processingState'
import type { ProcessingSnapshot } from './processingState'
import { Thumbnail } from './Recordings'
import { page } from './route'
import { Confirm, Empty, Icon, Problem, SkeletonCards, SkeletonRows } from './ui'

type StageProgress = { completed?: number; total?: number; eta_seconds?: number | null; windows_per_minute?: number; device?: string }
type Hardware = {
  actual_device?: string; checkpoint_devices?: string[]; indexed_frames?: { cpu: number; nvdec: number }
  codec?: string; runtime_fallback?: string; runtime_fallbacks?: string[]; cuda_initialization_fallbacks?: string[]
  admission?: { requested?: string; selected?: string; reason?: string }
  gpu_probe?: { free_mib?: number; total_mib?: number }
}

function deviceLabel(mode: string) {
  if (mode.toLowerCase() === 'cpu') return 'CPU'
  if (mode.toLowerCase().startsWith('cuda')) return 'CUDA GPU'
  return mode
}

function fileSize(size?: number) {
  if (size === undefined) return undefined
  if (size >= 1024 ** 3) return (size / 1024 ** 3).toFixed(2) + ' GiB'
  if (size < 1024 ** 2) return Math.round(size / 1024) + ' KiB'
  return (size / 1024 ** 2).toFixed(1) + ' MiB'
}

function Stage({ name, text, value, running = false }: {
  name: string; text: string; value?: number; running?: boolean
}) {
  const percent = value === undefined ? undefined : Math.floor(value * 100)
  return <div className="processing-stage">
    <div className="row spread"><span>{name}</span><span>{text}</span></div>
    {percent !== undefined ? <div className={'processing-meter' + (running ? ' flowing' : '')}
      role="progressbar" aria-label={name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
      <span style={{ width: percent + '%' }} />
    </div> : running && <div className="processing-meter indeterminate" aria-hidden="true"><span /></div>}
  </div>
}

function TechnicalDetails({ job }: { job: ProcessingSnapshot }) {
  return <details className="processing-details">
    <summary>Technical details</summary>
    <dl>{Object.entries(job.stages).map(([stage, values]) => {
      const hardware = values.hardware as Hardware | undefined
      const admission = hardware?.admission
      const gpu = hardware?.gpu_probe
      const fallbacks = [hardware?.runtime_fallback, ...(hardware?.runtime_fallbacks ?? []),
        ...(hardware?.cuda_initialization_fallbacks ?? [])].filter(Boolean)
      return <div key={stage}>
        <dt>{stageNames[stage] ?? stage}</dt>
        <dd>{typeof values.state === 'string' && values.state.replaceAll('_', ' ')}
          {typeof values.reason === 'string' && <p>{values.reason}</p>}
          {hardware?.codec && <p>Codec {hardware.codec}</p>}
          {admission?.selected && <p>Device admission {admission.selected}
            {admission.requested && ' · requested ' + admission.requested}
            {admission.reason && ' · ' + admission.reason.replaceAll('_', ' ')}</p>}
          {typeof gpu?.free_mib === 'number' && typeof gpu.total_mib === 'number' &&
            <p>GPU memory at admission {gpu.free_mib} of {gpu.total_mib} MiB free</p>}
          {hardware?.indexed_frames && <p>Indexed frames {hardware.indexed_frames.nvdec} NVDEC / {hardware.indexed_frames.cpu} CPU</p>}
          {fallbacks.map((reason, index) => <p key={index}>Fallback {reason}</p>)}
        </dd>
      </div>
    })}</dl>
    {job.next_retry_epoch_s && <p>Next retry {new Date(job.next_retry_epoch_s * 1000).toLocaleTimeString()}</p>}
    {!!job.retry_count && <p>Retry attempts {job.retry_count}</p>}
  </details>
}

function JobCard({ recording, project, focused }: { recording: Recording; project: string; focused: boolean }) {
  const { jobs, activeIds, errors, refresh } = useProcessing()
  const job = jobs[recording.id]
  const statusFailure = errors[recording.id]
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(false)
  const notify = useFeedback()
  const status = job?.state
  const running = activeIds.has(recording.id)
  const active = running ? job?.active_stages ?? [] : []
  const indexed = numberValue(job?.coverage.indexed_us)
  const visual = ratio(indexed, recording.duration)
  const visualSeconds = numberValue(job?.coverage.visual_seconds)
  const visualSpeed = indexed && visualSeconds ? indexed / 1_000_000 / visualSeconds : undefined
  const speech = job?.stages.speech?.progress as StageProgress | undefined
  const speechStage = job?.stages.speech?.state
  const audio = job?.audio_status ?? (speechStage === 'ready' ? 'complete'
    : speechStage === 'skipped' ? 'silent' : speechStage === 'disabled' ? 'disabled' : recording.audio_status)
  const audioComplete = audio === 'complete'
  const speechFraction = audioComplete ? 1 : audio === 'silent' || audio === 'disabled' ? undefined : ratio(speech?.completed, speech?.total)
  const speechState = job?.has_audio === false ? 'No audio track' : audioComplete ? 'Complete' : audio === 'silent' ? 'No speech required'
    : audio === 'disabled' ? 'Unavailable in this setup' : speechFraction !== undefined
      ? speech?.completed + ' / ' + speech?.total + ' windows this run'
      : audio === 'error' ? 'Needs attention' : active.includes('speech') ? 'Processing' : audio === 'partial' ? 'Partial' : 'Pending'
  const readiness = chatReadiness(recording, job)
  const searchBlocker = readiness?.blockers[0]
  const searchStage = active.find(stage => ['semantic', 'overview', 'fusion', 'discovery', 'knowledge'].includes(stage))
  const searchRatio = searchStage === 'semantic' ? ratio(job?.coverage.observation_count, job?.coverage.planned_observations)
    : searchStage === 'fusion' ? ratio(job?.fusion_progress?.completed, job?.fusion_progress?.total) : undefined
  const searchText = readiness?.ready ? 'Ready to chat' : searchStage ? stageNames[searchStage] :
    searchBlocker?.stage === 'knowledge' ? 'Building search index' : 'Waiting for required stages'
  const visualHardware = job?.stages.visual?.hardware as Hardware | undefined
  const speechHardware = job?.stages.speech?.hardware as Hardware | undefined
  const currentSpeechDevice = speech?.device ?? speechHardware?.actual_device
  const devices = [...new Set([...(speechHardware?.checkpoint_devices ?? []), ...(currentSpeechDevice ? [currentSpeechDevice] : [])])]
  const decoded = visualHardware?.indexed_frames
  const decodeLabel = decoded && (decoded.cpu || decoded.nvdec)
    ? [decoded.cpu ? 'CPU' : '', decoded.nvdec ? 'NVDEC GPU' : ''].filter(Boolean).join(' + ') : undefined
  const canPause = status === 'queued' || status === 'processing' || status === 'retry_scheduled'
  const canResume = status === 'paused' || status === 'failed' || status === 'canceled' ||
    status === 'blocked' && searchBlocker?.stage !== 'knowledge'
  const canCancel = canPause || status === 'paused'
  const speechEta = active.includes('speech') ? numberValue(speech?.eta_seconds) : undefined
  const speechSpeed = active.includes('speech') && (speech?.completed ?? 0) >= 2
    ? numberValue(speech?.windows_per_minute) : undefined
  const semanticEta = active.some(stage => stage === 'semantic' || stage === 'overview')
    ? numberValue(job?.semantic_run?.estimated_seconds) : undefined
  const elapsed = numberValue(job?.elapsed_wall_seconds)
  const activeSeconds = numberValue(job?.active_seconds)
  const banner = error || job?.error || (status === 'blocked' && searchBlocker?.stage !== 'knowledge' ? searchBlocker?.reason : undefined)
  const stream = recording.streams?.find(item => item.index === recording.video_stream)
  const width = job?.width ?? stream?.width, height = job?.height ?? stream?.height
  const resolution = width && height ? width + ' × ' + height : undefined

  async function action(suffix: string, result: string) {
    if (busy) return
    setBusy(true)
    setError('')
    try {
      await api(sourcePath(recording.id) + suffix, {})
      refresh()
      notify(result)
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }

  return <article className={'processing-card' + (focused ? ' focused-job' : '')}>
    <header className="processing-card-header">
      <Thumbnail recording={recording} />
      <div className="processing-card-name">
        <div className={'job-status' + (running ? ' inline-activity' : '') + (readiness?.ready ? ' is-ready' : '')}>
          <Icon name={running ? 'activity' : readiness?.ready ? 'check' : statusFailure || status === 'failed' ? 'alert' : 'clock'} size={15} />
          {processingCaption(recording, job, statusFailure)}
        </div>
        <h2><a href={page('recording', project, recording.id)} title={recording.filename}>{recordingName(recording)}</a></h2>
        {recording.display_name?.trim() && recording.filename !== recordingName(recording) &&
          <p className="job-filename" title={recording.filename}>{recording.filename}</p>}
        <p>{[clock(recording.duration), resolution, fileSize(job?.size_bytes ?? recording.size)].filter(Boolean).join(' · ')}</p>
      </div>
    </header>
    {statusFailure && <div className="row wrap">
      <Problem message={statusFailure} />
      <button className="studio-button" type="button" onClick={refresh}>Retry status</button>
    </div>}
    {!job ? (!statusFailure && <SkeletonRows label="Loading recording processing details" />) : <>
      {active.length > 0 && <p className="active-job-stages">{active.map(stage => stageNames[stage] ?? stage).join(' · ')}</p>}
      <div className="processing-card-stages">
        <Stage name="Visual indexing" text={visual === 1 && (job.stages.visual?.state === 'ready' || readiness?.ready) ? 'Complete'
          : visual === undefined ? 'No coverage measurement' : Math.floor(visual * 100) + '% scanned'}
          value={visual} running={active.includes('visual')} />
        <Stage name="Audio transcription" text={speechState} value={speechFraction} running={active.includes('speech')} />
        <Stage name="Search preparation" text={searchText} value={searchRatio}
          running={Boolean(searchStage)} />
      </div>
      <dl className="job-metrics">
        {elapsed !== undefined && <div><dt>Elapsed</dt><dd>{clock(elapsed * 1_000_000)}</dd></div>}
        {activeSeconds !== undefined && <div><dt>Active time</dt><dd>{clock(activeSeconds * 1_000_000)}</dd></div>}
        {indexed !== undefined && <div><dt>Footage scanned</dt><dd>{clock(indexed)}</dd></div>}
        {visualSpeed !== undefined && <div><dt>Visual scan speed</dt><dd>{visualSpeed.toFixed(1)}× realtime</dd></div>}
        {speechSpeed !== undefined && <div><dt>Audio rate</dt><dd>{speechSpeed.toFixed(1)} windows/min</dd></div>}
        {speechEta !== undefined && <div><dt>Audio stage estimate</dt><dd>{clock(Math.ceil(speechEta) * 1_000_000)}</dd></div>}
        {semanticEta !== undefined && <div><dt>Current reasoning stage estimate</dt><dd>{clock(Math.ceil(semanticEta) * 1_000_000)}</dd></div>}
      </dl>
      {(decodeLabel || devices.length > 0) && <div className="job-devices">
        {decodeLabel && <span>Decoded on {decodeLabel}</span>}
        {!!devices.length && <span>Speech on {devices.map(deviceLabel).join(' + ')}</span>}
      </div>}
      <Problem message={banner} />
      <div className="row wrap job-actions">
        {canPause && <button type="button" className="studio-button" disabled={busy || Boolean(statusFailure)}
          onClick={() => void action('/ingestion/pause', 'Pause requested')}><Icon name="pause" size={15} />Pause</button>}
        {canResume && <button type="button" className="studio-button" disabled={busy || Boolean(statusFailure)}
          onClick={() => void action('/resume', 'Resume requested')}><Icon name={status === 'failed' || status === 'blocked' ? 'retry' : 'play'} size={15} />
          {status === 'failed' || status === 'blocked' ? 'Retry' : 'Resume'}</button>}
        {canCancel && <button type="button" className="studio-button" disabled={busy || Boolean(statusFailure)} onClick={() => setConfirm(true)}>
          <Icon name="stop" size={14} />Cancel</button>}
      </div>
      {(Object.keys(job.stages).length > 0 || job.retry_count) ? <TechnicalDetails job={job} /> : null}
    </>}
    {confirm && <Confirm title="Cancel processing?" message={'Stop pending work for ' + recordingName(recording) + '? Completed checkpoints are kept.'}
      action="Cancel processing" destructive onClose={() => setConfirm(false)}
      onAccept={() => void action('/ingestion/cancel', 'Cancellation requested')} />}
  </article>
}

export function Processing({ project, target, registered, importWarning, dismissWarning, add }: {
  project: ProjectDetails; target?: string; registered: Recording[]; importWarning: string;
  dismissWarning: () => void; add: () => void
}) {
  const [limit, setLimit] = useState(12)
  const records = new Map<string, Recording>([...registered, ...project.videos].map(video => [video.id, video]))
  const missing = useResource<Source>(target && !records.has(target) ? sourcePath(target) : null)
  if (missing.data) records.set(missing.data.id, missing.data)
  const focused = target ? records.get(target) : undefined
  useWatchProcessing([...registered.map(video => video.id), ...(target ? [target] : [])])
  const visible = [...(focused ? [focused] : []), ...[...records.values()].filter(video => video.id !== focused?.id)]
  return <div className="studio-page processing-page">
    <header className="page-heading row spread wrap"><div><h1>Recording status</h1>
      <p>Indexing and chat readiness for {project.name}.</p></div>
      <button type="button" className="studio-button primary" onClick={add}><Icon name="plus" />Add recordings</button></header>
    {importWarning && <section className="import-warning" aria-label="Files that could not be imported">
      <div className="row spread"><h2>Some files could not be imported</h2>
        <button type="button" className="icon-button" aria-label="Dismiss import issues" onClick={dismissWarning}><Icon name="close" size={16} /></button></div>
      <Problem message={importWarning} />
    </section>}
    {missing.error && <div className="row wrap"><Problem message={missing.error} />
      <button className="studio-button" type="button" onClick={missing.refresh}>Retry recording</button></div>}
    {missing.loading && <SkeletonCards label="Loading selected recording" className="processing-grid" count={1} />}
    {!visible.length && !missing.loading && <Empty icon="clock" title="No recordings to process" />}
    <div className="processing-grid">{visible.slice(0, limit).map(recording =>
      <JobCard key={recording.id} recording={recording} project={project.id} focused={recording.id === target} />)}</div>
    {visible.length > limit && <button type="button" className="studio-button"
      onClick={() => setLimit(value => value + 12)}>Show more recordings</button>}
  </div>
}
