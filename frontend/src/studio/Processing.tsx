import { useId, useState } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails, Source } from '../api'
import { clock, recordingName, sourcePath, useResource } from './data'
import type { Recording } from './data'
import { useFeedback } from './feedback'
import { chatReadiness, numberValue, processingCaption, ratio, stageNames, useProcessing, useWatchProcessing } from './processingState'
import type { ProcessingSnapshot } from './processingState'
import { Thumbnail } from './Recordings'
import { page } from './route'
import { Confirm, Empty, Icon, Problem, Skeleton, SkeletonRows } from './ui'
import { canEnhance, useEnhancement } from './enhancement'
import type { EnhancementStatus } from './enhancement'

type StageProgress = { completed?: number; total?: number; eta_seconds?: number | null; windows_per_minute?: number; device?: string }
type Hardware = {
  actual_device?: string; checkpoint_devices?: string[]; indexed_frames?: { cpu: number; nvdec: number }
  codec?: string; runtime_fallback?: string; runtime_fallbacks?: string[]; cuda_initialization_fallbacks?: string[]
  speech_initialization_fallbacks?: string[]; checkpoint_backends?: string[]
  admission?: { requested?: string; selected?: string; reason?: string }
  gpu_probe?: { free_mib?: number; total_mib?: number }
}
type JobTone = 'ready' | 'active' | 'waiting' | 'paused' | 'attention'
type StageState = 'done' | 'active' | 'paused' | 'attention' | 'pending' | 'skipped'

const SEARCH_STAGES = new Set(['semantic', 'overview', 'fusion', 'discovery', 'knowledge'])
const PAGE_SIZE = 50
const stageStateLabels: Record<StageState, string> = {
  done: 'done', active: 'in progress', paused: 'paused', attention: 'needs attention', pending: 'pending', skipped: 'skipped',
}

const settingsModels = (project: string) => page('settings', project) + '?tab=models'

function deviceLabel(mode: string) {
  if (mode.toLowerCase() === 'cpu') return 'CPU'
  if (mode.toLowerCase().startsWith('cuda')) return 'CUDA GPU'
  if (mode.toLowerCase() === 'vulkan') return 'Vulkan GPU'
  return mode
}

function fileSize(size?: number) {
  if (size === undefined) return undefined
  if (size >= 1024 ** 3) return (size / 1024 ** 3).toFixed(2) + ' GiB'
  if (size < 1024 ** 2) return Math.round(size / 1024) + ' KiB'
  return (size / 1024 ** 2).toFixed(1) + ' MiB'
}

function stateTone(status: ProcessingSnapshot['state'] | undefined, ready: boolean, knowledgeOnly: boolean): JobTone {
  if (!status) return 'waiting'
  if (status === 'ready') return ready ? 'ready' : 'attention'
  if (status === 'paused') return 'paused'
  if (status === 'failed' || status === 'canceled') return 'attention'
  if (status === 'blocked') return knowledgeOnly ? 'active' : 'attention'
  if (status === 'processing') return 'active'
  return 'waiting'
}

function toneIcon(tone: JobTone) {
  if (tone === 'active') return 'activity' as const
  if (tone === 'ready') return 'check' as const
  if (tone === 'paused') return 'pause' as const
  if (tone === 'attention') return 'alert' as const
  return 'clock' as const
}

function jobDescription(job: ProcessingSnapshot | undefined, ready: boolean, knowledgeOnly: boolean,
  active: string[], statusFailure?: string) {
  if (statusFailure) return 'Processing status could not be loaded. Retry status to check this recording again.'
  if (!job) return 'Checking processing status…'
  const intelligence = job.intelligence?.state
  if (ready && intelligence === 'ready') return 'Enhanced intelligence is ready for questions about scenes, activities, plans and outcomes.'
  if (ready && (intelligence === 'running' || intelligence === 'queued'))
    return 'Local search and chat are ready. Enhanced intelligence is being built in the background.'
  if (ready && intelligence === 'paused') return 'Local search and chat are ready. Enhancement is paused and resumes from saved checkpoints.'
  if (ready && (intelligence === 'failed' || intelligence === 'blocked'))
    return 'Local search and chat are ready. ' + (job.intelligence?.reason || 'Enhancement did not finish. Retry to continue from saved checkpoints.')
  if (ready) return 'Ready for questions. Start a chat or open the recording to keep working with this footage.'
  switch (job.state) {
    case 'queued':
      return 'Queued for local processing. Indexing starts automatically when a local worker is free.'
    case 'processing':
      return active.length
        ? active.map(stage => stageNames[stage] ?? stage).join(' and ') + ' running locally. Processing continues in the background.'
        : 'Processing locally in the background.'
    case 'pausing':
      return 'Pause requested. Waiting for the current processing step to stop safely.'
    case 'paused':
      return 'Paused. Resume to continue from saved checkpoints.'
    case 'canceling':
      return 'Cancellation requested. Waiting for the current processing step to stop safely.'
    case 'canceled':
      return 'Canceled. Resume to start indexing again from saved checkpoints.'
    case 'retry_scheduled':
      return job.next_retry_epoch_s
        ? 'A retry is scheduled for ' + new Date(job.next_retry_epoch_s * 1000).toLocaleTimeString() + '.'
        : 'A retry is scheduled automatically.'
    case 'failed':
      return 'Failed. Retry to start again from saved checkpoints.'
    case 'blocked':
      return knowledgeOnly
        ? 'Finishing the local search index before this recording can be used in chat.'
        : 'Processing is blocked. Resolve the issue below, then retry.'
    case 'ready':
      return 'Ready for questions. Start a chat or open the recording to keep working with this footage.'
    default:
      return ''
  }
}

function DetailStage({ name, text, value, running = false }: {
  name: string; text: string; value?: number; running?: boolean
}) {
  const percent = value === undefined ? undefined : Math.floor(value * 100)
  return <div className="queue-detail-stage">
    <div className="queue-detail-stage-head"><span>{name}</span><span>{text}</span></div>
    {percent !== undefined ? <div className="queue-detail-meter" role="progressbar" aria-label={name}
      aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent} aria-valuetext={text}>
      <span style={{ width: percent + '%' }} /></div>
      : running ? <div className="queue-detail-meter indeterminate" role="progressbar" aria-label={name}
        aria-valuetext={text}><span /></div> : null}
  </div>
}

function TechnicalDetails({ job }: { job: ProcessingSnapshot }) {
  return <details className="queue-tech-details">
    <summary>Technical details</summary>
    <dl>{Object.entries(job.stages).map(([stage, values]) => {
      const hardware = values.hardware as Hardware | undefined
      const admission = hardware?.admission
      const gpu = hardware?.gpu_probe
      const fallbacks = [hardware?.runtime_fallback, ...(hardware?.runtime_fallbacks ?? []),
        ...(hardware?.cuda_initialization_fallbacks ?? []), ...(hardware?.speech_initialization_fallbacks ?? [])].filter(Boolean)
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

function JobRow({ recording, project, enhancement, enhance }: {
  recording: Recording; project: string; enhancement?: EnhancementStatus; enhance: (ids: string[]) => void
}) {
  const { jobs, activeIds, errors, refresh } = useProcessing()
  const job = jobs[recording.id]
  const statusFailure = errors[recording.id]
  const [pendingAction, setPendingAction] = useState('')
  const [error, setError] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const detailId = useId()
  const notify = useFeedback()
  const name = recordingName(recording)
  const status = job?.state
  const running = activeIds.has(recording.id)
  const readiness = chatReadiness(recording, job)
  const blockers = readiness?.blockers ?? []
  const searchBlocker = blockers[0]
  const knowledgeOnly = Boolean(readiness && !readiness.ready && blockers.length > 0
    && blockers.every(blocker => blocker.stage === 'knowledge'))
  const active = running ? job?.active_stages ?? [] : []
  const indexed = numberValue(job?.coverage.indexed_us)
  const visual = ratio(indexed, recording.duration)
  const visualComplete = visual === 1 && (job?.stages.visual?.state === 'ready' || Boolean(readiness?.ready))
  const visualPercent = visual === undefined ? undefined : Math.floor(visual * 100)
  const visualSeconds = numberValue(job?.coverage.visual_seconds)
  const visualSpeed = indexed && visualSeconds ? indexed / 1_000_000 / visualSeconds : undefined
  const speech = job?.stages.speech?.progress as StageProgress | undefined
  const speechStage = job?.stages.speech?.state
  const audio = job?.audio_status ?? (speechStage === 'ready' ? 'complete'
    : speechStage === 'skipped' ? 'silent' : speechStage === 'disabled' ? 'disabled' : recording.audio_status)
  const audioComplete = audio === 'complete'
  const speechFraction = audioComplete ? 1 : audio === 'silent' || audio === 'disabled' ? undefined
    : ratio(speech?.completed, speech?.total)
  const speechCount = speechFraction !== undefined && speech?.total !== undefined
    ? (speech?.completed ?? 0) + ' / ' + speech.total + ' track windows this run' : undefined
  const speechBase = job?.has_audio === false ? 'No audio track'
    : audioComplete ? 'Complete'
    : audio === 'silent' ? 'No speech required'
    : audio === 'disabled' ? 'Unavailable in this setup'
    : audio === 'error' ? 'Needs attention'
    : audio === 'partial' ? 'Partial'
    : speechCount ?? 'Pending'
  const speechSettled = job?.has_audio === false || audioComplete || audio === 'silent'
    || audio === 'disabled' || audio === 'error' || audio === 'partial'
  const speechText = speechSettled ? speechBase
    : status === 'queued' || status === 'retry_scheduled' ? 'Queued'
    : status === 'paused' ? (speechFraction !== undefined ? speechBase + ' · paused' : 'Paused before starting')
    : status === 'canceled' ? (speechFraction !== undefined ? speechBase + ' · canceled' : 'Canceled')
    : status === 'failed' ? 'Needs attention'
    : status === 'blocked' ? (speechFraction !== undefined ? speechBase : 'Needs attention')
    : active.includes('speech') ? (speechFraction !== undefined ? speechCount ?? 'Processing' : 'Processing')
    : speechBase
  const searchActiveStage = active.find(stage => SEARCH_STAGES.has(stage))
  const searchRatio = searchActiveStage === 'semantic' ? ratio(job?.coverage.observation_count, job?.coverage.planned_observations)
    : searchActiveStage === 'fusion' ? ratio(job?.fusion_progress?.completed, job?.fusion_progress?.total) : undefined
  const searchPercent = searchRatio === undefined ? undefined : Math.floor(searchRatio * 100)
  const searchPaused = status === 'paused' && visualComplete && (speechSettled || speechFraction === 1) && !readiness?.ready
  const searchActive = knowledgeOnly || Boolean(searchActiveStage)
    || (status === 'processing' && Boolean(searchBlocker && SEARCH_STAGES.has(searchBlocker.stage)))
  const searchAttention = Boolean(((status === 'blocked' && !knowledgeOnly) || status === 'failed')
    && blockers.some(blocker => SEARCH_STAGES.has(blocker.stage))) || job?.stages.knowledge?.state === 'error'
  const waitingStage = searchBlocker && stageNames[searchBlocker.stage] ? stageNames[searchBlocker.stage].toLowerCase() : 'required stages'
  const searchText = readiness?.ready ? 'Ready to chat'
    : knowledgeOnly && status === 'blocked' ? 'Preparing search index'
    : status === 'queued' || status === 'retry_scheduled' ? 'Queued'
    : status === 'paused' ? (searchPaused ? (searchPercent !== undefined ? searchPercent + '% · paused' : 'Paused') : 'Waiting for ' + waitingStage)
    : status === 'canceled' ? 'Canceled'
    : status === 'failed' ? (searchAttention ? 'Needs attention' : 'Waiting for ' + waitingStage)
    : searchActiveStage ? (stageNames[searchActiveStage] ?? 'Preparing search')
    : status === 'processing' ? (knowledgeOnly ? 'Preparing search index' : 'Waiting for ' + waitingStage)
    : status === 'blocked' ? 'Needs attention'
    : searchBlocker ? 'Waiting for ' + waitingStage : 'Waiting for required stages'
  const visualText = visualComplete ? 'Complete'
    : status === 'queued' || status === 'retry_scheduled' ? 'Queued'
    : visualPercent === undefined ? 'No coverage measurement'
    : status === 'paused' ? visualPercent + '% scanned · paused'
    : status === 'canceled' ? visualPercent + '% scanned · canceled'
    : status === 'failed' ? visualPercent + '% scanned · interrupted'
    : status === 'blocked' && !knowledgeOnly ? visualPercent + '% scanned · needs attention'
    : visualPercent === 0 && !active.includes('visual') && status === 'processing' ? 'Pending'
    : visualPercent + '% scanned'
  const visualState: StageState = visualComplete ? 'done'
    : job?.stages.visual?.state === 'error' ? 'attention'
    : status === 'paused' ? 'paused'
    : active.includes('visual') || (status === 'processing' && job?.stages.visual?.state === 'processing') ? 'active'
    : ((status === 'blocked' && !knowledgeOnly) || status === 'failed') && blockers.some(blocker => blocker.stage === 'visual') ? 'attention'
    : 'pending'
  const audioSkipped = job?.has_audio === false || audio === 'silent' || audio === 'disabled'
  const audioState: StageState = audioSkipped ? 'skipped'
    : audioComplete ? 'done'
    : audio === 'error' || speechStage === 'error' || audio === 'partial' ? 'attention'
    : status === 'paused' ? 'paused'
    : active.includes('speech') || (status === 'processing' && speechStage === 'processing') ? 'active'
    : ((status === 'blocked' && !knowledgeOnly) || status === 'failed') && blockers.some(blocker => blocker.stage === 'speech') ? 'attention'
    : 'pending'
  const searchState: StageState = readiness?.ready ? 'done'
    : searchActive || (knowledgeOnly && status === 'processing') ? 'active'
    : searchPaused ? 'paused'
    : searchAttention ? 'attention'
    : 'pending'
  const stages: { key: string; label: string; state: StageState; title: string }[] = [
    { key: 'verified', label: 'Verified', state: 'done', title: 'File verified and registered' },
    { key: 'visual', label: 'Visual', state: visualState, title: 'Visual indexing: ' + visualText },
    { key: 'audio', label: 'Audio', state: audioState, title: 'Audio transcription: ' + speechText },
    { key: 'search', label: 'Search', state: searchState, title: 'Search preparation: ' + searchText },
  ]
  const intelligence = job?.intelligence
  if (intelligence?.requested || intelligence?.level === 'enhanced') {
    const state = intelligence.state
    stages.push({ key: 'intelligence', label: 'Intelligence',
      state: state === 'ready' ? 'done' : state === 'running' ? 'active' : state === 'paused' ? 'paused'
        : state === 'failed' || state === 'blocked' ? 'attention' : state === 'canceled' ? 'skipped' : 'pending',
      title: 'Enhanced intelligence: ' + (state === 'ready' ? 'ready'
        : intelligence.observations !== undefined && intelligence.planned_observations
          ? intelligence.observations + ' of ' + intelligence.planned_observations + ' scene windows' : state ?? 'pending') })
  }
  const localReady = Boolean(readiness?.ready)
  const enhanceable = localReady && canEnhance(intelligence)
  const enhanceFailed = enhanceable && intelligence?.state === 'failed'
  const enhancing = intelligence?.state === 'running' || intelligence?.state === 'queued' || intelligence?.state === 'paused'
  const visualHardware = job?.stages.visual?.hardware as Hardware | undefined
  const speechHardware = job?.stages.speech?.hardware as Hardware | undefined
  const currentSpeechDevice = speech?.device ?? speechHardware?.actual_device
  const devices = [...new Set([...(speechHardware?.checkpoint_devices ?? []), ...(currentSpeechDevice ? [currentSpeechDevice] : [])])]
  const decoded = visualHardware?.indexed_frames
  const decodeLabel = decoded && (decoded.cpu || decoded.nvdec)
    ? [decoded.cpu ? 'CPU' : '', decoded.nvdec ? 'NVDEC GPU' : ''].filter(Boolean).join(' + ') : undefined
  const canPause = status === 'queued' || status === 'processing' || status === 'retry_scheduled'
  const canResume = status === 'paused' || status === 'failed' || status === 'canceled' ||
    status === 'blocked' && !knowledgeOnly
  const canCancel = canPause || status === 'paused'
  const speechEta = active.includes('speech') ? numberValue(speech?.eta_seconds) : undefined
  const speechSpeed = active.includes('speech') && (speech?.completed ?? 0) >= 2
    ? numberValue(speech?.windows_per_minute) : undefined
  const semanticEta = active.some(stage => stage === 'semantic' || stage === 'overview')
    ? numberValue(job?.semantic_run?.estimated_seconds) : undefined
  const elapsed = numberValue(job?.elapsed_wall_seconds)
  const activeSeconds = numberValue(job?.active_seconds)
  const stream = recording.streams?.find(item => item.index === recording.video_stream)
  const width = job?.width ?? stream?.width, height = job?.height ?? stream?.height
  const resolution = width && height ? width + ' × ' + height : undefined
  const sizeLabel = fileSize(job?.size_bytes ?? recording.size)
  const playable = job?.capabilities?.playback ?? recording.original_available !== false
  const tone: JobTone = statusFailure ? 'attention'
    : job ? stateTone(status, Boolean(readiness?.ready), knowledgeOnly)
    : readiness?.ready ? 'ready' : 'waiting'
  const caption = statusFailure ? 'Status unavailable'
    : status === 'ready' && !readiness?.ready ? 'Needs attention'
    : processingCaption(recording, job, statusFailure)
  const busy = Boolean(pendingAction)
  const retry = status === 'failed' || (status === 'blocked' && !knowledgeOnly)
  const banner = error || statusFailure || job?.error || (status === 'blocked' && !knowledgeOnly ? searchBlocker?.reason : undefined)
  const inlineError = statusFailure || error
  const description = jobDescription(job, Boolean(readiness?.ready), knowledgeOnly, active, statusFailure)
  const hint = inlineError || job?.error || (status === 'blocked' && !knowledgeOnly ? searchBlocker?.reason : undefined) || description
  const visualActive = active.includes('visual') || (status === 'processing' && job?.stages.visual?.state === 'processing')
  const audioActive = active.includes('speech') || (status === 'processing' && job?.stages.speech?.state === 'processing')
  let meterLabel = 'Processing'
  let meterValue: number | undefined
  let meterText = 'No progress measured yet'
  let meterIndeterminate = false
  if (readiness?.ready) {
    meterLabel = 'Processing complete'
    meterValue = 1
    meterText = 'Ready to chat'
  } else if (knowledgeOnly && status === 'blocked') {
    meterLabel = 'Search preparation'
    meterIndeterminate = true
    meterText = 'Preparing search index'
  } else if (visualActive) {
    meterLabel = 'Visual indexing'
    if (visual !== undefined) { meterValue = visual; meterText = visualPercent + '% scanned' }
    else { meterIndeterminate = true; meterText = 'Scan progress not measured yet' }
  } else if (audioActive) {
    meterLabel = 'Audio transcription'
    if (speechFraction !== undefined) {
      meterValue = speechFraction
      meterText = Math.floor(speechFraction * 100) + '% · ' + (speechCount ?? 'current run')
    } else { meterIndeterminate = true; meterText = 'Audio progress not measured yet' }
  } else if (searchActive) {
    meterLabel = searchActiveStage ? stageNames[searchActiveStage] ?? 'Search preparation' : 'Search preparation'
    if (searchRatio !== undefined) { meterValue = searchRatio; meterText = Math.floor(searchRatio * 100) + '%' }
    else { meterIndeterminate = true; meterText = searchText }
  } else if (visualComplete && speechFraction !== undefined && speechFraction < 1) {
    meterLabel = 'Audio transcription'
    meterValue = speechFraction
    meterText = Math.floor(speechFraction * 100) + '% · ' + (speechCount ?? 'current run')
  } else if (visual !== undefined) {
    meterLabel = 'Visual indexing'
    meterValue = visual
    meterText = (visualPercent ?? 0) + '% scanned'
  } else if (status === 'processing') {
    meterLabel = 'Processing'
    meterIndeterminate = true
    meterText = 'Progress not measured yet'
  }
  const meterPercent = meterValue === undefined ? undefined : Math.floor(meterValue * 100)
  const hasMetrics = [elapsed, activeSeconds, indexed, visualSpeed, speechSpeed, speechEta, semanticEta].some(value => value !== undefined)

  async function action(suffix: string, result: string, pendingLabel: string) {
    if (busy) return
    setPendingAction(pendingLabel)
    setError('')
    try {
      await api(sourcePath(recording.id) + suffix, {})
      refresh()
      notify(result, 'info')
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setPendingAction('') }
  }

  const enhanceLabel = enhanceFailed ? 'Retry enhancement' : 'Enhance'
  const enhanceAction = !enhanceable ? null : enhancement?.available ? (
    <button type="button" className="queue-action" disabled={busy} title="Build enhanced intelligence from the completed local index"
      onClick={() => enhance([recording.id])}><Icon name={enhanceFailed ? 'retry' : 'spark'} size={14} />{enhanceLabel}</button>
  ) : (
    <a className="queue-action" href={settingsModels(project)} title={enhancement?.reason || 'Connect an AI provider in Settings to enable Enhanced processing.'}>
      <Icon name="spark" size={14} />{enhanceLabel}</a>
  )
  const primaryAction = statusFailure ? (
    <button type="button" className="queue-action" onClick={refresh}><Icon name="retry" size={14} />Retry status</button>
  ) : enhanceFailed ? enhanceAction : canPause ? (
    <button type="button" className="queue-action" disabled={busy} data-pending={pendingAction ? 'true' : undefined}
      onClick={() => void action('/ingestion/pause', 'Pause requested', 'Requesting pause…')}>
      <Icon name={pendingAction ? 'activity' : 'pause'} size={14} />Pause</button>
  ) : canResume ? (
    <button type="button" className="queue-action" disabled={busy} data-pending={pendingAction ? 'true' : undefined}
      onClick={() => void action('/resume', retry ? 'Retry requested' : 'Resume requested', retry ? 'Requesting retry…' : 'Requesting resume…')}>
      <Icon name={pendingAction ? 'activity' : retry ? 'retry' : 'play'} size={14} />{retry ? 'Retry' : 'Resume'}</button>
  ) : enhanceAction
  const chatAction = localReady && !statusFailure ? (
    <a className="queue-action" href={page('chat', project)} title="Start a conversation"><Icon name="chat" size={14} />Chat</a>
  ) : null

  return <li className="queue-row" data-recording={recording.id} data-state={status ?? 'loading'} data-tone={tone}>
    <div className="queue-row-summary">
      <div className="queue-thumb"><Thumbnail recording={recording} /></div>
      <div className="queue-row-body">
        <h2 className="queue-row-title"><a href={page('recording', project, recording.id)} title={name}>{name}</a></h2>
        <p className="queue-row-meta">
          <span><span className="sr-only">Duration </span>{clock(recording.duration)}</span>
          {resolution && <span><span className="sr-only">Resolution </span>{resolution}</span>}
          {sizeLabel && <span><span className="sr-only">File size </span>{sizeLabel}</span>}
        </p>
        {inlineError && <p className="queue-row-alert" role="alert"><Icon name="alert" size={14} /><span>{inlineError}</span></p>}
      </div>
      <div className="queue-row-progress">
        {meterPercent !== undefined
          ? <div className="queue-meter" role="progressbar" aria-label={meterLabel} title={meterText}
            aria-valuemin={0} aria-valuemax={100} aria-valuenow={meterPercent} aria-valuetext={meterText}>
            <span style={{ width: meterPercent + '%' }} /></div>
          : meterIndeterminate
            ? <div className="queue-meter indeterminate" role="progressbar" aria-label={meterLabel} title={meterText}
              aria-valuetext={meterText}><span /></div>
            : <div className="queue-meter queue-meter-empty" aria-hidden="true" />}
        <ol className="queue-stages" aria-label="Processing stages">
          {stages.map(stage => <li key={stage.key} className="queue-stage" data-stage={stage.key} data-state={stage.state} title={stage.title}>
            <span className="queue-stage-mark" aria-hidden="true">
              {stage.state === 'done' && <Icon name="check" size={10} />}
              {stage.state === 'attention' && '!'}
            </span>
            <span>{stage.label}</span>
            <span className="sr-only">, {stageStateLabels[stage.state]}</span>
          </li>)}
        </ol>
      </div>
      <div className="queue-row-side">
        <div className="queue-row-status">
          <span className="queue-state" data-tone={tone} title={hint}>
            <Icon name={toneIcon(tone)} size={14} /><span>{caption}</span>
          </span>
          {pendingAction && <span className="queue-pending" role="status"><Icon name="activity" size={12} /><span>{pendingAction}</span></span>}
        </div>
        <div className="queue-row-actions">
          {primaryAction}
          {chatAction}
          <details className="chat-actions queue-menu"
            onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false }}
            onKeyDown={event => {
              if (event.key !== 'Escape') return
              event.currentTarget.querySelector('summary')?.focus()
              event.currentTarget.open = false
            }}>
            <summary className="icon-button" title="More actions" aria-label={'More actions for ' + name}><Icon name="more" size={17} /></summary>
            <div>
              <a href={page('recording', project, recording.id)} onClick={event => {
                event.currentTarget.closest('details')?.removeAttribute('open')
              }}>Open recording</a>
              {canCancel && <button type="button" className="danger-text" disabled={busy || Boolean(statusFailure)}
                onClick={event => {
                  const menu = event.currentTarget.closest('details')
                  menu?.querySelector('summary')?.focus()
                  menu?.removeAttribute('open')
                  setConfirm(true)
                }}>{enhancing && readiness?.ready ? 'Cancel enhancement' : 'Cancel processing'}</button>}
            </div>
          </details>
          <button type="button" className="icon-button queue-expand" aria-expanded={expanded} aria-controls={detailId}
            aria-label={(expanded ? 'Hide details for ' : 'Show details for ') + name} title={expanded ? 'Hide details' : 'Show details'}
            onClick={() => setExpanded(value => !value)}><Icon name="chevron" size={16} /></button>
        </div>
      </div>
    </div>
    {expanded && <div className="queue-row-details" id={detailId}>
      {!job ? (!statusFailure
        ? <SkeletonRows label={'Loading processing details for ' + name} rows={2} />
        : <section className="queue-detail-block" aria-label="Status and recovery">
          <h3>Status &amp; recovery</h3>
          <p className="queue-detail-description">{description}</p>
          <Problem message={statusFailure} />
        </section>)
        : <div className="queue-detail-grid">
          <section className="queue-detail-block" aria-label="Stage progress">
            <h3>Stages</h3>
            <DetailStage name="Visual indexing" text={visualText} value={visualComplete ? 1 : visual} running={visualActive} />
            <DetailStage name="Audio transcription" text={speechText} value={speechFraction} running={audioActive} />
            <DetailStage name="Search preparation" text={searchText} value={searchRatio} running={searchActive} />
          </section>
          <section className="queue-detail-block" aria-label="Processing metrics and estimates">
            <h3>Metrics &amp; estimates</h3>
            {hasMetrics
              ? <dl className="queue-detail-metrics">
                {indexed !== undefined && <div><dt>Footage scanned</dt><dd>{clock(indexed)}</dd></div>}
                {elapsed !== undefined && <div><dt>Elapsed processing time</dt><dd>{clock(elapsed * 1_000_000)}</dd></div>}
                {activeSeconds !== undefined && <div><dt>Active time</dt><dd>{clock(activeSeconds * 1_000_000)}</dd></div>}
                {visualSpeed !== undefined && <div><dt>Visual scan speed</dt><dd>{visualSpeed.toFixed(1)}× realtime</dd></div>}
                {speechSpeed !== undefined && <div><dt>Audio rate</dt><dd>{speechSpeed.toFixed(1)} track windows/min</dd></div>}
                {speechEta !== undefined && <div><dt>Audio estimate (current run)</dt><dd>{clock(Math.ceil(speechEta) * 1_000_000)}</dd></div>}
                {semanticEta !== undefined && <div><dt>Reasoning stage estimate</dt><dd>{clock(Math.ceil(semanticEta) * 1_000_000)}</dd></div>}
              </dl>
              : <p className="queue-detail-note">No backend metrics reported yet.</p>}
            {(decodeLabel || devices.length > 0) && <p className="queue-detail-hardware">
              {decodeLabel && <span>Decoded on {decodeLabel}</span>}
              {!!devices.length && <span>Speech on {devices.map(deviceLabel).join(' + ')}</span>}
            </p>}
          </section>
          <section className="queue-detail-block queue-detail-status" aria-label="Status and recovery">
            <h3>Status &amp; recovery</h3>
            <p className="queue-detail-description">{description}</p>
            {banner && <Problem message={banner} />}
            {recording.display_name?.trim() && recording.filename !== name && <p className="queue-detail-filename" title={recording.filename}>
              Source file · {recording.filename}</p>}
            {(Object.keys(job.stages).length > 0 || job.retry_count) ? <TechnicalDetails job={job} /> : null}
            {playable && <a className="queue-detail-link" href={page('recording', project, recording.id)}>Open recording</a>}
          </section>
        </div>}
    </div>}
    {confirm && <Confirm title={enhancing && readiness?.ready ? 'Cancel enhancement?' : 'Cancel processing?'}
      message={enhancing && readiness?.ready
        ? 'Stop building enhanced intelligence for ' + name + '? Local search, chat and completed work are kept.'
        : 'Stop pending work for ' + name + '? Completed checkpoints are kept.'}
      action={enhancing && readiness?.ready ? 'Cancel enhancement' : 'Cancel processing'} destructive onClose={() => setConfirm(false)}
      onAccept={() => void action('/ingestion/cancel', 'Cancellation requested', 'Requesting cancellation…')} />}
  </li>
}

export function Processing({ project, target, registered, importWarning, dismissWarning, add }: {
  project: ProjectDetails; target?: string; registered: Recording[]; importWarning: string;
  dismissWarning: () => void; add: () => void
}) {
  const [limit, setLimit] = useState(PAGE_SIZE)
  const { jobs, refresh } = useProcessing()
  const notify = useFeedback()
  const enhancement = useEnhancement()
  const [enhanceError, setEnhanceError] = useState('')
  function enhance(ids: string[]) {
    enhancement.authorize(() => void (async () => {
      setEnhanceError('')
      try {
        const result = await api<{ requested: number }>('/projects/' + encodeURIComponent(project.id) + '/enhance', { video_ids: ids })
        refresh()
        notify(result.requested ? 'Enhancement started for ' + result.requested + (result.requested === 1 ? ' recording' : ' recordings')
          : 'Nothing to enhance', 'info')
      } catch (failure) { setEnhanceError(errorMessage(failure)) }
    })())
  }
  const records = new Map<string, Recording>([...registered, ...project.videos].map(video => [video.id, video]))
  const missing = useResource<Source>(target && !records.has(target) ? sourcePath(target) : null)
  if (missing.data) records.set(missing.data.id, missing.data)
  useWatchProcessing([...registered.map(video => video.id), ...(target ? [target] : [])])
  const all = [...records.values()]
  const targetRecord = target ? records.get(target) : undefined
  const ordered = targetRecord ? [targetRecord, ...all.filter(video => video.id !== targetRecord.id)] : all
  const visible = ordered.slice(0, limit)
  const totalDuration = all.reduce((total, video) => total + (Number.isFinite(video.duration) ? video.duration : 0), 0)
  const sizeValues = all.map(video => numberValue(jobs[video.id]?.size_bytes) ?? numberValue(video.size))
    .filter((value): value is number => value !== undefined)
  const totalSize = sizeValues.length ? sizeValues.reduce((total, value) => total + value, 0) : undefined
  const eligible = all.filter(video => canEnhance(jobs[video.id]?.intelligence) && chatReadiness(video, jobs[video.id])?.ready)
    .map(video => video.id)
  const providerMissing = Boolean(enhancement.status && !enhancement.status.available)
  const requiredModels = useResource<{ installed: boolean }>('/system/setup/required-models')
  return <div className="studio-page processing-page">
    <header className="page-heading row spread wrap processing-heading">
      <div><h1>Recording Status</h1>
        <p>Indexing, intelligence and chat readiness for {project.name}.</p></div>
      <div className="row wrap processing-heading-actions">
        {eligible.length > 0 && (providerMissing
          ? <a className="studio-button" href={settingsModels(project.id)} title={enhancement.status?.reason}>
            <Icon name="spark" size={16} />Enhance all ({eligible.length})</a>
          : <button type="button" className="studio-button" disabled={!enhancement.status}
            onClick={() => enhance(eligible)} title="Build enhanced intelligence for Local-ready recordings in this project">
            <Icon name="spark" size={16} />Enhance all ({eligible.length})</button>)}
        <button type="button" className="studio-button primary" onClick={add}><Icon name="plus" size={17} />Add recordings</button>
      </div>
    </header>
    {providerMissing && eligible.length > 0 && <p className="workspace-note processing-provider-note">
      {enhancement.status?.reason} <a href={settingsModels(project.id)}>Open AI &amp; Models settings</a></p>}
    {requiredModels.data && !requiredModels.data.installed && <p className="workspace-note processing-required-models" role="status">
      Indexing needs these models. <a href={page('settings', project.id) + '?tab=system'}>Download required models in Settings → System</a>.
    </p>}
    {enhanceError && <Problem message={enhanceError} />}
    {enhancement.dialog}
    {importWarning && <section className="import-warning" aria-label="Files that could not be imported">
      <div className="row spread"><h2>Some files could not be imported</h2>
        <button type="button" className="icon-button" aria-label="Dismiss import issues" onClick={dismissWarning}><Icon name="close" size={16} /></button></div>
      <Problem message={importWarning} />
    </section>}
    {missing.error && <div className="row wrap"><Problem message={missing.error} />
      <button className="studio-button" type="button" onClick={missing.refresh}>Retry recording</button></div>}
    {missing.loading && <div className="queue-row queue-row-skeleton" role="status">
      <span className="sr-only">Loading selected recording</span>
      <Skeleton className="queue-skeleton-thumb" />
      <div className="queue-skeleton-lines"><Skeleton className="queue-skeleton-title" /><Skeleton className="queue-skeleton-meta" /></div>
    </div>}
    {!all.length && !missing.loading && !missing.error && <Empty className="processing-empty" icon="clock" title="No recordings to process">
      <p>Import footage into this workspace to verify recordings and start local indexing.</p>
    </Empty>}
    {!!all.length && <>
      <dl className="queue-summary" aria-label="Recording summary">
        <div><dt>Recordings</dt><dd>{all.length.toLocaleString()}</dd></div>
        <div><dt>Footage duration</dt><dd>{clock(totalDuration)}</dd></div>
        <div><dt>Source size</dt><dd>{totalSize === undefined ? '—' : fileSize(totalSize)}</dd></div>
      </dl>
      <ul className="queue-list" aria-label="Recording processing queue">
        {visible.map(recording => <JobRow key={recording.id} recording={recording} project={project.id}
          enhancement={enhancement.status} enhance={enhance} />)}
      </ul>
      {ordered.length > limit && <div className="queue-more">
        <button type="button" className="studio-button" onClick={() => setLimit(value => value + PAGE_SIZE)}>Show more recordings</button>
        <span className="queue-more-count">Showing {visible.length} of {ordered.length}</span>
      </div>}
    </>}
  </div>
}
