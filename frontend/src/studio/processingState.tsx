import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api, ApiError, errorMessage } from '../api'
import type { Source } from '../api'
import type { Processing } from '../../../docs/api/contracts'
import { sourcePath } from './data'
import { intelligenceCaption } from './enhancement'
import type { Intelligence } from './enhancement'
import type { Recording } from './data'

export type ProcessingSnapshot = Processing & {
  width?: number | null; height?: number | null; size_bytes?: number; thumbnail_id?: string | null
  has_audio?: boolean; audio_status?: string; context_status?: string
  semantic_run?: Source['semantic_run'] | null
  fusion_progress?: NonNullable<Source['readiness']>['fusion_progress']
  intelligence?: Intelligence
}

type StatusResult = { job?: ProcessingSnapshot; error?: string }

function missingStatus() {
  return 'This recording no longer has a source entry in the workspace. Check the Library and retry.'
}

function statusError(error: unknown) {
  if (error instanceof ApiError) {
    if (error.status === 404) return missingStatus()
    return 'The backend could not return processing status (' + error.status + '). ' + error.message
  }
  return 'Could not reach processing status. Check the local backend and retry. ' + errorMessage(error)
}

async function fetchStatuses(ids: string[], transport: { current: 'batch' | 'source' }, signal: AbortSignal) {
  const results: Record<string, StatusResult> = {}
  for (let start = 0; start < ids.length && !signal.aborted; start += 64) {
    const batch = ids.slice(start, start + 64)
    if (transport.current === 'batch') {
      try {
        const query = new URLSearchParams(batch.map(id => ['source_id', id]))
        const response = await api<{ items: ProcessingSnapshot[] }>('/processing?' + query, undefined, undefined, signal)
        const returned = new Map(response.items.map(job => [job.source_id, job]))
        for (const id of batch) {
          const job = returned.get(id)
          results[id] = job ? { job } : { error: missingStatus() }
        }
        continue
      } catch (failure) {
        if (signal.aborted) break
        if (failure instanceof ApiError && failure.status === 404) transport.current = 'source'
        else {
          for (const id of batch) results[id] = { error: statusError(failure) }
          continue
        }
      }
    }
    for (let offset = 0; offset < batch.length && !signal.aborted; offset += 4) {
      await Promise.all(batch.slice(offset, offset + 4).map(async id => {
        try {
          const job = await api<ProcessingSnapshot>(sourcePath(id) + '/processing', undefined, undefined, signal)
          results[id] = { job }
        } catch (failure) {
          if (!signal.aborted) results[id] = { error: statusError(failure) }
        }
      }))
    }
  }
  return results
}

const ProcessingContext = createContext<{
  jobs: Readonly<Record<string, ProcessingSnapshot>>
  errors: Readonly<Record<string, string>>
  activeIds: ReadonlySet<string>
  watch: (ids: string[]) => () => void
  refresh: () => void
}>({ jobs: {}, errors: {}, activeIds: new Set(), watch: () => () => {}, refresh: () => {} })

export function ProcessingProvider({ projectSources, invalidation, children }: {
  projectSources: string[]; invalidation: number; children: ReactNode
}) {
  const [watched, setWatched] = useState<Record<string, number>>({})
  const [results, setResults] = useState<Record<string, StatusResult>>({})
  const cache = useRef<Record<string, StatusResult>>({})
  const transport = useRef<'batch' | 'source'>('batch')
  const lastRefresh = useRef('0:0')
  const [revision, setRevision] = useState(0)
  const keys = JSON.stringify([...new Set([...projectSources, ...Object.keys(watched)])].sort())
  const refresh = useCallback(() => { transport.current = 'batch'; setRevision(value => value + 1) }, [])
  useEffect(() => {
    window.addEventListener('focus', refresh)
    window.addEventListener('online', refresh)
    return () => {
      window.removeEventListener('focus', refresh)
      window.removeEventListener('online', refresh)
    }
  }, [refresh])
  const watch = useCallback((ids: string[]) => {
    setWatched(previous => {
      const next = { ...previous }
      for (const id of ids) next[id] = (next[id] ?? 0) + 1
      return next
    })
    return () => setWatched(previous => {
      const next = { ...previous }
      for (const id of ids) {
        if (next[id] > 1) next[id]--
        else delete next[id]
      }
      return next
    })
  }, [])

  useEffect(() => {
    const ids: string[] = JSON.parse(keys)
    if (!ids.length) return
    const refreshKey = revision + ':' + invalidation
    const forced = lastRefresh.current !== refreshKey
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    async function poll(pending: string[]) {
      if (pending.length === 0) return
      const next = await fetchStatuses(pending, transport, controller.signal)
      if (controller.signal.aborted) return
      const updated = { ...cache.current }
      for (const [id, result] of Object.entries(next)) {
        updated[id] = result.error ? { ...updated[id], error: result.error } : result
      }
      cache.current = updated
      lastRefresh.current = refreshKey
      setResults(updated)
      const active = ids.filter(id => shouldPoll(updated[id]))
      if (active.length) timer = setTimeout(() => void poll(active), 3000)
    }
    void poll(ids.filter(id => forced || !cache.current[id] || shouldPoll(cache.current[id])))
    return () => { controller.abort(); clearTimeout(timer) }
  }, [keys, revision, invalidation])

  const status = useMemo(() => {
    const jobs: Record<string, ProcessingSnapshot> = {}, errors: Record<string, string> = {}
    const activeIds = new Set<string>()
    for (const [id, { job, error }] of Object.entries(results)) {
      if (job) jobs[id] = job
      if (error) errors[id] = error
      if (!error && job?.state === 'processing') activeIds.add(id)
    }
    return { jobs, errors, activeIds }
  }, [results])
  return <ProcessingContext.Provider value={{ ...status, watch, refresh }}>{children}</ProcessingContext.Provider>
}

export function useProcessing() { return useContext(ProcessingContext) }

export function useWatchProcessing(ids: string[]) {
  const { watch } = useProcessing()
  const keys = JSON.stringify([...new Set(ids)].sort())
  useEffect(() => {
    const list: string[] = JSON.parse(keys)
    return list.length ? watch(list) : undefined
  }, [keys, watch])
}

export function numberValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined
}

export function ratio(done: unknown, total: unknown): number | undefined {
  const current = numberValue(done), target = numberValue(total)
  return current !== undefined && target !== undefined && target > 0 ? Math.min(1, current / target) : undefined
}

export const stateNames: Record<Processing['state'], string> = {
  queued: 'Queued', processing: 'Processing', retry_scheduled: 'Retry scheduled', pausing: 'Pausing',
  paused: 'Paused', blocked: 'Needs attention', failed: 'Failed', canceling: 'Canceling', canceled: 'Canceled', ready: 'Ready to chat',
}

export const stageNames: Record<string, string> = {
  visual: 'Visual indexing', speech: 'Audio transcription', semantic: 'Semantic indexing',
  overview: 'Building overview', fusion: 'Multimodal context', discovery: 'Discovery',
  knowledge: 'Preparing search', media: 'Original recording',
}

function shouldPoll(result?: StatusResult) {
  const job = result?.job
  return !result?.error && job && (['processing', 'queued', 'retry_scheduled', 'pausing', 'canceling'].includes(job.state)
    || (job.state === 'blocked' && job.readiness.blockers.length > 0
      && job.readiness.blockers.every(blocker => blocker.stage === 'knowledge')))
}

export function chatReadiness(recording: Recording, job?: ProcessingSnapshot) {
  return job?.readiness ?? recording.readiness?.conversation
}

export type RecordingPhase = 'ready' | 'indexing' | 'paused' | 'attention'

export function recordingPhase(recording: Recording, job?: ProcessingSnapshot, error?: string): RecordingPhase {
  const ready = chatReadiness(recording, job)
  const unavailable = job?.capabilities?.playback === false || (!job && recording.original_available === false)
  if (unavailable) return 'attention'
  if (error && !job) return ready?.ready ? 'ready' : 'attention'
  if (job?.state === 'paused') return 'paused'
  if (job?.state === 'failed' || job?.state === 'canceled') return 'attention'
  if (job?.state === 'blocked') return ready?.blockers[0]?.stage === 'knowledge' ? 'indexing' : 'attention'
  if (job && ['processing', 'queued', 'retry_scheduled', 'pausing', 'canceling'].includes(job.state)) return 'indexing'
  if (ready?.ready) return 'ready'
  if (ready?.blockers[0]?.stage === 'knowledge') return 'indexing'
  return job ? 'attention' : 'indexing'
}

export function processingCaption(recording: Recording, job?: ProcessingSnapshot, error?: string) {
  const ready = chatReadiness(recording, job)
  if (error && !job) return ready?.ready ? 'Ready to chat' : 'Status unavailable'
  const active = job?.state === 'processing' ? job.active_stages ?? [] : []
  const intelligence = job?.intelligence
  if (ready?.ready && (!job || job.state === 'ready' || intelligence?.requested)) {
    if (!intelligence?.state) return 'Ready to chat'
    const stages = job?.stages ?? {}
    const overview = stages.overview
    const fusion = stages.fusion
    const progress = overview?.progress as { phase?: string } | undefined
    const phase = typeof progress?.phase === 'string' ? progress.phase : ''
    if (intelligence.state === 'failed') return 'Enhancement failed'
    if (intelligence.state === 'blocked') return 'Enhancement needs attention'
    if (intelligence.state === 'paused') return 'Enhancement paused'
    if (intelligence.state === 'ready') return 'Enhanced ready'
    if (overview?.state === 'retry_pending' || overview?.state === 'rate_limited') return 'Retrying overview…'
    if (fusion?.state === 'retry_pending' || fusion?.state === 'rate_limited') return 'Retrying episode intelligence…'
    if (job?.state === 'retry_scheduled' && overview?.state !== 'ready') return 'Retrying overview…'
    if (phase === 'final_merge' || phase === 'final_retry' || phase === 'final_fallback') return 'Finalizing intelligence…'
    if (/retry|split/.test(phase)) return 'Retrying overview…'
    if (intelligence.state === 'queued') return 'Local ready · enhancement queued'
    if (intelligence.state === 'running') {
      if (overview?.state === 'running' || (stages.semantic?.state === 'ready' && overview?.state !== 'ready'))
        return 'Preparing overview…'
      if (fusion?.state === 'running') {
        const fusionRatio = ratio(job?.fusion_progress?.completed, job?.fusion_progress?.total)
        return 'Building episode intelligence' + (fusionRatio === undefined ? '…' : ' · ' + Math.floor(fusionRatio * 100) + '%')
      }
      if (overview?.state === 'ready' && fusion?.state !== 'ready') return 'Finalizing intelligence…'
      const done = intelligence.observations, total = intelligence.planned_observations
      return 'Building semantic intelligence' + (done !== undefined && total ? ' · ' + Math.floor(Math.min(1, done / total) * 100) + '%' : '…')
    }
    return intelligenceCaption(intelligence)
  }
  if (!active.length) {
    if (ready?.blockers[0]?.stage === 'knowledge' && (!job || job.state === 'blocked')) return 'Preparing search'
    return job ? stateNames[job.state] : ready ? 'Preparing recording' : 'Checking status'
  }
  const first = active[0]
  const speech = job?.stages.speech?.progress as { completed?: number; total?: number } | undefined
  const measured = first === 'visual' ? ratio(job?.coverage.indexed_us, recording.duration)
    : first === 'speech' ? ratio(speech?.completed, speech?.total)
    : first === 'semantic' ? ratio(job?.coverage.observation_count, job?.coverage.planned_observations)
    : first === 'fusion' ? ratio(job?.fusion_progress?.completed, job?.fusion_progress?.total) : undefined
  return (stageNames[first] ?? stateNames.processing) + (measured === undefined ? '' : ' · ' + Math.floor(measured * 100) + '%')
    + (active.length > 1 ? ' +' + (active.length - 1) : '')
}
