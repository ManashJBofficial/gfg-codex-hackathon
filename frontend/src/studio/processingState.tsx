import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import type { ReactNode } from 'react'
import { api, errorMessage } from '../api'
import type { Source } from '../api'
import type { Processing } from '../../../docs/api/contracts'
import type { Recording } from './data'

export type ProcessingSnapshot = Processing & {
  width?: number | null; height?: number | null; size_bytes?: number; thumbnail_id?: string | null
  has_audio?: boolean; audio_status: string; context_status: string
  semantic_run?: Source['semantic_run'] | null
  fusion_progress?: NonNullable<Source['readiness']>['fusion_progress']
}

const ProcessingContext = createContext<{
  jobs: Readonly<Record<string, ProcessingSnapshot>>
  activeIds: ReadonlySet<string>
  watch: (ids: string[]) => () => void
  refresh: () => void
  error: string
}>({ jobs: {}, activeIds: new Set(), watch: () => () => {}, refresh: () => {}, error: '' })

export function ProcessingProvider({ projectSources, children }: { projectSources: string[]; children: ReactNode }) {
  const [watched, setWatched] = useState<Record<string, number>>({})
  const [jobs, setJobs] = useState<Record<string, ProcessingSnapshot>>({})
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const keys = JSON.stringify([...new Set([...projectSources, ...Object.keys(watched)])].sort())
  const refresh = useCallback(() => setRevision(value => value + 1), [])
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
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    async function poll() {
      let interval = 12000
      try {
        const next: Record<string, ProcessingSnapshot> = {}
        for (let start = 0; start < ids.length; start += 64) {
          const query = new URLSearchParams(ids.slice(start, start + 64).map(id => ['source_id', id]))
          const response = await api<{ items: ProcessingSnapshot[] }>('/processing?' + query, undefined, undefined, controller.signal)
          for (const job of response.items) next[job.source_id] = job
        }
        if (controller.signal.aborted) return
        setJobs(next)
        setError('')
        if (Object.values(next).some(item => needsQuickPoll(item) ||
          item.readiness.blockers.some(blocker => blocker.stage === 'knowledge'))) interval = 3000
      } catch (failure) {
        if (!controller.signal.aborted) setError(errorMessage(failure))
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(() => void poll(), interval)
      }
    }
    void poll()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [keys, revision])

  const activeIds = useMemo(() => new Set(error ? [] : Object.values(jobs)
    .filter(job => job.state === 'processing').map(job => job.source_id)), [jobs, error])
  return <ProcessingContext.Provider value={{ jobs, activeIds, watch, refresh, error }}>{children}</ProcessingContext.Provider>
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

function needsQuickPoll(job: ProcessingSnapshot) {
  return ['processing', 'queued', 'retry_scheduled', 'pausing', 'canceling'].includes(job.state)
}

export function chatReadiness(recording: Recording, job?: ProcessingSnapshot) {
  return job?.readiness ?? recording.readiness?.conversation
}

export function processingCaption(recording: Recording, job?: ProcessingSnapshot) {
  const ready = chatReadiness(recording, job)
  const active = job?.state === 'processing' ? job.active_stages ?? [] : []
  if (ready?.ready && (!job || job.state === 'ready')) return 'Ready to chat'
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
