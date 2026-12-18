import { useCallback, useEffect, useState } from 'react'
import { api, ApiError, errorMessage } from '../api'
import type { Evidence, Scope, Source } from '../api'
import type { PlaybackInterval, ResultMetadata } from '../../../docs/api/contracts'

export type { PlaybackInterval, ResultMetadata }
export type Recording = Pick<Source, 'id' | 'filename' | 'duration' | 'status' | 'audio_status' | 'context_status' | 'readiness'
  | 'size' | 'video_stream' | 'streams' | 'ingestion'> & {
  display_name?: string | null
  original_available?: boolean
  reused_registration?: boolean
  project_ids?: string[]
}
export type Conversation = { id: string; name: string; scope: Scope; created: string; updated?: string; turns?: number }
export type Citation = { id: string; video_id: string; filename: string; start: number; end: number;
  text: string; label?: string | null; evidence: Evidence[]; playback_available: boolean }
export type Cut = { video_id: string; start: number; end: number; title: string; description?: string;
  hook?: string; why?: string; payoff?: string; editorial_status?: string; evidence?: Evidence[] }
export type Turn = { turn: number; request_id?: string | null; user: { text: string }; contract?: ResultMetadata;
  assistant: { answer: string; stale?: boolean; notice?: string; uncertainty?: string;
    mode?: string; elapsed_seconds?: number; execution?: {
      mode: 'local' | 'hybrid'; requested_mode: 'local' | 'hybrid'; provider?: string; requested_model?: string;
      reported_models: string[]; fallback: string[]; reused?: boolean; estimated_usd?: number;
      usage?: { reported_input_tokens: number; reported_output_tokens: number; measured_calls: number };
    };
    citations: Citation[]; recommendations?: Cut[] } }
export type Session = Omit<Conversation, 'turns'> & { video_ids: string[]; include_speech: boolean; turns: Turn[];
  pending_request?: {
    question: { text: string; cloud: boolean; anchor?: { turn: number; index: number }; request_id: string;
      longer_budget?: boolean }
    state: 'running' | 'failed' | 'cancelled' | 'interrupted'; error?: string
  } | null; next_before: number | null }
export type Seek = { sourceId: string; start: number; end?: number; play?: boolean }

export const sourcePath = (id: string) => '/sources/' + encodeURIComponent(id)
export const projectPath = (id: string) => '/projects/' + encodeURIComponent(id)
export const chatPath = (id: string, chat?: string) =>
  projectPath(id) + '/conversations' + (chat ? '/' + encodeURIComponent(chat) : '')
export const recordingName = (source: Recording) => source.display_name?.trim() || source.filename
export const mediaPath = (id: string) => '/api' + sourcePath(id) + '/media'
export const framePath = (id: string) => '/api/evidence/' + encodeURIComponent(id)
export const playbackThumbnailPath = (id: string, at: number) =>
  '/api' + sourcePath(id) + '/playback-thumbnail?at=' + Math.max(0, Math.round(at))

export function clock(micros: number) {
  const total = Math.max(0, Math.floor(micros / 1_000_000))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor(total / 60) % 60
  const seconds = (total % 60).toString().padStart(2, '0')
  return hours ? hours + ':' + minutes.toString().padStart(2, '0') + ':' + seconds : minutes + ':' + seconds
}

export function clockPrecise(micros: number) {
  return clock(micros) + '.' + (Math.floor(micros / 100_000) % 10)
}

export function useResource<T>(route: string | null, poll = 0, scopeKey?: string) {
  const [revision, setRevision] = useState(0)
  const [result, setResult] = useState<{ route: string; data?: T; error?: string; status?: number }>()
  const [refreshing, setRefreshing] = useState(false)
  useEffect(() => {
    if (!route) { setRefreshing(false); return }
    const path = route
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    setRefreshing(true)
    async function load() {
      try {
        const data = await api<T>(path, undefined, undefined, abort.signal)
        if (!abort.signal.aborted) setResult({ route: path, data })
      } catch (error) {
        const status = error instanceof ApiError ? error.status : undefined
        if (!abort.signal.aborted) setResult(previous => ({
          route: path, data: previous?.route === path && status !== 404 ? previous.data : undefined,
          error: errorMessage(error), status,
        }))
      } finally {
        if (!abort.signal.aborted) {
          setRefreshing(false)
          if (poll) timer = setTimeout(() => void load(), poll)
        }
      }
    }
    void load()
    return () => { abort.abort(); clearTimeout(timer) }
  }, [route, revision, poll, scopeKey])
  const current = route !== null && result?.route === route ? result : undefined
  const refresh = useCallback(() => setRevision(value => value + 1), [])
  return { data: current?.data, error: current?.error, status: current?.status, loading: Boolean(route && !current),
    refreshing: Boolean(route && refreshing), refresh }
}
