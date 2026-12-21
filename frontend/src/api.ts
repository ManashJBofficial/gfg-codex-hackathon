export type Evidence = {
  id: string
  kind: 'frame' | 'transcript'
  phase?: 'before' | 'during' | 'after'
  role?: 'anchor' | 'before' | 'after'
  time?: number
  image_url?: string
  start?: number
  end?: number
  text?: string
  track?: number
}

export type Observation = {
  id: string
  model?: string
  start: number
  end: number
  body: {
    visible_entities: string[]
    environment: string
    activities: string[]
    state_changes: string[]
    events?: string[]
    processing?: {
      elapsed_ms: number
      embedded: boolean
      model_calls: { wall_ms: number; usage?: { prompt_tokens?: number; completion_tokens?: number; total_tokens?: number } | null }[]
    }
    reasoning_model?: string
    progression: string
    evidence: Evidence[]
    uncertainty: string
  }
}

type Summary = {
  start: number
  end: number
  covered: number
  body: { title: string; summary: string; uncertainty: string; children: string[]; reasoning_model?: string }
}

export type Source = {
  id: string
  filename: string
  display_name?: string | null
  path: string
  fingerprint: string
  visual_version: string
  duration: number
  size?: number
  video_stream?: number
  streams?: {
    index: number; codec_type: string; codec_name?: string; profile?: string; pix_fmt?: string;
    width?: number; height?: number; disposition?: { default?: number; attached_pic?: number }
  }[]
  status: string
  visual_error: string | null
  context_status: string
  semantic_run?: {
    phase: 'observations' | 'summarizing' | 'complete' | 'paused' | 'error'
    completed: number
    total: number
    remaining: number
    elapsed_seconds: number
    windows_per_minute: number | null
    estimated_seconds: number | null
    failures: number
    summary_done: number
    summary_total: number
    calls: number
    input_tokens: number
    output_tokens: number
  }
  context_error: string | null
  audio_status: string
  ingestion?: { state: string; error?: string; stages: Record<string, {
    state: string; reason?: string; progress?: { completed: number; total: number; device?: string }; hardware?: { actual_device?: string; checkpoint_devices?: string[] }
  }> } | null
  readiness?: {
    conversation: { ready: boolean; blockers: { stage: string; reason: string }[] }
    speech_search?: boolean
    multimodal?: boolean
    fusion_progress: { completed: number; total?: number | null; pending?: number | null;
      failures: { start: number; end: number; error: string }[] }
  }
  audio_error: string | null
  search_ready: boolean
  context_ready: boolean
  original_available: boolean
  coverage: {
    indexed_us: number
    anchors: number
    changes: number
    observation_count: number
    planned_observations: number
    observed_us: number
    transcript_segments: number
  }
  sampling: { note: string }
  summary: Summary | null
  playback: string
}

export type Clip = {
  start: number
  end: number
  verdict: 'supported' | 'contradicted' | 'insufficient'
  basis?: 'visible_state' | 'visible_change' | 'speech' | 'unclear'
  actor?: string
  target?: string
  answer?: string
  observed_action?: string
  sequence?: string
  uncertainty?: string
  evidence: Evidence[]
  sampled_frames?: Evidence[]
  boundary_evidence?: Evidence[]
  boundary?: { basis: string; uncertainty: string; onset: (number | null)[]; ending: (number | null)[] }
}

export type VerificationConfig = {
  strategy: string
  frames: number
  pixels: number
  image_tokens: number
  model: string
  version: string
}

export type ObservationReference = { id: string; start: number; end: number }
export type DiscoveryMoment = ObservationReference & { description: string; evidence: Evidence[] }
export type Overview = {
  title: string
  overview: string
  activities: string[]
  chapters: {title: string; start: number; end: number; description: string; activities: string[];
             observations: ObservationReference[]; highlights: DiscoveryMoment[]; uncertainty: string}[]
  notable: DiscoveryMoment[]
  questions: (ObservationReference & {question: string})[]
  uncertainties: string[]
}

export type IndexedFinding = {
  id: string
  kind: 'ai_observation' | 'verified_event' | 'transcript' | 'episode' | 'chapter'
  title?: string
  match?: 'direct' | 'related'
  relationship?: string
  model: string
  start: number
  end: number
  answer: string
  evidence: Evidence[]
  uncertainty?: string
}

export type Project = {
  id: string
  name: string
  description: string
  auto_ingest: boolean
  automatic_reasoning: boolean
  status: string
  video_count: number
  conversation_count?: number
  visual_complete: number
  semantic_complete: number
}

export type ProjectVideo = Source & { position: number; recorded_on: string | null }
export type ProjectDetails = Project & { videos: ProjectVideo[] }
export type Scope = 'video' | 'selected' | 'project'
export type ScopedCoverage = {
  video_id: string
  filename: string
  duration_us: number
  indexed_us: number
  observed_us: number
  transcript_segments: number
  playback: string
  playback_available: boolean
}
export type ScopedFinding = Omit<IndexedFinding, 'kind' | 'model'> & {
  kind: IndexedFinding['kind'] | 'context' | 'visual_suggestion'
  video_id: string
  coverage: ScopedCoverage
  citations?: (ObservationReference & { evidence: Evidence[] })[]
}
export type ScopedResult = {
  project_id: string
  query: string
  findings: ScopedFinding[]
  suggestions: ScopedFinding[]
  coverage: (ScopedCoverage & { state: string; detail?: string })[]
  searched_videos: number
  incomplete: boolean
  truncated: boolean
  elapsed_seconds: number
  project_context?: {
    answer: string
    partial: boolean
    version: number
    relationships: {
      kind: string
      state: 'candidate' | 'supported' | 'contradicted' | 'unresolved'
      explanation: string
      uncertainty: string
      chronology: { order: string; basis: string }
      left: { id: string; video_id: string; text: string }
      right: { id: string; video_id: string; text: string }
    }[]
  } | null
}

export type Investigation = {
  query: string
  intent?: string
  filename: string
  answer: string
  verdict: 'supported' | 'insufficient' | 'indexed'
  findings?: IndexedFinding[]
  can_investigate?: boolean
  citations?: ObservationReference[]
  uncertainty?: string
  clips: Clip[]
  checked: Clip[]
  candidates: { start: number; end: number }[]
  inspected_intervals?: number
  cached: boolean
  cache_mode?: 'fresh' | 'exact' | 'verified_finding' | 'indexed_summary' | 'indexed_observation' | 'local_index' | 'structured_overview' | 'indexed_context_limit' | 'context_answer'
  evidence?: Evidence[]
  observation_model?: string
  elapsed_seconds?: number
  model_config?: VerificationConfig
  profile?: { stages_ms: Record<string, number>; model_calls: unknown[] }
  coverage: string
}

export type Model = {
  state: 'available' | 'unavailable' | 'authorization_required' | 'local_only'
  processing_mode?: 'local' | 'cloud'
  model: string
  provider: string
  version: string
  verification?: VerificationConfig
  endpoint?: string
  message?: string
}

export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export async function api<T>(route: string, body?: unknown, method?: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch('/api' + route, {
    method: method ?? (body === undefined ? 'GET' : 'POST'),
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: 'no-store',
    signal,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    const detail = payload?.detail
    throw new ApiError(response.status, typeof detail === 'string' ? detail : detail?.[0]?.msg ?? 'Request failed.')
  }
  return response.status === 204 ? undefined as T : response.json() as Promise<T>
}

export function timestamp(micros: number) {
  const total = Math.max(0, Math.floor(micros / 100_000))
  const seconds = Math.floor(total / 10)
  const minutes = Math.floor(seconds / 60)
  return minutes + ':' + (seconds % 60).toString().padStart(2, '0') + '.' + total % 10
}

export function percent(covered: number, duration: number) {
  return Math.min(100, Math.floor(100 * covered / Math.max(1, duration)))
}

export function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'Could not complete the request.'
}
