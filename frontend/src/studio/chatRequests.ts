import { useSyncExternalStore } from 'react'
import { api, ApiError, errorMessage } from '../api'
import { chatPath } from './data'
import type { Citation, Conversation, Cut, ResultMetadata, Session, Turn } from './data'
import { streamChat, StreamFailure } from './chatStream'

export type Anchor = { turn: number; index: number }
type Question = { text: string; cloud: boolean; anchor?: Anchor; request_id: string; longer_budget?: boolean }
type Creation = { name: string; scope: 'video' | 'selected'; video_ids: string[] }
type Pending = { project: string; id: string; question: Question; creation?: Creation; error?: string; retryable?: boolean }
type Preview = { answer: string; activities: string[]; citations: Citation[]; recommendations: Cut[]; contract?: ResultMetadata }

const prefix = 'studio-conversation-request:'
const requests = new Map<string, Pending>()
const active = new Map<string, AbortController>()
const completed = new Map<string, Turn>()
const previews = new Map<string, Preview>()
const stopping = new Set<string>()
const acknowledged = new Set<string>()
const listeners = new Set<() => void>()
let version = 0

function emit() {
  version += 1
  listeners.forEach(listener => listener())
}

function storeRequest(id: string, value?: Pending) {
  if (value) {
    localStorage.setItem(prefix + id, JSON.stringify(value))
    requests.set(id, value)
  } else {
    localStorage.removeItem(prefix + id)
    requests.delete(id)
  }
  emit()
}

function restore(id: string, raw: string | null) {
  if (active.has(id)) return
  try {
    if (raw) {
      const value: Pending = JSON.parse(raw)
      if (value.id === id && value.project && value.question?.request_id) {
        requests.set(id, value)
        return
      }
    }
  } catch { /* Discard an unreadable local draft. */ }
  requests.delete(id)
}

for (let i = 0; i < localStorage.length; i += 1) {
  const key = localStorage.key(i)
  if (key?.startsWith(prefix)) restore(key.slice(prefix.length), localStorage.getItem(key))
}
window.addEventListener('storage', event => {
  if (!event.key?.startsWith(prefix)) return
  restore(event.key.slice(prefix.length), event.newValue)
  emit()
})

function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}

export function useChatRequests() {
  return useSyncExternalStore(subscribe, () => version)
}

export function pendingCreation(project: string) {
  return [...requests.values()].find(request => request.project === project && request.creation)
}

export function chatRequest(project: string, id: string) {
  const request = requests.get(id)
  return {
    pending: request?.project === project ? request : undefined,
    running: active.has(id),
    stopping: stopping.has(id),
    preview: previews.get(id),
    completed: completed.get(id),
  }
}

function title(text: string) {
  const value = text.trim().replace(/\s+/g, ' ')
  if (value.length <= 64) return value
  const boundary = value.lastIndexOf(' ', 63)
  return value.slice(0, boundary > 30 ? boundary : 63) + '…'
}

export function reasoningPreference(project: string, id: string) {
  const value = localStorage.getItem('studio-chat-mode:' + project + ':' + id)
  return value === 'hybrid' ? true : value === 'local' ? false : undefined
}

export function rememberReasoning(project: string, id: string, choice: boolean) {
  localStorage.setItem('studio-chat-mode:' + project + ':' + id, choice ? 'hybrid' : 'local')
}

export function beginChat(project: string, videoIds: string[], text: string, cloud: boolean, explicitMode?: boolean,
  longerBudget = false) {
  const previous = pendingCreation(project)
  if (previous) return previous.id
  const id = crypto.randomUUID().replaceAll('-', '')
  if (explicitMode !== undefined) rememberReasoning(project, id, explicitMode)
  storeRequest(id, { project, id, question: { text, cloud, request_id: crypto.randomUUID(),
    ...(longerBudget ? { longer_budget: true } : {}) },
    creation: { name: title(text), scope: videoIds.length === 1 ? 'video' : 'selected', video_ids: videoIds } })
  return id
}

export function queueQuestion(project: string, id: string, text: string, cloud: boolean, anchor?: Anchor,
  longerBudget = false) {
  if (requests.has(id) || active.has(id)) return
  storeRequest(id, { project, id, question: { text, cloud, anchor, request_id: crypto.randomUUID(),
    ...(longerBudget ? { longer_budget: true } : {}) } })
}

const streamPath = (project: string, id: string) => chatPath(project, id) + '/messages/stream'

export async function runChatRequest(project: string, id: string, onCreated?: (id: string) => void, retry = false) {
  let request = requests.get(id)
  if (!request || request.project !== project || active.has(id)) return
  const abort = new AbortController()
  active.set(id, abort)
  const initialPreview = { answer: '', activities: [], citations: [], recommendations: [] }
  previews.set(id, initialPreview)
  emit()
  try {
    if (request.creation) {
      const conversation = await api<Conversation>(chatPath(project, id), request.creation, 'PUT', abort.signal)
      if (conversation.id !== id) throw new Error('Update the backend to support resumable conversation creation.')
      request = { project, id, question: request.question }
      storeRequest(id, request)
      onCreated?.(id)
    }
    let final: Turn | undefined
    const path = streamPath(project, id)
    const receive = (name: string, value: unknown) => {
      const preview = previews.get(id)
      if (!preview) return
      if (name === 'accepted') {
        if ((value as { request_id: string }).request_id !== request?.question.request_id) {
          throw new StreamFailure('This stream belongs to a different message.', false)
        }
        acknowledged.add(id)
        if (stopping.delete(id)) void stopChatRequest(project, id).catch(() => undefined)
      } else if (name === 'progress') {
        preview.activities.push((value as { label: string }).label)
      } else if (name === 'answer_delta') {
        preview.answer += (value as { text: string }).text
      } else if (name === 'evidence') {
        Object.assign(preview, value as Pick<Preview, 'citations' | 'contract'>)
      } else if (name === 'recommendations') {
        preview.recommendations = (value as { items: Cut[] }).items
      } else if (name === 'error') {
        const problem = value as { message: string; retryable: boolean }
        throw new StreamFailure(problem.message, problem.retryable)
      } else if (name === 'complete') {
        final = (value as { turn: Turn }).turn
      } else return
      emit()
    }
    try {
      await streamChat(path, { ...request.question, retry_id: retry ? crypto.randomUUID() : undefined }, abort.signal, receive)
    } catch (error) {
      if (error instanceof ApiError || error instanceof StreamFailure || abort.signal.aborted) throw error
      // A reconnect can attach or replay. Only the explicit Retry action restarts failed work.
      previews.set(id, { answer: '', activities: ['Reconnecting to the answer'], citations: [], recommendations: [] })
      emit()
      await streamChat(path, request.question, abort.signal, receive)
    }
    const turn = final as Turn | undefined
    if (!turn || turn.request_id !== request.question.request_id) throw new StreamFailure('The answer could not be matched to this request.')
    completed.set(id, turn)
    if (completed.size > 32) {
      const oldest = completed.keys().next().value
      if (oldest) completed.delete(oldest)
    }
    storeRequest(id)
  } catch (error) {
    storeRequest(id, { ...request, retryable: !(error instanceof StreamFailure) || error.retryable,
      error: abort.signal.aborted ? 'The connection stopped. Check the conversation before retrying.' : errorMessage(error) })
  } finally {
    previews.delete(id)
    active.delete(id)
    acknowledged.delete(id)
    stopping.delete(id)
    emit()
  }
}

export function restoreChatRequest(project: string, id: string, saved: NonNullable<Session['pending_request']>) {
  if (active.has(id) || completed.get(id)?.request_id === saved.question.request_id) return
  const pending = requests.get(id)
  if (!pending) storeRequest(id, { project, id, question: saved.question, error: saved.error })
  if (pending && pending.question.request_id !== saved.question.request_id) return
  if (pending && !pending.error && saved.error) storeRequest(id, { ...pending, error: saved.error })
  if (saved.state === 'running') void runChatRequest(project, id)
}

export async function stopChatRequest(project: string, id: string) {
  const pending = requests.get(id)
  if (!pending || stopping.has(id)) return
  stopping.add(id)
  emit()
  if (!acknowledged.has(id)) return
  try { await api(streamPath(project, id) + '/' + encodeURIComponent(pending.question.request_id) + '/stop', undefined, 'POST') }
  catch (error) {
    stopping.delete(id)
    emit()
    throw error
  }
}

export async function dismissChatRequest(project: string, id: string) {
  const pending = requests.get(id)
  if (!pending || active.has(id)) return
  try { await api(streamPath(project, id) + '/' + encodeURIComponent(pending.question.request_id), undefined, 'DELETE') }
  catch (error) { if (!(error instanceof ApiError && error.status === 404)) throw error }
  discardChatRequest(id)
}

export function discardChatRequest(id: string) {
  if (!active.has(id)) storeRequest(id)
}
