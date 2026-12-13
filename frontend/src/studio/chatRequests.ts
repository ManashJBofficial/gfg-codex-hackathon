import { useSyncExternalStore } from 'react'
import { api, errorMessage } from '../api'
import { chatPath } from './data'
import type { Conversation, Turn } from './data'

export type Anchor = { turn: number; index: number }
type Question = { text: string; cloud: boolean; anchor?: Anchor; request_id: string }
type Creation = { name: string; scope: 'video' | 'selected'; video_ids: string[] }
type Pending = { project: string; id: string; question: Question; creation?: Creation; error?: string }

const prefix = 'studio-conversation-request:'
const requests = new Map<string, Pending>()
const active = new Map<string, AbortController>()
const completed = new Map<string, Turn>()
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
    completed: completed.get(id),
  }
}

function title(text: string) {
  const value = text.trim().replace(/\s+/g, ' ')
  if (value.length <= 64) return value
  const boundary = value.lastIndexOf(' ', 63)
  return value.slice(0, boundary > 30 ? boundary : 63) + '…'
}

export function beginChat(project: string, videoIds: string[], text: string, cloud: boolean) {
  const previous = pendingCreation(project)
  if (previous) return previous.id
  const id = crypto.randomUUID().replaceAll('-', '')
  storeRequest(id, { project, id, question: { text, cloud, request_id: crypto.randomUUID() },
    creation: { name: title(text), scope: videoIds.length === 1 ? 'video' : 'selected', video_ids: videoIds } })
  return id
}

export function queueQuestion(project: string, id: string, text: string, cloud: boolean, anchor?: Anchor) {
  if (requests.has(id) || active.has(id)) return
  storeRequest(id, { project, id, question: { text, cloud, anchor, request_id: crypto.randomUUID() } })
}

export async function runChatRequest(project: string, id: string, onCreated?: (id: string) => void) {
  let request = requests.get(id)
  if (!request || request.project !== project || active.has(id)) return
  const abort = new AbortController()
  active.set(id, abort)
  emit()
  try {
    if (request.creation) {
      const conversation = await api<Conversation>(chatPath(project, id), request.creation, 'PUT', abort.signal)
      if (conversation.id !== id) throw new Error('Update the backend to support resumable conversation creation.')
      request = { project, id, question: request.question }
      storeRequest(id, request)
      onCreated?.(id)
    }
    const turn = await api<Turn>(chatPath(project, id) + '/messages', request.question, 'POST', abort.signal)
    completed.set(id, turn)
    if (completed.size > 32) {
      const oldest = completed.keys().next().value
      if (oldest) completed.delete(oldest)
    }
    storeRequest(id)
  } catch (error) {
    storeRequest(id, { ...request, error: abort.signal.aborted ? 'Response stopped. Check the conversation before retrying.'
      : errorMessage(error) })
  } finally {
    active.delete(id)
    emit()
  }
}

export function stopChatRequest(id: string) { active.get(id)?.abort() }

export function discardChatRequest(id: string) {
  if (!active.has(id)) storeRequest(id)
}
