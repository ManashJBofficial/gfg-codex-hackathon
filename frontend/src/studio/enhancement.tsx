import { useCallback, useState } from 'react'
import { api } from '../api'
import { useResource } from './data'
import { Confirm } from './ui'

export type EnhancementStatus = {
  available: boolean; authorized: boolean; missing: string[]; reason: string; provider?: string; model?: string
}

export type Intelligence = {
  level?: 'local' | 'enhanced'
  state?: 'off' | 'queued' | 'running' | 'paused' | 'failed' | 'blocked' | 'canceled' | 'ready'
  requested?: boolean; reason?: string | null; observations?: number; planned_observations?: number
}

const PREFERENCE = 'studio-processing-preference'
const ACKNOWLEDGED = 'studio-enhanced-acknowledged'

export function providerName(provider?: string) {
  return provider === 'deepseek' ? 'DeepSeek' : 'your AI provider'
}

export function processingPreference(): 'local' | 'enhanced' {
  return localStorage.getItem(PREFERENCE) === 'enhanced' ? 'enhanced' : 'local'
}

export function rememberProcessing(choice: 'local' | 'enhanced') {
  localStorage.setItem(PREFERENCE, choice)
}

export function useEnhancement() {
  const status = useResource<EnhancementStatus>('/system/enhancement', 30000)
  const [asking, setAsking] = useState<() => void>()
  const ready = Boolean(status.data?.available && status.data.authorized && localStorage.getItem(ACKNOWLEDGED) === '1')
  const authorize = useCallback((then: () => void) => {
    if (ready) then()
    else setAsking(() => then)
  }, [ready])
  async function accept() {
    const next = asking
    setAsking(undefined)
    if (status.data && !status.data.authorized) {
      await api('/system/setup/privacy', { cloud: true, transcripts: true, frames: true }, 'PUT')
    }
    localStorage.setItem(ACKNOWLEDGED, '1')
    status.refresh()
    next?.()
  }
  const dialog = asking ? <Confirm title="Use Enhanced processing?"
    message={'Enhanced processing sends selected frames and transcript context from your recordings to '
      + providerName(status.data?.provider)
      + ' to build richer understanding. Provider charges may apply. Local indexes stay on this computer.'}
    action="Allow Enhanced" onClose={() => setAsking(undefined)} onAccept={() => void accept()} /> : null
  return { status: status.data, error: status.error, refresh: status.refresh, authorize, dialog }
}

export function intelligenceCaption(intelligence?: Intelligence, fallback = 'Ready to chat') {
  const state = intelligence?.state
  if (state === 'ready') return 'Enhanced ready'
  if (state === 'running') {
    const done = intelligence?.observations, total = intelligence?.planned_observations
    return 'Building intelligence' + (done !== undefined && total ? ' · ' + Math.floor(Math.min(1, done / total) * 100) + '%' : '')
  }
  if (state === 'queued') return 'Local ready · enhancement queued'
  if (state === 'paused') return 'Enhancement paused'
  if (state === 'failed') return 'Enhancement failed'
  if (state === 'blocked') return 'Enhancement needs attention'
  if (state === 'off' || state === 'canceled') return 'Local ready'
  return fallback
}

export function canEnhance(intelligence?: Intelligence) {
  return intelligence?.state === 'off' || intelligence?.state === 'canceled' || intelligence?.state === 'failed'
}
