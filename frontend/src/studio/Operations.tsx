import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project } from '../api'
import { useResource } from './data'
import { Diagnostics, MCPSetup, PrivacySetup, ProviderSetup } from './Setup'
import type { SetupState } from './Setup'
import { Problem, Select, SkeletonRows } from './ui'

export type Capabilities = { mode: 'local' | 'cloud'; provider: string; model: string; credentials_configured: boolean;
  native_recording_picker: boolean; issues: string[]; authorized_modalities: string[] }

export function Settings({ state, projects, capabilities, refresh, reopen }: {
  state?: SetupState; projects: Project[]; capabilities?: Capabilities; refresh: () => void; reopen: () => void
}) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const usage = useResource<{ attempts: number; reported_input_tokens: number; reported_output_tokens: number }>('/system/provider-usage')
  async function defaultMode(default_mode: string) {
    if (!state || busy) return
    setBusy(true)
    setError('')
    try {
      await api('/system/setup', { step: state.step, completed: state.completed, default_mode }, 'PUT')
      refresh()
    } catch (cause) { setError(errorMessage(cause)) }
    finally { setBusy(false) }
  }
  return <div className="studio-page settings-page">
    <header className="page-heading row spread wrap"><div><h1>Settings</h1><p>Reasoning, data sharing and this machine.</p></div>
      <button className="studio-button" disabled={!state} onClick={reopen}>Reopen setup</button></header>
    <section className="studio-section"><h2>AI provider</h2>
      {capabilities && <p>Active runtime · {capabilities.provider} · {capabilities.model}</p>}
      {state ? <ProviderSetup state={state} changed={refresh} /> : <SkeletonRows label="Reading provider configuration" rows={1} />}
      {state && <Select label="Default reasoning" value={state.default_mode} disabled={busy} onChange={value => void defaultMode(value)}
        options={[{ id: 'auto', name: 'Hybrid when verified and authorized' }, { id: 'local', name: 'Always start with local search' }]} />}
      <Problem message={error} />
    </section>
    {state && <section className="studio-section"><h2>Privacy</h2>
      <PrivacySetup key={state.privacy.join(',')} state={state} changed={refresh} />
    </section>}
    <section className="studio-section"><h2>System diagnostics</h2><Diagnostics /></section>
    <section className="studio-section"><h2>MCP</h2><MCPSetup projects={projects} /></section>
    <section className="studio-section"><h2>Provider usage</h2>
      <Problem message={usage.error} />
      {usage.loading && <SkeletonRows label="Reading provider usage" rows={1} />}
      {usage.data && <p>{usage.data.attempts} requests today · {usage.data.reported_input_tokens.toLocaleString()} input tokens · {usage.data.reported_output_tokens.toLocaleString()} output tokens</p>}
    </section>
  </div>
}
