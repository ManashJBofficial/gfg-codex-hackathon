import { useEffect, useState } from 'react'
import * as Tabs from '@radix-ui/react-tabs'
import { api, errorMessage } from '../api'
import type { Project } from '../api'
import { PRODUCT_NAME } from '../branding'
import { useResource } from './data'
import { Diagnostics, MCPSetup, PrivacySetup, ProviderSetup, RequiredModelsSetup, TranscriptionSetup } from './Setup'
import type { SetupState } from './Setup'
import { Icon, Problem, Select, SkeletonRows } from './ui'
import type { IconName } from './ui'

export type Capabilities = { mode: 'local' | 'cloud'; provider: string; model: string; credentials_configured: boolean;
  native_recording_picker: boolean; issues: string[]; authorized_modalities: string[] }

const sections: { id: string; name: string; icon: IconName }[] = [
  { id: 'general', name: 'General', icon: 'sliders' },
  { id: 'models', name: 'AI & Models', icon: 'spark' },
  { id: 'privacy', name: 'Privacy', icon: 'shield' },
  { id: 'integrations', name: 'Integrations', icon: 'plug' },
  { id: 'system', name: 'System', icon: 'cpu' },
  { id: 'usage', name: 'Usage', icon: 'usage' },
  { id: 'about', name: 'About', icon: 'info' },
]

type Usage = {
  day_utc: string; attempts: number; successes: number; failures: number; pending: number; request_limit: number;
  reported_input_tokens: number; reported_output_tokens: number; reported_cached_input_tokens: number;
  requests_with_usage: number; deepseek_flash_cost?: { reported_usage_estimate_usd: number; model: string };
  provider_cost?: { reported_usage_estimate_usd: number; model: string; provider?: string;
    rates_usd_per_million?: Record<string, number>; basis?: string } | null
}

function ProviderUsage({ model }: { model?: string }) {
  const usage = useResource<Usage>('/system/provider-usage')
  const current = usage.data
  const date = current && new Intl.DateTimeFormat(undefined, { dateStyle: 'long', timeZone: 'UTC' })
    .format(new Date(current.day_utc + 'T00:00:00Z'))
  const cost = current?.deepseek_flash_cost?.reported_usage_estimate_usd
  const showCost = cost !== undefined && (cost > 0 || model === 'deepseek-flash')
  const providerCost = current?.provider_cost
  const providerCostValue = providerCost?.reported_usage_estimate_usd
  const showProviderCost = providerCostValue !== undefined
  return <>
    <div className="row spread wrap"><div><h2>Provider usage</h2>
      <p className="settings-description">{date ? date + ' · UTC reporting day' : 'Requests and tokens recorded by this workspace.'}</p></div>
      <button type="button" className="studio-button" disabled={usage.refreshing} aria-busy={usage.refreshing || undefined}
        onClick={usage.refresh}><Icon name="retry" size={15} />{usage.refreshing ? 'Refreshing…' : 'Refresh'}</button></div>
    <Problem message={usage.error} />
    {usage.loading && !current && <SkeletonRows label="Reading provider usage" rows={3} />}
    {current && <>
      <dl className="usage-metrics">
        <div><dt>Requests</dt><dd>{current.attempts.toLocaleString()}</dd></div>
        <div><dt>Input tokens</dt><dd>{current.reported_input_tokens.toLocaleString()}</dd></div>
        <div><dt>Output tokens</dt><dd>{current.reported_output_tokens.toLocaleString()}</dd></div>
      </dl>
      <dl className="settings-facts">
        <div><dt>Daily request limit</dt><dd>{current.request_limit.toLocaleString()}</dd></div>
        <div><dt>Request outcomes</dt><dd>{current.successes.toLocaleString()} succeeded · {current.failures.toLocaleString()} failed · {current.pending.toLocaleString()} in progress</dd></div>
        <div><dt>Requests reporting tokens</dt><dd>{current.requests_with_usage.toLocaleString()} of {current.attempts.toLocaleString()}</dd></div>
        <div><dt>Cached input tokens</dt><dd>{current.reported_cached_input_tokens.toLocaleString()}</dd></div>
        {showCost && <div><dt>Estimated DeepSeek Flash cost</dt><dd>
          {new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 6 }).format(cost)}</dd></div>}
        {showProviderCost && <div><dt>Estimated {providerCost?.model || 'provider'} cost</dt><dd>
          {new Intl.NumberFormat(undefined, { style: 'currency', currency: 'USD', maximumFractionDigits: 6 }).format(providerCostValue)}</dd></div>}
      </dl>
      {showCost && <p className="workspace-note">The estimate uses reported tokens and DeepSeek Flash peak rates. Requests without reported usage are excluded.</p>}
      {showProviderCost && <p className="workspace-note">The estimate uses reported tokens and the prices configured for
        {' '}{providerCost?.model || 'this provider'}. Requests without reported usage are excluded.</p>}
    </>}
  </>
}

export function Settings({ state, error: loadError, projects, capabilities, refresh, reopen }: {
  state?: SetupState; error?: string; projects: Project[]; capabilities?: Capabilities; refresh: () => void; reopen: () => void
}) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [wideRail, setWideRail] = useState(() => window.matchMedia('(min-width: 900px)').matches)
  useEffect(() => {
    const layout = window.matchMedia('(min-width: 900px)')
    const change = () => setWideRail(layout.matches)
    layout.addEventListener('change', change)
    return () => layout.removeEventListener('change', change)
  }, [])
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
  const waitForSetup = loadError ? <><Problem message={loadError} />
    <button type="button" className="studio-button" onClick={refresh}>Retry settings</button></>
    : <SkeletonRows label="Reading settings" rows={2} />
  const requestedTab = new URLSearchParams(location.search).get('tab')
  const initialTab = sections.some(section => section.id === requestedTab) ? requestedTab ?? 'general' : 'general'
  return <div className="studio-page management-page settings-page">
    <header className="page-heading"><div><h1>Settings</h1><p>Manage how this workspace runs and shares evidence.</p></div></header>
    <Tabs.Root defaultValue={initialTab} orientation={wideRail ? 'vertical' : 'horizontal'} className="settings-layout">
      <Tabs.List aria-label="Settings categories" className="settings-tabs">
        {sections.map(section => <Tabs.Trigger className="settings-tab" value={section.id} key={section.id}>
          <Icon name={section.icon} size={17} />{section.name}
        </Tabs.Trigger>)}
      </Tabs.List>
      <Tabs.Content value="general" className="settings-panel">
        <div><h2>General</h2><p className="settings-description">Choose how new chats start.</p></div>
        {state ? <div className="settings-field-row">
          <div><h3>Default reasoning</h3><p className="settings-description">You can change the mode in any chat.</p></div>
          <Select label="Default reasoning" value={state.default_mode} disabled={busy} onChange={value => void defaultMode(value)}
            options={[{ id: 'auto', name: 'Hybrid when available' }, { id: 'local', name: 'Local search' }]} />
        </div> : waitForSetup}
        {busy && <p className="workspace-note inline-activity" role="status"><Icon name="activity" size={15} />
          <span>Saving default reasoning…</span></p>}
        <Problem message={error} />
        <div className="settings-field-row">
          <div><h3>Setup wizard</h3><p className="settings-description">Review system checks and your provider connection.</p></div>
          <button type="button" className="studio-button" onClick={reopen}><Icon name="setup" size={15} />Open setup wizard</button>
        </div>
      </Tabs.Content>
      <Tabs.Content value="models" className="settings-panel">
        <div><h2>AI &amp; Models</h2><p className="settings-description">Configure the provider used for hybrid reasoning.</p></div>
        {state ? <>
          <div className="settings-provider"><Icon name="spark" size={19} /><div>
            <strong>{state.provider.active_model || capabilities?.model || 'Local search'}</strong>
            <small>{state.provider.active_provider || capabilities?.provider || 'Local runtime'}</small></div>
            <span className="settings-status" data-ready={state.provider.verified && !state.provider.restart_required}>
              {state.provider.verified && !state.provider.restart_required ? 'Verified' : state.provider.has_key ? 'Needs verification' : 'Local search'}
            </span>
          </div>
          <ProviderSetup state={state} changed={refresh} />
        </> : waitForSetup}
        <div><h3>Speech transcription</h3><p className="settings-description">Faster Whisper transcribes speech on this computer. Audio never leaves this device.</p></div>
        <TranscriptionSetup />
      </Tabs.Content>
      <Tabs.Content value="privacy" className="settings-panel">
        <div><h2>Privacy</h2><p className="settings-description">Choose which evidence can leave this device.</p></div>
        {state ? <PrivacySetup key={state.privacy.join(',')} state={state} changed={refresh} /> : waitForSetup}
      </Tabs.Content>
      <Tabs.Content value="integrations" className="settings-panel">
        <div><h2>Integrations</h2><p className="settings-description">Connect a local client with the Model Context Protocol (MCP).</p></div>
        <MCPSetup projects={projects} />
      </Tabs.Content>
      <Tabs.Content value="system" className="settings-panel">
        <div><h2>System</h2><p className="settings-description">Check the tools and models used for local processing.</p></div>
        <Diagnostics />
        <div><h3>Required models</h3><p className="settings-description">CLIP vision and text plus MiniLM run locally for visual and semantic indexing.</p></div>
        <RequiredModelsSetup />
      </Tabs.Content>
      <Tabs.Content value="usage" className="settings-panel"><ProviderUsage model={capabilities?.model} /></Tabs.Content>
      <Tabs.Content value="about" className="settings-panel">
        <div><h2>About {PRODUCT_NAME}</h2><p className="settings-description">A local workspace for finding moments, asking about recordings, and reviewing the original evidence.</p></div>
        <dl className="settings-facts"><div><dt>Originals</dt><dd>Stay in their existing location on this device</dd></div>
          <div><dt>Workspace data</dt><dd>Projects, indexes and conversations are stored locally</dd></div>
          {capabilities && <div><dt>Runtime</dt><dd>{capabilities.mode === 'cloud' ? 'Cloud provider configured' : 'Local search'}</dd></div>}
        </dl>
      </Tabs.Content>
    </Tabs.Root>
  </div>
}
