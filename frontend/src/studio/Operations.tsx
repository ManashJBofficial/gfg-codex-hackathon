import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { WorkspaceConsentStatus } from '../../../docs/api/contracts'
import { useResource } from './data'
import { Checkbox, Confirm, Problem, SkeletonRows } from './ui'
import { useFeedback } from './feedback'
import { useProcessing } from './processingState'

export type Capabilities = { mode: 'local' | 'cloud'; provider: string; model: string; credentials_configured: boolean;
  native_recording_picker: boolean; issues: string[]; authorized_modalities: string[] }

export function Settings({ consent, capabilities, refresh }: {
  consent?: WorkspaceConsentStatus; capabilities?: Capabilities; refresh: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [frameChoice, setFrames] = useState<boolean>()
  const [transcriptChoice, setTranscripts] = useState<boolean>()
  const [confirm, setConfirm] = useState<'grant' | 'revoke'>()
  const notify = useFeedback()
  const { refresh: refreshProcessing } = useProcessing()
  const frames = frameChoice ?? consent?.effective_modalities.includes('frames') ?? false
  const transcripts = transcriptChoice ?? consent?.effective_modalities.includes('transcripts') ?? false
  const usage = useResource<{ attempts: number; reported_input_tokens: number; reported_output_tokens: number }>(
    '/system/provider-usage')
  async function update(enable: boolean) {
    if (!consent) return
    setBusy(true)
    setError('')
    try {
      const path = '/system/cloud-consent'
      const { provider, model, endpoint, version } = consent
      if (enable) await api(path, { provider, model, endpoint, version,
        modalities: ['context', ...(frames ? ['frames'] : []), ...(transcripts ? ['transcripts'] : [])] }, 'PUT')
      else await api(path, undefined, 'DELETE')
      if (!enable) { setFrames(false); setTranscripts(false) }
      refresh()
      refreshProcessing()
      usage.refresh()
      notify(enable ? 'Workspace grant saved' : 'Workspace sharing revoked')
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  return <div className="studio-page settings-page">
    <header className="page-heading"><h1>Settings</h1><p>Privacy, reasoning and local runtime status.</p></header>
    <section className="studio-section"><h2>Privacy</h2>
      <p className="studio-muted">Original recordings and raw audio stay on this computer. Cloud reasoning can share the evidence types you authorize.</p>
      <p><strong>Workspace consent</strong> {consent?.effective_modalities.join(', ') || 'No active grant'}</p>
      {consent?.cloud_enabled && <div className="permission-options">
        <p className="workspace-note">Derived context is included when you grant workspace access.</p>
        <Checkbox checked={frames} onChange={setFrames}>Sampled frames</Checkbox>
        <Checkbox checked={transcripts} onChange={setTranscripts}>Transcript evidence</Checkbox>
        <div className="row wrap">
          <button className="studio-button" type="button" disabled={busy} onClick={() => setConfirm('grant')}>Save workspace grant</button>
          <button className="studio-button" type="button" disabled={busy || !consent.effective_modalities.length}
            onClick={() => setConfirm('revoke')}>Revoke sharing</button>
        </div>
      </div>}
      <Problem message={error} />
    </section>
    <section className="studio-section"><h2>Reasoning</h2>
      {capabilities ? <p>{capabilities.mode === 'local' ? 'Local mode' : 'Cloud-enabled mode'} · {capabilities.provider} · {capabilities.model}</p>
        : <SkeletonRows label="Reading runtime configuration" rows={1} />}
      <p className="studio-muted">Provider credentials and model configuration are set before launch.</p>
      {capabilities?.issues.map(issue => <p className="workspace-note" key={issue}>{issue}</p>)}
    </section>
    <section className="studio-section"><h2>Provider usage</h2>
      <Problem message={usage.error} />
      {usage.loading && <SkeletonRows label="Loading provider usage" rows={1} />}
      {usage.data && <p>{usage.data.attempts} requests today · {usage.data.reported_input_tokens.toLocaleString()} input tokens · {usage.data.reported_output_tokens.toLocaleString()} output tokens</p>}
    </section>
    {confirm && <Confirm title={confirm === 'grant' ? 'Allow workspace sharing?' : 'Revoke workspace sharing?'}
      message={confirm === 'grant' ? 'The configured provider may receive derived context and the evidence types you selected.'
        : 'New requests will stop sharing evidence. Requests already admitted may finish.'}
      action={confirm === 'grant' ? 'Save workspace grant' : 'Revoke sharing'} destructive={confirm === 'revoke'}
      onClose={() => setConfirm(undefined)} onAccept={() => void update(confirm === 'grant')} />}
  </div>
}
