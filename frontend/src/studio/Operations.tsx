import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { ProjectDetails } from '../api'
import type { Processing as ProcessingStatus, WorkspaceConsentStatus } from '../../../docs/api/contracts'
import { recordingName, sourcePath, useResource } from './data'
import type { Recording } from './data'
import { Empty, Icon, Problem } from './ui'

const states: Record<ProcessingStatus['state'], string> = {
  queued: 'Queued', processing: 'Processing', retry_scheduled: 'Retry scheduled', pausing: 'Pausing',
  paused: 'Paused', blocked: 'Blocked', failed: 'Failed', canceling: 'Canceling', canceled: 'Canceled', ready: 'Ready',
}

function ProcessingRow({ item, changed }: { item: Recording; changed: () => void }) {
  const job = useResource<ProcessingStatus>(sourcePath(item.id) + '/processing', 5000)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const status = job.data?.state
  const covered = job.data?.coverage.indexed_us
  const percent = typeof covered === 'number' && item.duration > 0
    ? Math.floor(Math.max(0, Math.min(100, 100 * covered / item.duration))) : null
  const canStop = status === 'queued' || status === 'processing' || status === 'retry_scheduled'
  const canResume = status === 'paused' || status === 'failed' || status === 'blocked' || status === 'canceled'
  const phase = job.data?.active_stages?.join(', ')

  async function action(suffix: string) {
    setBusy(true)
    setError('')
    try { await api(sourcePath(item.id) + suffix, {}); job.refresh(); changed() }
    catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  return <article className="processing-row">
    <div className="row spread wrap"><div className="row">
      <span className="job-icon"><Icon name={status === 'ready' ? 'check' : 'activity'} size={20} /></span>
      <div><strong>{recordingName(item)}</strong>
        <p className="studio-muted">{status ? states[status] : job.loading ? 'Loading status…' : 'Status unavailable'}
          {phase && ' · ' + phase}</p></div>
    </div><div className="row wrap">
      {canStop && <button type="button" className="studio-button" disabled={busy}
        onClick={() => void action('/ingestion/pause')}>Pause</button>}
      {canResume && <button type="button" className="studio-button" disabled={busy}
        onClick={() => void action('/resume')}>{status === 'failed' || status === 'blocked' ? 'Retry' : 'Resume'}</button>}
      {(canStop || status === 'paused') && <button type="button" className="studio-button" disabled={busy}
        onClick={() => { if (window.confirm('Cancel this recording’s pending processing?')) void action('/ingestion/cancel') }}>Cancel</button>}
    </div></div>
    {percent !== null && <div className="job-progress"><label className="row spread">
      <span>Visual coverage</span><span>{percent}%</span></label>
      <progress max={100} value={percent} aria-label={'Visual coverage for ' + recordingName(item)} /></div>}
    <Problem message={error || job.error || job.data?.error || undefined} />
    {status === 'blocked' && job.data?.readiness.blockers[0] && <p className="workspace-note">
      {job.data.readiness.blockers[0].reason}</p>}
  </article>
}

export function Processing({ project, add, refresh }: { project: ProjectDetails; add: () => void; refresh: () => void }) {
  const [limit, setLimit] = useState(12)
  return <div className="studio-page">
    <header className="page-heading row spread wrap"><div><h1>Processing</h1><p>Ingestion and search readiness for {project.name}.</p></div>
      <button type="button" className="studio-button primary" onClick={add}><Icon name="plus" />Add recordings</button></header>
    {!project.videos.length && <Empty icon="activity" title="No recordings to process" />}
    <div className="processing-list">{project.videos.slice(0, limit).map(item =>
      <ProcessingRow key={item.id} item={item} changed={refresh} />)}</div>
    {project.videos.length > limit && <button type="button" className="studio-button"
      onClick={() => setLimit(value => value + 12)}>Show more recordings</button>}
  </div>
}

export type Capabilities = { mode: 'local' | 'cloud'; provider: string; model: string; credentials_configured: boolean;
  native_recording_picker: boolean; issues: string[]; authorized_modalities: string[] }

export function Settings({ consent, capabilities, refresh }: {
  consent?: WorkspaceConsentStatus; capabilities?: Capabilities; refresh: () => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [frames, setFrames] = useState(false)
  const [transcripts, setTranscripts] = useState(false)
  const usage = useResource<{ attempts: number; reported_input_tokens: number; reported_output_tokens: number }>(
    '/system/provider-usage')
  async function update(enable: boolean) {
    if (!consent) return
    if (!window.confirm(enable
      ? 'Allow this workspace to send the selected evidence to the configured provider?'
      : 'Revoke external sharing for this workspace?')) return
    setBusy(true)
    setError('')
    try {
      const path = '/system/cloud-consent'
      const { provider, model, endpoint, version } = consent
      if (enable) await api(path, { provider, model, endpoint, version,
        modalities: ['context', ...(frames ? ['frames'] : []), ...(transcripts ? ['transcripts'] : [])] }, 'PUT')
      else await api(path, undefined, 'DELETE')
      refresh()
      usage.refresh()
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
        <label><input type="checkbox" checked={frames} onChange={event => setFrames(event.target.checked)} /> Sampled frames</label>
        <label><input type="checkbox" checked={transcripts} onChange={event => setTranscripts(event.target.checked)} /> Transcript evidence</label>
        <div className="row wrap">
          <button className="studio-button" type="button" disabled={busy} onClick={() => void update(true)}>Save workspace grant</button>
          <button className="studio-button" type="button" disabled={busy || !consent.effective_modalities.length}
            onClick={() => void update(false)}>Revoke sharing</button>
        </div>
      </div>}
      <Problem message={error} />
    </section>
    <section className="studio-section"><h2>Reasoning</h2>
      <p>{capabilities ? capabilities.provider + ' · ' + capabilities.model : 'Reading runtime configuration…'}</p>
      <p className="studio-muted">Provider credentials and model configuration are set before launch.</p>
      {capabilities?.issues.map(issue => <p className="workspace-note" key={issue}>{issue}</p>)}
    </section>
    <section className="studio-section"><h2>Provider usage</h2>
      <Problem message={usage.error} />
      {usage.data && <p>{usage.data.attempts} requests today · {usage.data.reported_input_tokens.toLocaleString()} input tokens · {usage.data.reported_output_tokens.toLocaleString()} output tokens</p>}
    </section>
  </div>
}
