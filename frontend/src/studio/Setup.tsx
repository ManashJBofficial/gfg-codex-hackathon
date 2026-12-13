import { useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import { projectPath, recordingName, useResource } from './data'
import { Checkbox, Confirm, Icon, Problem, Select, SkeletonRows } from './ui'

type SourceMode = 'environment' | 'managed' | 'local'
export type SetupState = {
  completed: boolean; step: number; default_mode: 'auto' | 'local'; default_cloud: boolean; secure_storage: boolean;
  provider: { source: SourceMode; provider: string; endpoint: string; model: string; has_key: boolean;
    verified: boolean; problem?: string; restart_required: boolean; active_provider: string; active_model: string };
  privacy: string[]; presets: { provider: string; endpoint: string; model: string }[]
}
type Changed = () => void
const endpoint = '/system/setup'
const steps = ['Welcome', 'System check', 'AI configuration', 'Privacy', 'MCP', 'Complete']

export function Diagnostics() {
  const check = useResource<{ database_ready: boolean; ffmpeg: boolean; cpu_threads: number;
    dependencies: Record<string, boolean>; models: Record<string, boolean>;
    admission?: { gpu_probe?: { total_mib?: number; status?: string } } }>(endpoint + '/diagnostics')
  if (check.loading) return <SkeletonRows label="Checking the local system" />
  if (check.error || !check.data) return <><Problem message={check.error || 'System checks are unavailable.'} />
    <button className="studio-button" type="button" onClick={check.refresh}>Retry system check</button></>
  const { database_ready, ffmpeg, cpu_threads, dependencies, models, admission } = check.data
  const gpu = admission?.gpu_probe
  const rows: [string, string][] = [
    ['Backend', 'Connected'], ['Workspace database', database_ready ? 'Ready' : 'Unavailable'],
    ['FFmpeg and FFprobe', ffmpeg ? 'Available' : 'Missing'], ['CPU', cpu_threads ? cpu_threads + ' logical cores' : 'Unavailable'],
    ['GPU', gpu?.total_mib ? gpu.total_mib + ' MiB detected' : 'No compatible GPU reported'],
    ...Object.entries(dependencies).map(([name, ready]): [string, string] => [name, ready ? 'Available' : 'Missing']),
    ['Faster Whisper files', models.whisper_snapshot ? 'Found' : 'Missing'],
    ['CLIP cache directory', models.clip_cache_directory ? 'Found' : 'Missing'],
  ]
  return <dl className="setup-checks">{rows.map(([label, value]) =>
    <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
}

export function ProviderSetup({ state, changed }: { state: SetupState; changed: Changed }) {
  const current = state.provider
  const [source, setSource] = useState(current.source)
  const [provider, setProvider] = useState(current.provider === 'llama.cpp' ? 'openai-compatible' : current.provider)
  const [url, setUrl] = useState(current.provider === 'llama.cpp' ? '' : current.endpoint)
  const [model, setModel] = useState(current.provider === 'llama.cpp' ? '' : current.model)
  const [secret, setSecret] = useState('')
  const [models, setModels] = useState<string[]>([])
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const editing = source !== current.source || (source === 'managed' && (
    provider !== current.provider || url !== current.endpoint || model !== current.model || Boolean(secret)))

  async function perform(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    setNotice('')
    try { await action() }
    catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  function save() {
    return perform(async () => {
      await api(endpoint + '/provider', { source, provider, endpoint: url, model, api_key: secret || undefined }, 'PUT')
      setSecret('')
      setModels([])
      changed()
      setNotice('Provider settings saved. Compatibility and sharing are checked separately.')
    })
  }
  function test(paid: boolean) {
    setConfirm(false)
    return perform(async () => {
      const result = await api<{models?: string[]; model_listed?: boolean; compatible?: boolean}>(endpoint + '/provider-test',
        { authorize_network: true, approve_paid_inference: paid }, 'POST')
      if (result.models) setModels(result.models)
      setNotice(result.compatible ? 'Text, vision, and structured output passed.'
        : result.model_listed ? 'Connection works. The model is listed.' : 'Connection works. The model was absent from the discovery list.')
      changed()
    })
  }
  return <div className="setup-fields">
    <Select label="Credential source" value={source} onChange={value => setSource(value as SourceMode)} options={[
      { id: 'environment', name: 'Launcher environment' },
      ...(state.secure_storage ? [{ id: 'managed', name: 'Configure provider' }] : []),
      { id: 'local', name: 'Local only · remove saved key' },
    ]} />
    {source === 'managed' && <>
      <Select label="Provider adapter" value={provider} onChange={value => {
        setProvider(value)
        const preset = state.presets.find(item => item.provider === value)
        setUrl(preset?.endpoint ?? '')
        setModel(preset?.model ?? '')
        setSecret('')
      }} options={[{ id: 'openai-compatible', name: 'OpenAI-compatible API' },
        ...state.presets.map(item => ({ id: item.provider, name: item.provider === 'deepseek' ? 'DeepSeek' : item.provider }))]} />
      <label>HTTPS base URL<input value={url} onChange={event => setUrl(event.target.value)} spellCheck={false} /></label>
      <label>Model ID<input value={model} onChange={event => setModel(event.target.value)} spellCheck={false} /></label>
      {!!models.length && <Select label="Discovered models" placeholder="Select a discovered model" value={models.includes(model) ? model : ''}
        options={models.map(id => ({ id, name: id }))} onChange={setModel} />}
      <label>API key<input type="password" autoComplete="off" value={secret} onChange={event => setSecret(event.target.value)}
        placeholder={current.has_key && current.source === 'managed' ? 'Enter only to replace the saved key' : 'Enter provider key'} /></label>
    </>}
    {source === 'environment' && <p className="studio-muted">{current.provider} · {current.model}</p>}
    <div className="row wrap">
      <button className="studio-button primary" type="button" disabled={busy || !editing} onClick={() => void save()}>Save provider</button>
      <button className="studio-button" type="button" disabled={busy || editing || !current.has_key}
        onClick={() => void test(false)}>Check connection</button>
      <button className="studio-button" type="button" disabled={busy || editing || !current.has_key}
        onClick={() => setConfirm(true)}>Verify model capabilities</button>
    </div>
    <Problem message={error || current.problem} />
    {(busy || notice) && <p role="status" className="workspace-note">{busy ? 'Working…' : notice}</p>}
    {current.restart_required && <p className="workspace-note">Restart the backend to apply the saved provider. Active model: {current.active_model}.</p>}
    <p className="workspace-note">{current.verified ? 'This model passed the compatibility check.' : 'Hybrid chat defaults require a verified model.'}</p>
    {confirm && <Confirm title="Authorize one synthetic provider request?"
      message="This sends a generated color swatch and a short test string to the configured provider. It can incur a charge. No recording-derived information is included."
      action="Run paid capability check" onClose={() => setConfirm(false)} onAccept={() => void test(true)} />}
  </div>
}

export function PrivacySetup({ state, changed }: { state: SetupState; changed: Changed }) {
  const [cloud, setCloud] = useState(state.privacy.includes('context'))
  const [speech, setSpeech] = useState(state.privacy.includes('transcripts'))
  const [frames, setFrames] = useState(state.privacy.includes('frames'))
  const [confirm, setConfirm] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function save() {
    setConfirm(false)
    setBusy(true)
    setError('')
    try { await api(endpoint + '/privacy', { cloud, transcripts: speech, frames }, 'PUT'); changed() }
    catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  return <div className="setup-fields">
    <p className="studio-muted">Original recordings and raw audio stay on this computer.</p>
    <Checkbox checked={cloud} onChange={setCloud}>Cloud reasoning from indexed context</Checkbox>
    <Checkbox checked={speech} disabled={!cloud} onChange={setSpeech}>Share transcript excerpts when needed</Checkbox>
    <Checkbox checked={frames} disabled={!cloud} onChange={setFrames}>Share sampled frames when needed</Checkbox>
    {cloud && !state.provider.verified && <p className="workspace-note">Verify your provider before enabling sharing.</p>}
    <button className="studio-button" type="button" disabled={busy || (cloud && !state.provider.verified)}
      onClick={() => cloud ? setConfirm(true) : void save()}>{cloud ? 'Save sharing permissions' : 'Keep evidence local'}</button>
    <Problem message={error} />
    {confirm && <Confirm title="Allow the selected evidence to be shared?"
      message="This grants the verified provider access to the selected evidence types when a cloud request is made."
      action="Authorize sharing" onClose={() => setConfirm(false)} onAccept={() => void save()} />}
  </div>
}

export function MCPSetup({ projects }: { projects: Project[] }) {
  const [project, setProject] = useState('')
  const [selected, setSelected] = useState<string[]>([])
  const [speech, setSpeech] = useState(false)
  const [frames, setFrames] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const detail = useResource<ProjectDetails>(project ? projectPath(project) : null)
  const info = useResource<{ installed: boolean; grant_valid: boolean; grant?: unknown; config: unknown }>(endpoint + '/mcp')
  async function save(revoke = false) {
    setBusy(true)
    setError('')
    try {
      await api(endpoint + '/mcp', revoke ? undefined : { project, sources: selected, transcripts: speech, frames },
        revoke ? 'DELETE' : 'PUT')
      info.refresh()
      setMessage(revoke ? 'Local MCP grant revoked.' : 'Local MCP grant saved.')
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  return <div className="setup-fields">
    <p className="studio-muted">Grant an MCP client read-only access to selected recordings. This grant is independent of the chat provider.</p>
    <Select label="MCP project" value={project} placeholder="Choose a project" options={projects.map(p => ({ id: p.id, name: p.name }))}
      onChange={value => { setProject(value); setSelected([]) }} />
    <div className="setup-mcp-recordings">{detail.data?.videos.map(source =>
      <Checkbox key={source.id} checked={selected.includes(source.id)} onChange={enabled =>
        setSelected(previous => enabled ? [...previous, source.id] : previous.filter(id => id !== source.id))}>
        {recordingName(source)}
      </Checkbox>)}</div>
    {detail.data && !detail.data.videos.length && <p className="workspace-note">Import a recording to configure its MCP grant.</p>}
    <Checkbox checked={speech} onChange={setSpeech}>Allow transcript evidence</Checkbox>
    <Checkbox checked={frames} onChange={setFrames}>Allow requested evidence images</Checkbox>
    <div className="row wrap">
      <button className="studio-button" type="button" disabled={busy || !selected.length || selected.length > 64} onClick={() => void save()}>Save scoped grant</button>
      {Boolean(info.data?.grant) && <button className="studio-button" type="button" disabled={busy} onClick={() => void save(true)}>Revoke MCP grant</button>}
      <button className="studio-button" type="button" onClick={info.refresh}>Check local MCP setup</button>
    </div>
    {info.data && <><p className="workspace-note">SDK {info.data.installed ? 'installed' : 'missing'}. {info.data.grant_valid ? 'Source grant verified.' : 'No current source grant.'}
      {' '}Use your MCP client’s tool list to verify its connection.</p>
      <details><summary>Stdio client configuration</summary><p className="workspace-note">Paste this configuration into a client that supports JSON stdio servers.</p>
        <pre className="setup-config">{JSON.stringify(info.data.config, null, 2)}</pre>
        <button className="studio-button" type="button" onClick={() => void navigator.clipboard.writeText(JSON.stringify(info.data?.config, null, 2))
          .then(() => setMessage('Configuration copied.'), error => setError(errorMessage(error)))}>Copy configuration</button>
      </details></>}
    <Problem message={error || info.error || detail.error} />
    {message && <p role="status" className="workspace-note">{message}</p>}
  </div>
}

export function Setup({ state, error, retry, projects, close, changed, reopening }: {
  state?: SetupState; error?: string; retry: Changed; projects: Project[]; close: Changed; changed: Changed; reopening: boolean
}) {
  const [step, setStep] = useState(reopening ? 0 : state?.step ?? 0)
  const [problem, setProblem] = useState('')
  const [busy, setBusy] = useState(false)
  async function go(next: number, complete = false, local = false) {
    if (!state || busy) return
    setBusy(true)
    setProblem('')
    try {
      await api(endpoint, { step: next, completed: complete || state.completed,
        default_mode: local ? 'local' : state.default_mode }, 'PUT')
      changed()
      setStep(next)
      if (complete) close()
    } catch (error) { setProblem(errorMessage(error)) }
    finally { setBusy(false) }
  }
  return <main className="studio setup-shell">
    <aside className="setup-rail">
      <div className="row setup-brand"><span className="studio-mark"><Icon name="play" size={19} /></span>AskYourFootage</div>
      <ol>{steps.map((name, i) => <li key={name} aria-current={i === step ? 'step' : undefined}>
        <span>{i < step ? <Icon name="check" size={14} /> : i + 1}</span>{name}
      </li>)}</ol>
      <p>Your footage stays on your machine.</p>
    </aside>
    <section className="setup-main">
      <div className="setup-card">
        <header><p className="setup-step">{steps[step]}</p>
          <h1>{['A workspace for your footage', 'Check this machine', 'Connect a reasoning provider',
            'Choose what to share', 'Connect an MCP client', 'Your workspace is ready'][step]}</h1>
        </header>
        {!state ? error ? <><Problem message={error} /><button className="studio-button" onClick={retry}>Retry connecting</button></>
          : <SkeletonRows label="Connecting to the workspace" /> : <>
          {step === 0 && <p className="studio-muted">Search your recordings, ask questions, and jump to the evidence. Local search works without a provider. Hybrid reasoning can synthesize indexed context with your permission.</p>}
          {step === 1 && <Diagnostics />}
          {step === 2 && <ProviderSetup state={state} changed={changed} />}
          {step === 3 && <PrivacySetup key={String(state.provider.verified)} state={state} changed={changed} />}
          {step === 4 && <MCPSetup projects={projects} />}
          {step === 5 && <dl className="setup-checks">
            <div><dt>Configured model</dt><dd>{state.provider.has_key ? state.provider.model : 'Local search'}</dd></div>
            <div><dt>Compatibility</dt><dd>{state.provider.verified ? 'Verified' : 'No verified cloud model'}</dd></div>
            <div><dt>Sharing</dt><dd>{state.privacy.join(', ') || 'Private to this device'}</dd></div>
            <div><dt>Active default</dt><dd>{state.default_cloud ? 'Hybrid reasoning' : 'Local search'}</dd></div>
            {state.provider.restart_required && <div><dt>Saved provider</dt><dd>Restart required</dd></div>}
          </dl>}
          <Problem message={problem} />
          <footer className="row wrap setup-footer">
            {step > 0 && <button className="studio-button" type="button" disabled={busy} onClick={() => void go(step - 1)}>Back</button>}
            {step < 5 && <button className="studio-button" type="button" disabled={busy}
              onClick={() => void go(5, true, true)}>Skip setup and use local search</button>}
            <button className="studio-button primary" type="button" disabled={busy} onClick={() => void go(Math.min(step + 1, 5), step === 5)}>
              {step === 5 ? 'Open workspace' : 'Continue'}
            </button>
          </footer>
        </>}
      </div>
    </section>
  </main>
}
