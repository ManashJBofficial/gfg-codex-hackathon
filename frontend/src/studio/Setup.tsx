import { useEffect, useState } from 'react'
import { api, errorMessage } from '../api'
import type { Project, ProjectDetails } from '../api'
import { projectPath, recordingName, useResource } from './data'
import { Checkbox, Confirm, Icon, Problem, Select, SkeletonRows, Switch } from './ui'
import { projectLabel } from './ProjectEditor'

type SourceMode = 'environment' | 'managed' | 'local'
type ProviderCapabilities = {
  structured_output?: string; vision?: boolean; output_token_parameter?: string;
  temperature?: boolean; reasoning_fields?: string[]
}
type ProviderPrices = { input?: number | null; cached_input?: number | null; output?: number | null }
type ProviderLimits = {
  context_window?: number; max_output_tokens?: number; prices_per_million?: ProviderPrices
}
export type SetupState = {
  completed: boolean; step: number; default_mode: 'auto' | 'local'; default_cloud: boolean; secure_storage: boolean;
  provider: { source: SourceMode; provider: string; endpoint: string; model: string; has_key: boolean;
    verified: boolean; problem?: string; restart_required: boolean; active_provider: string; active_model: string;
    capabilities?: ProviderCapabilities; limits?: ProviderLimits };
  privacy: string[]; presets: { provider: string; endpoint: string; model: string }[]
}
type Changed = () => void
const endpoint = '/system/setup'
const steps = ['Welcome', 'System Check', 'Connect AI', 'Complete']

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
    ['Required dependencies', Object.values(dependencies).every(Boolean) ? 'Available' :
      Object.keys(dependencies).filter(name => !dependencies[name]).join(', ') + ' missing'],
    ['Faster Whisper files', models.whisper_snapshot ? 'Found' : 'Missing'],
    ['CLIP cache directory', models.clip_cache_directory ? 'Found' : 'Missing'],
  ]
  return <dl className="setup-checks">{rows.map(([label, value]) =>
    <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
}

type SpeechModel = {
  name: string; label: string; short_label: string; summary: string; recommended: boolean; size_bytes: number
  installed: boolean; active: boolean
  download: { status: 'idle' | 'downloading' | 'ready' | 'failed'; error?: string | null }
}
type Transcription = {
  active: { name: string | null; label: string | null; source: 'selected' | 'launcher' | 'none'; installed: boolean }
  selected: string | null; recommended: string; models: SpeechModel[]
}
const gigabytes = (bytes: number) => (bytes / 1e9).toFixed(bytes < 1e9 ? 2 : 1) + ' GB'

export function TranscriptionSetup() {
  const [watch, setWatch] = useState(false)
  const info = useResource<Transcription>(endpoint + '/transcription', watch ? 1500 : 0)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const downloading = Boolean(info.data?.models.some(model => model.download.status === 'downloading'))
  useEffect(() => setWatch(downloading), [downloading])
  async function choose(model: SpeechModel) {
    setBusy(model.name)
    setError('')
    setNotice('')
    try {
      if (model.installed) {
        await api(endpoint + '/transcription', { model: model.name }, 'PUT')
        setNotice(model.label + ' will be used for new transcription work.')
      } else {
        await api(endpoint + '/transcription/download', { model: model.name, activate: true }, 'POST')
        setNotice('Downloading ' + model.label + '. It will be used once the download completes.')
      }
      info.refresh()
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy('') }
  }
  if (info.loading) return <SkeletonRows label="Checking transcription models" rows={2} />
  if (!info.data) return <><Problem message={info.error || 'Transcription settings are unavailable.'} />
    <button className="studio-button" type="button" onClick={info.refresh}>Retry</button></>
  const current = info.data.active
  return <div className="setup-fields transcription-setup">
    <ul className="transcription-models">{info.data.models.map(model => {
      const job = model.download
      const status = model.active ? 'In use' : job.status === 'downloading' ? 'Downloading ' + model.short_label + '…'
        : job.status === 'failed' ? 'Download failed' : model.installed ? 'Installed' : 'Not downloaded · ' + gigabytes(model.size_bytes)
      return <li key={model.name} className="transcription-model" data-active={model.active || undefined}
        data-downloading={job.status === 'downloading' || undefined} aria-busy={job.status === 'downloading' || undefined}>
        <Icon name={job.status === 'downloading' ? 'activity' : 'cpu'} size={18} />
        <div>
          <strong>{model.label}<span className="transcription-badge" data-kind={model.recommended ? 'recommended' : 'light'}>{model.recommended ? 'Recommended' : 'Lightweight'}</span></strong>
          <small>{model.summary}</small>
          {job.status === 'failed' && job.error && <small className="transcription-error">{job.error}</small>}
        </div>
        <div className="transcription-actions">
          <span className="settings-status" data-ready={model.active}>{status}</span>
          {!model.active && job.status !== 'downloading' && <button className="studio-button" type="button"
            disabled={Boolean(busy)} aria-busy={busy === model.name || undefined} onClick={() => void choose(model)}>
            {model.installed ? 'Use this model' : job.status === 'failed' ? 'Retry download' : 'Download & use'}</button>}
        </div>
      </li>
    })}</ul>
    {current.source === 'selected' && !current.installed && <p className="workspace-note">{current.label} is selected but its files
      are missing. Transcription stops with an error until it is downloaded again or another model is chosen.</p>}
    {current.source === 'launcher' && !info.data.models.some(model => model.active) && <p className="workspace-note">Using the
      Faster Whisper model configured by your launcher.</p>}
    {current.source === 'none' && <p className="workspace-note">No transcription model is installed. Speech stays unindexed until one is downloaded.</p>}
    <p className="workspace-note">Applies to transcription that runs from now on, including recordings still being transcribed.
      Existing transcripts are kept, and nothing is transcribed again automatically.</p>
    <Problem message={error || info.error} />
    {notice && <p role="status" className="workspace-note">{notice}</p>}
  </div>
}

export function ProviderSetup({ state, changed, onConnected }: {
  state: SetupState; changed: Changed; onConnected?: Changed
}) {
  const current = state.provider
  const preset = state.presets[0]
  const [source, setSource] = useState<SourceMode>(() =>
    (current.source === 'environment' && current.has_key) || !state.secure_storage ? 'environment' : 'managed')
  const [provider, setProvider] = useState(current.provider === 'llama.cpp'
    ? preset?.provider ?? 'openai-compatible' : current.provider)
  const [url, setUrl] = useState(current.provider === 'llama.cpp' ? preset?.endpoint ?? '' : current.endpoint)
  const [model, setModel] = useState(current.provider === 'llama.cpp' ? preset?.model ?? '' : current.model)
  const [secret, setSecret] = useState('')
  const [advanced, setAdvanced] = useState(false)
  const limits = current.limits ?? {}
  const prices = limits.prices_per_million ?? {}
  const [contextWindow, setContextWindow] = useState(limits.context_window ? String(limits.context_window) : '')
  const [maxOutputTokens, setMaxOutputTokens] = useState(limits.max_output_tokens ? String(limits.max_output_tokens) : '')
  const [priceInput, setPriceInput] = useState(prices.input !== null && prices.input !== undefined ? String(prices.input) : '')
  const [priceCached, setPriceCached] = useState(prices.cached_input !== null && prices.cached_input !== undefined ? String(prices.cached_input) : '')
  const [priceOutput, setPriceOutput] = useState(prices.output !== null && prices.output !== undefined ? String(prices.output) : '')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const sameEndpoint = source === current.source && provider === current.provider && url.trim() === current.endpoint
  const alreadyChecked = current.verified && !secret && (
    source === 'environment' ? current.source === source : sameEndpoint && model.trim() === current.model)
  const savedKeyAvailable = sameEndpoint && current.has_key
  const ready = source === 'environment' ? true : Boolean(url.trim() && model.trim() && (secret.trim() || savedKeyAvailable))

  function advancedFields() {
    if (provider === 'deepseek') return {}
    const fields: Record<string, unknown> = {}
    const context = contextWindow.trim() === '' ? null : Number(contextWindow)
    const output = maxOutputTokens.trim() === '' ? null : Number(maxOutputTokens)
    if (context !== null) fields.context_window = context
    if (output !== null) fields.max_output_tokens = output
    fields.prices_per_million = {
      input: priceInput.trim() === '' ? null : Number(priceInput),
      cached_input: priceCached.trim() === '' ? null : Number(priceCached),
      output: priceOutput.trim() === '' ? null : Number(priceOutput),
    }
    return fields
  }

  async function perform(action: () => Promise<void>) {
    setBusy(true)
    setError('')
    setNotice('')
    try { await action() }
    catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }
  function connect(approved: boolean) {
    setConfirm(false)
    return perform(async () => {
      const result = await api<SetupState>(endpoint + '/connect', {
        source, provider, endpoint: url, model, api_key: secret.trim() || undefined,
        authorize_sharing: true, approve_paid_inference: approved, ...advancedFields(),
      }, 'POST')
      setSecret('')
      changed()
      setNotice(result.provider.active_model + ' is connected.')
      onConnected?.()
    })
  }
  function remove() {
    return perform(async () => {
      await api(endpoint + '/provider', { source: 'local' }, 'PUT')
      changed()
      setSecret('')
      setNotice('Saved credential removed. Local search is active.')
    })
  }
  return <form className="setup-fields connect-fields" onSubmit={event => {
    event.preventDefault()
    if (ready && !busy) alreadyChecked ? void connect(false) : setConfirm(true)
  }}>
    {source === 'managed' && <>
      <div className="connect-field"><span>Provider</span><Select label="Provider" value={provider} disabled={busy} onChange={value => {
        setProvider(value)
        const selected = state.presets.find(item => item.provider === value)
        setUrl(selected?.endpoint ?? '')
        setModel(selected?.model ?? '')
        setSecret('')
        if (!selected) {
          setContextWindow('')
          setMaxOutputTokens('')
          setPriceInput('')
          setPriceCached('')
          setPriceOutput('')
        }
        setAdvanced(!selected)
      }} options={[{ id: 'openai-compatible', name: 'OpenAI-compatible API' },
        ...state.presets.map(item => ({ id: item.provider, name: item.provider === 'deepseek' ? 'DeepSeek' : item.provider }))]} /></div>
      <label className="connect-field">API key<input type="password" autoComplete="off" disabled={busy} value={secret}
        onChange={event => setSecret(event.target.value)} placeholder={savedKeyAvailable ? 'Saved key · enter only to replace' : 'Enter provider key'} /></label>
      <label className="connect-field">Model<input value={model} disabled={busy}
        readOnly={state.presets.some(item => item.provider === provider)} onChange={event => setModel(event.target.value)} spellCheck={false} /></label>
    </>}
    {source === 'environment' && <p className="studio-muted">Using the provider configured by your launcher.</p>}
    <details className="connect-advanced" open={advanced} onToggle={event => setAdvanced(event.currentTarget.open)}>
      <summary>Advanced configuration</summary>
      <div className="setup-fields">
        {source === 'managed' && !state.presets.some(item => item.provider === provider) &&
          <label className="connect-field">HTTPS base URL<input value={url} disabled={busy}
            onChange={event => setUrl(event.target.value)} spellCheck={false} placeholder="https://provider.example/v1" /></label>}
        {state.secure_storage && <Checkbox checked={source === 'environment'}
          onChange={value => setSource(value ? 'environment' : 'managed')}>Use launcher configuration</Checkbox>}
        {provider === 'deepseek'
          ? <p className="workspace-note">DeepSeek uses a fixed capability and pricing profile: 131,072 context tokens,
            8,192 output tokens and published DeepSeek Flash rates.</p>
          : <div className="setup-fields">
            {current.capabilities?.structured_output && <p className="workspace-note">
              Detected capability: {current.capabilities.structured_output}; output parameter {current.capabilities.output_token_parameter};
              vision {current.capabilities.vision ? 'supported' : 'unsupported'};
              temperature {current.capabilities.temperature ? 'accepted' : 'omitted'};
              reasoning fields {(current.capabilities.reasoning_fields ?? []).join(', ') || 'none'}.</p>}
            <label className="connect-field">Context window tokens<input type="number" min={1024} step={1}
              value={contextWindow} disabled={busy} onChange={event => setContextWindow(event.target.value)}
              placeholder="65536" /></label>
            <label className="connect-field">Max output tokens<input type="number" min={1} step={1}
              value={maxOutputTokens} disabled={busy} onChange={event => setMaxOutputTokens(event.target.value)}
              placeholder="4096" /></label>
            <label className="connect-field">Input price (USD per million tokens)<input type="number" min={0} step="any"
              value={priceInput} disabled={busy} onChange={event => setPriceInput(event.target.value)}
              placeholder="Optional" /></label>
            <label className="connect-field">Cached input price (USD per million tokens)<input type="number" min={0} step="any"
              value={priceCached} disabled={busy} onChange={event => setPriceCached(event.target.value)}
              placeholder="Optional" /></label>
            <label className="connect-field">Output price (USD per million tokens)<input type="number" min={0} step="any"
              value={priceOutput} disabled={busy} onChange={event => setPriceOutput(event.target.value)}
              placeholder="Optional" /></label>
          </div>}
      </div>
    </details>
    <p className="connect-disclosure"><Icon name="shield" size={16} /><span>Connecting authorizes relevant transcript excerpts and sampled frames for reasoning. Original recordings stay on this device. You can revoke sharing in Settings.</span></p>
    <Problem message={error || current.problem} />
    {(busy || notice) && <p role="status" className="workspace-note">{busy ? 'Checking text, image understanding and answer format…' : notice}</p>}
    <div className="row wrap connect-actions">
      <button className="studio-button primary" type="submit" disabled={busy || !ready}>{onConnected ? 'Connect & Continue' : 'Connect provider'}</button>
      {!onConnected && current.source !== 'local' && <button type="button" className="studio-button"
        disabled={busy} onClick={() => void remove()}>Remove credentials</button>}
    </div>
    {confirm && <Confirm title="Authorize one synthetic provider request?"
      message="We’ll send a generated image and test text to verify model compatibility. This single request may incur a charge. It uses no footage or transcripts."
      action="Approve test & connect" onClose={() => setConfirm(false)} onAccept={() => void connect(true)} />}
  </form>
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
    <div className="privacy-controls">
      <Switch checked={cloud} disabled={busy} onChange={setCloud}
        description="Allow the verified provider to reason over indexed evidence.">Cloud reasoning</Switch>
      <Switch checked={speech} disabled={!cloud || busy} onChange={setSpeech}
        description="Send relevant excerpts when a question needs speech evidence.">Transcript excerpts</Switch>
      <Switch checked={frames} disabled={!cloud || busy} onChange={setFrames}
        description="Send selected images when a question needs visual evidence.">Sampled frames</Switch>
    </div>
    {cloud && !state.provider.verified && <p className="workspace-note">Verify your provider before enabling sharing.</p>}
    {busy && <p className="workspace-note inline-activity" role="status"><Icon name="activity" size={15} />
      <span>Saving sharing permissions…</span></p>}
    <button className="studio-button" type="button" disabled={busy || (cloud && !state.provider.verified)} aria-busy={busy || undefined}
      onClick={() => cloud ? setConfirm(true) : void save()}>{busy ? 'Saving…' : cloud ? 'Save sharing permissions' : 'Keep evidence local'}</button>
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
    <Select label="MCP project" value={project} placeholder="Choose a project" options={projects.map(p => ({ id: p.id, name: projectLabel(p) }))}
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
      <button className="studio-button" type="button" disabled={busy || !selected.length || selected.length > 64} aria-busy={busy || undefined}
        onClick={() => void save()}>{busy ? 'Updating grant…' : 'Save scoped grant'}</button>
      {Boolean(info.data?.grant) && <button className="studio-button" type="button" disabled={busy} onClick={() => void save(true)}>Revoke MCP grant</button>}
      <button className="studio-button" type="button" disabled={info.refreshing} onClick={info.refresh}>{info.refreshing ? 'Checking…' : 'Check local MCP setup'}</button>
    </div>
    {busy && <p className="workspace-note inline-activity" role="status"><Icon name="activity" size={15} />
      <span>Updating local MCP grant…</span></p>}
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

export function Setup({ state, error, retry, close, changed, reopening }: {
  state?: SetupState; error?: string; retry: Changed; close: Changed; changed: Changed; reopening: boolean
}) {
  const lastStep = Math.min(state?.step ?? 0, state?.provider.has_key && !state.provider.verified ? 2 : 3)
  const [step, setStep] = useState(reopening ? 0 : lastStep)
  const [problem, setProblem] = useState('')
  const [busy, setBusy] = useState(false)
  async function go(next: number, complete = false, choice?: 'local' | 'auto') {
    if (!state || busy) return
    if (reopening) {
      if (complete) close()
      else setStep(next)
      return
    }
    setBusy(true)
    setProblem('')
    try {
      await api(endpoint, { step: next, completed: complete || state.completed,
        default_mode: choice ?? state.default_mode }, 'PUT')
      changed()
      setStep(next)
      if (complete) close()
    } catch (error) { setProblem(errorMessage(error)) }
    finally { setBusy(false) }
  }
  return <main className="studio setup-shell">
    <header className="setup-rail">
      <div className="row setup-brand"><span className="studio-mark"><Icon name="play" size={19} /></span>AskYourFootage</div>
      <ol>{steps.map((name, i) => <li key={name} aria-current={i === step ? 'step' : undefined}>
        <span>{i < step ? <Icon name="check" size={14} /> : i + 1}</span>{name}
      </li>)}</ol>
    </header>
    <section className="setup-main">
      <div className="setup-card">
        <header>
          <h1>{['A workspace for your footage', 'Check this machine', 'Connect AI', 'Your workspace is ready'][step]}</h1>
        </header>
        {!state ? error ? <><Problem message={error} /><button className="studio-button" onClick={retry}>Retry connecting</button></>
          : <SkeletonRows label="Connecting to the workspace" /> : <>
          {step === 0 && <p className="studio-muted">Search your recordings, ask questions, and jump to the evidence. Local search works without a provider. Hybrid reasoning can synthesize indexed context with your permission.</p>}
          {step === 1 && <><Diagnostics /><TranscriptionSetup /></>}
          {step === 2 && <ProviderSetup state={state} changed={changed} onConnected={() => void go(3, false, 'auto')} />}
          {step === 3 && <dl className="setup-checks setup-completion-summary">
            <div><dt>Default chat mode</dt><dd>{state.default_cloud ? 'Hybrid reasoning' : 'Local search'}</dd></div>
            {state.provider.verified && !state.provider.restart_required && <div><dt>Active model</dt><dd>{state.provider.active_model}</dd></div>}
          </dl>}
          <Problem message={problem} />
          <footer className="row wrap setup-footer">
            {busy && <span className="workspace-note inline-activity" role="status"><Icon name="activity" size={15} />
              <span>Saving setup progress…</span></span>}
            {step > 0 && <button className="studio-button" type="button" disabled={busy} onClick={() => void go(step - 1)}>Back</button>}
            {step < 3 && <button className="studio-button setup-skip" type="button" disabled={busy}
              onClick={() => void go(3, true, 'local')}>{reopening ? 'Close setup wizard' : 'Skip setup and use local search'}</button>}
            {reopening && step === 2 && <button className="studio-button" type="button" disabled={busy}
              onClick={() => void go(3)}>Keep current settings</button>}
            {step !== 2 && <button className="studio-button primary" type="button" disabled={busy}
              onClick={() => void go(Math.min(step + 1, 3), step === 3)}>{step === 3 ? 'Open workspace' : 'Continue'}</button>}
          </footer>
        </>}
      </div>
    </section>
  </main>
}
