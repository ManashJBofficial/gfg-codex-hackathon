import { useState } from 'react'
import type { ProjectDetails, Scope } from '../api'
import { api, errorMessage } from '../api'
import { chatPath } from './data'
import type { Conversation } from './data'
import { Composer } from './Composer'
import { SourceAttachments, SourceChooser } from './SourceChooser'
import { Checkbox, Icon, Problem } from './ui'
import type { IconName } from './ui'
import { chatReadiness, useProcessing } from './processingState'
import { ExplorerSplit } from './ExplorerSplit'
import { VideoWorkspace } from './VideoWorkspace'

const prompts: { label: string; prompt: string; icon: IconName }[] = [
  { label: 'Find key moments', prompt: 'Find three distinct turning points and cite the evidence for each.', icon: 'search' },
  { label: 'Understand the footage', prompt: 'Give me a concise overview of what happened in the selected recordings.', icon: 'spark' },
  { label: 'Trace what changed', prompt: 'Summarize how the activity changes from the beginning to the end.', icon: 'layers' },
  { label: 'Suggest Shorts', prompt: 'Suggest three distinct Shorts of 30 to 55 seconds with a hook and payoff.', icon: 'scissors' },
]

export type FirstMessage = { chatId: string; text: string; cloud: boolean }

export function NewChat({ active, addFootage, created, initialText = '', initialSources = [], allowCloud = false }: {
  active: ProjectDetails; addFootage: () => void; created: (first: FirstMessage) => void;
  initialText?: string; initialSources?: string[]; allowCloud?: boolean
}) {
  const [text, setText] = useState(initialText)
  const [ids, setIds] = useState(initialSources)
  const [whole, setWhole] = useState(!initialSources.length)
  const [cloud, setCloud] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [choosing, setChoosing] = useState(false)
  const [preview, setPreview] = useState<string>()
  const [previewOpen, setPreviewOpen] = useState(false)
  const { jobs } = useProcessing()
  const videos = active.videos
  const previewSource = videos.find(source => source.id === preview)
  const readyVideos = videos.filter(source => chatReadiness(source, jobs[source.id])?.ready)
  const readyIds = new Set(readyVideos.map(source => source.id))
  const attached = whole ? readyVideos : videos.filter(source => ids.includes(source.id))
  const selected = attached.filter(source => readyIds.has(source.id)).map(source => source.id)
  const excluded = whole ? videos.length - readyVideos.length : attached.length - selected.length
  const scope: Scope = whole && !excluded ? 'project' : selected.length === 1 ? 'video' : 'selected'
  const selectionTooLarge = scope !== 'project' && selected.length > 64

  async function submit() {
    const query = text.trim()
    if (!query || !selected.length || selectionTooLarge || busy) return
    setBusy(true)
    setError('')
    try {
      const name = query.split('\n')[0].slice(0, 88).trim()
      const chat = await api<Conversation>(chatPath(active.id), { name, scope, video_ids: scope === 'project' ? [] : selected })
      created({ chatId: chat.id, text: query, cloud: allowCloud && cloud })
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  function toggle(id: string) {
    setIds(values => values.includes(id) ? values.filter(value => value !== id) : readyIds.has(id) ? [...values, id] : values)
  }

  const choose = () => setChoosing(true)
  return <ExplorerSplit id="new-chat-explorer" className="launch-split" open={Boolean(previewOpen && previewSource)}
    close={() => { setPreviewOpen(false); document.getElementById('new-question')?.focus() }}
    explorer={previewSource && <VideoWorkspace key={previewSource.id} sources={[previewSource]} visible={previewOpen} />}>
  <div className="new-workspace">
    <header className="new-hero">
      <h1>Ask about your footage</h1>
      <p>{videos.length ? 'Find a moment, ask what happened, or follow a story across recordings.'
        : 'Add a recording to find moments, ask questions, and jump straight to the evidence.'}</p>
    </header>
    <div className="new-composer">
      <Composer inputId="new-question" text={text} setText={setText} submit={() => void submit()} busy={busy}
        disabled={!selected.length || selectionTooLarge} placeholder="Ask a question about your recordings…"
        attachments={attached.length > 0 && <SourceAttachments projectName={active.name} sources={attached}
          whole={whole} excluded={excluded} onChoose={choose} onRemove={id => setIds(values => values.filter(value => value !== id))} />}>
        {videos.length ? <button type="button" className="studio-button source-choose-button" onClick={choose} aria-haspopup="dialog">
          <Icon name="plus" size={16} />Sources
        </button> : <button type="button" className="studio-button" onClick={addFootage}>
          <Icon name="upload" size={16} />Add footage
        </button>}
        {allowCloud && <Checkbox className="scope-pill" checked={cloud} onChange={setCloud}>Use cloud reasoning</Checkbox>}
      </Composer>
      <Problem message={error} />
      {selectionTooLarge ? <p className="workspace-note" role="status">Select up to 64 ready recordings.</p>
        : excluded > 0 ? <p className="workspace-note" role="status">
          {excluded} {excluded === 1 ? 'recording is' : 'recordings are'} excluded until ready.
          {' '}<button type="button" className="scope-link" onClick={choose}>View sources</button>
        </p> : videos.length > 0 && !selected.length ? <p className="workspace-note">Choose ready recordings to send a question.</p> : null}
    </div>
    {videos.length > 0 && <section className="new-suggestions" aria-label="Suggested questions">
      <div className="prompt-grid">{prompts.map(item => <button key={item.label} type="button" className="prompt-card"
        onClick={() => { setText(item.prompt); document.getElementById('new-question')?.focus() }}>
        <Icon name={item.icon} size={15} /><span>{item.label}</span></button>)}</div>
    </section>}
    {choosing && <SourceChooser project={active.id} recordings={videos} selected={ids} whole={whole} setWhole={setWhole}
      toggle={toggle} onClose={() => setChoosing(false)} onImport={addFootage}
      onPreview={id => { setPreview(id); setPreviewOpen(true) }} />}
  </div>
  </ExplorerSplit>
}
