import { useState } from 'react'
import type { ProjectDetails } from '../api'
import { errorMessage } from '../api'
import { beginChat, chatRequest, discardChatRequest, pendingCreation, runChatRequest, useChatRequests } from './chatRequests'
import { cloudBlocker, Composer, ReasoningMode } from './Composer'
import type { CloudAccess } from './Composer'
import { SourceScope, SourceChooser } from './SourceChooser'
import { Icon, Problem, Tooltip } from './ui'
import { chatReadiness, useProcessing } from './processingState'
import { ExplorerSplit } from './ExplorerSplit'
import { VideoWorkspace } from './VideoWorkspace'
import { projectLabel } from './ProjectEditor'
import { page } from './route'

const prompts = [
  { label: 'Find key moments', prompt: 'Find three distinct turning points and cite the evidence for each.' },
  { label: 'Summarize the footage', prompt: 'Give me a concise overview of what happened in the selected recordings.' },
  { label: 'What changed?', prompt: 'Summarize how the activity changes from the beginning to the end.' },
  { label: 'Suggest Shorts', prompt: 'Suggest three distinct Shorts of 30 to 55 seconds with a hook and payoff.' },
]

export function NewChat({ active, addFootage, created, onChange, initialText = '', initialSources = [], cloudAccess }: {
  active: ProjectDetails; addFootage: () => void; created: (id: string) => void; onChange: () => void;
  initialText?: string; initialSources?: string[]; cloudAccess?: CloudAccess
}) {
  const [text, setText] = useState(initialText)
  const [ids, setIds] = useState(initialSources)
  const [whole, setWhole] = useState(!initialSources.length)
  const [modeChoice, setCloud] = useState<boolean>()
  const cloud = modeChoice ?? Boolean(cloudAccess?.defaultCloud)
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
  const reasoningBlocker = cloudBlocker(cloudAccess)
  const excluded = whole ? videos.length - readyVideos.length : attached.length - selected.length
  const selectionTooLarge = selected.length > 500
  useChatRequests()
  const pending = pendingCreation(active.id)
  const busy = Boolean(pending && chatRequest(active.id, pending.id).running)
  const playable = (video: ProjectDetails['videos'][number]) => jobs[video.id]?.capabilities?.playback ?? video.original_available !== false
  const explorerSource = (previewSource && playable(previewSource) ? previewSource : undefined)
    ?? attached.find(playable) ?? videos.find(playable)
  const explorerOpen = Boolean(previewOpen && previewSource)

  function submit() {
    const query = text.trim()
    if ((!pending && (!query || !selected.length || selectionTooLarge)) || busy) return
    setError('')
    try {
      const locationAtSubmit = location.href
      const id = pending?.id ?? beginChat(active.id, selected, query, !reasoningBlocker && cloud, modeChoice)
      void runChatRequest(active.id, id, conversation => {
        onChange()
        if (location.href === locationAtSubmit) created(conversation)
      })
    } catch (error) { setError(errorMessage(error)) }
  }

  function toggle(id: string) {
    setIds(values => values.includes(id) ? values.filter(value => value !== id) : readyIds.has(id) ? [...values, id] : values)
  }

  const choose = () => setChoosing(true)
  function openPreview(id: string) { setPreview(id); setPreviewOpen(true) }
  return <div className="launch-workspace">
    <header className="workspace-header launch-header">
      <div className="launch-context">
        <span className="truncate" title={projectLabel(active)}>{projectLabel(active)}</span>
        <span className="launch-context-divider" aria-hidden="true" />
        <span>New chat</span>
      </div>
      <Tooltip label={explorerOpen ? 'Hide video explorer' : 'Open video explorer'}>
        <button className="icon-button launch-explorer-toggle" type="button" aria-controls="new-chat-explorer"
          aria-expanded={explorerOpen} aria-label={explorerOpen ? 'Hide video explorer' : 'Open video explorer'}
          disabled={!explorerSource} onClick={() => {
            if (explorerOpen) setPreviewOpen(false)
            else if (explorerSource) openPreview(explorerSource.id)
          }}><Icon name="explorer" size={17} /></button>
      </Tooltip>
    </header>
  <ExplorerSplit id="new-chat-explorer" className="launch-split" open={explorerOpen}
    close={() => { setPreviewOpen(false); document.getElementById('new-question')?.focus() }}
    explorer={previewSource && <VideoWorkspace key={previewSource.id} sources={[previewSource]} visible={previewOpen} />}>
  <div className="new-workspace">
    <header className="new-hero">
      <h1>Ask about your footage</h1>
      <p>{videos.length ? 'Find a moment, follow a thread, or ask across recordings.'
        : 'Add a recording to search it, ask questions, and jump to the evidence.'}</p>
    </header>
    <div className="new-composer">
      <Composer inputId="new-question" text={pending?.question.text ?? text} setText={setText} submit={submit} busy={busy}
        disabled={Boolean(pending) || !selected.length || selectionTooLarge} placeholder="What would you like to find?"
        mode={<ReasoningMode blocked={reasoningBlocker} cloud={cloud} onChange={setCloud} disabled={busy} />}>
        <Tooltip label="Add footage">
          <button type="button" className={'composer-control' + (videos.length ? ' composer-add' : '')}
            onClick={addFootage} aria-label="Add footage"><Icon name="plus" size={17} />{!videos.length && 'Add footage'}</button>
        </Tooltip>
        {videos.length > 0 && <SourceScope sources={attached} whole={whole} excluded={excluded} onChoose={choose}
          onRemove={id => setIds(values => values.filter(value => value !== id))} />}
      </Composer>
      <Problem message={error} />
      {busy && <p className="workspace-note inline-activity" role="status"><Icon name="activity" size={15} />
        <span>Starting the conversation and sending your question…</span></p>}
      {cloudAccess?.needsConnection && <p className="workspace-note">
        Finish connecting your saved provider in <a className="scope-link" href={page('settings', active.id)}>Settings</a>.
      </p>}
      {pending && !busy && <div className="chat-readiness">
        <Problem message={pending.error || 'Conversation creation was interrupted.'} />
        <div className="row wrap">
          <button type="button" className="studio-button" onClick={submit}>Retry starting chat</button>
          <button type="button" className="studio-button" onClick={() => {
            setText(pending.question.text)
            discardChatRequest(pending.id)
          }}>Start a different question</button>
        </div>
      </div>}
      {selectionTooLarge ? <p className="workspace-note" role="status">Select up to 500 ready recordings.</p>
        : excluded > 0 ? <p className="workspace-note" role="status">
          {excluded} {excluded === 1 ? 'recording is' : 'recordings are'} excluded until ready.
          {' '}<button type="button" className="scope-link" onClick={choose}>View sources</button>
        </p> : videos.length > 0 && !selected.length ? <p className="workspace-note">Choose ready recordings to send a question.</p> : null}
    </div>
    {videos.length > 0 && <section className="new-suggestions" aria-label="Suggested questions">
      <div className="prompt-grid">{prompts.map(item => <button key={item.label} type="button" className="prompt-card"
        onClick={() => { setText(item.prompt); document.getElementById('new-question')?.focus() }}>
        {item.label}</button>)}</div>
    </section>}
    {choosing && <SourceChooser project={active.id} recordings={videos} selected={ids} whole={whole} setWhole={setWhole}
      toggle={toggle} onClose={() => setChoosing(false)} onImport={addFootage}
      onPreview={openPreview} />}
  </div>
  </ExplorerSplit>
  </div>
}
