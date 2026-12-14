import { useState } from 'react'
import type { ReactNode } from 'react'
import { recordingName } from './data'
import type { Recording } from './data'
import { MediaFrame } from './MediaFrame'
import { chatReadiness, useProcessing } from './processingState'
import { RecordingStatus } from './Recordings'
import { page } from './route'
import { Checkbox, Dialog, Icon, SearchField } from './ui'

export function SourceThumbnail({ recording }: { recording: Recording }) {
  const frameId = useProcessing().jobs[recording.id]?.thumbnail_id
  return <span className="source-thumbnail"><MediaFrame frame={frameId ? { id: frameId } : undefined} /></span>
}

export function SourceScope({ sources, whole, excluded, onChoose, onRemove }: {
  sources: Recording[]; whole: boolean; excluded: number; onChoose: () => void; onRemove: (id: string) => void
}) {
  const { jobs } = useProcessing()
  const ready = sources.filter(source => chatReadiness(source, jobs[source.id])?.ready).length
  const single = !whole && sources.length === 1 ? sources[0] : undefined
  const label = whole ? (excluded ? 'Ready recordings' : 'Entire project')
    : single ? recordingName(single) : sources.length ? sources.length + ' recordings' : 'Choose recordings'
  return <div className="composer-scope">
    <button type="button" className="composer-control composer-source" onClick={onChoose} aria-haspopup="dialog"
      aria-label={'Choose recordings: ' + label} title={label}>
      {single ? <SourceThumbnail recording={single} /> : <Icon name={whole ? 'layers' : 'film'} size={15} />}
      <span className="truncate">{label}</span>
      {sources.length > 0 && <small className="composer-source-meta">{ready} ready</small>}
      <Icon name="chevron" size={12} />
    </button>
    {single && <button className="icon-button composer-remove" type="button" onClick={() => onRemove(single.id)}
      aria-label={'Remove ' + recordingName(single)}><Icon name="close" size={13} /></button>}
  </div>
}

export function SourceChooser({ project, recordings, whole, selected, setWhole, toggle, onClose, onImport, onPreview,
  title = 'Choose recordings', scopeLabel = 'Chat scope', footer }: {
  project: string; recordings: Recording[]; whole: boolean; selected: string[];
  setWhole: (whole: boolean) => void; toggle: (id: string) => void; onClose: () => void; onImport?: () => void;
  onPreview: (id: string) => void
  title?: string; scopeLabel?: string; footer?: ReactNode
}) {
  const [filter, setFilter] = useState('')
  const { jobs } = useProcessing()
  const matching = recordings.filter(recording => recordingName(recording).toLowerCase().includes(filter.trim().toLowerCase()))
  const notReady = recordings.filter(recording => !chatReadiness(recording, jobs[recording.id])?.ready).length
  return <Dialog title={title} onClose={onClose} className="source-picker-dialog">
    <div className="segmented" role="group" aria-label={scopeLabel}>
      <button type="button" aria-pressed={whole} onClick={() => setWhole(true)}>
        {notReady ? 'All ready recordings' : 'Entire project'}
      </button>
      <button type="button" aria-pressed={!whole} onClick={() => setWhole(false)}>Select recordings</button>
    </div>
    {recordings.length > 0 && <SearchField value={filter} onChange={event => setFilter(event.target.value)}
      placeholder="Filter recordings…" aria-label="Filter recordings" maxLength={200} />}
    <ul className="source-picker-list">
      {matching.map(recording => {
        const status = chatReadiness(recording, jobs[recording.id])
        const ready = Boolean(status?.ready)
        const playable = jobs[recording.id]?.capabilities?.playback ?? recording.original_available !== false
        const checked = whole ? ready : selected.includes(recording.id)
        return <li key={recording.id} className={ready ? 'source-picker-item' : 'source-picker-item unavailable-source'}>
          <div className="row spread source-picker-line">
            <Checkbox checked={checked} disabled={whole || (!ready && !checked)}
              onChange={() => toggle(recording.id)} className="source-picker-check">
              <span className="source-picker-ident">
                <SourceThumbnail recording={recording} />
                <span className="attachment-copy"><strong className="truncate">{recordingName(recording)}</strong>
                  <RecordingStatus recording={recording} /></span>
              </span>
            </Checkbox>
            <button type="button" className="icon-button" disabled={!playable} title="Preview recording"
              aria-label={'Preview ' + recordingName(recording)} onClick={() => { onClose(); onPreview(recording.id) }}>
              <Icon name="play" size={15} />
            </button>
          </div>
          {!ready && <div className="source-picker-blocker">
            <p>{status?.blockers[0]?.reason ?? 'Checking chat readiness.'}</p>
            <a href={page('processing', project, recording.id)} onClick={onClose}>View recording status</a>
          </div>}
        </li>
      })}
    </ul>
    {!matching.length && <p className="workspace-note">{recordings.length ? 'No recordings match the filter.' : 'This project has no recordings.'}</p>}
    {footer ?? <div className="row spread wrap">
      {onImport && <button type="button" className="studio-button" onClick={() => { onClose(); onImport() }}>
        <Icon name="upload" size={15} />Import footage</button>}
      <button type="button" className="studio-button primary" onClick={onClose}>Done</button>
    </div>}
  </Dialog>
}
