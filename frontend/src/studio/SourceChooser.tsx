import { useState } from 'react'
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

export function SourceAttachments({ projectName, sources, whole, excluded, onChoose, onRemove }: {
  projectName: string; sources: Recording[]; whole: boolean; excluded: number;
  onChoose: () => void; onRemove: (id: string) => void
}) {
  const { jobs } = useProcessing()
  const readyCount = sources.filter(source => chatReadiness(source, jobs[source.id])?.ready).length
  if (!sources.length) return null
  if (whole) return <button className="attachment-chip" type="button" onClick={onChoose}
    aria-haspopup="dialog" aria-label={'Choose recordings for ' + projectName}>
    <Icon name="layers" size={16} />
    <span className="attachment-copy"><strong className="truncate">{projectName}</strong>
      <small>{excluded ? 'Ready recordings' : 'Entire project'} · {readyCount} ready</small></span>
    <Icon name="chevron" size={14} />
  </button>
  if (sources.length > 2) return <button className="attachment-chip" type="button" onClick={onChoose}
    aria-haspopup="dialog" aria-label={'Manage ' + sources.length + ' selected recordings'}>
    <SourceThumbnail recording={sources[0]} />
    <span className="attachment-copy"><strong>{sources.length} recordings selected</strong>
      <small>{readyCount} ready{readyCount !== sources.length && ' · ' + (sources.length - readyCount) + ' excluded'}</small></span>
    <Icon name="chevron" size={14} />
  </button>
  return <div className="attachment-list">
    {sources.map(source => <div className="attachment-chip" key={source.id}>
      <button className="attachment-hit" type="button" onClick={onChoose} aria-haspopup="dialog"
        aria-label={'Manage sources: ' + recordingName(source)}>
        <SourceThumbnail recording={source} />
        <span className="attachment-copy"><strong className="truncate" title={recordingName(source)}>{recordingName(source)}</strong>
          <RecordingStatus recording={source} /></span>
      </button>
      <button className="icon-button" type="button" onClick={() => onRemove(source.id)}
        aria-label={'Remove ' + recordingName(source)}><Icon name="close" size={14} /></button>
    </div>)}
  </div>
}

export function SourceChooser({ project, recordings, whole, selected, setWhole, toggle, onClose, onImport, onPreview }: {
  project: string; recordings: Recording[]; whole: boolean; selected: string[];
  setWhole: (whole: boolean) => void; toggle: (id: string) => void; onClose: () => void; onImport: () => void;
  onPreview: (id: string) => void
}) {
  const [filter, setFilter] = useState('')
  const { jobs } = useProcessing()
  const matching = recordings.filter(recording => recordingName(recording).toLowerCase().includes(filter.trim().toLowerCase()))
  const notReady = recordings.filter(recording => !chatReadiness(recording, jobs[recording.id])?.ready).length
  return <Dialog title="Choose recordings" onClose={onClose} className="source-picker-dialog">
    <div className="segmented" role="group" aria-label="Chat scope">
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
            <a href={page('processing', project, recording.id)} onClick={onClose}>View processing</a>
          </div>}
        </li>
      })}
    </ul>
    {!matching.length && <p className="workspace-note">{recordings.length ? 'No recordings match the filter.' : 'This project has no recordings.'}</p>}
    <div className="row spread wrap">
      <button type="button" className="studio-button" onClick={() => { onClose(); onImport() }}>
        <Icon name="upload" size={15} />Import footage</button>
      <button type="button" className="studio-button primary" onClick={onClose}>Done</button>
    </div>
  </Dialog>
}
