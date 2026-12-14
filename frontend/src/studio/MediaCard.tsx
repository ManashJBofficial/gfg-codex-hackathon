import { clock, recordingName } from './data'
import type { Recording } from './data'
import { RecordingStatus, Thumbnail } from './Recordings'
import { page } from './route'
import { chatReadiness, recordingPhase, useProcessing } from './processingState'
import { Icon, Skeleton } from './ui'

export type MediaView = 'grid' | 'list'
export type MediaMenuItem = { label: string; href?: string; run?: () => void; danger?: boolean }

export function MediaCard({ recording, project, view = 'grid', memberships, onChat, chatUnavailable, menu = [] }: {
  recording: Recording; project: string; view?: MediaView; memberships?: string[];
  onChat?: () => void; chatUnavailable?: string; menu?: MediaMenuItem[]
}) {
  const { jobs, errors } = useProcessing()
  const job = jobs[recording.id]
  const readiness = chatReadiness(recording, job)
  const phase = recordingPhase(recording, job, errors[recording.id])
  const name = recordingName(recording)
  const href = page('recording', project, recording.id)
  const canChat = Boolean(onChat && readiness?.ready)
  const chatReason = canChat ? 'Chat about ' + name : chatUnavailable ?? readiness?.blockers[0]?.reason ?? 'Checking chat readiness'
  const projectNames = (memberships ?? []).filter(Boolean)
  const membership = projectNames.length ? projectNames.join(', ') : 'Not in a project'
  const membershipTitle = projectNames.length ? 'In ' + projectNames.join(', ') : 'Not in any project'
  return <article className="media-card" data-view={view} data-phase={phase}>
    <a className="media-card-thumb" href={href} tabIndex={-1} aria-hidden="true" title={name}>
      <Thumbnail recording={recording} />
    </a>
    <div className="media-card-body">
      <h3 className="media-card-title clamp-two" title={name}>{name}</h3>
      <div className="media-card-facts">
        <span className="media-card-duration" title="Duration"><Icon name="clock" size={13} /><span>{clock(recording.duration)}</span></span>
        <RecordingStatus recording={recording} />
      </div>
      <p className="media-card-membership" title={membershipTitle}>
        <Icon name="folder" size={13} /><span className="truncate">{membership}</span>
      </p>
    </div>
    <div className="media-card-actions">
      <a className="media-action media-preview" href={href} aria-label={'Preview ' + name}>
        <Icon name="play" size={14} />Preview
      </a>
      <span className="media-chat-wrap" title={canChat ? undefined : chatReason}>
        <button type="button" className="media-action media-chat" disabled={!canChat}
          title={canChat ? 'Chat about ' + name : undefined} aria-label={'Chat about ' + name} onClick={onChat}>
          <Icon name="chat" size={14} />Chat
        </button>
      </span>
      {menu.length > 0 && <details className="media-actions chat-actions"
        onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false }}
        onKeyDown={event => {
          if (event.key !== 'Escape') return
          event.currentTarget.querySelector('summary')?.focus()
          event.currentTarget.open = false
        }}>
        <summary className="icon-button" title="More actions" aria-label={'Actions for ' + name}><Icon name="more" size={17} /></summary>
        <div>{menu.map(item => item.href
          ? <a key={item.label} href={item.href} className={item.danger ? 'danger-text' : undefined} onClick={event => {
            event.currentTarget.closest('details')?.removeAttribute('open')
          }}>{item.label}</a>
          : <button key={item.label} type="button" className={item.danger ? 'danger-text' : undefined} onClick={event => {
            const details = event.currentTarget.closest('details')
            details?.querySelector('summary')?.focus()
            details?.removeAttribute('open')
            item.run?.()
          }}>{item.label}</button>)}</div>
      </details>}
    </div>
  </article>
}

export function MediaSkeleton({ view = 'grid', count }: { view?: MediaView; count?: number }) {
  const total = count ?? (view === 'grid' ? 8 : 4)
  return <div role="status" aria-label="Loading recordings" className={view === 'grid' ? 'library-grid' : 'library-list'}>
    <span className="sr-only">Loading recordings</span>
    {Array.from({ length: total }, (_, index) => <div className="media-card-skeleton" data-view={view} key={index}>
      <Skeleton className="skeleton-preview" />
      <div className="media-card-skeleton-body">
        <Skeleton className="media-skeleton-title" />
        <div className="media-card-skeleton-facts"><Skeleton className="media-skeleton-meta" /><Skeleton className="media-skeleton-meta short" /></div>
        <Skeleton className="media-skeleton-membership" />
      </div>
      <div className="media-card-skeleton-actions">
        <Skeleton className="media-skeleton-button" /><Skeleton className="media-skeleton-button" /><Skeleton className="media-skeleton-menu" />
      </div>
    </div>)}
  </div>
}
