import { useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import { Icon, Tooltip } from './ui'

const minShare = 34
const maxShare = 66
const preferredShare = (value: number) => Math.min(maxShare, Math.max(minShare, value))

export function ExplorerSplit({ id, open, close, explorer, children, className = '' }: {
  id: string; open: boolean; close: () => void; explorer?: ReactNode; children: ReactNode; className?: string
}) {
  const [share, setShare] = useState(() => preferredShare(Number(localStorage.getItem('studio-explorer-width')) || 48))
  const [dragging, setDragging] = useState(false)

  function change(value: number) {
    const width = preferredShare(value)
    setShare(width)
    localStorage.setItem('studio-explorer-width', String(width))
  }

  return <div className={'workspace-split ' + className + (open ? ' explorer-open' : ' explorer-closed') +
    (dragging ? ' explorer-resizing' : '')} style={{ '--explorer-width': share + '%' } as CSSProperties}>
    {children}
    {open && <div className="explorer-divider" role="separator" aria-label="Resize video explorer"
      aria-orientation="vertical" aria-controls={id} aria-valuemin={minShare} aria-valuemax={maxShare}
      aria-valuenow={Math.round(share)} aria-valuetext={Math.round(share) + '% preferred explorer width'} tabIndex={0}
      onPointerDown={event => {
        if (event.button !== 0 || !event.isPrimary) return
        event.currentTarget.setPointerCapture(event.pointerId)
        event.currentTarget.focus()
        setDragging(true)
      }}
      onPointerMove={event => {
        if (!event.currentTarget.hasPointerCapture(event.pointerId)) return
        const bounds = event.currentTarget.parentElement?.getBoundingClientRect()
        if (bounds?.width) setShare(preferredShare((bounds.right - event.clientX) / bounds.width * 100))
      }}
      onLostPointerCapture={() => { setDragging(false); change(share) }}
      onKeyDown={event => {
        let width = share
        if (event.key === 'ArrowLeft') width += 4
        else if (event.key === 'ArrowRight') width -= 4
        else if (event.key === 'Home') width = minShare
        else if (event.key === 'End') width = maxShare
        else return
        event.preventDefault()
        change(width)
      }} />}
    <section id={id} className="explorer-pane" aria-label="Video explorer" hidden={!open}>
      <div className="explorer-pane-heading row spread"><h2>Video explorer</h2>
        <Tooltip label="Hide video explorer">
          <button type="button" className="icon-button" onClick={close} aria-label="Hide video explorer">
            <Icon name="close" size={16} />
          </button>
        </Tooltip>
      </div>
      <div className="explorer-pane-body">{explorer}</div>
    </section>
  </div>
}
