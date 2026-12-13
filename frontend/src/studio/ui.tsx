import { useEffect, useRef } from 'react'
import type { ReactNode } from 'react'

const paths = {
  play: 'M8 5v14l11-7z', film: 'M3 4h18v16H3zM7 4v16m10-16v16M3 9h4m-4 6h4m10-6h4m-4 6h4',
  plus: 'M12 5v14M5 12h14', search: 'm20 20-4-4m2-5a7 7 0 1 1-14 0 7 7 0 0 1 14 0Z',
  layers: 'm3 8 9-5 9 5-9 5zM3 12l9 5 9-5M3 16l9 5 9-5',
  spark: 'M12 2c1 6 4 9 10 10-6 1-9 4-10 10-1-6-4-9-10-10 6-1 9-4 10-10z',
  folder: 'M3 6h7l2 3h9v11H3z', chat: 'M20 4H4v13h4l4 4v-4h8z',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 7v5l3 2',
  activity: 'M21 12a9 9 0 1 1-9-9m0 0v4', settings: 'M4 7h16M4 17h16M9 4v6m6 4v6',
  panel: 'M3 4h18v16H3zM9 4v16m7-11-3 3 3 3',
  chevron: 'm6 9 6 6 6-6', arrow: 'M5 12h14m-7-7 7 7-7 7',
  send: 'm3 4 18 8-18 8 3-8zm3 8h15', close: 'm6 6 12 12M18 6 6 18',
  upload: 'M12 15V3m-5 5 5-5 5 5M4 15v5h16v-5',
  check: 'm5 12 4 4L19 6', link: 'M10 14l4-4m-5 6-2 2a3 3 0 0 1-4-4l4-4a3 3 0 0 1 4 0m2-2 2-2a3 3 0 0 1 4 4l-4 4a3 3 0 0 1-4 0',
  scissors: 'm9 10 11 10M9 14l11-10M10 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0Zm0 8a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z',
  shield: 'm12 22 6-5 2-5V5l-8-3-8 3v7l2 5zm-4-10 3 3 5-6',
}
export type IconName = keyof typeof paths

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
    strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>
}

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const modal = dialog.current
    modal?.showModal()
    return () => modal?.close()
  }, [])
  return <dialog className="studio-dialog" ref={dialog} aria-label={title}
    onCancel={event => { event.preventDefault(); onClose() }}
    onClick={event => { if (event.target === event.currentTarget) onClose() }}>
    <div className="dialog-inner">
      <div className="row spread"><h2>{title}</h2><button type="button" className="icon-button" onClick={onClose}
        aria-label="Close dialog"><Icon name="close" /></button></div>
      {children}
    </div>
  </dialog>
}

export function Empty({ icon = 'film', title, children }: { icon?: IconName; title: string; children?: ReactNode }) {
  return <div className="studio-empty"><span className="empty-icon"><Icon name={icon} size={24} /></span>
    <h3>{title}</h3>{children}</div>
}

export function Problem({ message }: { message?: string }) {
  return message ? <p role="alert" className="studio-problem">{message}</p> : null
}
