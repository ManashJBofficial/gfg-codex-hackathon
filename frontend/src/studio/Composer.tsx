import type { ReactNode } from 'react'
import { Icon } from './ui'

export function Composer({ text, setText, submit, children, busy, disabled, cancel, placeholder, inputId }: {
  text: string; setText: (text: string) => void; submit: () => void; children?: ReactNode
  busy?: boolean; disabled?: boolean; cancel?: () => void; placeholder: string; inputId?: string
}) {
  function send() { if (!disabled && !busy && text.trim()) submit() }
  return <form className="studio-composer" onSubmit={event => { event.preventDefault(); send() }}>
    <textarea id={inputId} value={text} onChange={event => setText(event.target.value)} rows={2} maxLength={600}
      aria-label="Ask about your footage" placeholder={placeholder} onKeyDown={event => {
        if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
          event.preventDefault()
          send()
        }
      }} />
    <div className="composer-actions row spread">
      <div className="row wrap">{children}</div>
      {busy && cancel
        ? <button type="button" className="studio-button" onClick={cancel}><Icon name="stop" size={14} />Stop</button>
        : <button className="studio-button primary" disabled={disabled || busy || !text.trim()}>
          <Icon name="send" size={16} />{busy ? 'Starting…' : 'Ask'}</button>}
    </div>
  </form>
}
