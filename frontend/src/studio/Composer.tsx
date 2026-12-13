import { useLayoutEffect, useRef } from 'react'
import type { ReactNode } from 'react'
import { Icon, Select, Tooltip } from './ui'

export function ReasoningMode({ allowed, cloud, onChange, disabled }: {
  allowed: boolean; cloud: boolean; onChange: (value: boolean) => void; disabled?: boolean
}) {
  if (!allowed) return <span className="composer-mode composer-mode-local" title="Local search">
    <Icon name="shield" size={15} /><span>Local search</span>
  </span>
  return <Select label="Reasoning mode" value={cloud ? 'cloud' : 'local'} onChange={mode => onChange(mode === 'cloud')}
    className="composer-mode" icon={cloud ? 'spark' : 'shield'} disabled={disabled} options={[
      { id: 'local', name: 'Local search' }, { id: 'cloud', name: 'Cloud reasoning' },
    ]} />
}

export function Composer({ text, setText, submit, children, mode, busy, disabled, cancel, placeholder, inputId }: {
  text: string; setText: (text: string) => void; submit: () => void; children?: ReactNode; mode?: ReactNode
  busy?: boolean; disabled?: boolean; cancel?: () => void; placeholder: string; inputId?: string
}) {
  const input = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    if (CSS.supports('field-sizing', 'content')) return
    const element = input.current
    if (!element) return
    function fit() {
      if (!element) return
      element.style.height = 'auto'
      element.style.height = element.scrollHeight + 'px'
    }
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [text])

  function send() { if (!disabled && !busy && text.trim()) submit() }
  return <form className="studio-composer" onSubmit={event => { event.preventDefault(); send() }}>
    <textarea ref={input} id={inputId} value={text} onChange={event => setText(event.target.value)} rows={2} maxLength={600}
      aria-label="Ask about your footage" placeholder={placeholder} onKeyDown={event => {
        if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
          event.preventDefault()
          send()
        }
      }} />
    <div className="composer-actions" aria-label="Question options">
      <div className="composer-tools">{children}</div>
      <div className="composer-end">
        {mode}
        {busy && cancel
          ? <Tooltip label="Stop generating"><button type="button" className="composer-send stop-send" onClick={cancel}
            aria-label="Stop generating"><Icon name="stop" size={15} /></button></Tooltip>
          : <button type="submit" className={'composer-send' + (busy ? ' inline-activity' : '')}
            aria-label={busy ? 'Starting conversation' : 'Send question'} title="Send question"
            disabled={disabled || busy || !text.trim()}>
            <Icon name={busy ? 'activity' : 'up'} size={18} />
          </button>}
      </div>
    </div>
  </form>
}
