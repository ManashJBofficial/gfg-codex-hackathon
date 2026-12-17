import { useState } from 'react'
import { api, errorMessage } from '../api'
import { chatRequest, discardChatRequest } from './chatRequests'
import { chatPath } from './data'
import { openPage } from './route'
import { Dialog, Icon, Problem } from './ui'

export function ConversationActions({ project, id, name, current, changed }: {
  project: string; id: string; name: string; current: boolean; changed: () => void
}) {
  const [action, setAction] = useState<'rename' | 'delete'>()
  const [title, setTitle] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function save() {
    if (busy || (action === 'rename' && !title.trim())) return
    setError('')
    if (action === 'delete' && chatRequest(project, id).running) {
      setError('Stop generation before deleting this conversation.')
      return
    }
    const startingUrl = location.href
    setBusy(true)
    try {
      if (action === 'rename') await api(chatPath(project, id), { name: title.trim() }, 'PATCH')
      else {
        await api(chatPath(project, id), undefined, 'DELETE')
        discardChatRequest(id)
        if (current && location.href === startingUrl) openPage('chat', project)
      }
      setAction(undefined)
      changed()
    } catch (failure) { setError(errorMessage(failure)) }
    finally { setBusy(false) }
  }

  return <>
    <details className="chat-actions"
      onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) event.currentTarget.open = false }}
      onKeyDown={event => {
        if (event.key !== 'Escape') return
        event.currentTarget.querySelector('summary')?.focus()
        event.currentTarget.open = false
      }}>
      <summary className="icon-button" title="Conversation actions" aria-label="Conversation actions"><Icon name="more" size={17} /></summary>
      <div>
        {(['rename', 'delete'] as const).map(next => <button key={next} type="button" onClick={event => {
          const menu = event.currentTarget.closest('details')
          menu?.querySelector('summary')?.focus()
          menu?.removeAttribute('open')
          setTitle(name)
          setError('')
          setAction(next)
        }}>{next === 'rename' ? 'Rename conversation' : 'Delete conversation'}</button>)}
      </div>
    </details>
    {action && <Dialog title={action === 'rename' ? 'Rename conversation' : 'Delete conversation?'}
      busy={busy} onClose={() => setAction(undefined)}>
      <form className="dialog-inner" onSubmit={event => { event.preventDefault(); void save() }}>
        {action === 'rename' ? <label>Conversation title<input autoFocus value={title} maxLength={100}
          onChange={event => setTitle(event.target.value)} /></label>
          : <p>This deletes the saved messages and citations from “{name}”.</p>}
        <Problem message={error} />
        <div className="row wrap">
          <button type="button" className="studio-button" disabled={busy} onClick={() => setAction(undefined)}>Cancel</button>
          <button className={'studio-button ' + (action === 'rename' ? 'primary' : 'danger')}
            disabled={busy || (action === 'rename' && !title.trim())} aria-busy={busy || undefined}>
            {busy ? (action === 'rename' ? 'Saving title…' : 'Deleting conversation…')
              : action === 'rename' ? 'Save title' : 'Delete conversation'}</button>
        </div>
      </form>
    </Dialog>}
  </>
}
