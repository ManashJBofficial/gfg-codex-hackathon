import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { Icon } from './ui'

export type FeedbackTone = 'success' | 'info' | 'error'
type Notify = (text: string, tone?: FeedbackTone) => void

const Feedback = createContext<Notify>(() => {})

export function FeedbackProvider({ children }: { children: ReactNode }) {
  const [notice, setNotice] = useState<{ text: string; tone: FeedbackTone }>()
  const notify = useCallback<Notify>((text, tone = 'success') => setNotice({ text, tone }), [])
  useEffect(() => {
    if (!notice) return
    const timeout = window.setTimeout(() => setNotice(undefined), 5400)
    return () => window.clearTimeout(timeout)
  }, [notice])
  return <Feedback.Provider value={notify}>
    {children}
    <div className="studio-notices" role="status" aria-live="polite">
      {notice && <div className="studio-toast" data-tone={notice.tone}>
        <Icon name={notice.tone === 'error' ? 'alert' : notice.tone === 'info' ? 'info' : 'check'} size={17} />
        <span>{notice.text}</span>
        <button type="button" className="icon-button" aria-label="Dismiss notification"
          onClick={() => setNotice(undefined)}><Icon name="close" size={15} /></button></div>}
    </div>
  </Feedback.Provider>
}

export function useFeedback() { return useContext(Feedback) }
