import { createContext, useContext, useEffect, useState } from 'react'
import type { ReactNode } from 'react'
import { Icon } from './ui'

const Feedback = createContext<(text: string) => void>(() => {})

export function FeedbackProvider({ children }: { children: ReactNode }) {
  const [notice, setNotice] = useState<{ text: string }>()
  useEffect(() => {
    if (!notice) return
    const timeout = window.setTimeout(() => setNotice(undefined), 5400)
    return () => window.clearTimeout(timeout)
  }, [notice])
  return <Feedback.Provider value={text => setNotice({ text })}>
    {children}
    <div className="studio-notices" role="status" aria-live="polite">
      {notice && <div className="studio-toast"><Icon name="check" size={17} /><span>{notice.text}</span>
        <button type="button" className="icon-button" aria-label="Dismiss notification"
          onClick={() => setNotice(undefined)}><Icon name="close" size={15} /></button></div>}
    </div>
  </Feedback.Provider>
}

export function useFeedback() { return useContext(Feedback) }
