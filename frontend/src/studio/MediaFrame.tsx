import { useState } from 'react'
import { clockPrecise, framePath } from './data'
import { Icon, Skeleton } from './ui'

export type FramePreview = { id: string; time?: number; cited?: boolean }

export function MediaFrame({ frame, speech = false, onError }: {
  frame?: FramePreview | null; speech?: boolean; onError?: () => void
}) {
  const [loaded, setLoaded] = useState<string>()
  const [failed, setFailed] = useState<string>()
  return <span className="media-frame">
    {frame && failed !== frame.id ? <>
      {loaded !== frame.id && <Skeleton className="media-frame-loading" />}
      <img className={loaded === frame.id ? 'frame-visible' : undefined} src={framePath(frame.id)} loading="lazy" alt=""
        onLoad={() => setLoaded(frame.id)} onError={() => { setFailed(frame.id); onError?.() }} />
    </> : <span className="media-frame-fallback"><Icon name={speech ? 'chat' : 'film'} size={21} /></span>}
  </span>
}

export function MediaTime({ start, end }: { start: number; end: number }) {
  return <span className="media-time">
    <span>{clockPrecise(start)}–{clockPrecise(end)}</span>
    <span title="Duration"><span className="sr-only">Duration </span>{clockPrecise(Math.max(0, end - start))}</span>
  </span>
}
