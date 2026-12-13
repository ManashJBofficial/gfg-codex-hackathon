import { useState } from 'react'
import { clockPrecise, framePath, playbackThumbnailPath } from './data'
import { Icon, Skeleton } from './ui'

export type FramePreview = { id: string; time?: number; cited?: boolean }

export function MediaFrame({ frame, playback, speech = false, onError }: {
  frame?: FramePreview | null; playback?: { sourceId: string; at: number }; speech?: boolean; onError?: () => void
}) {
  const [loaded, setLoaded] = useState<string>()
  const [failedIndex, setFailedIndex] = useState<string>()
  const [failedPreview, setFailedPreview] = useState<string>()
  const indexed = frame ? framePath(frame.id) : undefined
  const preview = playback ? playbackThumbnailPath(playback.sourceId, playback.at) : undefined
  const url = indexed && failedIndex !== indexed ? indexed : preview
  return <span className="media-frame">
    {url && failedPreview !== url ? <>
      {loaded !== url && <Skeleton className="media-frame-loading" />}
      <img key={url} className={loaded === url ? 'frame-visible' : undefined} src={url} loading="lazy" alt=""
        onLoad={() => setLoaded(url)} onError={() => {
          if (url === indexed) setFailedIndex(url)
          else setFailedPreview(url)
          if (url !== indexed || !preview) onError?.()
        }} />
    </> : <span className="media-frame-fallback" title={playback ? 'Video preview unavailable' : undefined}>
      <Icon name={speech && !playback ? 'chat' : 'film'} size={21} /></span>}
  </span>
}

export function MediaTime({ start, end }: { start: number; end: number }) {
  return <span className="media-time">
    <span>{clockPrecise(start)}–{clockPrecise(end)}</span>
    <span title="Duration"><span className="sr-only">Duration </span>{clockPrecise(Math.max(0, end - start))}</span>
  </span>
}
