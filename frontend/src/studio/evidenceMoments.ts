import type { Citation } from './data'

type Reference = { citation: Citation; index: number }

function sameMoment(a: Citation, b: Citation) {
  if (a.video_id !== b.video_id) return false
  const overlap = Math.min(a.end, b.end) - Math.max(a.start, b.start)
  const duration = Math.max(a.end - a.start, b.end - b.start, 1)
  if (a.start === b.start && a.end === b.end || overlap / duration >= .65) return true
  if (Math.abs(a.start - b.start) > 2_000_000 || Math.abs(a.end - b.end) > 2_000_000 || overlap < -600_000) return false
  const words = (text: string) => new Set(text.toLocaleLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? [])
  const left = words(a.text), right = words(b.text)
  const shared = [...left].filter(word => right.has(word)).length
  return shared >= 3 && shared / Math.max(left.size, right.size) >= .7
}

export function groupEvidenceMoments(citations: Citation[]) {
  const groups: Reference[][] = []
  for (const [index, citation] of citations.entries()) {
    // Compare against the full group to avoid chaining distinct consecutive events.
    const group = groups.find(members => members.every(item => sameMoment(item.citation, citation)))
    if (group) group.push({ citation, index })
    else groups.push([{ citation, index }])
  }
  return groups
}
