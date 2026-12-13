import type { ReactNode } from 'react'

const listItem = /^(?:([-+*])|(\d+)[.)])\s+(.+)$/
const heading = /^#{1,6}\s+(.+)$/

/** Render the answer's Markdown subset as text and React elements. */
export function AnswerText({ answer, reference }: {
  answer: string
  reference?: (label: string) => { title: string; open: () => void } | undefined
}) {
  function inline(text: string): ReactNode[] {
    return text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*|\[\d+(?:,\s*\d+)*\])/g).map((part, i) => {
      if (part.startsWith('**') && part.endsWith('**') && part.length > 4) return <strong key={i}>{inline(part.slice(2, -2))}</strong>
      if (/^`[^`]+`$/.test(part)) return <code key={i}>{part.slice(1, -1)}</code>
      if (/^\*[^*]+\*$/.test(part)) return <em key={i}>{inline(part.slice(1, -1))}</em>
      if (reference && /^\[\d+(?:,\s*\d+)*\]$/.test(part)) {
        return <span key={i} className="citation-group">{part.slice(1, -1).split(',').map((token, j) => {
          const label = token.trim()
          const link = reference(label)
          return link ? <button key={j} type="button" className="inline-citation" onClick={link.open}
            title={link.title} aria-label={'Citation ' + label + '. ' + link.title}>{label}</button>
            : <span key={j}>[{label}]</span>
        })}</span>
      }
      return part
    })
  }

  const lines = answer.split(/\r?\n/)
  const blocks: ReactNode[] = []
  for (let index = 0; index < lines.length;) {
    const start = index
    const line = lines[index++].trim()
    if (!line) continue
    const title = heading.exec(line)
    const item = listItem.exec(line)
    if (line.startsWith('```')) {
      const code = []
      while (index < lines.length && !lines[index].trim().startsWith('```')) code.push(lines[index++])
      if (index < lines.length) index++
      blocks.push(<pre key={start}><code>{code.join('\n')}</code></pre>)
    } else if (title) {
      blocks.push(<h4 key={start}>{inline(title[1])}</h4>)
    } else if (item) {
      const ordered = Boolean(item[2])
      const items = [<li key={start}>{inline(item[3])}</li>]
      while (index < lines.length) {
        const next = listItem.exec(lines[index].trim())
        if (!next || Boolean(next[2]) !== ordered) break
        items.push(<li key={index++}>{inline(next[3])}</li>)
      }
      blocks.push(ordered ? <ol key={start} start={Number(item[2])}>{items}</ol> : <ul key={start}>{items}</ul>)
    } else {
      const paragraph = [line]
      while (index < lines.length) {
        const next = lines[index].trim()
        if (!next || heading.test(next) || listItem.test(next) || next.startsWith('```')) break
        paragraph.push(next)
        index++
      }
      blocks.push(<p key={start}>{inline(paragraph.join(' '))}</p>)
    }
  }
  return <>{blocks}</>
}
